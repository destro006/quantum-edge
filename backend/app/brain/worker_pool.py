"""True ProcessPoolExecutor Zero-GIL Quant Worker Pool & Picklable Top-Level Worker Functions."""

from __future__ import annotations

import asyncio
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
import logging
import multiprocessing
import os
import pickle
import time
from typing import Any, Callable

import numpy as np
import pandas as pd

logger = logging.getLogger("quantum_edge.brain.worker_pool")


FEATURE_NAMES = [
    "symbol_id",
    "style_id",
    "atr_ratio",
    "adx",
    "chop",
    "ewo",
    "rsi4",
    "vwap_dist",
    "relative_vol",
    "spread_ratio",
    "news_sentiment",
    "utc_hour",
    "htf_alignment",
]


def _noop_ping() -> int:
    return 1


# ---------------------------------------------------------------- Purged time-series OOS gate & calibration
OOS_TEST_FRACTION = 0.20  # newest 20% of chronologically sorted lessons = untouched OOS test window
OOS_PURGE_TRADES = 5  # purge buffer between train and test (and inside calibration CV folds)
OOS_AUC_GATE = 0.53  # model may only influence live probability when true OOS AUC >= this
NEUTRAL_PRIOR_PROB = 0.55  # neutral fallback probability (55.0%) when the OOS gate fails / is inconclusive
MIN_OOS_TRAIN = 12
MIN_OOS_TEST = 6
CALIBRATION_CV_SPLITS = 3
MIN_CALIBRATION_POINTS = 8


def _lesson_epoch(r: dict[str, Any]) -> float | None:
    raw = r.get("created_at") or r.get("closed_at") or r.get("timestamp")
    if raw is None or raw == "":
        return None
    try:
        if isinstance(raw, (int, float)):
            v = float(raw)
            return v / 1000.0 if v > 1e12 else v
        s = str(raw).strip()
        try:
            v = float(s)
            return v / 1000.0 if v > 1e12 else v
        except ValueError:
            pass
        from datetime import datetime, timezone

        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:
        return None


def _chronological_order(rows: list[dict[str, Any]]) -> list[int]:
    """Oldest -> newest. Rows without a parseable timestamp are treated as oldest; ties keep input order."""
    epochs = [_lesson_epoch(r) for r in rows]
    return sorted(range(len(rows)), key=lambda i: (epochs[i] if epochs[i] is not None else float("-inf"), i))


def _fit_base_model(kind: str, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[Any, Any]:
    if kind == "HistGradientBoosting":
        from sklearn.ensemble import HistGradientBoostingClassifier  # type: ignore

        clf = HistGradientBoostingClassifier(max_depth=3, max_iter=35, learning_rate=0.08, random_state=42)
        clf.fit(X, y, sample_weight=w)
        return clf, None
    from sklearn.linear_model import SGDClassifier  # type: ignore
    from sklearn.preprocessing import StandardScaler  # type: ignore

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    clf = SGDClassifier(loss="log_loss", max_iter=400, tol=1e-3, random_state=42)
    clf.fit(Xs, y, sample_weight=w)
    return clf, scaler


def _raw_proba(clf: Any, scaler: Any, X: np.ndarray) -> np.ndarray:
    Xin = scaler.transform(X) if scaler is not None else X
    p = np.asarray(clf.predict_proba(Xin), dtype=float)[:, 1]
    return np.clip(np.nan_to_num(p, nan=NEUTRAL_PRIOR_PROB, posinf=1.0, neginf=0.0), 0.0, 1.0)


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=float), 1e-4, 1.0 - 1e-4)
    return np.log(pc / (1.0 - pc)).reshape(-1, 1)


def apply_platt_calibration(calibrator: Any, p_raw: np.ndarray) -> np.ndarray:
    """Map raw model probabilities through a fitted Platt (sigmoid) calibrator; identity when None."""
    if calibrator is None:
        return np.asarray(p_raw, dtype=float)
    return np.asarray(calibrator.predict_proba(_logit(p_raw)), dtype=float)[:, 1]


def _fit_platt_calibrator(kind: str, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> Any:
    """
    Platt/sigmoid calibration on purged, expanding-window (TimeSeriesSplit, gap=purge) out-of-fold scores.
    Never sees future rows for any OOF prediction. Returns None (identity) when the sample is too small,
    single-class, or the OOF ranking is non-positive (a monotone-decreasing map would invert the model).
    """
    try:
        from sklearn.linear_model import LogisticRegression  # type: ignore
        from sklearn.model_selection import TimeSeriesSplit  # type: ignore
    except ImportError:
        return None
    n = len(y)
    if n < MIN_CALIBRATION_POINTS * 2:
        return None
    try:
        tss = TimeSeriesSplit(n_splits=CALIBRATION_CV_SPLITS, gap=OOS_PURGE_TRADES)
        splits = list(tss.split(X))
    except ValueError:
        return None
    oof_p: list[float] = []
    oof_y: list[int] = []
    for tr_idx, te_idx in splits:
        if len(tr_idx) < 6 or len(np.unique(y[tr_idx])) < 2:
            continue
        try:
            clf, scaler = _fit_base_model(kind, X[tr_idx], y[tr_idx], w[tr_idx])
            oof_p.extend(_raw_proba(clf, scaler, X[te_idx]).tolist())
            oof_y.extend(int(v) for v in y[te_idx])
        except Exception:
            continue
    if len(oof_y) < MIN_CALIBRATION_POINTS or len(set(oof_y)) < 2:
        return None
    cal = LogisticRegression(C=1.0)
    cal.fit(_logit(np.array(oof_p)), np.array(oof_y, dtype=int))
    if float(cal.coef_[0][0]) <= 0.0:
        return None
    return cal


def _bars_to_df(bars_payload: Any) -> pd.DataFrame:
    """Reconstruct a DataFrame inside the worker subprocess from ndarray, columnar dict, or row list."""
    if isinstance(bars_payload, np.ndarray) and bars_payload.ndim == 2 and bars_payload.shape[1] >= 6:
        df = pd.DataFrame(bars_payload[:, :6], columns=["time", "open", "high", "low", "close", "volume"])
        df["time"] = df["time"].astype(np.int64)
        return df
    if isinstance(bars_payload, dict) and "close" in bars_payload:
        return pd.DataFrame(bars_payload)
    if isinstance(bars_payload, list):
        return pd.DataFrame(bars_payload)
    return pd.DataFrame()


def _apply_cost_settings(cost_settings_dict: dict[str, Any] | None) -> None:
    if not cost_settings_dict:
        return
    from app.brain.cost_model import real_cost_model

    real_cost_model.configure(
        crypto_roundtrip_fee_pct=float(cost_settings_dict.get("crypto_roundtrip_fee_pct", 0.08)),
        crypto_slippage_pct=float(cost_settings_dict.get("crypto_slippage_pct", 0.025)),
        gold_spread_usd=float(cost_settings_dict.get("gold_spread_usd", 0.35)),
        fx_spread_pips=float(cost_settings_dict.get("fx_spread_pips", 1.1)),
    )


def worker_fit_meta_filter(lessons: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Subprocess Zero-GIL training of source-weighted HistGradientBoosting / OnlineSGDClassifier with a
    purged time-series OOS gate + Platt calibration:
      1. sort lessons chronologically (`created_at`), train on the oldest 80%, purge 5 trades, test on newest 20%
      2. true OOS `oos_auc` (roc_auc_score; None for single-class test) + `brier_score` of calibrated probs
      3. only when `oos_auc >= 0.53` refit the final calibrated model on the full clean set and ship it;
         otherwise ship NO model -> live probability falls back to the neutral 0.55 prior.
    Returns picklable primitives / bytes only (ProcessPoolExecutor spawn-safe).
    """
    from app.brain.storage import LIVE_FORWARD_SOURCES, compute_lesson_weight, normalize_trade_source

    try:
        from sklearn.ensemble import HistGradientBoostingClassifier  # type: ignore
        from sklearn.linear_model import SGDClassifier  # type: ignore
        from sklearn.metrics import brier_score_loss, roc_auc_score  # type: ignore
        from sklearn.preprocessing import StandardScaler  # type: ignore
    except ImportError:
        HistGradientBoostingClassifier = None
        SGDClassifier = None
        StandardScaler = None

    from app.market.instruments import INSTRUMENTS

    symbol_order = list(INSTRUMENTS.keys())
    symbol_map = {sym: float(i) for i, sym in enumerate(symbol_order)}
    style_map = {"SCALP": 0.0, "INTRADAY": 1.0, "SWING": 2.0}

    valid_raw = [r for r in lessons if r.get("symbol") in symbol_map]
    valid = [valid_raw[i] for i in _chronological_order(valid_raw)]
    src_counts = {
        "HISTORICAL_REPLAY": 0,
        "SHADOW_LIVE": 0,
        "PAPER_LIVE_FORWARD": 0,
        "REAL_LIVE": 0,
    }
    gate_defaults: dict[str, Any] = {
        "calibrator_bytes": None,
        "calibration": "NONE",
        "oos_auc": None,
        "brier_score": None,
        "oos_gate_passed": False,
        "oos_gate_threshold": OOS_AUC_GATE,
        "neutral_prior_prob": NEUTRAL_PRIOR_PROB,
        "oos_train_samples": 0,
        "oos_test_samples": 0,
        "purge_trades": OOS_PURGE_TRADES,
    }
    now_ts = time.time()
    rows_x: list[list[float]] = []
    rows_y: list[int] = []
    rows_w: list[float] = []
    for r in valid:
        ts = normalize_trade_source(r.get("trade_source"), r.get("source"))
        src_counts[ts] = src_counts.get(ts, 0) + 1
        rows_x.append(
            [
                symbol_map.get(str(r.get("symbol", "")), 0.0),
                style_map.get(str(r.get("style", "INTRADAY")).upper(), 1.0),
                float(r.get("atr_ratio", 1.0)),
                float(r.get("adx", 22.0)),
                float(r.get("chop", 48.0)),
                float(r.get("ewo", 0.0)),
                float(r.get("rsi4", 50.0)),
                float(r.get("vwap_dist", 0.0)),
                float(r.get("relative_vol", r.get("volume_ratio", 1.0))),
                float(r.get("spread_ratio", 0.4)),
                float(r.get("news_sentiment", 0.0)),
                float(r.get("utc_hour", 12)),
                float(r.get("htf_alignment", 1.0)),
            ]
        )
        rows_y.append(int(r.get("outcome", 1 if float(r.get("pnl_r", 0.0)) > 0 else 0)))
        rows_w.append(compute_lesson_weight(r, now_ts=now_ts))

    if len(valid) < 12 or SGDClassifier is None or StandardScaler is None:
        return {
            "kind": "CALIBRATED_PRIOR",
            "samples": len(valid),
            "model_bytes": None,
            "scaler_bytes": None,
            "source_counts": src_counts,
            "live_samples": sum(src_counts.get(k, 0) for k in LIVE_FORWARD_SOURCES),
            **gate_defaults,
        }

    X = np.nan_to_num(np.array(rows_x, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    y = np.array(rows_y, dtype=int)
    w = np.nan_to_num(np.array(rows_w, dtype=float), nan=1.0, posinf=1.0, neginf=1.0)
    stds = np.std(X, axis=0)
    active_indices = [idx for idx, s in enumerate(stds) if float(s) >= 1e-9]
    dropped_features = [FEATURE_NAMES[idx] for idx, s in enumerate(stds) if float(s) < 1e-9]
    if len(np.unique(y)) < 2 or not active_indices:
        return {
            "kind": "CALIBRATED_PRIOR",
            "samples": len(valid),
            "model_bytes": None,
            "scaler_bytes": None,
            "source_counts": src_counts,
            "live_samples": sum(src_counts.get(k, 0) for k in LIVE_FORWARD_SOURCES),
            "active_indices": active_indices,
            "dropped_features": dropped_features,
            **gate_defaults,
        }

    X_active = X[:, active_indices]
    n = len(valid)
    kind = "HistGradientBoosting" if (n >= 40 and HistGradientBoostingClassifier is not None) else "OnlineSGDLogLoss"

    # ---- 1-2. Purged chronological OOS evaluation (train oldest 80% | purge 5 | test newest 20%)
    n_test = max(int(round(n * OOS_TEST_FRACTION)), 1)
    train_end = n - n_test - OOS_PURGE_TRADES
    oos_auc: float | None = None
    brier: float | None = None
    oos_train = 0
    oos_test = 0
    if train_end >= MIN_OOS_TRAIN and n_test >= MIN_OOS_TEST:
        X_tr, y_tr, w_tr = X_active[:train_end], y[:train_end], w[:train_end]
        X_te, y_te = X_active[n - n_test:], y[n - n_test:]
        oos_train, oos_test = int(train_end), int(n_test)
        if len(np.unique(y_tr)) >= 2:
            try:
                clf_tr, sc_tr = _fit_base_model(kind, X_tr, y_tr, w_tr)
                cal_tr = _fit_platt_calibrator(kind, X_tr, y_tr, w_tr)
                p_te = apply_platt_calibration(cal_tr, _raw_proba(clf_tr, sc_tr, X_te))
                brier = round(float(brier_score_loss(y_te, p_te)), 4)
                if len(np.unique(y_te)) >= 2:
                    oos_auc = round(float(roc_auc_score(y_te, p_te)), 4)
            except Exception:
                logger.exception("Purged OOS meta-filter evaluation failed; gate stays closed")
                oos_auc, brier = None, None
    gate_passed = bool(oos_auc is not None and oos_auc >= OOS_AUC_GATE)

    # ---- 3. Final calibrated refit on the full clean set ONLY when the OOS gate passed
    model_bytes: bytes | None = None
    scaler_bytes: bytes | None = None
    calibrator_bytes: bytes | None = None
    calibration = "NONE"
    if gate_passed:
        clf, scaler = _fit_base_model(kind, X_active, y, w)
        cal = _fit_platt_calibrator(kind, X_active, y, w)
        model_bytes = pickle.dumps(clf)
        scaler_bytes = pickle.dumps(scaler) if scaler is not None else None
        calibrator_bytes = pickle.dumps(cal) if cal is not None else None
        calibration = "PLATT_SIGMOID_PURGED_TS_OOF" if cal is not None else "NONE"

    return {
        "kind": kind,
        "samples": n,
        "model_bytes": model_bytes,
        "scaler_bytes": scaler_bytes,
        "source_counts": src_counts,
        "live_samples": sum(src_counts.get(k, 0) for k in LIVE_FORWARD_SOURCES),
        "active_indices": active_indices,
        "dropped_features": dropped_features,
        **gate_defaults,
        "calibrator_bytes": calibrator_bytes,
        "calibration": calibration,
        "oos_auc": oos_auc,
        "brier_score": brier,
        "oos_gate_passed": gate_passed,
        "oos_train_samples": oos_train,
        "oos_test_samples": oos_test,
    }


def worker_run_vectorized_replay(
    bars_payload: Any,
    spec_dict: dict[str, Any],
    profile_dict: dict[str, Any],
    style: str,
    cost_settings_dict: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Subprocess Zero-GIL execution of vectorized NumPy/Pandas historical replay."""
    _apply_cost_settings(cost_settings_dict)
    from app.models import InstrumentSpec
    from app.veteran.models import PairStyleProfile
    from app.veteran.validator import run_vectorized_replay

    df = _bars_to_df(bars_payload)
    spec = InstrumentSpec.model_validate(spec_dict)
    prof = PairStyleProfile.model_validate(profile_dict)
    metrics, tel = run_vectorized_replay(df, spec, prof, style)
    return metrics.model_dump(), tel


def worker_run_rolling_walk_forward(
    bars_payload: Any,
    spec_dict: dict[str, Any],
    profile_dict: dict[str, Any],
    style: str,
    cost_settings_dict: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Subprocess Zero-GIL execution of 30-90 day rolling multi-regime Walk-Forward validation."""
    _apply_cost_settings(cost_settings_dict)
    from app.models import InstrumentSpec
    from app.veteran.models import PairStyleProfile
    from app.veteran.validator import run_rolling_walk_forward

    df = _bars_to_df(bars_payload)
    spec = InstrumentSpec.model_validate(spec_dict)
    prof = PairStyleProfile.model_validate(profile_dict)
    wf = run_rolling_walk_forward(df, spec, prof, style)

    oos_tel = wf.get("oos_telemetry", [])
    win_r = [float(t.get("pnl_r", 0.0)) for t in oos_tel if float(t.get("pnl_r", 0.0)) > 0]
    loss_r = [abs(float(t.get("pnl_r", 0.0))) for t in oos_tel if float(t.get("pnl_r", 0.0)) < 0]
    avg_rr = round((sum(win_r) / len(win_r)) / max(sum(loss_r) / max(len(loss_r), 1), 0.1), 2) if win_r else 0.0

    return {
        "folds": int(wf.get("folds", 0)),
        "oos_metrics": wf["oos_metrics"].model_dump(),
        "positive_folds": int(wf.get("positive_folds", 0)),
        "multi_regime_passed": bool(wf.get("multi_regime_passed", False)),
        "regimes_tested": list(wf.get("regimes_tested", [])),
        "avg_rr": avg_rr,
        "fold_details": list(wf.get("fold_details", [])),
    }


def worker_optimize_pair_bayesian(
    bars_payload: Any,
    spec_dict: dict[str, Any],
    base_profile_dict: dict[str, Any],
    style: str = "INTRADAY",
    n_trials: int = 16,
    cost_settings_dict: dict[str, Any] | None = None,
    target_regime: str | None = None,
) -> dict[str, Any] | None:
    """Subprocess Zero-GIL execution of Optuna Bayesian TPE + multi-regime OOS gate."""
    _apply_cost_settings(cost_settings_dict)
    from app.brain.meta_learner import optimize_pair_bayesian
    from app.models import InstrumentSpec
    from app.veteran.models import PairStyleProfile

    df = _bars_to_df(bars_payload)
    spec = InstrumentSpec.model_validate(spec_dict)
    base_prof = PairStyleProfile.model_validate(base_profile_dict)
    res = optimize_pair_bayesian(df, spec, base_prof, style=style, n_trials=n_trials, target_regime=target_regime)
    if not res:
        return None
    return {
        "candidate_profile": res["candidate_profile"].model_dump(),
        "train_before": res["train_before"].model_dump(),
        "train_after": res["train_after"].model_dump(),
        "oos_before": res["oos_before"].model_dump(),
        "oos_after": res["oos_after"].model_dump(),
        "oos_profit_delta": res["oos_profit_delta"],
        "oos_pf_delta": res["oos_pf_delta"],
        "wf_folds": res["wf_folds"],
        "positive_folds": res["positive_folds"],
        "regimes_tested": res["regimes_tested"],
    }


def worker_audit_pair_style(
    bars_payload: Any,
    spec_dict: dict[str, Any],
    style: str,
    profile_dict: dict[str, Any],
    closed_live_trades: list[dict[str, Any]] | None,
    trigger: str,
    cost_settings_dict: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Subprocess Zero-GIL execution of MarketVeteranAuditor self-diagnosis & zero-regression proof."""
    _apply_cost_settings(cost_settings_dict)
    from app.models import InstrumentSpec
    from app.veteran.auditor import veteran_auditor
    from app.veteran.models import PairStyleProfile

    df = _bars_to_df(bars_payload)
    spec = InstrumentSpec.model_validate(spec_dict)
    prof = PairStyleProfile.model_validate(profile_dict)
    next_prof, snap, receipt, after_m = veteran_auditor.audit_pair_style(
        spec=spec,
        style=style,
        profile=prof,
        df=df,
        closed_live_trades=closed_live_trades,
        trigger=trigger,
    )
    return {
        "next_profile": next_prof.model_dump(),
        "snapshot": snap.model_dump() if snap is not None else None,
        "receipt": receipt.model_dump() if receipt is not None else None,
        "after_metrics": after_m.model_dump(),
    }


class QuantWorkerPool:
    """
    Persistent ProcessPoolExecutor (spawn context) isolating CPU-heavy quant math
    completely from the main FastAPI asyncio loop so Python GIL contention cannot spike latency.
    """

    def __init__(self) -> None:
        self._pool: ProcessPoolExecutor | None = None
        self._max_workers: int = self._compute_worker_count()
        self._prewarmed: bool = False
        self._tasks_completed: int = 0
        self._last_task_ms: float = 0.0

    @staticmethod
    def _compute_worker_count() -> int:
        raw_env = os.environ.get("QUANT_WORKERS", "").strip()
        if raw_env:
            try:
                return max(1, min(4, int(raw_env)))
            except ValueError:
                pass
        cpu = os.cpu_count() or 1
        # On containerized hosts (Railway / Fly.io), host os.cpu_count() can over-report quota vCPUs:
        # cap strictly to 1 worker so subprocesses never starve the main asyncio event loop.
        if (
            cpu <= 2
            or os.environ.get("FLY_ALLOC_ID")
            or os.environ.get("RAILWAY_ENVIRONMENT")
            or os.environ.get("RAILWAY_PROJECT_ID")
        ):
            return 1
        return min(2, max(1, cpu - 1))

    def _start_and_prewarm_sync(self) -> None:
        if self._pool is None:
            ctx = multiprocessing.get_context("spawn")
            self._pool = ProcessPoolExecutor(max_workers=self._max_workers, mp_context=ctx)
        # Pre-spawn subprocess outside the event loop so first steady-state submit incurs zero fork/spawn stall
        fut = self._pool.submit(_noop_ping)
        fut.result(timeout=30.0)
        self._prewarmed = True

    async def start(self) -> None:
        try:
            await asyncio.to_thread(self._start_and_prewarm_sync)
            logger.info("QuantWorkerPool started (spawn, max_workers=%s, prewarmed=%s)", self._max_workers, self._prewarmed)
        except Exception:
            logger.exception("QuantWorkerPool prewarm failed; will retry lazily on demand")

    async def shutdown(self) -> None:
        pool = self._pool
        self._pool = None
        self._prewarmed = False
        if pool is not None:
            try:
                await asyncio.to_thread(pool.shutdown, True, True)
            except TypeError:
                await asyncio.to_thread(pool.shutdown, True)
            except Exception:
                logger.exception("QuantWorkerPool shutdown encountered an error")

    async def run_cpu(self, fn: Callable[..., Any], *args: Any) -> Any:
        if self._pool is None:
            await self.start()
        loop = asyncio.get_running_loop()
        t0 = time.perf_counter()
        try:
            res = await loop.run_in_executor(self._pool, fn, *args)
        except BrokenProcessPool:
            logger.warning("BrokenProcessPool detected; recycling QuantWorkerPool once")
            await self.shutdown()
            await self.start()
            res = await loop.run_in_executor(self._pool, fn, *args)
        self._tasks_completed += 1
        self._last_task_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return res

    def status(self) -> dict[str, Any]:
        return {
            "mode": "PROCESS_POOL_SPAWN",
            "max_workers": self._max_workers,
            "active": self._pool is not None,
            "prewarmed": self._prewarmed,
            "tasks_completed": self._tasks_completed,
            "last_task_ms": self._last_task_ms,
        }


quant_pool = QuantWorkerPool()
