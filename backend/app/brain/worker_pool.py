"""True ProcessPoolExecutor Zero-GIL Quant Worker Pool & Picklable Top-Level Worker Functions."""

from __future__ import annotations

import asyncio
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
import multiprocessing
import logging
import os
import pickle
import time
from typing import Any, Callable

import numpy as np
import pandas as pd

logger = logging.getLogger("quantum_edge.brain.worker_pool")


from app.quant.alpha_v9 import QUANT_V9_FEATURE_NAMES, ensure_finite_matrix

FEATURE_NAMES = list(QUANT_V9_FEATURE_NAMES)


def _noop_ping() -> int:
    return 1


def _process_worker_init() -> None:
    """Runs once in the spawned training process: one OpenMP/BLAS thread (HistGradientBoosting on a shared 4-vCPU
    container was ~4x slower from thread oversubscription) and a lower CPU priority than the web process."""
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    try:
        os.nice(5)
    except Exception:
        pass
    try:
        from threadpoolctl import threadpool_limits  # type: ignore

        threadpool_limits(1)
    except Exception:
        pass


# ---------------------------------------------------------------- Purged time-series OOS gate & calibration
OOS_TEST_FRACTION = 0.25  # newest 25% = untouched OOS window (matches triple_barrier.fit_purged_embargo_meta_labeler)
OOS_PURGE_TRADES = 5  # purge buffer between train and test (and inside calibration CV folds)
OOS_AUC_GATE = 0.55  # model may only influence live probability when true OOS AUC >= this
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
    X_fin = ensure_finite_matrix(X)
    w_fin = np.clip(np.nan_to_num(np.asarray(w, dtype=np.float64), nan=1.0, posinf=5.0, neginf=0.1), 0.05, 10.0)
    if kind == "HistGradientBoosting":
        from sklearn.ensemble import HistGradientBoostingClassifier  # type: ignore

        clf = HistGradientBoostingClassifier(max_depth=3, max_iter=35, learning_rate=0.08, random_state=42)
        clf.fit(X_fin, y, sample_weight=w_fin)
        return clf, None
    from sklearn.linear_model import SGDClassifier  # type: ignore
    from sklearn.preprocessing import StandardScaler  # type: ignore

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X_fin)
    clf = SGDClassifier(loss="log_loss", max_iter=400, tol=1e-3, random_state=42)
    clf.fit(Xs, y, sample_weight=w_fin)
    return clf, scaler


def _raw_proba(clf: Any, scaler: Any, X: np.ndarray) -> np.ndarray:
    X_fin = ensure_finite_matrix(X)
    Xin = scaler.transform(X_fin) if scaler is not None else X_fin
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
    Subprocess Zero-GIL training of De Prado Triple-Barrier + Qlib 20-Feature `HistGradientBoostingClassifier`
    with Sample Concurrency Uniqueness (`1/c_bar`), 21-Day Exponential Time Decay, Platt Calibration,
    and a Purged + 10-Bar Embargoed Out-of-Sample Expectancy Gate (`E[R]_meta > E[R]_raw` & `E[R]_meta > 0`).
    Returns picklable primitives / bytes only (ProcessPoolExecutor spawn-safe).
    """
    from app.brain.triple_barrier import DEFAULT_EMBARGO_BARS, fit_purged_embargo_meta_labeler

    return fit_purged_embargo_meta_labeler(lessons, embargo_bars=DEFAULT_EMBARGO_BARS)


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
    CPU isolation for the brain.

    - Heavy, picklable training jobs (`PROCESS_JOBS`, e.g. the 30-feature meta-labeler fit) run in ONE spawned
      subprocess: no GIL contention with the FastAPI event loop (the in-thread fit pushed loop p95 to ~530 ms,
      max 1.4 s) and only one extra interpreter, so the container is not at risk of OOM.
    - Everything else keeps the bounded thread pool (shared memory, cheap).
    A broken / unavailable process pool falls back to the thread pool once, then is retried later.
    """

    PROCESS_JOBS: frozenset[str] = frozenset({"worker_fit_meta_filter", "worker_run_rolling_walk_forward"})

    def __init__(self) -> None:
        self._pool: ThreadPoolExecutor | None = None
        self._proc_pool: ProcessPoolExecutor | None = None
        self._max_workers: int = self._compute_worker_count()
        self._prewarmed: bool = False
        self._tasks_completed: int = 0
        self._process_tasks_completed: int = 0
        self._process_failures: int = 0
        self._last_task_ms: float = 0.0
        self._last_task_mode: str = ""

    @staticmethod
    def _compute_worker_count() -> int:
        raw_env = os.environ.get("QUANT_WORKERS", "").strip()
        if raw_env:
            try:
                return max(1, min(4, int(raw_env)))
            except ValueError:
                pass
        return 2

    @staticmethod
    def process_pool_enabled() -> bool:
        raw = os.environ.get("QUANT_PROCESS_POOL", "").strip().lower()
        if raw in ("0", "false", "off", "no"):
            return False
        if raw in ("1", "true", "on", "yes"):
            return True
        return "PYTEST_CURRENT_TEST" not in os.environ  # tests opt in explicitly (spawn costs seconds)

    def _start_and_prewarm_sync(self) -> None:
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=self._max_workers, thread_name_prefix="qe-quant")
        fut = self._pool.submit(_noop_ping)
        fut.result(timeout=10.0)
        self._prewarmed = True

    def _ensure_process_pool(self) -> ProcessPoolExecutor:
        if self._proc_pool is None:
            self._proc_pool = ProcessPoolExecutor(
                max_workers=1, mp_context=multiprocessing.get_context("spawn"), initializer=_process_worker_init
            )
        return self._proc_pool

    async def start(self) -> None:
        try:
            await asyncio.to_thread(self._start_and_prewarm_sync)
            logger.info("QuantWorkerPool started (thread_pool, max_workers=%s, prewarmed=%s)", self._max_workers, self._prewarmed)
        except Exception:
            logger.exception("QuantWorkerPool prewarm failed; will retry lazily on demand")

    async def shutdown(self) -> None:
        pool = self._pool
        self._pool = None
        self._prewarmed = False
        proc = self._proc_pool
        self._proc_pool = None
        if proc is not None:
            try:
                await asyncio.to_thread(proc.shutdown, True, cancel_futures=True)
            except Exception:
                logger.exception("QuantWorkerPool process pool shutdown encountered an error")
        if pool is not None:
            try:
                await asyncio.to_thread(pool.shutdown, True, True)
            except TypeError:
                await asyncio.to_thread(pool.shutdown, True)
            except Exception:
                logger.exception("QuantWorkerPool shutdown encountered an error")

    async def run_in_process(self, fn: Callable[..., Any], *args: Any) -> Any:
        loop = asyncio.get_running_loop()
        try:
            res = await loop.run_in_executor(self._ensure_process_pool(), fn, *args)
            self._process_tasks_completed += 1
            self._last_task_mode = "PROCESS"
            return res
        except (BrokenProcessPool, OSError, RuntimeError):
            self._process_failures += 1
            logger.warning("QuantWorkerPool process pool unavailable; recycling it and running this job in a thread")
            proc = self._proc_pool
            self._proc_pool = None
            if proc is not None:
                try:
                    proc.shutdown(wait=False, cancel_futures=True)
                except Exception:
                    pass
            raise

    async def run_cpu(self, fn: Callable[..., Any], *args: Any) -> Any:
        t0 = time.perf_counter()
        if getattr(fn, "__name__", "") in self.PROCESS_JOBS and self.process_pool_enabled():
            try:
                res = await self.run_in_process(fn, *args)
                self._tasks_completed += 1
                self._last_task_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return res
            except (BrokenProcessPool, OSError, RuntimeError):
                pass  # fall through to the thread pool for this one job
        if self._pool is None:
            await self.start()
        loop = asyncio.get_running_loop()
        try:
            res = await loop.run_in_executor(self._pool, fn, *args)
        except RuntimeError:
            logger.warning("QuantWorkerPool executor closed; recycling once")
            await self.shutdown()
            await self.start()
            res = await loop.run_in_executor(self._pool, fn, *args)
        self._tasks_completed += 1
        self._last_task_mode = "THREAD"
        self._last_task_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return res

    def status(self) -> dict[str, Any]:
        return {
            "mode": "HYBRID_PROCESS_TRAINING_THREAD_IO" if self.process_pool_enabled() else "BOUNDED_THREAD_POOL",
            "max_workers": self._max_workers,
            "active": self._pool is not None,
            "prewarmed": self._prewarmed,
            "process_pool_active": self._proc_pool is not None,
            "process_jobs": sorted(self.PROCESS_JOBS),
            "process_tasks_completed": self._process_tasks_completed,
            "process_failures": self._process_failures,
            "tasks_completed": self._tasks_completed,
            "last_task_ms": self._last_task_ms,
            "last_task_mode": self._last_task_mode,
        }


quant_pool = QuantWorkerPool()
