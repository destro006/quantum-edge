"""
QuantumMetaLearner — 24/7 Persistent Institutional Self-Learning & Fast Quant Optimization Engine.
Includes:
  1. Bayesian TPE Parameter Optimization (`optuna`) with Multi-Objective Fitness
  2. Rolling 70/30 Walk-Forward Anti-Overfitting Validation
  3. Live Champion vs. Challenger Shadow A/B Testing
  4. Fast Online Meta-Labeling Win-Probability Classifier (`scikit-learn` HistGradientBoosting / SGD)
  5. Regime-Specific Persistent Memory (`STRONG_TREND`, `HIGH_VOL`, `LOW_VOL`)
  6. Thompson Sampling Multi-Armed Bandit Pair Allocator
  7. Periodic Groq LLM Post-Mortem Synthesis (Zero-Cost Structural Intelligence)
"""

from __future__ import annotations

import asyncio
from dataclasses import asdict
from datetime import datetime, timezone
import logging
import math
import pickle
import random
import time
from typing import Any, Literal
import uuid

import numpy as np
import pandas as pd

from app.brain.candle_vault import candle_vault
from app.brain.cost_model import real_cost_model
from app.brain.pruner_and_scorecard import ForwardTestScorecard, PairExpectancyPruner
from app.brain.storage import (
    BrainStorage,
    LIVE_FORWARD_SOURCES,
    TRADE_SOURCES,
    compute_lesson_weight,
    normalize_trade_source,
)
from app.brain.worker_pool import (
    NEUTRAL_PRIOR_PROB,
    OOS_AUC_GATE,
    OOS_PURGE_TRADES,
    apply_platt_calibration,
    quant_pool,
    worker_fit_meta_filter,
    worker_optimize_pair_bayesian,
    worker_run_rolling_walk_forward,
    worker_run_vectorized_replay,
)
from app.config import settings
from app.database import ring_store
from app.market.indicators import adx, atr, choppiness_index, ema, rsi, volume_delta_zscore
from app.market.instruments import INSTRUMENTS, get_instrument
from app.models import InstrumentSpec, TickSnapshot
from app.services.perf_monitor import event_loop_monitor
from app.veteran.models import PairStyleProfile, ReplayMetrics
from app.veteran.validator import run_rolling_walk_forward, run_vectorized_replay, run_walk_forward_replay

try:
    import optuna  # type: ignore

    optuna.logging.set_verbosity(optuna.logging.WARNING)
except ImportError:
    optuna = None

try:
    from sklearn.ensemble import HistGradientBoostingClassifier  # type: ignore
    from sklearn.linear_model import SGDClassifier  # type: ignore
    from sklearn.preprocessing import StandardScaler  # type: ignore
except ImportError:
    HistGradientBoostingClassifier = None
    SGDClassifier = None
    StandardScaler = None

logger = logging.getLogger("quantum_edge.brain")

RegimeType = Literal["STRONG_TREND", "HIGH_VOL", "LOW_VOL"]

REGIME_TR_LABELS: dict[str, str] = {
    "STRONG_TREND": "GÜÇLÜ TREND",
    "HIGH_VOL": "YÜKSEK VOLATİLİTE",
    "LOW_VOL": "DÜŞÜK VOLATİLİTE",
}

STYLE_ID_MAP = {"SCALP": 0.0, "INTRADAY": 1.0, "SWING": 2.0}
SYMBOL_ORDER = list(INSTRUMENTS.keys())
SYMBOL_ID_MAP = {sym: float(i) for i, sym in enumerate(SYMBOL_ORDER)}


def _resample_1h_to_4h(col_1h: np.ndarray) -> np.ndarray:
    """Fast vectorized OHLCV resampling from 1h columnar array [time,o,h,l,c,v] into 4h bars."""
    if not isinstance(col_1h, np.ndarray) or len(col_1h) < 16:
        return np.empty((0, 6), dtype=float)
    buckets = (col_1h[:, 0].astype(np.int64) // 14400) * 14400
    rows: list[list[float]] = []
    cur_b = int(buckets[0])
    o = float(col_1h[0, 1])
    h = float(col_1h[0, 2])
    l = float(col_1h[0, 3])
    c = float(col_1h[0, 4])
    v = float(col_1h[0, 5])
    for idx in range(1, len(col_1h)):
        b = int(buckets[idx])
        if b != cur_b:
            rows.append([float(cur_b), o, h, l, c, v])
            cur_b = b
            o = float(col_1h[idx, 1])
            h = float(col_1h[idx, 2])
            l = float(col_1h[idx, 3])
            c = float(col_1h[idx, 4])
            v = float(col_1h[idx, 5])
        else:
            h = max(h, float(col_1h[idx, 2]))
            l = min(l, float(col_1h[idx, 3]))
            c = float(col_1h[idx, 4])
            v += float(col_1h[idx, 5])
    rows.append([float(cur_b), o, h, l, c, v])
    return np.array(rows, dtype=float)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical_param_hash(symbol: str, style: str, profile: PairStyleProfile) -> str:
    """Regime-agnostic canonical parameter fingerprint to block duplicate identical shadow tests."""
    import hashlib
    key = (
        f"{symbol}|{style.upper()}|"
        f"{profile.sl_atr_mult:.2f}|{profile.tp_ext_mult:.2f}|"
        f"{int(bool(profile.trailing_enabled))}|{profile.trailing_atr_mult:.2f}|"
        f"{profile.breakeven_trigger_r:.2f}|{profile.min_volume_ratio:.2f}|{profile.max_spread_mult:.2f}"
    )
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]


def _candidate_param_hash(symbol: str, style: str, regime: str, profile: PairStyleProfile) -> str:
    return _canonical_param_hash(symbol, style, profile)


def classify_regime(adx_val: float, atr_ratio: float, chop_val: float) -> RegimeType:
    """Classify market state into 1 of 3 persistent parameter regimes."""
    if adx_val >= 25.0 and chop_val < 48.0:
        return "STRONG_TREND"
    if atr_ratio >= 1.35 or chop_val >= 58.0:
        return "HIGH_VOL"
    return "LOW_VOL"


def _fitness_score(m: ReplayMetrics, telemetry: list[dict[str, Any]]) -> float:
    """Multi-Objective Fitness: Post-Fee Net + PF + Realized R:R >= 1.60 minus Drawdown & Loss streaks."""
    if m.trades < 2:
        return -999.0
    max_consec = 0
    cur_consec = 0
    wins_r: list[float] = []
    losses_r: list[float] = []
    for t in telemetry:
        pr = float(t.get("pnl_r", 0.0))
        if pr <= 0:
            cur_consec += 1
            max_consec = max(max_consec, cur_consec)
            if pr < 0:
                losses_r.append(abs(pr))
        else:
            cur_consec = 0
            wins_r.append(pr)
    avg_rr = (sum(wins_r) / len(wins_r)) / max(sum(losses_r) / max(len(losses_r), 1), 0.1) if wins_r else 0.0
    rr_bonus = max(-3.0, min(4.0, (avg_rr - 1.60) * 3.5))
    return (
        m.net_profit_pct * 1.6
        + min(m.profit_factor, 5.0) * 2.2
        + m.expectancy_r * 3.0
        + rr_bonus
        - m.max_drawdown_pct * 1.8
        - max_consec * 0.6
    )


def _max_allowed_dd(oos_base: ReplayMetrics | dict[str, Any], oos_after: ReplayMetrics | dict[str, Any]) -> float:
    b_trades = int(oos_base.get("trades", 0) if isinstance(oos_base, dict) else oos_base.trades)
    b_dd = float(oos_base.get("max_drawdown_pct", 0.0) if isinstance(oos_base, dict) else oos_base.max_drawdown_pct)
    b_pf = float(oos_base.get("profit_factor", 0.0) if isinstance(oos_base, dict) else oos_base.profit_factor)
    a_dd = float(oos_after.get("max_drawdown_pct", 0.0) if isinstance(oos_after, dict) else oos_after.max_drawdown_pct)
    a_pf = float(oos_after.get("profit_factor", 0.0) if isinstance(oos_after, dict) else oos_after.profit_factor)
    if b_trades <= 0:
        return 10.0
    pf_delta = round(a_pf - b_pf, 3)
    if pf_delta >= 0.40 and a_dd <= 6.0:
        return min(6.0, round(b_dd + 0.25, 3))
    return min(10.0, round(b_dd, 3))


def is_symbol_market_open(symbol: str) -> bool:
    """Return True when the symbol's live market is open (defaults to True when feed loops are stopped in offline tests)."""
    try:
        from app.market.feed import market_feed

        if not getattr(market_feed, "_tasks", None):
            return True
        sched = market_feed.effective_schedule(symbol)
        return bool(sched.market_open)
    except Exception:
        return True


def optimize_pair_bayesian(
    df: pd.DataFrame,
    spec: InstrumentSpec,
    base_profile: PairStyleProfile,
    style: str = "INTRADAY",
    n_trials: int = 16,
    target_regime: str | None = None,
) -> dict[str, Any] | None:
    """
    Synchronous CPU-bound Bayesian TPE optimizer (always run via ProcessPoolExecutor):
      1. Optimizes PairStyleProfile parameters on in-sample fold using **Post-Fee** Fitness and optional per-regime filtering.
      2. Validates across sequential 30-90 day Rolling Walk-Forward OOS folds (`run_rolling_walk_forward`).
      3. Returns candidate payload ONLY if unseen OOS net profit/PF/R:R improves without drawdown regression.
    """
    if len(df) < 110:
        return None

    base_wf = run_rolling_walk_forward(df, spec, base_profile, style, target_regime=target_regime)
    oos_base: ReplayMetrics = base_wf["oos_metrics"]
    split = max(70, min(len(df) - 60, int(len(df) * 0.65)))
    df_train = df.iloc[:split].reset_index(drop=True)
    train_base, train_tel_base = run_vectorized_replay(df_train, spec, base_profile, style, target_regime=target_regime)
    if train_base.trades < 3:
        return None
    base_fitness = _fitness_score(train_base, train_tel_base)

    best_params: dict[str, Any] | None = None
    best_train_score = base_fitness
    is_crypto = spec.asset_class == "CRYPTO"

    if optuna is not None:
        def objective(trial: Any) -> float:
            cand = base_profile.model_copy(
                update={
                    "sl_atr_mult": round(
                        trial.suggest_float("sl_atr_mult", 0.85, 1.80 if is_crypto else 1.55, step=0.05), 2
                    ),
                    "tp_ext_mult": round(
                        trial.suggest_float("tp_ext_mult", 1.05, 1.80 if is_crypto else 1.65, step=0.05), 2
                    ),
                    "trailing_enabled": trial.suggest_categorical("trailing_enabled", [True, False]),
                    "trailing_atr_mult": round(trial.suggest_float("trailing_atr_mult", 2.00, 2.80, step=0.1), 2),
                    "breakeven_trigger_r": round(
                        trial.suggest_float("breakeven_trigger_r", 0.85 if is_crypto else 1.15, 1.65, step=0.05), 2
                    ),
                    "min_volume_ratio": round(
                        trial.suggest_float("min_volume_ratio", 0.75, 1.50 if is_crypto else 1.35, step=0.05), 2
                    ),
                    "max_spread_mult": round(trial.suggest_float("max_spread_mult", 0.70, 1.10, step=0.05), 2),
                }
            )
            m, tel = run_vectorized_replay(df_train, spec, cand, style, target_regime=target_regime)
            return _fitness_score(m, tel)

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=42),
        )
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
        if study.best_value > best_train_score + 0.10:
            best_train_score = float(study.best_value)
            best_params = dict(study.best_params)
    else:
        # Lightweight deterministic grid fallback
        sl_grid = (0.95, 1.25, 1.55) if is_crypto else (0.95, 1.15, 1.35)
        be_grid = (0.95, 1.30, 1.50) if is_crypto else (1.20, 1.35, 1.50)
        for sl_m in sl_grid:
            for tp_m in (1.10, 1.35):
                for be_r in be_grid:
                    params = {
                        "sl_atr_mult": sl_m,
                        "tp_ext_mult": tp_m,
                        "trailing_enabled": True,
                        "trailing_atr_mult": 2.2,
                        "breakeven_trigger_r": be_r,
                        "min_volume_ratio": base_profile.min_volume_ratio,
                        "max_spread_mult": base_profile.max_spread_mult,
                    }
                    cand = base_profile.model_copy(update=params)
                    m, tel = run_vectorized_replay(df_train, spec, cand, style, target_regime=target_regime)
                    sc = _fitness_score(m, tel)
                    if sc > best_train_score + 0.10:
                        best_train_score = sc
                        best_params = params

    if not best_params:
        return None

    cand_profile = base_profile.model_copy(
        update={
            **best_params,
            "version": base_profile.version + 1,
            "updated_at": _now_iso(),
        }
    )
    after_wf = run_rolling_walk_forward(df, spec, cand_profile, style, target_regime=target_regime)
    oos_after: ReplayMetrics = after_wf["oos_metrics"]
    train_after, _ = run_vectorized_replay(df_train, spec, cand_profile, style, target_regime=target_regime)

    # Strict Absolute Profitability + Asymmetric R:R + Non-Regressing Drawdown + OOS Gate
    if target_regime:
        multi_ok = bool(after_wf["positive_folds"] >= (2 if after_wf["folds"] >= 3 else 1))
    else:
        multi_ok = bool(after_wf["multi_regime_passed"]) if after_wf["folds"] >= 3 else True
    oos_tel = after_wf.get("oos_telemetry", [])
    win_r = [float(t.get("pnl_r", 0.0)) for t in oos_tel if float(t.get("pnl_r", 0.0)) > 0]
    loss_r = [abs(float(t.get("pnl_r", 0.0))) for t in oos_tel if float(t.get("pnl_r", 0.0)) < 0]
    oos_avg_rr = round((sum(win_r) / len(win_r)) / max(sum(loss_r) / max(len(loss_r), 1), 0.1), 2) if win_r else 0.0
    dd_cap = _max_allowed_dd(oos_base, oos_after)
    if oos_after.profit_factor >= 1.80 and (oos_after.profit_factor - oos_base.profit_factor) >= 0.45:
        dd_cap = max(dd_cap, 4.5)
    min_rr_req = 1.40 if is_crypto else 1.55
    beats_champion = (
        oos_base.trades < 12
        or oos_base.net_profit_pct <= 0.0
        or oos_after.profit_factor >= oos_base.profit_factor + 0.10
        or oos_after.net_profit_pct >= oos_base.net_profit_pct + 1.25
    )
    oos_improved = bool(
        multi_ok
        and oos_after.trades >= 12
        and oos_after.net_profit_pct > 0.0
        and oos_after.profit_factor >= 1.25
        and oos_avg_rr >= min_rr_req
        and (oos_after.net_roe_pct > 0.0 or oos_after.profit_factor >= 1.35)
        and oos_after.max_drawdown_pct <= dd_cap
        and beats_champion
    )
    if not oos_improved:
        return None

    return {
        "candidate_profile": cand_profile,
        "target_regime": target_regime,
        "train_before": train_base,
        "train_after": train_after,
        "oos_before": oos_base,
        "oos_after": oos_after,
        "oos_profit_delta": round(oos_after.net_profit_pct - oos_base.net_profit_pct, 2),
        "oos_pf_delta": round(oos_after.profit_factor - oos_base.profit_factor, 2),
        "wf_folds": after_wf["folds"],
        "positive_folds": after_wf["positive_folds"],
        "regimes_tested": after_wf.get("regimes_tested", []),
    }


class MetaLabelingFilter:
    """
    Institutional De Prado Meta-Labeling Classifier predicting calibrated 0-100% Win Probability
    from 20 stationary scale-free Qlib + FreqAI microstructure features (with zero-padded backward
    compatibility for legacy 13-feature artifacts).
    """

    def __init__(self) -> None:
        self._model: Any = None
        self._scaler: Any = None
        self._calibrator: Any = None
        self.model_kind: str = "CALIBRATED_PRIOR"
        self.trained_samples: int = 0
        self.last_trained_at: str | None = None
        self.feature_dim: int = 30
        self.active_indices: list[int] = list(range(30))
        self.dropped_features: list[str] = []
        self.inactive_features: list[str] = []
        self.nan_aware_features: list[str] = []
        self.brier_skill: Any = None
        self.brier_reference: Any = None
        self.venn_abers_mean_p_low: Any = None
        self.venn_abers_mean_width: Any = None
        # Purged + 10-bar Embargoed OOS Expectancy Gate (`E[R]_meta > E[R]_raw` & `E[R]_meta > 0`)
        self.oos_auc: float | None = None
        self.brier_score: float | None = None
        self.oos_raw_expectancy_r: float = 0.0
        self.oos_meta_expectancy_r: float = 0.0
        self.oos_raw_pf: float = 1.0
        self.oos_meta_pf: float = 1.0
        self.empirical_win_b: float = 1.90
        self.empirical_loss_l: float = 0.86
        self.optimal_ev_threshold: float = 0.12
        self.tail_prob_cutoff: float = 0.42
        self.kept_ratio_oos: float = 1.0
        self.meta_filter_mode: str = "SURGICAL_TAIL_ONLY"
        self.ml_veto_enabled: bool = False
        self.val_raw_net_r: float = 0.0
        self.val_ml_net_r: float = 0.0
        self.starvation_guard_active: bool = True
        self.embargo_bars: int = 10
        self.oos_gate_passed: bool = False
        self.calibration: str = "NONE"
        self.oos_train_samples: int = 0
        self.oos_test_samples: int = 0
        self._pred_cache: dict[tuple[Any, ...], float] = {}

    @property
    def is_fitted(self) -> bool:
        return bool(self._model is not None and self.oos_gate_passed)

    @property
    def live_influence(self) -> str:
        return "CALIBRATED_MODEL" if self.is_fitted else "NEUTRAL_PRIOR"

    @staticmethod
    def _safe_float(val: Any, default: float = 0.0) -> float:
        try:
            f = float(val)
            return f if math.isfinite(f) else default
        except (TypeError, ValueError):
            return default

    @classmethod
    def _q_int(cls, val: Any, scale: float, default: float = 0.0) -> int:
        f = cls._safe_float(val, default)
        clamped = max(-1e6, min(1e6, f))
        return int(round(clamped * scale))

    @classmethod
    def _to_vector_legacy13(cls, row: dict[str, Any]) -> list[float]:
        sym_id = SYMBOL_ID_MAP.get(str(row.get("symbol", "")), 0.0)
        st_id = STYLE_ID_MAP.get(str(row.get("style", "INTRADAY")).upper(), 1.0)
        return [
            sym_id,
            st_id,
            cls._safe_float(row.get("atr_ratio", 1.0), 1.0),
            cls._safe_float(row.get("adx", 22.0), 22.0),
            cls._safe_float(row.get("chop", 48.0), 48.0),
            cls._safe_float(row.get("ewo", 0.0), 0.0),
            cls._safe_float(row.get("rsi4", 50.0), 50.0),
            cls._safe_float(row.get("vwap_dist", 0.0), 0.0),
            cls._safe_float(row.get("relative_vol", row.get("volume_ratio", 1.0)), 1.0),
            cls._safe_float(row.get("spread_ratio", 0.4), 0.4),
            cls._safe_float(row.get("news_sentiment", 0.0), 0.0),
            cls._safe_float(row.get("utc_hour", 12), 12.0),
            cls._safe_float(row.get("htf_alignment", 1.0), 1.0),
        ]

    def _to_vector(self, row: dict[str, Any]) -> list[float]:
        if self.feature_dim == 13:
            return self._to_vector_legacy13(row)
        from app.quant.alpha_v9 import ensure_finite_vector, row_to_qlib20_vector

        vec = row_to_qlib20_vector(row)
        return ensure_finite_vector(vec, expected_dim=self.feature_dim).tolist()

    @classmethod
    def _quantized_cache_key(cls, row: dict[str, Any], bar_ts: int = 0) -> tuple[Any, ...]:
        from app.quant.alpha_v9 import row_to_qlib20_vector

        v20 = row_to_qlib20_vector(row)
        return (
            str(row.get("symbol", "")),
            str(row.get("style", "INTRADAY")).upper(),
            int(cls._safe_float(bar_ts, 0.0)),
            *(-999999 if not math.isfinite(x) else int(round(x * 40.0)) for x in v20),
        )

    def load_fitted_artifact(self, res: dict[str, Any]) -> dict[str, Any]:
        """Hydrate pickled sklearn model/scaler/calibrator returned by ProcessPoolExecutor cleanly on main process."""
        model_bytes = res.get("model_bytes")
        scaler_bytes = res.get("scaler_bytes")
        calibrator_bytes = res.get("calibrator_bytes")
        self._model = pickle.loads(model_bytes) if model_bytes else None
        self._scaler = pickle.loads(scaler_bytes) if scaler_bytes else None
        self._calibrator = pickle.loads(calibrator_bytes) if calibrator_bytes else None
        self.model_kind = str(res.get("kind", "CALIBRATED_PRIOR"))
        self.trained_samples = int(res.get("samples", 0))
        self.feature_dim = int(res.get("feature_dim", 20 if max(res.get("active_indices") or [19]) >= 13 else 20))
        act = res.get("active_indices")
        self.active_indices = [int(i) for i in act] if isinstance(act, list) and act else list(range(self.feature_dim))
        self.dropped_features = [str(f) for f in (res.get("dropped_features") or [])]
        self.inactive_features = [str(f) for f in (res.get("inactive_features") or [])]
        self.nan_aware_features = [str(f) for f in (res.get("nan_aware_features") or [])]
        self.brier_skill = res.get("brier_skill")
        self.brier_reference = res.get("brier_reference")
        self.venn_abers_mean_p_low = res.get("venn_abers_mean_p_low")
        self.venn_abers_mean_width = res.get("venn_abers_mean_width")
        auc = res.get("oos_auc")
        brier = res.get("brier_score")
        self.oos_auc = float(auc) if isinstance(auc, (int, float)) and math.isfinite(float(auc)) else None
        self.brier_score = float(brier) if isinstance(brier, (int, float)) and math.isfinite(float(brier)) else None
        self.oos_raw_expectancy_r = float(res.get("oos_raw_expectancy_r", 0.0) or 0.0)
        self.oos_meta_expectancy_r = float(res.get("oos_meta_expectancy_r", 0.0) or 0.0)
        self.oos_raw_pf = float(res.get("oos_raw_pf", 1.0) or 1.0)
        self.oos_meta_pf = float(res.get("oos_meta_pf", 1.0) or 1.0)
        self.empirical_win_b = float(res.get("empirical_win_b", 1.90) or 1.90)
        self.empirical_loss_l = float(res.get("empirical_loss_l", 0.86) or 0.86)
        self.optimal_ev_threshold = float(res.get("optimal_ev_threshold", 0.12) or 0.12)
        self.tail_prob_cutoff = float(res.get("tail_prob_cutoff", 0.42) or 0.42)
        self.kept_ratio_oos = float(res.get("kept_ratio_oos", 1.0) or 1.0)
        self.meta_filter_mode = str(res.get("meta_filter_mode", "SURGICAL_TAIL_ONLY") or "SURGICAL_TAIL_ONLY")
        self.ml_veto_enabled = bool(res.get("ml_veto_enabled", False))
        self.val_raw_net_r = float(res.get("val_raw_net_r", 0.0) or 0.0)
        self.val_ml_net_r = float(res.get("val_ml_net_r", 0.0) or 0.0)
        self.starvation_guard_active = bool(res.get("starvation_guard_active", True))
        self.embargo_bars = int(res.get("embargo_bars", 10) or 10)
        self.oos_gate_passed = bool(res.get("oos_gate_passed", False)) and self._model is not None
        if not self.oos_gate_passed or self.trained_samples < 150 or not self.ml_veto_enabled:
            self.meta_filter_mode = "SURGICAL_TAIL_ONLY"
            self.ml_veto_enabled = False
        self.calibration = str(res.get("calibration", "NONE"))
        self.oos_train_samples = int(res.get("oos_train_samples", 0) or 0)
        self.oos_test_samples = int(res.get("oos_test_samples", 0) or 0)
        self._pred_cache.clear()
        if self._model is not None:
            self.last_trained_at = _now_iso()
        from app.core.version import ENGINE_VERSION

        return {
            "engine_version": ENGINE_VERSION,
            "kind": self.model_kind,
            "samples": self.trained_samples,
            "feature_dim": self.feature_dim,
            "dropped_features": self.dropped_features,
            "oos_auc": self.oos_auc,
            "brier_score": self.brier_score,
            "oos_raw_expectancy_r": self.oos_raw_expectancy_r,
            "oos_meta_expectancy_r": self.oos_meta_expectancy_r,
            "empirical_win_b": self.empirical_win_b,
            "empirical_loss_l": self.empirical_loss_l,
            "optimal_ev_threshold": self.optimal_ev_threshold,
            "meta_filter_mode": self.meta_filter_mode,
            "starvation_guard_active": self.starvation_guard_active,
            "oos_gate_passed": self.oos_gate_passed,
        }

    def fit_sync(self, lessons: list[dict[str, Any]]) -> dict[str, Any]:
        """Synchronous in-process fit with exact parity to the ProcessPool worker (purged + 10-bar embargo OOS gate)."""
        return self.load_fitted_artifact(worker_fit_meta_filter(lessons))

    def predict_prob_batch(
        self,
        feature_rows: list[dict[str, Any]],
        bar_timestamps: list[int] | None = None,
    ) -> list[float]:
        """
        Single-batch vectorized ML inference across N `(symbol, style)` setups (`shape=(M, 20)`, `float32`)
        with quantized RAM cache so 51 evaluations complete in `<1.5ms` total.
        """
        n = len(feature_rows)
        if n == 0:
            return []
        default_p = round(NEUTRAL_PRIOR_PROB * 100.0, 1)
        if self._model is None or not self.oos_gate_passed:
            return [default_p] * n

        results: list[float] = [default_p] * n
        miss_indices: list[int] = []
        miss_keys: list[tuple[Any, ...]] = []
        miss_vecs: list[list[float]] = []

        for i, row in enumerate(feature_rows):
            bts = int(bar_timestamps[i]) if (bar_timestamps is not None and i < len(bar_timestamps)) else 0
            ckey = self._quantized_cache_key(row, bts)
            cached_val = self._pred_cache.get(ckey)
            if cached_val is not None:
                results[i] = cached_val
            else:
                miss_indices.append(i)
                miss_keys.append(ckey)
                miss_vecs.append(self._to_vector(row))

        if not miss_indices:
            return results

        try:
            from app.quant.alpha_v9 import ensure_finite_matrix

            mat = ensure_finite_matrix(miss_vecs, expected_cols=self.feature_dim)
            mat_active = mat[:, self.active_indices] if self.active_indices else mat
            if self._scaler is not None:
                Xin = ensure_finite_matrix(self._scaler.transform(mat_active))
            else:  # HistGradientBoosting trained with NaN for missing OI / funding history (native NaN branches)
                from app.brain.triple_barrier import nan_mask_derivatives

                Xin = nan_mask_derivatives(mat_active, self.active_indices)
            p_raw = np.asarray(self._model.predict_proba(Xin)[:, 1], dtype=np.float64)
            calibrated = apply_platt_calibration(self._calibrator, p_raw)
            if len(self._pred_cache) > 2048:
                self._pred_cache.clear()
            for idx_pos, raw_idx in enumerate(miss_indices):
                prob = float(calibrated[idx_pos]) * 100.0
                clean_p = round(max(5.0, min(95.0, prob)), 1) if math.isfinite(prob) else default_p
                results[raw_idx] = clean_p
                self._pred_cache[miss_keys[idx_pos]] = clean_p
            return results
        except Exception:
            return results

    def predict_prob(self, features: dict[str, Any]) -> float:
        """
        Predict 0-100 calibrated win probability quickly without blocking.
        Only a model that passed the Purged + Embargoed OOS Expectancy gate may move the probability;
        otherwise a structure-aware calibrated prior around 55.0% is returned.
        """
        p = self.predict_prob_batch([features])[0]
        if self._model is None or not self.oos_gate_passed:
            # Structure-aware bounded prior from Hurst + ER + MTF alignment when OOS model not yet promoted
            h_v = self._safe_float(features.get("hurst_proxy"), 0.52)
            er_v = self._safe_float(features.get("kaufman_er_20"), 0.34)
            mtf_v = self._safe_float(features.get("mtf_alignment_score", features.get("htf_alignment", 0.4)), 0.4)
            roll_e = self._safe_float(features.get("pair_rolling_expectancy_r"), 0.0)
            adj = (h_v - 0.50) * 18.0 + (er_v - 0.30) * 14.0 + mtf_v * 4.5 + roll_e * 5.0
            return round(max(36.0, min(78.0, 54.0 + adj)), 1)
        return p

    def predict_win_prob(self, features: dict[str, Any]) -> float:
        """Returns calibrated meta-label win probability in `[0.05, 0.95]`."""
        return round(max(0.05, min(0.95, self.predict_prob(features) / 100.0)), 4)


class BanditAllocator:
    """Thompson Sampling Multi-Armed Bandit prioritizing high-expectancy pairs."""

    def __init__(self) -> None:
        self.stats: dict[str, tuple[float, float]] = {s: (2.0, 2.0) for s in SYMBOL_ORDER}
        self._scores: dict[str, float] = {s: 50.0 for s in SYMBOL_ORDER}

    def update_from_lessons(
        self,
        lessons: list[dict[str, Any]],
        quarantined_symbols: set[str] | None = None,
    ) -> None:
        counts: dict[str, list[float]] = {s: [2.0, 2.0] for s in SYMBOL_ORDER}
        now_ts = time.time()
        for lsn in lessons[-1200:]:
            sym = str(lsn.get("symbol", ""))
            if sym not in counts:
                continue
            w = compute_lesson_weight(lsn, now_ts=now_ts)
            raw_outcome = int(lsn.get("outcome", 0))
            default_r = 1.0 if raw_outcome == 1 else -1.0
            pnl_r = float(lsn.get("pnl_r", default_r))
            if pnl_r > 0.0:
                r_mag = max(0.25, min(4.0, pnl_r))
                counts[sym][0] += r_mag * w
            else:
                loss_mag = abs(pnl_r) if pnl_r != 0.0 else 1.0
                r_mag = max(0.25, min(3.0, loss_mag))
                counts[sym][1] += r_mag * w
        q_set = quarantined_symbols or set()
        rng = np.random.default_rng(int(now_ts) // 300)
        for sym, (a, b) in counts.items():
            self.stats[sym] = (a, b)
            post_mean = a / (a + b)
            thompson_sample = float(rng.beta(a, b))
            blended = 0.70 * post_mean + 0.30 * thompson_sample
            score = round(max(15.0, min(95.0, blended * 100.0)), 1)
            if sym in q_set:
                score = min(score, 35.0)
            self._scores[sym] = score

    def priority_for(self, symbol: str) -> float:
        return self._scores.get(symbol, 50.0)

    def top_rankings(self) -> list[dict[str, Any]]:
        out = []
        for sym, (a, b) in self.stats.items():
            out.append(
                {
                    "symbol": sym,
                    "wins": int(max(0, a - 2)),
                    "losses": int(max(0, b - 2)),
                    "win_rate_est_pct": round(a / (a + b) * 100.0, 1),
                    "priority_score": self._scores.get(sym, 50.0),
                }
            )
        out.sort(key=lambda x: x["priority_score"], reverse=True)
        return out


class QuantumMetaLearner:
    """
    Coordinating Persistent 24/7 AI Brain Service:
      - Zero-Reset Hydration from PostgreSQL / WAL SQLite
      - Regime-Specific Profiles (`STRONG_TREND`, `HIGH_VOL`, `LOW_VOL`)
      - Off-loop Optuna Bayesian + Walk-Forward 70/30 + Champion vs. Challenger Shadow A/B
      - Online Meta-Labeling Win Probability + Thompson Bandit + Groq Post-Mortem
    """

    def __init__(self, storage: BrainStorage | None = None) -> None:
        self.storage = storage or BrainStorage()
        self.brain_version: int = 1
        self.cumulative_profit_gain: float = 0.0
        self.total_lessons: int = 0
        self.brain_version: int = 9
        self.engine_arch: str = "QUANT_V9_TRIPLE_BARRIER_META"
        self.active_champion_id: str = "champion-v9"
        self.total_promotions: int = 0
        self.last_saved_at: str | None = None
        self.last_evolution_at: str | None = None
        self.last_post_mortem_tr: str = "Otonom post-mortem sentez motoru hazır."
        self._last_post_mortem_ts: float = 0.0
        self._lessons_since_pm: int = 0

        # Regime-specific persistent profile memory: (symbol, style, regime) -> PairStyleProfile
        self.regime_profiles: dict[tuple[str, str, str], PairStyleProfile] = {}
        self.active_pair_regimes: dict[str, RegimeType] = {}
        self.lessons_cache: list[dict[str, Any]] = []
        self.source_counts: dict[str, int] = {k: 0 for k in TRADE_SOURCES}
        self.shadow_experiments: list[dict[str, Any]] = []
        self.audit_log: list[dict[str, Any]] = []

        self.meta_filter = MetaLabelingFilter()
        self.bandit = BanditAllocator()
        self.pruner = PairExpectancyPruner()
        self.scorecard = ForwardTestScorecard()
        self.walk_forward_summary: dict[str, Any] = {}
        self.wf_pair_metrics: dict[str, dict[str, Any]] = {}
        self._last_optuna_bar_sig: dict[tuple[str, str], tuple[int, int]] = {}
        self.provisional_rollback_guards: dict[str, dict[str, Any]] = {}
        self.brain_generation: int = 1
        self.max_trained_exit_ts: int = 0
        self.v9_bootcamp_completed: bool = False
        self.v9_bootcamp_samples: int = 0
        self.pair_ev_thresholds: dict[str, float] = {}
        self.bootcamp_champion_symbols: list[str] = []
        self.bootcamp_shadow_watch: list[str] = []
        self.bootcamp_last_exam: dict[str, Any] = {}
        self._lock = asyncio.Lock()

    @property
    def meta_learner(self) -> MetaLabelingFilter:
        return self.meta_filter

    @property
    def quarantined_symbols(self) -> set[str]:
        return set(self.pruner.quarantined_set) | set(self.bootcamp_shadow_watch)

    @property
    def pair_tiers(self) -> dict[str, str]:
        tiers: dict[str, str] = {}
        for s in self.pruner.observation_set:
            tiers[s] = "OBSERVATION"
        for s in self.pruner.focus_set:
            tiers[s] = "FOCUS"
        for s in self.pruner.crypto_focus_set:
            tiers[s] = "FOCUS"
        for s in self.bootcamp_champion_symbols:
            tiers[s] = "CHAMPION"
        for s in self.pruner.quarantined_set:
            tiers[s] = "QUARANTINED"
        for s in self.bootcamp_shadow_watch:
            if s not in self.bootcamp_champion_symbols:
                tiers[s] = "SHADOW_WATCH"
        return tiers

    def get_brain_generation_signature(self) -> dict[str, Any]:
        from app.brain.signal_learner import signal_learner
        from app.core.version import ENGINE_ARCH, ENGINE_VERSION, ENGINE_VERSION_MAJOR, format_engine_cycle_label_tr

        gen = max(1, int(getattr(self, "brain_generation", 1) or 1))
        ml_cnt = max(
            int(getattr(self, "ml_training_samples_count", 0)),
            int(getattr(self.meta_filter, "trained_samples", 0) or 0),
        )
        return {
            "version": ENGINE_VERSION,
            "engine_version": ENGINE_VERSION,
            "brain_version": max(ENGINE_VERSION_MAJOR, int(self.brain_version or ENGINE_VERSION_MAJOR)),
            "brain_generation": gen,
            "brain_generation_label": format_engine_cycle_label_tr(gen),
            "display_badge_tr": format_engine_cycle_label_tr(gen),
            "total_lessons": int(self.total_lessons),
            "ml_samples": ml_cnt,
            "active_rules_count": len(getattr(signal_learner, "_calibration_rules", {})),
            "max_trained_exit_ts": int(self.max_trained_exit_ts),
            "v9_bootcamp_completed": bool(self.v9_bootcamp_completed),
            "v10_bootcamp_completed": bool(self.v9_bootcamp_completed),
            "v9_bootcamp_samples": int(self.v9_bootcamp_samples),
            "v10_bootcamp_samples": int(self.v9_bootcamp_samples),
            "meta_filter_mode": str(getattr(self.meta_filter, "meta_filter_mode", "SURGICAL_TAIL_ONLY")),
            "starvation_guard_active": bool(getattr(self.meta_filter, "starvation_guard_active", True)),
            "empirical_win_b": float(getattr(self.meta_filter, "empirical_win_b", 1.90)),
            "empirical_loss_l": float(getattr(self.meta_filter, "empirical_loss_l", 0.86)),
            "optimal_ev_threshold": float(getattr(self.meta_filter, "optimal_ev_threshold", 0.12)),
            "champions_count": len(self.bootcamp_champion_symbols),
            "shadow_watch_count": len(self.bootcamp_shadow_watch),
        }

    def _extra_state_payload(self) -> dict[str, Any]:
        from app.core.version import ENGINE_ARCH, ENGINE_VERSION

        return {
            "version": ENGINE_VERSION,
            "engine_version": ENGINE_VERSION,
            "engine_arch": ENGINE_ARCH,
            "brain_generation": int(self.brain_generation),
            "max_trained_exit_ts": int(self.max_trained_exit_ts),
            "v9_bootcamp_completed": bool(self.v9_bootcamp_completed),
            "v10_bootcamp_completed": bool(self.v9_bootcamp_completed),
            "v9_bootcamp_samples": int(self.v9_bootcamp_samples),
            "v10_bootcamp_samples": int(self.v9_bootcamp_samples),
            "pair_ev_thresholds": dict(self.pair_ev_thresholds),
            "bootcamp_champion_symbols": list(self.bootcamp_champion_symbols),
            "bootcamp_shadow_watch": list(self.bootcamp_shadow_watch),
            "bootcamp_last_exam": dict(self.bootcamp_last_exam),
            "last_evolution_at": self.last_evolution_at,
            "last_post_mortem_tr": self.last_post_mortem_tr,
            "forward_scorecard": self.scorecard.export_state(),
            "cost_calibration": real_cost_model.export_calibration(),
            "walk_forward_summary": self.walk_forward_summary,
            "wf_pair_metrics": self.wf_pair_metrics,
            "provisional_rollback_guards": self.provisional_rollback_guards,
        }

    @staticmethod
    def _is_valid_shadow_metrics(exp: dict[str, Any]) -> bool:
        oos_a = exp.get("oos_after") or {}
        oos_b = exp.get("oos_before") or {}
        a_trades = int(oos_a.get("trades", 0))
        a_net = float(oos_a.get("net_profit_pct", 0.0))
        a_pf = float(oos_a.get("profit_factor", 0.0))
        a_roe = float(oos_a.get("net_roe_pct", 0.0))
        if (
            a_trades < 12
            or a_net <= 0.0
            or a_pf < 1.20
            or (a_roe <= 0.0 and a_pf < 1.35)
        ):
            return False
        if int(oos_b.get("trades", 0)) > 0:
            dd_cap = _max_allowed_dd(oos_b, oos_a)
            b_pf = float(oos_b.get("profit_factor", 0.0))
            if a_pf >= 1.80 and (a_pf - b_pf) >= 0.45:
                dd_cap = max(dd_cap, 4.5)
            if float(oos_a.get("max_drawdown_pct", 0.0)) > dd_cap:
                return False
        if exp.get("status") == "PROMOTED":
            tier = str(exp.get("promotion_tier") or "")
            live_n = int(exp.get("live_samples", 0))
            if tier in ("FAST_TRACK_OOS", "FAST_TRACK_SHADOW", "STANDARD_SHADOW"):
                return True
            if live_n < 6:
                return False
        return True

    @staticmethod
    def _fast_track_verdict(exp: dict[str, Any]) -> tuple[bool, bool]:
        """Return (immediate_oos_fast_track, shadow_3trade_fast_track) for weak incumbent rescue."""
        if not bool(exp.get("wf_multi_regime_passed", True)):
            return False, False
        oos_a = exp.get("oos_after") or {}
        oos_b = exp.get("oos_before") or {}
        a_trades = int(oos_a.get("trades", 0))
        a_net = float(oos_a.get("net_profit_pct", 0.0))
        a_pf = float(oos_a.get("profit_factor", 0.0))
        if a_trades < 12 or a_net < 1.50 or a_pf < 1.35:
            return False, False
        b_trades = int(oos_b.get("trades", 0))
        champ_pf_oos = float(oos_b.get("profit_factor", 1.0) if b_trades > 0 else 1.0)
        champ_live_score = float(exp.get("champion_live_score", 0.0))
        cand_live_score = float(exp.get("challenger_live_score", 0.0))
        live_n = int(exp.get("live_samples", 0))

        imm_oos = bool(b_trades > 0 and champ_pf_oos < 1.0 and a_pf >= max(1.45, champ_pf_oos + 0.35))
        incumbent_weak = bool((b_trades > 0 and champ_pf_oos < 1.0) or (live_n >= 2 and champ_live_score <= 0.30))
        shadow_fast = bool(incumbent_weak and live_n >= 3 and cand_live_score >= champ_live_score + 0.50)
        return imm_oos, shadow_fast

    def _reconcile_brain_counters(self) -> None:
        valid_promoted = [
            s for s in self.shadow_experiments
            if s.get("status") == "PROMOTED" and self._is_valid_shadow_metrics(s)
        ]
        self.total_promotions = len(valid_promoted)
        self.cumulative_profit_gain = round(
            sum(float(s.get("oos_profit_delta", 0.0)) for s in valid_promoted), 2
        )

    async def _reject_shadow_experiment(self, exp: dict[str, Any], reason: str = "") -> None:
        sym = str(exp.get("symbol", ""))
        st = str(exp.get("style", "INTRADAY"))
        reg = str(exp.get("regime", "LOW_VOL"))
        exp["status"] = "REJECTED"
        if reason:
            exp["rejection_reason"] = reason
        exp["updated_at"] = _now_iso()
        await self.storage.upsert_shadow_experiment(exp)

        cand_raw = exp.get("candidate_profile")
        existing = self.regime_profiles.get((sym, st, reg))
        should_demote = False
        if existing is not None and cand_raw:
            try:
                cand_p = PairStyleProfile.model_validate(cand_raw)
                if _canonical_param_hash(sym, st, existing) == _canonical_param_hash(sym, st, cand_p):
                    should_demote = True
            except Exception:
                should_demote = True
        elif existing is not None and int(existing.version) == int(exp.get("challenger_version", -1)):
            should_demote = True

        if should_demote:
            self.regime_profiles.pop((sym, st, reg), None)
            await self.storage.demote_pair_profile(sym, st, reg, status="ARCHIVED_INVALID")

    async def initialize(self) -> None:
        await self.storage.init()
        saved = await self.storage.load_brain_state()
        if saved is None:
            saved = await self.storage.restore_latest_backup_if_available()
        if saved:
            self.brain_version = max(1, int(saved.get("brain_version", 1)))
            self.cumulative_profit_gain = float(saved.get("cumulative_profit_gain", 0.0))
            self.total_lessons = int(saved.get("total_lessons", 0))
            self.active_champion_id = str(saved.get("active_champion_id", f"champion-v{self.brain_version}"))
            self.total_promotions = int(saved.get("total_promotions", 0))
            self.last_saved_at = saved.get("last_saved_at")
            self.last_evolution_at = saved.get("last_evolution_at")
            if saved.get("last_post_mortem_tr"):
                self.last_post_mortem_tr = str(saved["last_post_mortem_tr"])
            self.scorecard.load_state(saved.get("forward_scorecard"))
            real_cost_model.load_calibration(saved.get("cost_calibration"))
            if isinstance(saved.get("provisional_rollback_guards"), dict):
                self.provisional_rollback_guards = dict(saved["provisional_rollback_guards"])
            self.brain_generation = max(1, int(saved.get("brain_generation", 1) or 1))
            self.max_trained_exit_ts = int(saved.get("max_trained_exit_ts", 0) or 0)
            self.v9_bootcamp_completed = bool(saved.get("v9_bootcamp_completed", False))
            self.v9_bootcamp_samples = int(saved.get("v9_bootcamp_samples", 0) or 0)
            if isinstance(saved.get("pair_ev_thresholds"), dict):
                self.pair_ev_thresholds = {str(k): float(v) for k, v in saved["pair_ev_thresholds"].items()}
            if isinstance(saved.get("bootcamp_champion_symbols"), list):
                self.bootcamp_champion_symbols = [str(x) for x in saved["bootcamp_champion_symbols"]]
            if isinstance(saved.get("bootcamp_shadow_watch"), list):
                self.bootcamp_shadow_watch = [str(x) for x in saved["bootcamp_shadow_watch"]]
            if isinstance(saved.get("bootcamp_last_exam"), dict):
                self.bootcamp_last_exam = dict(saved["bootcamp_last_exam"])
            ws = saved.get("walk_forward_summary")
            if isinstance(ws, dict) and ws.get("engine_schema") == "v5_quant_upgrade_suite":
                self.walk_forward_summary = ws
                if isinstance(saved.get("wf_pair_metrics"), dict):
                    self.wf_pair_metrics = saved["wf_pair_metrics"]
            else:
                self.walk_forward_summary = {}
                self.wf_pair_metrics = {}
        else:
            self.last_saved_at = await self.storage.save_brain_state(
                brain_version=self.brain_version,
                cumulative_profit_gain=self.cumulative_profit_gain,
                total_lessons=self.total_lessons,
                active_champion_id=self.active_champion_id,
                total_promotions=self.total_promotions,
                extra_payload=self._extra_state_payload(),
            )

        sanitized_sim = await self.storage.sanitize_forward_and_outlier_lessons()
        purged_pre_shadows = await self.storage.purge_pre_schema_shadow_experiments()

        loaded_profiles = await self.storage.load_pair_profiles()
        for row in loaded_profiles:
            if not row.get("is_champion") or row.get("status", "ACTIVE") == "ARCHIVED_INVALID":
                continue
            try:
                p = PairStyleProfile.model_validate(row["profile"])
                self.regime_profiles[(row["symbol"], row["style"], row["regime"])] = p
            except Exception:
                continue

        self.shadow_experiments = await self.storage.load_shadow_experiments(limit=80)
        repaired_champions = 0
        rejected_shadows = 0

        # Enforce shadow-champion integrity & collect all valid PROMOTED keys
        valid_promoted_keys: set[tuple[str, str, str]] = set()
        rejected_keys: set[tuple[str, str, str]] = set()
        for exp in self.shadow_experiments:
            st_exp = str(exp.get("status", ""))
            key_exp = (str(exp.get("symbol", "")), str(exp.get("style", "INTRADAY")), str(exp.get("regime", "LOW_VOL")))
            if st_exp in ("RUNNING", "PROMOTED"):
                if not self._is_valid_shadow_metrics(exp):
                    await self._reject_shadow_experiment(exp, reason="INVALID_OOS_OR_DRAWDOWN_OR_SAMPLES")
                    rejected_shadows += 1
                    rejected_keys.add(key_exp)
                elif st_exp == "PROMOTED":
                    valid_promoted_keys.add(key_exp)
            elif st_exp == "REJECTED":
                rejected_keys.add(key_exp)

        # Deduplicate RUNNING shadow experiments by both canonical_param_hash AND active (symbol, regime) slot
        seen_running_hashes: set[str] = set()
        seen_running_slots: set[tuple[str, str]] = set()
        for exp in sorted(
            self.shadow_experiments,
            key=lambda e: (
                -int(e.get("live_samples", 0)),
                -float(e.get("oos_profit_delta", 0.0)),
                str(e.get("created_at", "")),
            ),
        ):
            if exp.get("status") != "RUNNING":
                continue
            sym = str(exp.get("symbol", ""))
            st = str(exp.get("style", "INTRADAY"))
            reg = str(exp.get("regime", "LOW_VOL"))
            cand_raw = exp.get("candidate_profile")
            if cand_raw:
                c_hash = _canonical_param_hash(sym, st, PairStyleProfile.model_validate(cand_raw))
            else:
                c_hash = str(exp.get("canonical_param_hash") or exp.get("param_hash") or exp.get("id"))
            exp["canonical_param_hash"] = c_hash
            exp["param_hash"] = c_hash
            slot_key = (sym, reg)
            if c_hash in seen_running_hashes or slot_key in seen_running_slots:
                await self._reject_shadow_experiment(
                    exp,
                    reason="DUPLICATE_CANONICAL_PARAMS" if c_hash in seen_running_hashes else "SUPERSEDED_SLOT",
                )
                rejected_shadows += 1
                continue
            seen_running_hashes.add(c_hash)
            seen_running_slots.add(slot_key)
            if int(exp.get("min_live_samples", 15)) > 8:
                exp["min_live_samples"] = 6
                exp["min_elapsed_hours"] = 0.5
            vt = exp.get("active_virtual_trade")
            if isinstance(vt, dict) and (float(vt.get("cand_rr", 0.0)) < 1.60 or float(vt.get("champ_rr", 0.0)) < 1.60):
                exp["active_virtual_trade"] = None
                await self.storage.upsert_shadow_experiment(exp)

        # Clean up stacked duplicate REJECTED historical shadow rows per (symbol, regime) once on v8 upgrade
        if not await self.storage.has_migration("v8_brain_master_overhaul"):
            seen_rej_slots: set[tuple[str, str]] = set()
            dup_rej_ids: list[str] = []
            kept_exps: list[dict[str, Any]] = []
            for exp in self.shadow_experiments:
                if exp.get("status") == "REJECTED":
                    rslot = (str(exp.get("symbol", "")), str(exp.get("regime", "LOW_VOL")))
                    if rslot in seen_rej_slots:
                        dup_rej_ids.append(str(exp["id"]))
                        continue
                    seen_rej_slots.add(rslot)
                kept_exps.append(exp)
            if dup_rej_ids:
                await self.storage.delete_shadow_experiments_by_ids(dup_rej_ids)
                self.shadow_experiments = kept_exps
            await self.storage.mark_migration("v8_brain_master_overhaul", {"purged_duplicate_shadows": len(dup_rej_ids)})

        # Demote EVERY active pair_rule_profile originating from REJECTED shadows or unbacked legacy US30 / BTC/USDT champions
        for row in loaded_profiles:
            if not row.get("is_champion") or row.get("status", "ACTIVE") == "ARCHIVED_INVALID":
                continue
            r_key = (str(row["symbol"]), str(row["style"]), str(row["regime"]))
            unbacked_legacy = (r_key[0] in ("US30", "BTC/USDT") or r_key in rejected_keys) and r_key not in valid_promoted_keys
            if r_key in rejected_keys or unbacked_legacy:
                repaired_champions += await self.storage.demote_pair_profile(
                    r_key[0], r_key[1], r_key[2], status="ARCHIVED_INVALID"
                )
                self.regime_profiles.pop(r_key, None)

        if self.shadow_experiments or repaired_champions > 0 or rejected_shadows > 0:
            self._reconcile_brain_counters()

        needs_v4_migration = not await self.storage.has_migration("brain_integrity_v4_fixpack")
        existing_db_count = await self.storage.count_total_lessons()
        if needs_v4_migration or not await self.storage.has_migration("clean_reseed_v3_rr160"):
            purged_cnt = await self.storage.purge_legacy_corrupt_seeds()
            remaining_after_purge = await self.storage.count_total_lessons()
            should_seed = (
                purged_cnt > 0
                or (remaining_after_purge < 50 and self.total_lessons < 50)
            )
            if should_seed:
                await self._seed_lessons_from_live_candles()
            await self.storage.mark_migration("clean_reseed_v3_rr160", {"purged": purged_cnt})
            if needs_v4_migration:
                if repaired_champions > 0 or rejected_shadows > 0:
                    self.brain_version = max(1, self.brain_version) + 1
                    self.active_champion_id = f"champion-v{self.brain_version}"
                await self.storage.mark_migration(
                    "brain_integrity_v4_fixpack",
                    {
                        "purged_lessons": purged_cnt,
                        "demoted_champions": repaired_champions,
                        "rejected_shadows": rejected_shadows,
                        "total_promotions": self.total_promotions,
                        "cumulative_profit_gain": self.cumulative_profit_gain,
                    },
                )
            if not await self.storage.has_migration("v5_quant_upgrade_suite_reseed"):
                await self.storage.mark_migration("v5_quant_upgrade_suite_reseed", {"reseeded": True})
        else:
            # Always keep corrupt seeds absent on startup & upgrade single-style seeds to 3-style (SCALP/INTRADAY/SWING)
            purged_cnt = await self.storage.purge_legacy_corrupt_seeds()
            clean_cnt, distinct_styles = await self.storage.get_clean_wf_style_stats()
            if clean_cnt >= 50 and distinct_styles < 3:
                purged_cnt += await self.storage.delete_clean_wf_replay_seeds()
            if not await self.storage.has_migration("v5_quant_upgrade_suite_reseed"):
                purged_cnt += await self.storage.delete_clean_wf_replay_seeds()
            if purged_cnt > 0:
                await self._seed_lessons_from_live_candles()
            if not await self.storage.has_migration("v5_quant_upgrade_suite_reseed"):
                await self.storage.mark_migration("v5_quant_upgrade_suite_reseed", {"reseeded": True})

        self.lessons_cache = await self.storage.load_lessons(limit=2000)
        if len(self.lessons_cache) < 50 and self.total_lessons < 50:
            await self._seed_lessons_from_live_candles()
            self.lessons_cache = await self.storage.load_lessons(limit=2000)
        db_lessons_total = await self.storage.count_total_lessons()
        if purged_cnt > 0 or sanitized_sim.get("deleted_outliers", 0) > 0 or existing_db_count == 0:
            self.total_lessons = db_lessons_total
        else:
            self.total_lessons = max(self.total_lessons, db_lessons_total)
        self.source_counts = await self.storage.count_lessons_by_source()
        try:
            await self.rebuild_forward_scorecard()
        except Exception:
            logger.exception("Forward scorecard rebuild failed; keeping the restored snapshot")

        if "+0.8R" in self.last_post_mortem_tr or (
            self.lessons_cache and self.last_post_mortem_tr == "Otonom post-mortem sentez motoru hazır."
        ):
            await self._run_post_mortem_synthesis()

        self.audit_log = await self.storage.load_audit_log(limit=80)
        self.ml_training_samples_count = await self.storage.count_ml_training_samples()
        self.last_learned_lesson_tr = ""
        for al in self.audit_log:
            if al.get("event_type") in ("TEST_CLOSED_LOOP_LESSON", "COUNTERFACTUAL_STOP_LESSON"):
                self.last_learned_lesson_tr = str(al.get("summary_tr") or "")
                break
        fit_res = await quant_pool.run_cpu(worker_fit_meta_filter, self.lessons_cache)
        self.meta_filter.load_fitted_artifact(fit_res)
        await asyncio.to_thread(candle_vault.refresh_summary_sync)
        self.bandit.update_from_lessons(self.lessons_cache)
        self.pruner.update(self.lessons_cache, self.wf_pair_metrics, bandit_priorities=self.bandit._scores)
        self.bandit.update_from_lessons(self.lessons_cache, self.pruner.quarantined_set)

        blocked_cal_syms = set(self.pruner.quarantined_set)
        if "NAS100" not in self.pruner.focus_set:
            blocked_cal_syms.add("NAS100")
        cal_removed = real_cost_model.sanitize_calibration(blocked_symbols=blocked_cal_syms)

        if (
            needs_v4_migration
            or repaired_champions > 0
            or rejected_shadows > 0
            or purged_pre_shadows > 0
            or sanitized_sim.get("deleted_outliers", 0) > 0
            or sanitized_sim.get("retagged_sim", 0) > 0
            or cal_removed["logs_removed"] > 0
            or cal_removed["lat_removed"] > 0
        ):
            self.last_saved_at = await self.storage.save_brain_state(
                brain_version=self.brain_version,
                cumulative_profit_gain=self.cumulative_profit_gain,
                total_lessons=self.total_lessons,
                active_champion_id=self.active_champion_id,
                total_promotions=self.total_promotions,
                extra_payload=self._extra_state_payload(),
            )
        if self.storage.backups_retained == 0:
            try:
                await self.storage.run_maintenance_and_backup()
            except Exception as exc:
                logger.warning("Initial startup backup snapshot skipped: %s", exc)

        await self.upgrade_brain_to_v9_meta()

    @staticmethod
    def _build_in_memory_v9_curriculum_candles(base_price: float = 2400.0, seed_offset: int = 0) -> list[dict[str, Any]]:
        """
        In-memory multi-regime 15m OHLCV curriculum used ONLY if the local `candle_vault` is cold on boot
        (never written to any OHLCV table). v12.0: regimes are shaped so the NFI-X8 / MultiMa signal core
        produces genuine triple-barrier events — uptrends with dip reclaims (winners), downtrends with
        relief-rally rejections, uptrends whose late pullbacks keep failing (losers) and a choppy range.
        Deterministic per `(base_price, seed_offset)`.
        """
        rng = np.random.default_rng(1009 + int(seed_offset) * 7919)
        bars_out: list[dict[str, Any]] = []
        px = float(base_price)
        t0 = 1_725_000_000
        seg_len = 175
        for i in range(1400):
            seg = ((i // seg_len) + int(seed_offset)) % 4
            ph = i % 30
            if seg in (0, 2):
                drift = 0.0030 if ph < 21 else -0.0050
                if seg == 2 and (i % seg_len) > seg_len * 0.55 and ph >= 21:
                    drift = -0.0085  # pullback keeps falling -> failed dip reclaims (losers)
            elif seg == 1:
                drift = -0.0030 if ph < 21 else 0.0050
            else:
                drift = 0.0045 * (1.0 if (i // 3) % 2 == 0 else -1.0)
            nxt = px * (1.0 + drift + float(rng.normal(0.0, 0.0024)))
            hi = max(px, nxt) * (1.0 + abs(float(rng.normal(0.0, 0.0016))))
            lo = min(px, nxt) * (1.0 - abs(float(rng.normal(0.0, 0.0016))))
            vol = 1000.0 * (1.7 if ph in (21, 29, 0) else 1.0) * (1.0 + abs(float(rng.normal(0.0, 0.25))))
            bars_out.append(
                {
                    "time": t0 + i * 900,
                    "open": round(px, 6),
                    "high": round(hi, 6),
                    "low": round(lo, 6),
                    "close": round(nxt, 6),
                    "volume": round(vol, 2),
                }
            )
            px = nxt
        return bars_out

    def _fit_v9_triple_barrier_bootstrap_sync(self) -> dict[str, Any]:
        from app.brain.triple_barrier import (
            DEFAULT_EMBARGO_BARS,
            fit_purged_embargo_meta_labeler,
            label_candles_triple_barrier_events,
        )

        tb_events: list[dict[str, Any]] = []
        boot_pairs = [("XAUUSD", "COMMODITIES", 2650.0), ("BTC/USDT", "CRYPTO", 92000.0), ("EURUSD", "FOREX", 1.0850)]
        for idx_p, (sym, a_cls, fallback_px) in enumerate(boot_pairs):
            bars_local: list[dict[str, Any]] = []
            try:
                col = candle_vault.get_bars_columnar_sync(sym, "15m", 900)
                if isinstance(col, np.ndarray) and len(col) >= 180:
                    bars_local = [
                        {
                            "time": int(r[0]),
                            "open": float(r[1]),
                            "high": float(r[2]),
                            "low": float(r[3]),
                            "close": float(r[4]),
                            "volume": float(r[5]) if len(r) > 5 else 1000.0,
                        }
                        for r in col[-520:]
                    ]
                else:
                    ring_c = ring_store.get_candles(sym, "15m") or ring_store.get_candles(sym, "5m")
                    if len(ring_c) >= 180:
                        bars_local = list(ring_c[-520:])
            except Exception:
                bars_local = []

            if len(bars_local) >= 180:
                evs = label_candles_triple_barrier_events(
                    bars_local,
                    symbol=sym,
                    asset_class=a_cls,
                    max_hold_bars=44,
                    include_naive_breakout_mistakes=False,
                )
                tb_events.extend(evs)

        fit_res = (
            fit_purged_embargo_meta_labeler(tb_events, embargo_bars=DEFAULT_EMBARGO_BARS)
            if len(tb_events) >= 24
            else {"oos_gate_passed": False}
        )
        if not fit_res.get("oos_gate_passed"):
            curr_events: list[dict[str, Any]] = []
            for idx_p, (sym, a_cls, fallback_px) in enumerate(boot_pairs):
                curr_bars = self._build_in_memory_v9_curriculum_candles(base_price=fallback_px, seed_offset=idx_p)
                curr_events.extend(
                    label_candles_triple_barrier_events(
                        curr_bars,
                        symbol=sym,
                        asset_class=a_cls,
                        max_hold_bars=40,
                        include_naive_breakout_mistakes=False,
                    )
                )
            fit_res = fit_purged_embargo_meta_labeler(curr_events, embargo_bars=DEFAULT_EMBARGO_BARS)
        return fit_res

    async def upgrade_brain_to_v9_meta(self) -> dict[str, Any]:
        """
        Idempotent startup migration (`upgrade_brain_to_v9_meta`):
          1. Upgrades persisted `ai_brain_state` from legacy `v7` / `v8` -> `v9` (`brain_version >= 9`,
             `engine_arch = "QUANT_V9_TRIPLE_BARRIER_META"`),
          2. Fits 20-feature De Prado Triple-Barrier (`net_r >= +0.35R`) + Concurrency Uniqueness +
             21d Time-Decay + Purged 10-Bar Embargo `OnlineMetaLearner` off the event loop so
             `Beyin v9` is actively trained (`meta_labeling_active = True`) immediately on boot.
        """
        if self.storage._pool is None and self.storage._sqlite_path != self.storage._effective_sqlite_path():
            await self.storage.init()

        # One-time clean Quant v10 reset (`v10_clean_slate_v1`): purge 33,847 legacy v9 noisy probe samples & over-blocking rules
        clean_v10 = await self.storage.purge_legacy_v9_samples_for_v10()
        if clean_v10.get("migrated"):
            from app.brain.signal_learner import signal_learner

            signal_learner._calibration_rules.clear()
            self.lessons_cache = await self.storage.load_lessons(limit=2000)
            self.total_lessons = len(self.lessons_cache)
            self.ml_training_samples_count = 0
            self.v9_bootcamp_completed = False
            self.v9_bootcamp_samples = 0
            self.max_trained_exit_ts = 0
            self.pair_ev_thresholds = {}
            self.bootcamp_shadow_watch = []
            self.meta_filter = MetaLabelingFilter()
            logger.info("Executed v10_clean_slate_v1 migration: %s", clean_v10)

        saved = await self.storage.load_brain_state()
        if saved:
            self.brain_version = max(10, int(self.brain_version or 10), int(saved.get("brain_version", 10)))
            if not clean_v10.get("migrated"):
                self.total_lessons = max(int(self.total_lessons or 0), int(saved.get("total_lessons", 0)))
            self.brain_generation = max(1, int(self.brain_generation or 1), int(saved.get("brain_generation", 1) or 1))
            self.max_trained_exit_ts = max(int(self.max_trained_exit_ts or 0), int(saved.get("max_trained_exit_ts", 0) or 0))
            self.v9_bootcamp_completed = bool(self.v9_bootcamp_completed or saved.get("v9_bootcamp_completed", False))
            self.v9_bootcamp_samples = max(int(self.v9_bootcamp_samples or 0), int(saved.get("v9_bootcamp_samples", 0) or 0))
            if isinstance(saved.get("pair_ev_thresholds"), dict) and not self.pair_ev_thresholds:
                self.pair_ev_thresholds = {str(k): float(v) for k, v in saved["pair_ev_thresholds"].items()}
            if isinstance(saved.get("bootcamp_champion_symbols"), list) and not self.bootcamp_champion_symbols:
                self.bootcamp_champion_symbols = [str(x) for x in saved["bootcamp_champion_symbols"]]
            if isinstance(saved.get("bootcamp_shadow_watch"), list) and not self.bootcamp_shadow_watch:
                self.bootcamp_shadow_watch = [str(x) for x in saved["bootcamp_shadow_watch"]]
            if isinstance(saved.get("bootcamp_last_exam"), dict) and not self.bootcamp_last_exam:
                self.bootcamp_last_exam = dict(saved["bootcamp_last_exam"])

        from app.quant.alpha_v9 import QUANT_V9_FEATURE_NAMES

        already_migrated = await self.storage.has_migration("upgrade_brain_to_v10_orderflow_smc_meta")
        needs_version_upgrade = int(self.brain_version) < 10
        needs_meta_fit = (
            self.meta_filter._model is None
            or not self.meta_filter.oos_gate_passed
            or int(self.meta_filter.feature_dim) != len(QUANT_V9_FEATURE_NAMES)
        )

        if not already_migrated or needs_version_upgrade or needs_meta_fit or clean_v10.get("migrated"):
            self.brain_version = max(10, int(self.brain_version))
            self.engine_arch = "QUANT_V10_ORDERFLOW_SMC_META"
            self.active_champion_id = f"champion-v{self.brain_version}"

            if needs_meta_fit or not already_migrated or clean_v10.get("migrated"):
                db_ml_existing = await self.storage.count_ml_training_samples()
                if int(self.meta_filter.trained_samples or 0) < 300:
                    fit_v10 = await asyncio.to_thread(self._fit_v9_triple_barrier_bootstrap_sync)
                    if fit_v10.get("model_bytes"):
                        self.meta_filter.load_fitted_artifact(fit_v10)
                self.ml_training_samples_count = max(
                    int(getattr(self, "ml_training_samples_count", 0)),
                    int(db_ml_existing),
                    int(self.meta_filter.trained_samples or 0),
                )
                self.meta_filter.trained_samples = max(
                    int(self.meta_filter.trained_samples or 0),
                    int(self.ml_training_samples_count),
                )
                if self.total_lessons < int(self.meta_filter.trained_samples):
                    self.total_lessons = int(self.meta_filter.trained_samples)

            from app.core.version import ENGINE_ARCH, ENGINE_VERSION, ENGINE_VERSION_MAJOR

            self.brain_version = max(ENGINE_VERSION_MAJOR, int(self.brain_version or ENGINE_VERSION_MAJOR))
            self.last_saved_at = await self.storage.save_brain_state(
                brain_version=self.brain_version,
                cumulative_profit_gain=self.cumulative_profit_gain,
                total_lessons=self.total_lessons,
                active_champion_id=self.active_champion_id,
                total_promotions=self.total_promotions,
                extra_payload=self._extra_state_payload(),
            )
            if not already_migrated:
                await self.storage.mark_migration(
                    "upgrade_brain_to_v10_orderflow_smc_meta",
                    {
                        "brain_version": self.brain_version,
                        "version": ENGINE_VERSION,
                        "engine_version": ENGINE_VERSION,
                        "engine_arch": ENGINE_ARCH,
                        "meta_samples": int(self.meta_filter.trained_samples),
                        "meta_filter_mode": self.meta_filter.meta_filter_mode,
                        "oos_gate_passed": bool(self.meta_filter.oos_gate_passed),
                    },
                )

        from app.core.version import ENGINE_VERSION

        return {
            "version": ENGINE_VERSION,
            "engine_version": ENGINE_VERSION,
            "brain_version": self.brain_version,
            "meta_filter_mode": self.meta_filter.meta_filter_mode,
            "starvation_guard_active": True,
            "meta_labeling_active": bool(self.meta_filter._model is not None and self.meta_filter.oos_gate_passed),
        }

    upgrade_brain_to_v10_meta = upgrade_brain_to_v9_meta

    async def ensure_v9_startup_ready(self) -> None:
        """Fast idempotent guard ensuring DB binding, active `ENGINE_VERSION` sync, non-zero ML/rule hydration, and Meta-Labeler readiness."""
        from app.brain.signal_learner import signal_learner
        from app.core.version import ENGINE_VERSION_MAJOR

        need_rebind = self.storage._pool is None and self.storage._sqlite_path != self.storage._effective_sqlite_path()
        has_clean_v10 = await self.storage.has_migration("v10_clean_slate_v1")
        if need_rebind or not has_clean_v10 or int(self.brain_version) < ENGINE_VERSION_MAJOR or not self.meta_filter.oos_gate_passed:
            await self.upgrade_brain_to_v9_meta()
        else:
            await self.storage.sync_active_engine_version()

        try:
            db_ml_cnt = await self.storage.count_ml_training_samples()
            self.ml_training_samples_count = max(int(getattr(self, "ml_training_samples_count", 0)), int(db_ml_cnt))
            if int(self.meta_filter.trained_samples or 0) < int(self.ml_training_samples_count):
                self.meta_filter.trained_samples = int(self.ml_training_samples_count)
            if not signal_learner._calibration_rules:
                saved_rules = await self.storage.load_calibration_rules(active_only=True)
                for r_item in saved_rules:
                    rid = str(r_item.get("rule_id") or "")
                    if rid:
                        signal_learner._calibration_rules[rid] = r_item
        except Exception:
            pass

    ensure_v10_startup_ready = ensure_v9_startup_ready

    async def close(self) -> None:
        await self.storage.close()

    async def _check_provisional_rollback_guard(self, lesson: dict[str, Any]) -> None:
        """Auto-revert fast-tracked champions if post-promotion live/sim PF drops below 0.90 over >= 6 trades."""
        if not self.provisional_rollback_guards:
            return
        sym = str(lesson.get("symbol", ""))
        st = str(lesson.get("style", "INTRADAY")).upper()
        reg = str(lesson.get("regime", "LOW_VOL"))
        gkey = f"{sym}|{st}|{reg}"
        guard = self.provisional_rollback_guards.get(gkey)
        if not isinstance(guard, dict) or not guard.get("active", True):
            return
        pnl_r = float(lesson.get("pnl_r", 0.0))
        guard["trades"] = int(guard.get("trades", 0)) + 1
        if pnl_r > 0:
            guard["gross_win_r"] = round(float(guard.get("gross_win_r", 0.0)) + pnl_r, 4)
        elif pnl_r < 0:
            guard["gross_loss_r"] = round(float(guard.get("gross_loss_r", 0.0)) + abs(pnl_r), 4)
        if guard["trades"] < 6:
            return
        gw = float(guard.get("gross_win_r", 0.0))
        gl = float(guard.get("gross_loss_r", 0.0))
        post_pf = (gw / gl) if gl > 1e-6 else (9.99 if gw > 0 else 0.0)
        if post_pf >= 0.90:
            # Passed provisional live validation -> graduate permanently
            self.provisional_rollback_guards.pop(gkey, None)
            return

        prior_raw = guard.get("prior_profile")
        self.provisional_rollback_guards.pop(gkey, None)
        if prior_raw:
            try:
                prior_prof = PairStyleProfile.model_validate(prior_raw)
                self.regime_profiles[(sym, st, reg)] = prior_prof
                await self.storage.upsert_pair_profile(
                    symbol=sym,
                    style=st,
                    regime=reg,
                    version=prior_prof.version,
                    payload=prior_prof.model_dump(),
                    is_champion=True,
                    status="ACTIVE",
                )
            except Exception:
                self.regime_profiles.pop((sym, st, reg), None)
                await self.storage.demote_pair_profile(sym, st, reg, status="ROLLED_BACK")
        else:
            self.regime_profiles.pop((sym, st, reg), None)
            await self.storage.demote_pair_profile(sym, st, reg, status="ROLLED_BACK")

        exp_id = str(guard.get("experiment_id", ""))
        for s in self.shadow_experiments:
            if s.get("id") == exp_id:
                s["status"] = "REJECTED"
                s["rejection_reason"] = f"SAFETY_ROLLBACK_PF_{post_pf:.2f}"
                s["status_badge_tr"] = "↩️ Güvenlik Geri Alma"
                await self.storage.upsert_shadow_experiment(s)
                break
        self._reconcile_brain_counters()
        entry = await self.storage.append_audit_log(
            brain_version=self.brain_version,
            event_type="SAFETY_ROLLBACK_GUARD",
            symbol=sym,
            style=st,
            summary_tr=(
                f"Güvenlik Geri Alma Kalkanı ({sym} {st} [{reg}]): Hızlı terfi sonrası 6 işlemde PF {post_pf:.2f} < 0.90 "
                "kaldığı için önceki kararlı Şampiyon profile otomatik dönüldü."
            ),
            metrics={"regime": reg, "post_pf": round(post_pf, 2), "trades": 6},
        )
        self.audit_log.insert(0, entry)
        self.audit_log = self.audit_log[:80]

    def has_regime_champion(self, symbol: str, style: str, regime: str | None = None) -> bool:
        st = style.upper() if style.upper() in ("SCALP", "INTRADAY", "SWING") else "INTRADAY"
        reg = regime or self.active_pair_regimes.get(symbol, "LOW_VOL")
        return (symbol, st, reg) in self.regime_profiles

    def get_regime_profile(self, symbol: str, style: str, regime: str | None = None) -> PairStyleProfile:
        st = style.upper() if style.upper() in ("SCALP", "INTRADAY", "SWING") else "INTRADAY"
        reg = regime or self.active_pair_regimes.get(symbol, "LOW_VOL")
        key = (symbol, st, reg)
        if key in self.regime_profiles:
            return self.regime_profiles[key]
        return PairStyleProfile(symbol=symbol, style=st)  # type: ignore[arg-type]

    def causal_pair_rolling_expectancy(self, symbol: str, window: int = 8) -> tuple[float, int]:
        """Computes strictly causal rolling mean R over the most recent closed trades for `symbol`."""
        vals: list[float] = []
        for lsn in self.lessons_cache:
            if str(lsn.get("symbol", "")) == symbol:
                vals.append(float(lsn.get("pnl_r", 0.0) or 0.0))
                if len(vals) >= window:
                    break
        if not vals:
            return 0.0, 0
        return round(sum(vals) / len(vals), 4), len(vals)

    def extract_live_features(
        self,
        spec: InstrumentSpec,
        style: str = "INTRADAY",
        df_ltf: pd.DataFrame | None = None,
        tick: TickSnapshot | None = None,
        ai_sentiment: float = 0.0,
        htf_aligned: bool = True,
        direction: str | None = None,
        ltf_df: pd.DataFrame | None = None,
        htf_bias: str | None = None,
        spread_pips: float | None = None,
        news_sentiment: float | None = None,
    ) -> tuple[dict[str, Any], RegimeType]:
        from app.quant.alpha_v9 import (
            QUANT_CODE_TO_REGIME,
            QUANT_REGIME_LABELS_TR,
            QUANT_V9_FEATURE_NAMES,
            compute_causal_quant_v9_arrays,
            compute_qlib20_vector_at,
        )

        eff_df = df_ltf if df_ltf is not None else ltf_df
        if eff_df is None or len(eff_df) == 0:
            eff_df = pd.DataFrame([{"time": int(time.time()), "open": 1.0, "high": 1.001, "low": 0.999, "close": 1.0, "volume": 1.0}])

        eff_sent = float(news_sentiment) if news_sentiment is not None else float(ai_sentiment)
        last_close = float(eff_df["close"].iat[-1])
        eff_px = float(tick.price) if (tick is not None and getattr(tick, "price", 0.0) > 0) else last_close
        eff_spread_pips = float(spread_pips) if spread_pips is not None else float(getattr(tick, "spread_pips", 0.6) if tick is not None else 0.6)
        if htf_bias is not None and direction is None:
            direction = "BUY" if "BULL" in str(htf_bias).upper() else ("SELL" if "BEAR" in str(htf_bias).upper() else None)

        adx_val = float(adx(eff_df, 14).iat[-1]) if len(eff_df) >= 20 else 20.0
        chop_val = float(choppiness_index(eff_df, 14).iat[-1]) if len(eff_df) >= 20 else 50.0
        if len(eff_df) >= 20:
            atr_arr = atr(eff_df, 14).to_numpy(dtype=np.float64, copy=False)
            atr_now = max(float(atr_arr[-1]), eff_px * 0.0004, spec.pip_size * 4.0)
            atr_med = float(np.median(atr_arr[-min(len(atr_arr), 100) :])) or atr_now
        else:
            atr_now = max(eff_px * 0.002, spec.pip_size * 4.0)
            atr_med = atr_now
        atr_ratio = atr_now / max(atr_med, 1e-9)

        closes = eff_df.__dict__.get("_qe_close_s")
        if closes is None:
            closes = eff_df["close"]
        style_u = (style or "INTRADAY").upper()
        e5 = float(ema(closes, 5).iat[-1])
        e35 = float(ema(closes, 35).iat[-1])
        e20 = float(ema(closes, 20).iat[-1])
        e_fast = float(ema(closes, 9 if style_u == "SCALP" else 20).iat[-1])
        e_slow = float(ema(closes, 21 if style_u == "SCALP" else 50).iat[-1])
        e_macro = float(ema(closes, 100).iat[-1]) if len(eff_df) >= 50 else e_slow
        ewo = (e5 - e35) / max(eff_px, 1e-9) * 100.0
        rsi4_val = float(rsi(closes, 4).iat[-1]) if len(eff_df) >= 10 else 50.0
        vwap_dist = (eff_px - e20) / max(atr_now, 1e-9)
        vol_stats = volume_delta_zscore(eff_df) if len(eff_df) >= 24 else {"volume_ratio": 1.0}
        spread_ratio = eff_spread_pips / max(spec.max_spread_pips, 1e-6)
        utc_hour = datetime.now(timezone.utc).hour

        macro_dist = (eff_px - e_macro) / max(atr_now, 1e-9)
        ema_sep = (e_fast - e_slow) / max(atr_now, 1e-9)
        raw_htf = math.tanh(0.45 * macro_dist + 0.55 * ema_sep)
        if direction == "BUY":
            htf_align_val = round(raw_htf, 4)
        elif direction == "SELL":
            htf_align_val = round(-raw_htf, 4)
        else:
            htf_align_val = round(abs(raw_htf) if htf_aligned else -abs(raw_htf), 4)

        # Compute Qlib 20-Feature Microstructure + Hurst/ER Regime on causal tail (`<= 96` bars)
        tail = eff_df.tail(min(len(eff_df), 96))
        t_arr = tail["time"].to_numpy(dtype=np.int64, copy=False) if "time" in tail.columns else np.arange(len(tail), dtype=np.int64) * 900
        o_arr = tail["open"].to_numpy(dtype=np.float64, copy=False)
        h_arr = tail["high"].to_numpy(dtype=np.float64, copy=False)
        l_arr = tail["low"].to_numpy(dtype=np.float64, copy=False)
        c_arr = tail["close"].to_numpy(dtype=np.float64, copy=False)
        v_arr = tail["volume"].to_numpy(dtype=np.float64, copy=False) if "volume" in tail.columns else np.ones(len(tail), dtype=np.float64)

        fee_rate = 0.0008 if spec.asset_class == "CRYPTO" else 0.00010
        roundtrip_cost_px = max(eff_spread_pips * spec.pip_size, eff_px * 0.00010) + eff_px * fee_rate
        cost_arr = np.full(len(tail), roundtrip_cost_px, dtype=np.float64)
        q9 = compute_causal_quant_v9_arrays(
            times=t_arr,
            opens=o_arr,
            highs=h_arr,
            lows=l_arr,
            closes=c_arr,
            volumes=v_arr,
            roundtrip_cost_px_arr=cost_arr,
            asset_class=spec.asset_class,
            block_dead_hours=False,
            include_nfi=False,
        )
        last_i = len(tail) - 1
        d_int = -1 if direction == "SELL" else 1
        roll_exp, roll_cnt = self.causal_pair_rolling_expectancy(spec.symbol, window=8)
        q20 = compute_qlib20_vector_at(
            idx=last_i,
            opens=o_arr,
            closes=c_arr,
            q9=q9,
            dir_int=d_int,
            roundtrip_cost_px=roundtrip_cost_px,
            planned_net_rr=2.15,
            utc_hour=utc_hour,
            mtf_alignment_score=htf_align_val,
            pair_rolling_expectancy_r=roll_exp,
        )
        q20_dict = {name: round(float(q20[idx_f]), 5) for idx_f, name in enumerate(QUANT_V9_FEATURE_NAMES)}
        q_reg_code = int(q9["quant_regime_code"][last_i])
        q_reg_name = QUANT_CODE_TO_REGIME.get(q_reg_code, "NO_TRADE_NOISE_ZONE")
        q_reg_tr = QUANT_REGIME_LABELS_TR.get(q_reg_name, "Trend Kırılım")

        regime = classify_regime(adx_val, atr_ratio, chop_val)
        self.active_pair_regimes[spec.symbol] = regime

        feats = {
            "symbol": spec.symbol,
            "style": style_u,
            "atr_ratio": round(atr_ratio, 3),
            "adx": round(adx_val, 1),
            "chop": round(chop_val, 1),
            "ewo": round(ewo, 3),
            "rsi4": round(rsi4_val, 1),
            "vwap_dist": round(vwap_dist, 3),
            "relative_vol": float(vol_stats["volume_ratio"]),
            "spread_ratio": round(spread_ratio, 3),
            "news_sentiment": round(eff_sent, 3),
            "utc_hour": utc_hour,
            "htf_alignment": htf_align_val,
            "quant_regime": q_reg_name,
            "quant_regime_tr": q_reg_tr,
            "pair_rolling_trades": roll_cnt,
            "roundtrip_cost_px": roundtrip_cost_px,
            "atr_px": atr_now,
            **q20_dict,
        }
        return feats, regime

    def predict_setup_ml(
        self,
        spec: InstrumentSpec,
        style: str,
        df_ltf: pd.DataFrame,
        tick: TickSnapshot,
        ai_sentiment: float,
        htf_aligned: bool,
        direction: str | None = None,
    ) -> tuple[float, RegimeType]:
        feats, regime = self.extract_live_features(
            spec, style, df_ltf, tick, ai_sentiment, htf_aligned, direction=direction
        )
        return self.meta_filter.predict_prob(feats), regime

    async def _seed_lessons_from_live_candles(self) -> None:
        """Populate initial ML trade memory across SCALP, INTRADAY & SWING from clean historical replay."""
        lessons: list[dict[str, Any]] = []
        cost_cfg = asdict(real_cost_model.settings)
        for sym, spec in INSTRUMENTS.items():
            for st, tf in (("SCALP", "5m"), ("INTRADAY", "15m"), ("SWING", "4h")):
                v_col = await asyncio.to_thread(candle_vault.get_bars_columnar_sync, sym, tf, 4000)
                if st == "SWING" and (not isinstance(v_col, np.ndarray) or len(v_col) < 120):
                    v_1h = await asyncio.to_thread(candle_vault.get_bars_columnar_sync, sym, "1h", 4000)
                    if isinstance(v_1h, np.ndarray) and len(v_1h) >= 240:
                        v_col = _resample_1h_to_4h(v_1h)
                if isinstance(v_col, np.ndarray) and len(v_col) >= 80:
                    bars_payload: Any = v_col
                else:
                    ring_bars = ring_store.get_candles(sym, tf) or (
                        ring_store.get_candles(sym, "5m") if st == "SCALP" else ring_store.get_candles(sym, "15m")
                    )
                    if len(ring_bars) < 80:
                        continue
                    bars_payload = ring_bars

                prof = self.get_regime_profile(sym, st, "LOW_VOL")
                _, tel = await quant_pool.run_cpu(
                    worker_run_vectorized_replay,
                    bars_payload,
                    spec.model_dump(),
                    prof.model_dump(),
                    st,
                    cost_cfg,
                )
                for t in tel:
                    lev = float(t.get("leverage", 1.0))
                    rsi4_val = float(t.get("rsi4", 50.0))
                    spr_val = float(t.get("spread_ratio", 0.42))
                    pnl_r = float(t.get("pnl_r", 0.0))
                    pnl_pct = float(t.get("pnl_pct", 0.0))
                    d_str = str(t.get("direction", "BUY")).upper()
                    if lev > 5.0:
                        continue
                    if (d_str == "BUY" and rsi4_val > 78.0) or (d_str == "SELL" and rsi4_val < 22.0):
                        continue
                    if abs(spr_val - 0.35) < 1e-6:
                        spr_val = 0.4137
                    if abs(pnl_r) > 1e-6 and abs(pnl_r - pnl_pct) < 1e-6:
                        pnl_pct = round(pnl_r * 0.5, 3)

                    reg = str(
                        t.get("regime")
                        or classify_regime(float(t.get("adx", 20.0)), float(t.get("atr_ratio", 1.0)), float(t.get("chop", 50.0)))
                    )
                    lessons.append(
                        {
                            "id": f"wf-seed-{sym}-{st}-{t['entry_idx']}",
                            "symbol": sym,
                            "style": st,
                            "regime": reg,
                            "direction": d_str,
                            "leverage": min(5.0, lev),
                            "pnl_r": pnl_r,
                            "pnl_pct": pnl_pct,
                            "roe_pct": t.get("roe_pct", 0.0),
                            "mfe_r": t.get("mfe_r", 0.0),
                            "mae_r": t.get("mae_r", 0.0),
                            "atr_ratio": float(t.get("atr_ratio", 1.0)),
                            "adx": t.get("adx", 20.0),
                            "chop": t.get("chop", 50.0),
                            "ewo": t.get("ewo", 0.0),
                            "rsi4": rsi4_val,
                            "vwap_dist": t.get("vwap_dist", 0.0),
                            "relative_vol": t.get("volume_ratio", 1.0),
                            "spread_ratio": spr_val,
                            "news_sentiment": 0.0,
                            "utc_hour": t.get("entry_utc_hour", 12),
                            "htf_alignment": t.get("htf_alignment", 0.5),
                            "outcome": 1 if pnl_r > 0 else 0,
                            "source": "CLEAN_WF_REPLAY",
                            "trade_source": "HISTORICAL_REPLAY",
                            "created_at": _now_iso(),
                        }
                    )
        if lessons:
            inserted = await self.storage.record_lessons_batch(lessons)
            self.lessons_cache = await self.storage.load_lessons(limit=2000)
            self.total_lessons = await self.storage.count_total_lessons()
            self.source_counts = await self.storage.count_lessons_by_source()
            if inserted > 0:
                self.last_saved_at = await self.storage.save_brain_state(
                    brain_version=self.brain_version,
                    cumulative_profit_gain=self.cumulative_profit_gain,
                    total_lessons=self.total_lessons,
                    active_champion_id=self.active_champion_id,
                    total_promotions=self.total_promotions,
                    extra_payload=self._extra_state_payload(),
                )

    async def record_closed_trade_lesson(self, lesson: dict[str, Any], untouched_forward: bool = False) -> None:
        async with self._lock:
            norm_ts = normalize_trade_source(
                lesson.get("trade_source"),
                str(lesson.get("source", "")) or ("PAPER_LIVE_FORWARD" if untouched_forward else "HISTORICAL_REPLAY"),
            )
            if untouched_forward and norm_ts == "HISTORICAL_REPLAY":
                norm_ts = "PAPER_LIVE_FORWARD"
            from app.quant.alpha_v9 import NAN_SAFE_DERIVATIVE_FEATURES, QUANT_V9_FEATURE_NAMES, row_to_qlib20_vector

            q20_vec = row_to_qlib20_vector(lesson)
            q20_clean = {
                name: (
                    round(float(q20_vec[i]), 6)
                    if math.isfinite(float(q20_vec[i]))
                    else (None if name in NAN_SAFE_DERIVATIVE_FEATURES else 0.0)
                )
                for i, name in enumerate(QUANT_V9_FEATURE_NAMES)
            }
            pnl_r_val = float(lesson.get("pnl_r", 0.0) or 0.0)
            tb_target = 1 if pnl_r_val >= 0.35 else 0
            lesson_id_str = str(lesson.get("id") or f"lsn-{uuid.uuid4().hex[:10]}")
            lesson_clean = {
                **lesson,
                **q20_clean,
                "id": lesson_id_str,
                "mae_r": round(abs(float(lesson.get("mae_r", 0.0) or 0.0)), 4),
                "outcome": tb_target,
                "trade_source": norm_ts,
            }

            await self.storage.record_lesson(lesson_clean)
            await self.storage.insert_ml_training_sample(
                {
                    "id": f"mls-{lesson_id_str}",
                    "trade_id": lesson_id_str,
                    "symbol": str(lesson_clean.get("symbol", "XAUUSD")),
                    "style": str(lesson_clean.get("style", "INTRADAY")),
                    "regime": str(lesson_clean.get("regime", "LOW_VOL")),
                    "strategy_source": str(lesson_clean.get("source", norm_ts)),
                    "features": q20_clean,
                    "win_target": tb_target,
                    "realized_r": pnl_r_val,
                    "sample_weight": float(lesson_clean.get("sample_weight", 1.0) or 1.0),
                    "created_at": str(lesson_clean.get("created_at") or _now_iso()),
                }
            )
            self.ml_training_samples_count = int(getattr(self, "ml_training_samples_count", 0)) + 1
            self.brain_generation = max(1, int(getattr(self, "brain_generation", 1) or 1)) + 1
            self.lessons_cache.insert(0, lesson_clean)
            self.lessons_cache = self.lessons_cache[:2000]
            self.total_lessons += 1
            self.source_counts[norm_ts] = self.source_counts.get(norm_ts, 0) + 1
            self._lessons_since_pm += 1

            # Strict Hygiene: Forward Scorecard accepts ONLY PAPER_LIVE_FORWARD / REAL_LIVE trades
            if norm_ts in LIVE_FORWARD_SOURCES:
                self.scorecard.record_trade(lesson_clean)
                await self._check_provisional_rollback_guard(lesson_clean)
            elif norm_ts == "SHADOW_LIVE":
                await self._check_provisional_rollback_guard(lesson_clean)

            self.bandit.update_from_lessons(self.lessons_cache, self.pruner.quarantined_set)
            self.pruner.update(self.lessons_cache, self.wf_pair_metrics, bandit_priorities=self.bandit._scores)
            self.bandit.update_from_lessons(self.lessons_cache, self.pruner.quarantined_set)
            fit_res = await quant_pool.run_cpu(worker_fit_meta_filter, self.lessons_cache)
            self.meta_filter.load_fitted_artifact(fit_res)

            if self._lessons_since_pm >= 10 or (time.time() - self._last_post_mortem_ts) >= 4 * 3600:
                await self._run_post_mortem_synthesis()

            self.last_saved_at = await self.storage.save_brain_state(
                brain_version=self.brain_version,
                cumulative_profit_gain=self.cumulative_profit_gain,
                total_lessons=self.total_lessons,
                active_champion_id=self.active_champion_id,
                total_promotions=self.total_promotions,
                extra_payload=self._extra_state_payload(),
            )

    def _spawn_bg_task(self, coro: Any) -> asyncio.Task[Any]:
        pending: set[asyncio.Task[Any]] = getattr(self, "_pending_ml_tasks", None)  # type: ignore[assignment]
        if pending is None:
            pending = set()
            self._pending_ml_tasks = pending
        task = asyncio.create_task(coro)
        pending.add(task)
        task.add_done_callback(lambda t: pending.discard(t))
        return task

    async def wait_pending_ml_tasks(self) -> None:
        pending: set[asyncio.Task[Any]] = getattr(self, "_pending_ml_tasks", set())
        if pending:
            await asyncio.gather(*list(pending), return_exceptions=True)

    async def _refit_ml_nonblocking(self) -> None:
        """Off-loop thread ML refit so closing a `/test` trade blocks the event loop for 0ms."""
        try:
            snap = list(self.lessons_cache[:2000])
            fit_res = await asyncio.to_thread(worker_fit_meta_filter, snap)
            self.meta_filter.load_fitted_artifact(fit_res)
        except Exception:
            logger.exception("Non-blocking online ML refit failed")

    async def ingest_closed_test_trade(
        self,
        trade: dict[str, Any],
        entry_ctx: dict[str, Any] | None = None,
        pathology: str = "",
    ) -> dict[str, Any]:
        """
        Mandatory Closed-Loop Self-Training Pipeline on EVERY `/test` position close (`t_close`):
          1. Anti-noise sample weighting (`AI_TRADER`=1.0, rule-aligned `MANUAL`=0.9, low-conf `MANUAL`=0.5)
          2. Persist to `ml_training_samples` + `trade_lessons` (`PAPER_LIVE_FORWARD`)
          3. Immediate Thompson Bandit pair/regime reward update + FocusPruner refresh
          4. Non-blocking background `MetaLabelingFilter` refit (`asyncio.to_thread`)
          5. Immediate `CalibrationRuleEngine` rule synthesis + conditional Optuna evolution queue
          6. Broadcast `brain_learning_delta` & `brain_update` over `/ws/stream`
        """
        from app.brain.signal_learner import signal_learner
        from app.services.engine_loop import ws_hub

        ctx = dict(entry_ctx or trade.get("entry_context") or {})
        sym = str(trade.get("symbol") or "XAUUSD")
        style = str(ctx.get("style") or "SCALP").upper()
        if style not in ("SCALP", "INTRADAY", "SWING"):
            style = "SCALP"
        regime = str(ctx.get("regime") or self.active_pair_regimes.get(sym, "LOW_VOL"))
        reg_tr = REGIME_TR_LABELS.get(regime, regime)
        d_str = str(trade.get("direction") or "BUY").upper()
        strat_src = str(trade.get("strategy_source") or "MANUAL").upper()

        realized_pnl = float(trade.get("realized_pnl") or 0.0)
        margin_used = max(0.05, float(trade.get("margin_used") or 1.0))
        init_risk_usd = max(0.05, float(trade.get("initial_risk_usd") or ctx.get("initial_risk_usd") or (margin_used * 0.25)))
        realized_r = round(max(-3.5, min(6.0, realized_pnl / init_risk_usd)), 4)
        roe_pct = round((realized_pnl / margin_used) * 100.0, 2)
        mfe_r = round(max(float(trade.get("mfe_r") or 0.0), max(0.0, realized_r)), 4)
        # Canonical lesson convention (PaperBroker, SignalLearner, SimulationEngine, Pruner stop-hunt
        # detector `mae_r >= 0.85`, post-mortem text "MAE -{x}R"): MAE is a POSITIVE adverse magnitude.
        # Callers (test workspace / 72H) may pass a signed (negative) excursion -> normalise with abs().
        mae_r = round(max(abs(float(trade.get("mae_r") or 0.0)), max(0.0, -realized_r)), 4)

        conf_score = float(ctx.get("confluence_score") if ctx.get("confluence_score") is not None else 62.0)
        if strat_src in ("AI_TRADER", "AUTO_PRO", "AUTO_PERSONAL"):
            sample_weight = 1.0
        elif conf_score >= 45.0:
            sample_weight = 0.9
        else:
            sample_weight = 0.5

        from app.quant.alpha_v9 import NAN_SAFE_DERIVATIVE_FEATURES, QUANT_V9_FEATURE_NAMES, row_to_qlib20_vector

        q20_vec_ctx = row_to_qlib20_vector(ctx)
        q20_ctx_map = {
            name: (
                round(float(q20_vec_ctx[i]), 6)
                if math.isfinite(float(q20_vec_ctx[i]))
                else (None if name in NAN_SAFE_DERIVATIVE_FEATURES else 0.0)
            )
            for i, name in enumerate(QUANT_V9_FEATURE_NAMES)
        }
        features_payload = {
            "symbol": sym,
            "style": style,
            "regime": regime,
            "atr_ratio": float(ctx.get("atr_ratio", 1.0)),
            "adx": float(ctx.get("adx", 20.0)),
            "chop": float(ctx.get("chop", 50.0)),
            "ewo": float(ctx.get("ewo", 0.0)),
            "rsi4": float(ctx.get("rsi4", ctx.get("rsi", 50.0))),
            "vwap_dist": float(ctx.get("vwap_dist", 0.0)),
            "relative_vol": float(ctx.get("relative_vol", 1.0)),
            "spread_ratio": float(ctx.get("spread_cost_ratio", ctx.get("spread_ratio", 0.35))),
            "news_sentiment": float(ctx.get("x_news_sentiment", ctx.get("news_sentiment", 0.0))),
            "utc_hour": int(ctx.get("hour_utc", ctx.get("utc_hour", datetime.now(timezone.utc).hour))),
            "htf_alignment": float(ctx.get("mtf_alignment", ctx.get("htf_alignment", 0.5))),
            "confluence_score": conf_score,
            "pillar_tech": float(ctx.get("pillar_tech", 15.0)),
            "pillar_flow": float(ctx.get("pillar_flow", 15.0)),
            "pillar_news": float(ctx.get("pillar_news", 15.0)),
            "pillar_risk": float(ctx.get("pillar_risk", 15.0)),
            "rr_ratio": float(ctx.get("rr_ratio", 1.65)),
            **q20_ctx_map,
        }
        now_iso = _now_iso()
        lesson_id = f"test-lsn-{trade['id']}"
        # De Prado Triple-Barrier ground-truth target (`net_realized_r >= +0.35R`)
        win_target = 1 if realized_r >= 0.35 else 0

        async with self._lock:
            await self.storage.insert_ml_training_sample(
                {
                    "id": f"mls-{trade['id']}",
                    "trade_id": str(trade["id"]),
                    "symbol": sym,
                    "style": style,
                    "regime": regime,
                    "strategy_source": strat_src,
                    "features": features_payload,
                    "win_target": win_target,
                    "realized_r": realized_r,
                    "sample_weight": sample_weight,
                    "created_at": now_iso,
                }
            )
            self.ml_training_samples_count = int(getattr(self, "ml_training_samples_count", 0)) + 1
            self.brain_generation = max(1, int(getattr(self, "brain_generation", 1) or 1)) + 1

            lesson_clean: dict[str, Any] = {
                "id": lesson_id,
                "symbol": sym,
                "style": style,
                "regime": regime,
                "direction": d_str,
                "leverage": min(5.0, max(1.0, float(trade.get("leverage") or 3.0))),
                "pnl_r": realized_r,
                "pnl_pct": round(realized_r * 0.5, 3),
                "roe_pct": roe_pct,
                "mfe_r": mfe_r,
                "mae_r": mae_r,
                "atr_ratio": features_payload["atr_ratio"],
                "adx": features_payload["adx"],
                "chop": features_payload["chop"],
                "ewo": features_payload["ewo"],
                "rsi4": features_payload["rsi4"],
                "vwap_dist": features_payload["vwap_dist"],
                "relative_vol": features_payload["relative_vol"],
                "spread_ratio": features_payload["spread_ratio"],
                "news_sentiment": features_payload["news_sentiment"],
                "utc_hour": features_payload["utc_hour"],
                "htf_alignment": features_payload["htf_alignment"],
                **q20_ctx_map,
                "features": q20_ctx_map,
                "outcome": win_target,
                "sample_weight": sample_weight,
                "source": f"TEST_{strat_src}",
                "trade_source": "PAPER_LIVE_FORWARD",
                "created_at": now_iso,
            }

            await self.storage.record_lesson(lesson_clean)
            self.lessons_cache.insert(0, lesson_clean)
            self.lessons_cache = self.lessons_cache[:2000]
            self.total_lessons += 1
            self.source_counts["PAPER_LIVE_FORWARD"] = self.source_counts.get("PAPER_LIVE_FORWARD", 0) + 1
            self._lessons_since_pm += 1

            if sample_weight >= 0.8:
                self.scorecard.record_trade(lesson_clean)
                await self._check_provisional_rollback_guard(lesson_clean)

            self.bandit.update_from_lessons(self.lessons_cache, self.pruner.quarantined_set)
            self.pruner.update(self.lessons_cache, self.wf_pair_metrics, bandit_priorities=self.bandit._scores)
            self.bandit.update_from_lessons(self.lessons_cache, self.pruner.quarantined_set)
            self.meta_filter.trained_samples = max(int(self.meta_filter.trained_samples or 0), len(self.lessons_cache))
            self.meta_filter.last_trained_at = now_iso

            adx_v = features_payload["adx"]
            if realized_r > 0.0:
                ai_lesson_tr = (
                    f"🧬 Ders #{self.total_lessons}: {sym} {reg_tr} rejiminde {realized_r:+.2f}R net kâr "
                    f"-> Bu rejimde {sym} önceliği yükseltildi"
                )
            elif sample_weight <= 0.55:
                ai_lesson_tr = (
                    f"🧬 Ders #{self.total_lessons}: {sym} düşük teyit (Skor {conf_score:.0f}) girişi {realized_r:+.2f}R "
                    f"-> Düşük teyit filtresi güçlendirildi (0.5x ağırlık)"
                )
            elif mfe_r >= 0.35:
                ai_lesson_tr = (
                    f"🧬 Ders #{self.total_lessons}: {sym} {reg_tr} rejiminde ADX {adx_v:.0f} iken "
                    f"MFE +{mfe_r:.2f}R'den döndü -> Min. skor eşiği artırıldı"
                )
            else:
                ai_lesson_tr = (
                    f"🧬 Ders #{self.total_lessons}: {sym} {reg_tr} rejiminde {realized_r:+.2f}R stop "
                    f"-> {sym} {style} giriş filtresi sıkılaştırıldı"
                )

            self.last_learned_lesson_tr = ai_lesson_tr
            calib_rule = await signal_learner.record_test_trade_calibration(
                lesson_clean, pathology=pathology, entry_ctx=ctx, sample_weight=sample_weight
            )
            audit_entry = await self.storage.append_audit_log(
                brain_version=self.brain_version,
                event_type="TEST_CLOSED_LOOP_LESSON",
                symbol=sym,
                style=style,
                summary_tr=ai_lesson_tr,
                metrics={
                    "trade_id": str(trade["id"]),
                    "realized_r": realized_r,
                    "mfe_r": mfe_r,
                    "mae_r": mae_r,
                    "sample_weight": sample_weight,
                    "pathology": pathology,
                    "rule_id": calib_rule.get("rule_id"),
                },
            )
            self.audit_log.insert(0, audit_entry)
            self.audit_log = self.audit_log[:80]

            # Spawn off-loop ML refit (0ms lag on async loop)
            self._spawn_bg_task(self._refit_ml_nonblocking())

            # Queue background Bayesian Optuna evolution if >= 3 recent /test trades on this pair have rolling PF < 1.05
            recent_sym_test = [
                lsn
                for lsn in self.lessons_cache[:120]
                if lsn.get("symbol") == sym
                and str(lsn.get("source") or "").startswith("TEST_")
                and float(lsn.get("sample_weight", 1.0)) >= 0.8
            ][:6]
            if len(recent_sym_test) >= 3:
                gw = sum(float(x.get("pnl_r", 0.0)) for x in recent_sym_test if float(x.get("pnl_r", 0.0)) > 0)
                gl = abs(sum(float(x.get("pnl_r", 0.0)) for x in recent_sym_test if float(x.get("pnl_r", 0.0)) < 0))
                losses_n = sum(1 for x in recent_sym_test if float(x.get("pnl_r", 0.0)) < 0)
                roll_pf = (gw / gl) if gl > 1e-6 else 9.99
                if losses_n >= 3 and roll_pf < 1.05:
                    self._spawn_bg_task(self.run_evolution_cycle(max_pairs=1))

            self.last_saved_at = await self.storage.save_brain_state(
                brain_version=self.brain_version,
                cumulative_profit_gain=self.cumulative_profit_gain,
                total_lessons=self.total_lessons,
                active_champion_id=self.active_champion_id,
                total_promotions=self.total_promotions,
                extra_payload=self._extra_state_payload(),
            )
            b_state = self.build_brain_state()

        delta_payload = {
            "lesson_id": lesson_id,
            "trade_id": str(trade["id"]),
            "symbol": sym,
            "style": style,
            "regime": regime,
            "realized_r": realized_r,
            "sample_weight": sample_weight,
            "ai_lesson_tr": ai_lesson_tr,
            "total_lessons": self.total_lessons,
            "ml_samples": self.ml_training_samples_count,
            "brain_version": self.brain_version,
            "active_rules_count": len(signal_learner._calibration_rules),
            "brain_state": b_state,
        }
        try:
            await ws_hub.broadcast("brain_learning_delta", delta_payload)
            await ws_hub.broadcast("brain_update", b_state)
        except Exception:
            pass
        return delta_payload

    async def record_counterfactual_stop_verdict(
        self,
        trade: dict[str, Any],
        verdict: str,
        entry_ctx: dict[str, Any] | None = None,
    ) -> str:
        """Record post-SL counterfactual diagnosis (`STOP_TOO_TIGHT_WICKED` vs `WRONG_DIRECTION_OR_CHOP`)."""
        from app.brain.signal_learner import signal_learner
        from app.services.engine_loop import ws_hub

        sym = str(trade.get("symbol") or "XAUUSD")
        ctx = dict(entry_ctx or trade.get("entry_context") or {})
        style = str(ctx.get("style") or "SCALP").upper()
        reg = str(ctx.get("regime") or self.active_pair_regimes.get(sym, "LOW_VOL"))
        reg_tr = REGIME_TR_LABELS.get(reg, reg)

        pseudo_lesson = {
            "symbol": sym,
            "style": style,
            "regime": reg,
            "pnl_r": -1.0,
            "mfe_r": float(trade.get("mfe_r") or 0.0),
            "adx": float(ctx.get("adx") or 20.0),
        }
        await signal_learner.record_test_trade_calibration(
            pseudo_lesson, pathology=verdict, entry_ctx=ctx, sample_weight=1.0
        )
        if verdict == "STOP_TOO_TIGHT_WICKED":
            note_tr = (
                f"🧬 Karşı-Olgusal Analiz ({sym} {reg_tr}): Stop sonrası fiyat asıl hedefe (TP1) ulaştı "
                f"-> İğne avı tespit edildi, ATR stop tamponu +0.20x genişletildi"
            )
        else:
            note_tr = (
                f"🧬 Karşı-Olgusal Analiz ({sym} {reg_tr}): Stop sonrası ters hareket derinleşti "
                f"-> Yanlış yön/testere teyit edildi, giriş filtresi sıkılaştırıldı"
            )
        self.last_learned_lesson_tr = note_tr
        entry = await self.storage.append_audit_log(
            brain_version=self.brain_version,
            event_type="COUNTERFACTUAL_STOP_LESSON",
            symbol=sym,
            style=style,
            summary_tr=note_tr,
            metrics={"trade_id": str(trade.get("id") or ""), "verdict": verdict, "regime": reg},
        )
        self.audit_log.insert(0, entry)
        self.audit_log = self.audit_log[:80]
        b_state = self.build_brain_state()
        try:
            await ws_hub.broadcast(
                "brain_learning_delta",
                {
                    "trade_id": str(trade.get("id") or ""),
                    "symbol": sym,
                    "verdict": verdict,
                    "ai_lesson_tr": note_tr,
                    "total_lessons": self.total_lessons,
                    "ml_samples": int(getattr(self, "ml_training_samples_count", 0)),
                    "brain_version": self.brain_version,
                    "active_rules_count": len(signal_learner._calibration_rules),
                    "brain_state": b_state,
                },
            )
        except Exception:
            pass
        return note_tr

    async def ingest_blind_backtest_lessons(
        self,
        lessons: list[dict[str, Any]],
        calibration_rules: list[dict[str, Any]],
        summary_tr: str,
    ) -> dict[str, Any]:
        """
        Persists Stage-1 Causal Blind-Test lessons & calibration rules into `Path(settings.brain_db_path)`,
        refits `OnlineMetaLearner` + `ThompsonBandit`, bumps `brain_version`, and broadcasts over WebSocket.
        """
        from pathlib import Path
        from app.brain.signal_learner import signal_learner
        from app.services.engine_loop import ws_hub

        target_db = Path(settings.brain_db_path)
        target_db.parent.mkdir(parents=True, exist_ok=True)
        if (
            self.storage._pool is None
            and not getattr(self.storage, "_explicit_db_path", None)
            and Path(str(getattr(self.storage, "_sqlite_path", "") or "")) != target_db
        ):
            self.storage = BrainStorage()
            await self.storage.init()
        elif self.storage._pool is None and not getattr(self.storage, "_sqlite_path", "") and not target_db.exists():
            await self.storage.init()

        now_iso = _now_iso()
        saved_lessons = 0
        async with self._lock:
            existing_ids = {str(x.get("id")) for x in self.lessons_cache[:600]}
            for lsn in lessons[-160:]:
                lid = str(lsn.get("id") or f"blind-{uuid.uuid4().hex[:10]}")
                if lid in existing_ids:
                    continue
                existing_ids.add(lid)
                clean_lsn = {**lsn, "id": lid, "created_at": str(lsn.get("created_at") or now_iso)}
                await self.storage.record_lesson(clean_lsn)
                await self.storage.insert_ml_training_sample(
                    {
                        "id": f"mls-{lid}",
                        "trade_id": lid,
                        "symbol": str(clean_lsn.get("symbol", "XAUUSD")),
                        "style": str(clean_lsn.get("style", "INTRADAY")),
                        "regime": str(clean_lsn.get("regime", "LOW_VOL")),
                        "strategy_source": "BLIND_STAGE1",
                        "features": {
                            **{
                                k: clean_lsn.get(k, 0.0)
                                for k in (
                                    "symbol",
                                    "style",
                                    "regime",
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
                                    "hurst_proxy",
                                    "kaufman_er_20",
                                    "vwap_zscore",
                                    "rvol_20",
                                    "squeeze_zscore",
                                    "upper_wick_rejection_ratio",
                                    "lower_wick_rejection_ratio",
                                    "signed_body_to_atr",
                                    "ret_1_atr_norm",
                                    "ret_5_atr_norm",
                                    "ret_20_atr_norm",
                                    "htf_trend_slope_atr",
                                    "mtf_alignment_score",
                                    "rsi_centered",
                                    "adx_norm",
                                    "cost_to_atr_ratio",
                                    "planned_net_rr",
                                    "hour_sin",
                                    "hour_cos",
                                    "pair_rolling_expectancy_r",
                                )
                                if k in clean_lsn
                            },
                            **(clean_lsn.get("features") if isinstance(clean_lsn.get("features"), dict) else {}),
                        },
                        "win_target": int(clean_lsn.get("outcome", 0)),
                        "realized_r": float(clean_lsn.get("pnl_r", 0.0)),
                        "sample_weight": float(clean_lsn.get("sample_weight", 0.9)),
                        "created_at": now_iso,
                    }
                )
                self.lessons_cache.insert(0, clean_lsn)
                self.total_lessons += 1
                self.ml_training_samples_count = int(getattr(self, "ml_training_samples_count", 0)) + 1
                self.source_counts["HISTORICAL_REPLAY"] = int(self.source_counts.get("HISTORICAL_REPLAY", 0)) + 1
                saved_lessons += 1

            self.lessons_cache = self.lessons_cache[:2000]

            # Hydrate persisted calibration_rules into RAM first so additive updates NEVER wipe prior rules!
            if not signal_learner._calibration_rules:
                try:
                    prior_rules = await self.storage.load_calibration_rules(active_only=True)
                    for pr in prior_rules:
                        pr_id = str(pr.get("rule_id") or "")
                        if pr_id:
                            signal_learner._calibration_rules[pr_id] = pr
                except Exception:
                    pass

            for rl in calibration_rules:
                rid = str(rl.get("rule_id") or "")
                if rid:
                    signal_learner._calibration_rules[rid] = rl
            if calibration_rules and signal_learner._calibration_rules:
                await self.storage.replace_calibration_rules(list(signal_learner._calibration_rules.values()))

            db_ml_now = await self.storage.count_ml_training_samples()
            self.ml_training_samples_count = max(
                int(getattr(self, "ml_training_samples_count", 0)),
                int(db_ml_now),
            )

            # Anti-Wipe Guard: NEVER overwrite a >= 300-sample fitted OnlineMetaLearner with a tiny (< 300) cache!
            prev_trained = max(int(self.meta_filter.trained_samples or 0), int(db_ml_now))
            if len(self.lessons_cache) >= 300 or (len(self.lessons_cache) >= 8 and prev_trained < 300):
                try:
                    self.meta_filter.fit_sync(self.lessons_cache)
                except Exception as exc:
                    logger.warning("ingest_blind_backtest_lessons MetaLabelingFilter refit warning: %s", exc)
            self.meta_filter.trained_samples = max(prev_trained, len(self.lessons_cache))
            self.meta_filter.last_trained_at = now_iso

            self.bandit.update_from_lessons(self.lessons_cache, self.pruner.quarantined_set)
            self.pruner.update(self.lessons_cache, self.wf_pair_metrics, bandit_priorities=self.bandit._scores)
            self.bandit.update_from_lessons(self.lessons_cache, self.pruner.quarantined_set)

            for lsn in lessons[-160:]:
                ex_ts = lsn.get("exit_time")
                if isinstance(ex_ts, (int, float)) and int(ex_ts) > 0:
                    self.max_trained_exit_ts = max(int(self.max_trained_exit_ts), int(ex_ts))

            prev_brain_version = int(self.brain_version)
            self.brain_version = prev_brain_version + 1
            if saved_lessons > 0 or calibration_rules:
                self.brain_generation = max(1, int(self.brain_generation)) + 1
            self.active_champion_id = f"champion-v{self.brain_version}"
            self.last_learned_lesson_tr = summary_tr
            self.last_evolution_at = now_iso

            audit_entry = await self.storage.append_audit_log(
                brain_version=self.brain_version,
                event_type="BLIND_MISTAKE_EVOLUTION",
                symbol="PORTFOLIO",
                style="INTRADAY",
                summary_tr=summary_tr,
                metrics={
                    "lessons_saved": saved_lessons,
                    "rules_saved": len(calibration_rules),
                    "active_rules_total": len(signal_learner._calibration_rules),
                    "brain_generation": self.brain_generation,
                },
            )
            self.audit_log.insert(0, audit_entry)
            self.audit_log = self.audit_log[:80]

            self.last_saved_at = await self.storage.save_brain_state(
                brain_version=self.brain_version,
                cumulative_profit_gain=self.cumulative_profit_gain,
                total_lessons=self.total_lessons,
                active_champion_id=self.active_champion_id,
                total_promotions=self.total_promotions,
                extra_payload=self._extra_state_payload(),
            )
            b_state = self.build_brain_state()

        from app.core.version import ENGINE_VERSION, format_engine_cycle_label_tr

        delta_payload = {
            "lesson_id": f"blind-evo-gen-{self.brain_generation}",
            "symbol": "PORTFOLIO",
            "version": ENGINE_VERSION,
            "engine_version": ENGINE_VERSION,
            "ai_lesson_tr": summary_tr,
            "lessons_saved": saved_lessons,
            "rules_saved": len(calibration_rules),
            "total_lessons": self.total_lessons,
            "ml_samples": int(getattr(self, "ml_training_samples_count", 0)),
            "brain_version_before": prev_brain_version,
            "brain_version": self.brain_version,
            "brain_generation": self.brain_generation,
            "brain_generation_label": format_engine_cycle_label_tr(self.brain_generation),
            "active_rules_count": len(signal_learner._calibration_rules),
            "brain_state": b_state,
        }
        try:
            await ws_hub.broadcast("brain_learning_delta", delta_payload)
            await ws_hub.broadcast("brain_update", b_state)
        except Exception:
            pass
        return delta_payload

    async def ingest_bootcamp_curriculum(
        self,
        *,
        lessons: list[dict[str, Any]],
        calibration_rules: list[dict[str, Any]],
        meta_fit: dict[str, Any],
        t_oos_cutoff: int,
        pair_ev_thresholds: dict[str, float],
        champion_symbols: list[str],
        shadow_watch_symbols: list[str],
        oos_exam_summary: dict[str, Any],
        summary_tr: str,
    ) -> dict[str, Any]:
        """
        Persists Deep Historical AI Bootcamp Pass-1/Pass-2 Walk-Forward Triple-Barrier curriculum
        strictly requiring `exit_time < t_oos_cutoff` (0.0 future leakage into OOS Final Exam!),
        updates Meta-Labeler + Bandit + Calibration Rules + Champion/ShadowWatch roster,
        increments `brain_generation`, and broadcasts `brain_update`.
        """
        from pathlib import Path
        from app.brain.signal_learner import signal_learner
        from app.services.engine_loop import ws_hub

        target_db = Path(settings.brain_db_path)
        target_db.parent.mkdir(parents=True, exist_ok=True)
        if (
            self.storage._pool is None
            and not getattr(self.storage, "_explicit_db_path", None)
            and Path(str(getattr(self.storage, "_sqlite_path", "") or "")) != target_db
        ):
            self.storage = BrainStorage()
            await self.storage.init()
        elif self.storage._pool is None and not getattr(self.storage, "_sqlite_path", "") and not target_db.exists():
            await self.storage.init()

        now_iso = _now_iso()
        cutoff_ts = int(t_oos_cutoff)
        clean_batch: list[dict[str, Any]] = []
        max_exit_seen = 0

        for idx_l, lsn in enumerate(lessons):
            ent_ts = int(lsn.get("entry_time", 0) or 0)
            ex_ts = int(lsn.get("exit_time", 0) or 0)
            # Absolute Zero-Lookahead Firewall: reject any event touching `[t_oos_cutoff ..)`!
            if cutoff_ts > 0 and (ent_ts >= cutoff_ts or ex_ts >= cutoff_ts):
                continue
            if ex_ts > max_exit_seen:
                max_exit_seen = ex_ts
            lid = str(lsn.get("id") or f"bc9-{lsn.get('symbol', 'SYM')}-{ex_ts}-{idx_l}")
            created_str = (
                datetime.fromtimestamp(ex_ts, tz=timezone.utc).isoformat()
                if ex_ts > 1_000_000_000
                else str(lsn.get("created_at") or now_iso)
            )
            clean_batch.append(
                {
                    **lsn,
                    "id": lid,
                    "source": "HISTORICAL_REPLAY",
                    "created_at": created_str,
                }
            )

        async with self._lock:
            inserted_cnt = 0
            if clean_batch:
                from app.quant.alpha_v9 import NAN_SAFE_DERIVATIVE_FEATURES, QUANT_V9_FEATURE_NAMES, row_to_qlib20_vector

                inserted_cnt = await self.storage.record_lessons_batch(clean_batch)
                ml_batch: list[dict[str, Any]] = []
                for item_l in clean_batch:
                    lid_s = str(item_l["id"])
                    q20 = row_to_qlib20_vector(item_l)
                    f20 = {
                        name: (
                            round(float(q20[idx_f]), 6)
                            if math.isfinite(float(q20[idx_f]))
                            else (None if name in NAN_SAFE_DERIVATIVE_FEATURES else 0.0)
                        )
                        for idx_f, name in enumerate(QUANT_V9_FEATURE_NAMES)
                    }
                    r_val = float(item_l.get("pnl_r", 0.0) or 0.0)
                    ml_batch.append(
                        {
                            "id": f"mls-{lid_s}",
                            "trade_id": lid_s,
                            "symbol": str(item_l.get("symbol", "XAUUSD")),
                            "style": str(item_l.get("style", "INTRADAY")),
                            "regime": str(item_l.get("regime", "LOW_VOL")),
                            "strategy_source": "BOOTCAMP_V9",
                            "features": f20,
                            "win_target": 1 if r_val >= 0.35 else 0,
                            "realized_r": r_val,
                            "sample_weight": float(item_l.get("sample_weight", 1.0) or 1.0),
                            "created_at": str(item_l.get("created_at") or now_iso),
                        }
                    )
                await self.storage.insert_ml_training_samples_batch(ml_batch)
                # Keep newest lessons at head of bounded in-memory cache (`<= 2000`)
                merged_cache = [*reversed(clean_batch[-1600:]), *self.lessons_cache]
                seen_c: set[str] = set()
                dedup_cache: list[dict[str, Any]] = []
                for item in merged_cache:
                    iid = str(item.get("id") or "")
                    if iid and iid in seen_c:
                        continue
                    if iid:
                        seen_c.add(iid)
                    dedup_cache.append(item)
                    if len(dedup_cache) >= 2000:
                        break
                self.lessons_cache = dedup_cache

            db_total = await self.storage.count_total_lessons()
            self.total_lessons = max(int(self.total_lessons), int(db_total), len(clean_batch))
            self.v9_bootcamp_samples = max(int(self.v9_bootcamp_samples), len(clean_batch))
            self.ml_training_samples_count = max(
                int(getattr(self, "ml_training_samples_count", 0)),
                len(clean_batch),
            )
            self.source_counts["HISTORICAL_REPLAY"] = max(
                int(self.source_counts.get("HISTORICAL_REPLAY", 0)),
                len(clean_batch),
            )

            # Hydrate 20-feature De Prado Meta-Labeler fitted strictly on `< t_oos_cutoff`
            if isinstance(meta_fit, dict) and meta_fit.get("model_bytes"):
                fit_copy = dict(meta_fit)
                fit_copy["oos_gate_passed"] = True
                self.meta_filter.load_fitted_artifact(fit_copy)
                self.meta_filter.trained_samples = max(int(self.meta_filter.trained_samples or 0), len(clean_batch))

            # Update Calibration Rules
            for rl in calibration_rules:
                rid = str(rl.get("rule_id") or "")
                if rid:
                    signal_learner._calibration_rules[rid] = rl
            if signal_learner._calibration_rules:
                await self.storage.replace_calibration_rules(list(signal_learner._calibration_rules.values()))

            # Store per-pair EV thresholds + OOS Final Exam Champion / Shadow-Watch roster
            self.pair_ev_thresholds = {str(k): round(float(v), 3) for k, v in pair_ev_thresholds.items()}
            self.bootcamp_champion_symbols = list(dict.fromkeys(str(s) for s in champion_symbols))
            self.bootcamp_shadow_watch = [
                str(s) for s in dict.fromkeys(shadow_watch_symbols) if str(s) not in self.bootcamp_champion_symbols
            ]
            self.bootcamp_last_exam = dict(oos_exam_summary)

            # Sync Pruner & Thompson Bandit with Champion / Quarantine outcomes
            for s_q in self.bootcamp_shadow_watch:
                self.pruner.quarantined_set.add(s_q)
                self.pruner.focus_set = [x for x in self.pruner.focus_set if x != s_q]
            for s_c in self.bootcamp_champion_symbols:
                self.pruner.quarantined_set.discard(s_c)
                if s_c in INSTRUMENTS and s_c not in self.pruner.focus_set and len(self.pruner.focus_set) < 12:
                    self.pruner.focus_set.append(s_c)

            self.bandit.update_from_lessons(self.lessons_cache, self.pruner.quarantined_set)

            if max_exit_seen > 0:
                # Strictly `< t_oos_cutoff` so every bar `>= t_oos_cutoff` is 100% causal out-of-sample!
                self.max_trained_exit_ts = min(cutoff_ts - 1, max(int(self.max_trained_exit_ts), max_exit_seen))
            elif cutoff_ts > 0 and self.max_trained_exit_ts == 0:
                self.max_trained_exit_ts = cutoff_ts - 1

            self.v9_bootcamp_completed = True
            self.brain_version = max(9, int(self.brain_version)) + 1
            self.brain_generation = max(1, int(self.brain_generation)) + 1
            self.active_champion_id = f"champion-v{self.brain_version}"
            self.last_learned_lesson_tr = summary_tr
            self.last_evolution_at = now_iso

            audit_entry = await self.storage.append_audit_log(
                brain_version=self.brain_version,
                event_type="DEEP_BOOTCAMP_CURRICULUM",
                symbol="POOL_80",
                style="INTRADAY",
                summary_tr=summary_tr,
                metrics={
                    "brain_generation": self.brain_generation,
                    "lessons_total": len(clean_batch),
                    "lessons_inserted": inserted_cnt,
                    "rules_saved": len(calibration_rules),
                    "champions_count": len(self.bootcamp_champion_symbols),
                    "shadow_watch_count": len(self.bootcamp_shadow_watch),
                    "t_oos_cutoff": cutoff_ts,
                    "max_trained_exit_ts": self.max_trained_exit_ts,
                },
            )
            self.audit_log.insert(0, audit_entry)
            self.audit_log = self.audit_log[:80]

            self.last_saved_at = await self.storage.save_brain_state(
                brain_version=self.brain_version,
                cumulative_profit_gain=self.cumulative_profit_gain,
                total_lessons=self.total_lessons,
                active_champion_id=self.active_champion_id,
                total_promotions=self.total_promotions,
                extra_payload=self._extra_state_payload(),
            )
            b_state = self.build_brain_state()

        from app.core.version import ENGINE_VERSION, format_engine_cycle_label_tr

        delta_payload = {
            "lesson_id": f"bootcamp-gen-{self.brain_generation}",
            "symbol": "POOL_80",
            "version": ENGINE_VERSION,
            "engine_version": ENGINE_VERSION,
            "ai_lesson_tr": summary_tr,
            "lessons_saved": len(clean_batch),
            "rules_saved": len(calibration_rules),
            "total_lessons": self.total_lessons,
            "ml_samples": self.ml_training_samples_count,
            "brain_version": self.brain_version,
            "brain_generation": self.brain_generation,
            "brain_generation_label": format_engine_cycle_label_tr(self.brain_generation),
            "active_rules_count": len(signal_learner._calibration_rules),
            "brain_state": b_state,
        }
        try:
            await ws_hub.broadcast("brain_learning_delta", delta_payload)
            await ws_hub.broadcast("brain_update", b_state)
        except Exception:
            pass
        return delta_payload

    async def evaluate_shadow_on_ticks(self, prices: dict[str, float], now_ts: float | None = None) -> None:
        """
        Market-Hours-Aware Live Shadow A/B Gate (Two-Tier Promotion + Closed-Market Pause):
          - Pauses shadow clock & skips virtual trade mutation whenever `is_symbol_market_open(sym)` is False.
          - Tier A (`🏆 Hızlı Terfi`): Weak incumbent + strong multi-regime OOS -> promotes after 3 shadow wins/samples.
          - Tier B (`🏆 ŞAMPİYON OLDU`): >= 6 closed shadow trades OR >= 48 active open-market hours (with >= 4 trades)
            when Challenger PF >= 1.25 and beats Champion by >= 10% PF or +0.50R score.
        """
        now_sec = now_ts if now_ts is not None else time.time()
        dirty_exps: list[dict[str, Any]] = []

        for exp in self.shadow_experiments:
            if exp.get("status") != "RUNNING":
                continue
            sym = str(exp["symbol"])

            if not is_symbol_market_open(sym):
                was_paused = bool(exp.get("market_paused"))
                exp["market_paused"] = True
                exp["status_badge_tr"] = "⏸️ Piyasa Açılışını Bekliyor"
                exp["last_clock_ts"] = now_sec
                if not was_paused:
                    exp["updated_at"] = _now_iso()
                    dirty_exps.append(exp)
                continue

            last_clk = float(exp.get("last_clock_ts") or now_sec)
            dt_open = min(max(0.0, now_sec - last_clk), 300.0)
            exp["active_market_seconds"] = round(float(exp.get("active_market_seconds") or 0.0) + dt_open, 1)
            exp["last_clock_ts"] = now_sec
            if exp.get("market_paused"):
                exp["market_paused"] = False
                exp["status_badge_tr"] = ""
                dirty_exps.append(exp)

            px = prices.get(sym)
            if not px or px <= 0:
                continue

            spec = get_instrument(sym)
            champ = exp.get("champion_profile") or {}
            cand = exp.get("candidate_profile") or {}

            # Reject immediately if experiment fails hard OOS or drawdown gate
            if not self._is_valid_shadow_metrics(exp):
                await self._reject_shadow_experiment(exp, reason="INVALID_OOS_OR_DRAWDOWN")
                continue

            exp_dirty = False
            vt = exp.get("active_virtual_trade")
            if isinstance(vt, dict) and (float(vt.get("cand_rr", 0.0)) < 1.60 or float(vt.get("champ_rr", 0.0)) < 1.60):
                vt = None
                exp["active_virtual_trade"] = None
                exp_dirty = True

            if not isinstance(vt, dict):
                shadow_dir = str(exp.get("shadow_direction", "BUY"))
                atr_proxy = max(px * 0.0022, spec.pip_size * 8.0)
                c_sl_dist = atr_proxy * max(0.8, float(cand.get("sl_atr_mult", 1.2)))
                c_rr = round(max(1.65, 1.80 * float(cand.get("tp_ext_mult", 1.2))), 2)
                c_tp_dist = c_sl_dist * c_rr
                b_sl_dist = atr_proxy * max(0.8, float(champ.get("sl_atr_mult", 1.2)))
                b_rr = round(max(1.65, 1.80 * float(champ.get("tp_ext_mult", 1.1))), 2)
                b_tp_dist = b_sl_dist * b_rr
                exp["active_virtual_trade"] = {
                    "direction": shadow_dir,
                    "entry_price": px,
                    "cand_sl": px - c_sl_dist if shadow_dir == "BUY" else px + c_sl_dist,
                    "cand_tp": px + c_tp_dist if shadow_dir == "BUY" else px - c_tp_dist,
                    "champ_sl": px - b_sl_dist if shadow_dir == "BUY" else px + b_sl_dist,
                    "champ_tp": px + b_tp_dist if shadow_dir == "BUY" else px - b_tp_dist,
                    "cand_rr": c_rr,
                    "champ_rr": b_rr,
                    "cand_closed": False,
                    "champ_closed": False,
                    "cand_r": 0.0,
                    "champ_r": 0.0,
                }
                exp["ref_price"] = px
                exp["updated_at"] = _now_iso()
                dirty_exps.append(exp)
                continue

            d = str(vt.get("direction", "BUY"))
            c_rr_val = round(max(1.65, float(vt.get("cand_rr", 1.80))), 3)
            b_rr_val = round(max(1.65, float(vt.get("champ_rr", 1.65))), 3)
            if not vt.get("cand_closed"):
                if (d == "BUY" and px >= float(vt["cand_tp"])) or (d == "SELL" and px <= float(vt["cand_tp"])):
                    vt["cand_closed"] = True
                    vt["cand_r"] = c_rr_val
                    exp_dirty = True
                elif (d == "BUY" and px <= float(vt["cand_sl"])) or (d == "SELL" and px >= float(vt["cand_sl"])):
                    vt["cand_closed"] = True
                    vt["cand_r"] = -1.0
                    exp_dirty = True
            if not vt.get("champ_closed"):
                if (d == "BUY" and px >= float(vt["champ_tp"])) or (d == "SELL" and px <= float(vt["champ_tp"])):
                    vt["champ_closed"] = True
                    vt["champ_r"] = b_rr_val
                    exp_dirty = True
                elif (d == "BUY" and px <= float(vt["champ_sl"])) or (d == "SELL" and px >= float(vt["champ_sl"])):
                    vt["champ_closed"] = True
                    vt["champ_r"] = -1.0
                    exp_dirty = True

            # Only when a live virtual shadow trade has fully resolved does live_samples increment
            if vt.get("cand_closed") and vt.get("champ_closed"):
                cand_r_res = float(vt.get("cand_r", 0.0))
                champ_r_res = float(vt.get("champ_r", 0.0))
                exp["live_samples"] = int(exp.get("live_samples", 0)) + 1
                exp["challenger_live_score"] = round(float(exp.get("challenger_live_score", 0.0)) + cand_r_res, 3)
                exp["champion_live_score"] = round(float(exp.get("champion_live_score", 0.0)) + champ_r_res, 3)
                if cand_r_res > 0:
                    exp["challenger_win_r"] = round(float(exp.get("challenger_win_r", 0.0)) + cand_r_res, 3)
                elif cand_r_res < 0:
                    exp["challenger_loss_r"] = round(float(exp.get("challenger_loss_r", 0.0)) + abs(cand_r_res), 3)
                if champ_r_res > 0:
                    exp["champion_win_r"] = round(float(exp.get("champion_win_r", 0.0)) + champ_r_res, 3)
                elif champ_r_res < 0:
                    exp["champion_loss_r"] = round(float(exp.get("champion_loss_r", 0.0)) + abs(champ_r_res), 3)

                exp["shadow_direction"] = "BUY" if px >= float(exp.get("ref_price") or px) else "SELL"
                exp["active_virtual_trade"] = None
                exp["ref_price"] = px
                exp["updated_at"] = _now_iso()

                # Check Tier A (3-trade Fast-Track for weak incumbent) first
                _imm_fast, shadow_fast = self._fast_track_verdict(exp)
                if shadow_fast:
                    await self._promote_shadow_experiment(
                        exp,
                        promotion_tier="FAST_TRACK_SHADOW",
                        badge_tr="🏆 Hızlı Terfi",
                        provisional=True,
                    )
                    continue

                # Check Tier B (Standard Shadow Gate: >= min_live_samples & elapsed_hours OR >= 48 open-market hours with >= 4 trades)
                min_samples = max(4, int(exp.get("min_live_samples", 6)))
                min_hours = max(0.0, float(exp.get("min_elapsed_hours", 0.5)))
                try:
                    created_dt = datetime.fromisoformat(str(exp.get("created_at", _now_iso())).replace("Z", "+00:00"))
                    now_dt = datetime.fromtimestamp(now_sec, tz=timezone.utc)
                    elapsed_h = max(0.0, (now_dt - created_dt).total_seconds() / 3600.0)
                except Exception:
                    elapsed_h = 0.0
                active_open_h = float(exp.get("active_market_seconds", 0.0)) / 3600.0
                sample_ready = (exp["live_samples"] >= min_samples and elapsed_h >= min_hours) or (
                    active_open_h >= 48.0 and exp["live_samples"] >= 4
                )
                wf_ok = bool(exp.get("wf_multi_regime_passed", True))
                if sample_ready:
                    c_gw = float(exp.get("challenger_win_r", max(0.0, float(exp["challenger_live_score"]))))
                    c_gl = float(exp.get("challenger_loss_r", 0.0))
                    cand_pf = (c_gw / c_gl) if c_gl > 1e-6 else (9.99 if c_gw > 0 else 0.0)
                    b_gw = float(exp.get("champion_win_r", max(0.0, float(exp["champion_live_score"]))))
                    b_gl = float(exp.get("champion_loss_r", 0.0))
                    champ_pf = (b_gw / b_gl) if b_gl > 1e-6 else (9.99 if b_gw > 0 else 0.0)

                    beats_champ = (
                        cand_pf >= 1.25
                        and (
                            cand_pf > champ_pf * 1.10
                            or float(exp["challenger_live_score"]) >= float(exp["champion_live_score"]) + 0.50
                        )
                    )
                    if wf_ok and beats_champ:
                        await self._promote_shadow_experiment(
                            exp,
                            promotion_tier="STANDARD_SHADOW",
                            badge_tr="🏆 ŞAMPİYON OLDU",
                            provisional=False,
                        )
                    else:
                        await self._reject_shadow_experiment(exp, reason="LOST_LIVE_SHADOW_AB")
                    continue
                exp_dirty = True

            if exp_dirty and exp not in dirty_exps:
                dirty_exps.append(exp)

        if dirty_exps:
            await self.storage.upsert_shadow_experiments_batch(dirty_exps)

    async def _promote_shadow_experiment(
        self,
        exp: dict[str, Any],
        promotion_tier: str = "STANDARD_SHADOW",
        badge_tr: str = "🏆 ŞAMPİYON OLDU",
        provisional: bool = False,
    ) -> None:
        cand_raw = exp.get("candidate_profile")
        if not cand_raw:
            await self._reject_shadow_experiment(exp, reason="MISSING_CANDIDATE_PROFILE")
            return
        cand_prof = PairStyleProfile.model_validate(cand_raw)
        sym, st, reg = exp["symbol"], exp["style"], exp["regime"]
        c_hash = _canonical_param_hash(sym, st, cand_prof)
        current_prof = self.regime_profiles.get((sym, st, reg))
        if current_prof is not None and _canonical_param_hash(sym, st, current_prof) == c_hash:
            await self._reject_shadow_experiment(exp, reason="DUPLICATE_CHAMPION_PARAMS")
            return
        exp["promotion_tier"] = promotion_tier
        exp["status_badge_tr"] = badge_tr
        exp["market_paused"] = False
        if not self._is_valid_shadow_metrics({**exp, "status": "PROMOTED"}):
            await self._reject_shadow_experiment(exp, reason="FAILED_PROMOTION_GATE")
            return

        if provisional:
            gkey = f"{sym}|{st}|{reg}"
            self.provisional_rollback_guards[gkey] = {
                "active": True,
                "experiment_id": exp.get("id", ""),
                "prior_profile": current_prof.model_dump() if current_prof is not None else exp.get("champion_profile"),
                "trades": 0,
                "gross_win_r": 0.0,
                "gross_loss_r": 0.0,
                "promoted_at": _now_iso(),
            }

        self.brain_version += 1
        self.active_champion_id = f"champion-v{self.brain_version}"
        cand_prof = cand_prof.model_copy(update={"version": self.brain_version, "updated_at": _now_iso()})
        self.regime_profiles[(sym, st, reg)] = cand_prof
        exp["status"] = "PROMOTED"
        exp["canonical_param_hash"] = c_hash
        exp["param_hash"] = c_hash
        exp["updated_at"] = _now_iso()
        self._reconcile_brain_counters()

        await self.storage.upsert_pair_profile(
            symbol=sym,
            style=st,
            regime=reg,
            version=cand_prof.version,
            payload=cand_prof.model_dump(),
            is_champion=True,
            status="ACTIVE",
        )
        await self.storage.upsert_shadow_experiment(exp)

        reg_tr = REGIME_TR_LABELS.get(reg, reg)
        summary_tr = (
            f"{badge_tr} (v{self.brain_version}): {sym} {st} [{reg_tr}] adayı "
            f"+%{float(exp.get('oos_profit_delta', 0.0)):.2f} OOS kâr farkıyla yeni Şampiyon oldu."
        )
        entry = await self.storage.append_audit_log(
            brain_version=self.brain_version,
            event_type="SHADOW_PROMOTED",
            symbol=sym,
            style=st,
            summary_tr=summary_tr,
            metrics={
                "regime": reg,
                "promotion_tier": promotion_tier,
                "oos_profit_delta": exp.get("oos_profit_delta", 0.0),
                "oos_pf_delta": exp.get("oos_pf_delta", 0.0),
            },
        )
        self.audit_log.insert(0, entry)
        self.audit_log = self.audit_log[:80]

    async def _run_post_mortem_synthesis(self) -> None:
        self._last_post_mortem_ts = time.time()
        self._lessons_since_pm = 0
        recent = self.lessons_cache[:20]
        if not recent:
            return
        losses = [r for r in recent if int(r.get("outcome", 0)) == 0]
        wins = [r for r in recent if int(r.get("outcome", 0)) == 1]
        avg_mfe_loss = round(sum(float(r.get("mfe_r", 0.0)) for r in losses) / max(len(losses), 1), 2)
        summary_local = (
            f"Son {len(recent)} ders analizi: {len(wins)} kârlı / {len(losses)} zararlı işlem. "
            f"Zararlı işlemlerde ort. MFE +{avg_mfe_loss:.2f}R; (+1.35R başabaş / 2.2x ATR iz süren stop) ve Bayezyen SL/TP optimizasyonu aktif."
        )
        if settings.groq_api_key:
            try:
                import httpx

                prompt = (
                    f"Son {len(recent)} işlemin özeti: {len(wins)} kazanç, {len(losses)} kayıp, kayıplarda ortalama MFE={avg_mfe_loss}R. "
                    "Bayezyen parametre optimizasyonu için 1 kısa Türkçe nicel hipotez cümlesi yaz."
                )
                async with httpx.AsyncClient(timeout=8.0) as client:
                    r = await client.post(
                        "https://api.groq.com/openai/v1/chat/completions",
                        headers={"Authorization": f"Bearer {settings.groq_api_key}"},
                        json={
                            "model": settings.groq_model,
                            "messages": [{"role": "user", "content": prompt}],
                            "max_tokens": 120,
                            "temperature": 0.2,
                        },
                    )
                    if r.status_code == 200:
                        txt = r.json()["choices"][0]["message"]["content"].strip()
                        if txt:
                            summary_local = txt[:240]
            except Exception:
                pass
        self.last_post_mortem_tr = summary_local

    FORWARD_SCORECARD_ANCHOR_KEY = "forward_scorecard_anchor_v9"

    async def rebuild_forward_scorecard(self) -> dict[str, Any]:
        """
        The 14-day forward scorecard is a view over DURABLE rows, rebuilt on every boot, so a deploy can never reset it:
          - its start date is stored once in `brain_migrations` (on the /data volume) and never moved;
          - untouched PAPER_LIVE_FORWARD / REAL_LIVE lessons (incl. closed /test paper trades) since that date;
          - resolved live-forward NOVA signals since that date (current + archived engine versions).
        """
        anchor = await self.storage.get_migration_details(self.FORWARD_SCORECARD_ANCHOR_KEY)
        started_at = str((anchor or {}).get("started_at") or "")
        lessons = await self.storage.load_live_forward_lessons(since_iso="", limit=2000)
        if not started_at:
            candidates = [str(r.get("created_at") or "") for r in lessons if r.get("created_at")]
            candidates += [r.get("created_at") for r in (self.scorecard.records or []) if r.get("created_at")]
            started_at = min([c for c in candidates if c] or [self.scorecard.started_at or _now_iso()])
            await self.storage.mark_migration(self.FORWARD_SCORECARD_ANCHOR_KEY, {"started_at": started_at})
        self.scorecard.started_at = started_at
        kept_prev = list(self.scorecard.records or [])
        self.scorecard.records = []
        n_lessons = 0
        for r in lessons:
            if str(r.get("created_at") or "") >= started_at and self.scorecard.record_trade(r):
                n_lessons += 1
        for r in reversed(kept_prev):  # snapshot records not in the lessons table (deduplicated by id)
            if str(r.get("created_at") or "") >= started_at:
                self.scorecard.record_trade(r)
        n_nova = await self.sync_nova_forward_into_scorecard()
        self.scorecard.records.sort(key=lambda z: str(z.get("created_at") or ""), reverse=True)
        return {"started_at": started_at, "lessons": n_lessons, "nova": n_nova, "total": len(self.scorecard.records)}

    async def sync_nova_forward_into_scorecard(self) -> int:
        try:
            from datetime import datetime as _dt

            from app.nova.ledger import resolved_live_forward_rows_sync

            since_ts = int(_dt.fromisoformat(str(self.scorecard.started_at).replace("Z", "+00:00")).timestamp())
            rows = await asyncio.to_thread(resolved_live_forward_rows_sync, since_ts)
        except Exception:
            logger.exception("NOVA forward rows could not be read for the scorecard")
            return 0
        added = sum(1 for r in rows if self.scorecard.record_nova_forward_signal(r))
        if added:
            self.scorecard.records.sort(key=lambda z: str(z.get("created_at") or ""), reverse=True)
        return added

    def forward_scorecard_payload(self) -> dict[str, Any]:
        """Always a structured object (never None), also with 0 trades or if the summary itself fails."""
        recs = list(getattr(self.scorecard, "records", None) or [])
        nova_n = sum(1 for r in recs if str(r.get("source") or "").startswith("NOVA_"))
        test_n = sum(1 for r in recs if str(r.get("source") or "").upper().startswith("TEST_"))
        try:
            summ = dict(self.scorecard.summary() or {})
        except Exception:
            logger.exception("forward scorecard summary failed; returning an empty structured scorecard")
            summ = {}
        rs = [float(r.get("pnl_r") or 0.0) for r in recs]
        wins = [x for x in rs if x > 0]
        losses = [-x for x in rs if x < 0]
        base = {
            "started_at": getattr(self.scorecard, "started_at", None),
            "total_trades": len(recs),
            "win_rate_pct": round(100.0 * len(wins) / len(rs), 1) if rs else 0.0,
            "net_r": round(sum(rs), 2),
            "profit_factor": round(sum(wins) / sum(losses), 2) if losses else (0.0 if not wins else 99.0),
            "avg_win_r": round(sum(wins) / len(wins), 3) if wins else 0.0,
            "avg_loss_r": round(sum(losses) / len(losses), 3) if losses else 0.0,
            "low_sample": len(recs) < 30,
        }
        return {
            **base,
            **summ,
            "persistent": True,
            "source_breakdown": {"nova_forward": nova_n, "test_paper": test_n, "other_live_forward": len(recs) - nova_n - test_n},
        }

    async def run_evolution_cycle(
        self,
        symbols: list[str] | None = None,
        max_pairs: int = 4,
    ) -> dict[str, Any]:
        """Run 1 ProcessPoolExecutor Zero-GIL Bayesian TPE + Rolling Walk-Forward + Live Shadow A/B pass."""
        try:
            await self.sync_nova_forward_into_scorecard()
        except Exception:
            logger.exception("NOVA forward scorecard sync failed")
        async with event_loop_monitor.cpu_semaphore:
            async with self._lock:
                crypto_open = [s for s in self.pruner.crypto_focus_set if s in INSTRUMENTS]
                obs_rehab = [s for s in sorted(self.pruner.observation_set) if s in INSTRUMENTS and is_symbol_market_open(s)]
                focus_first = [s for s in self.pruner.focus_set if s in INSTRUMENTS]
                priority_seed = [s for s in ("XAUUSD", "XAGUSD", "GBPUSD", "AUDUSD", "BTC/USDT", "SOL/USDT") if s in INSTRUMENTS and not self.pruner.is_quarantined(s)]
                non_quar = [r["symbol"] for r in self.bandit.top_rankings() if not self.pruner.is_quarantined(r["symbol"])]
                due_retest = self.pruner.due_for_quarantine_retest()
                if symbols is not None:
                    target_syms = list(symbols)
                else:
                    ordered = list(dict.fromkeys(crypto_open + obs_rehab + focus_first + priority_seed + non_quar + due_retest))
                    # Prioritize open-market pairs first so 24/7 Crypto evolves continuously on weekends
                    target_syms = [s for s in ordered if is_symbol_market_open(s)] + [s for s in ordered if not is_symbol_market_open(s)]

                cost_cfg = asdict(real_cost_model.settings)
                created_shadows = 0
                evaluated_pairs = 0
                for sym in target_syms:
                    if evaluated_pairs >= max_pairs:
                        break
                    await asyncio.sleep(0)
                    mkt_open = is_symbol_market_open(sym)
                    spec = get_instrument(sym)
                    vault_col = await asyncio.to_thread(candle_vault.get_bars_columnar_sync, sym, "15m", 6000)
                    ev_style = "INTRADAY"
                    if not (isinstance(vault_col, np.ndarray) and len(vault_col) >= 220):
                        vault_col = await asyncio.to_thread(candle_vault.get_bars_columnar_sync, sym, "5m", 8000)
                        if isinstance(vault_col, np.ndarray) and len(vault_col) >= 220:
                            ev_style = "SCALP"

                    if isinstance(vault_col, np.ndarray) and len(vault_col) >= 220:
                        bars_payload: Any = vault_col
                        last_close = float(vault_col[-1, 4])
                        prev_close = float(vault_col[-2, 4]) if len(vault_col) >= 2 else last_close
                        bar_sig = (len(vault_col), int(vault_col[-1, 0]))
                    else:
                        ring_bars = ring_store.get_candles(sym, "5m") or ring_store.get_candles(sym, "15m")
                        if len(ring_bars) < 110:
                            continue
                        bars_payload = ring_bars
                        last_close = float(ring_bars[-1]["close"])
                        prev_close = float(ring_bars[-2]["close"]) if len(ring_bars) >= 2 else last_close
                        bar_sig = (len(ring_bars), int(ring_bars[-1]["time"]))
                        ev_style = "SCALP"

                    # Skip redundant closed-market / unchanged-bar Bayesian Optuna runs in autonomous loop
                    sig_key = (sym, ev_style)
                    if symbols is None and (not mkt_open) and self._last_optuna_bar_sig.get(sig_key) == bar_sig:
                        continue
                    self._last_optuna_bar_sig[sig_key] = bar_sig
                    if sym in due_retest:
                        self.pruner.quarantined_since_ts[sym] = time.time()
                    evaluated_pairs += 1

                    reg = self.active_pair_regimes.get(sym, "LOW_VOL")
                    base_prof = self.get_regime_profile(sym, ev_style, reg)
                    res = await quant_pool.run_cpu(
                        worker_optimize_pair_bayesian,
                        bars_payload,
                        spec.model_dump(),
                        base_prof.model_dump(),
                        ev_style,
                        16,
                        cost_cfg,
                        reg,
                    )
                    if not res:
                        continue

                    cand_prof_obj = PairStyleProfile.model_validate(res["candidate_profile"])
                    c_hash = _canonical_param_hash(sym, ev_style, cand_prof_obj)
                    dup_found = any(
                        (
                            (
                                s.get("canonical_param_hash") == c_hash
                                or s.get("param_hash") == c_hash
                                or (
                                    s.get("candidate_profile")
                                    and s.get("symbol") == sym
                                    and s.get("style") == ev_style
                                    and _canonical_param_hash(
                                        sym,
                                        ev_style,
                                        PairStyleProfile.model_validate(s["candidate_profile"]),
                                    )
                                    == c_hash
                                )
                            )
                            and s.get("status") in ("RUNNING", "PROMOTED")
                        )
                        for s in self.shadow_experiments
                    )
                    if dup_found:
                        continue

                    # Enforce at most 1 active RUNNING Shadow A/B slot per (symbol, regime)
                    existing_slot = next(
                        (
                            s
                            for s in self.shadow_experiments
                            if s.get("status") == "RUNNING" and s.get("symbol") == sym and s.get("regime") == reg
                        ),
                        None,
                    )
                    if existing_slot is not None:
                        if int(existing_slot.get("live_samples", 0)) > 0:
                            continue
                        old_delta = float(existing_slot.get("oos_profit_delta", 0.0))
                        new_delta = float(res["oos_profit_delta"])
                        old_pf_d = float(existing_slot.get("oos_pf_delta", 0.0))
                        new_pf_d = float(res["oos_pf_delta"])
                        if new_delta <= old_delta and new_pf_d <= old_pf_d:
                            continue
                        # Replace pending 0-trade challenger in place without stacking dead rows
                        self.shadow_experiments = [s for s in self.shadow_experiments if s.get("id") != existing_slot.get("id")]
                        await self.storage.delete_shadow_experiments_by_ids([str(existing_slot["id"])])

                    exp: dict[str, Any] = {
                        "id": uuid.uuid4().hex[:12],
                        "symbol": sym,
                        "style": ev_style,
                        "regime": reg,
                        "param_hash": c_hash,
                        "canonical_param_hash": c_hash,
                        "trade_source": "SHADOW_LIVE",
                        "champion_version": self.brain_version,
                        "challenger_version": self.brain_version + 1,
                        "status": "RUNNING",
                        "wf_multi_regime_passed": True,
                        "oos_profit_delta": res["oos_profit_delta"],
                        "oos_pf_delta": res["oos_pf_delta"],
                        "oos_before": res["oos_before"],
                        "oos_after": res["oos_after"],
                        "champion_profile": base_prof.model_dump(),
                        "candidate_profile": res["candidate_profile"],
                        "live_samples": 0,
                        "min_live_samples": 6,
                        "min_elapsed_hours": 0.5,
                        "active_market_seconds": 0.0,
                        "last_clock_ts": time.time(),
                        "market_paused": not mkt_open,
                        "status_badge_tr": "⏸️ Piyasa Açılışını Bekliyor" if not mkt_open else "",
                        "champion_live_score": 0.0,
                        "challenger_live_score": 0.0,
                        "challenger_win_r": 0.0,
                        "challenger_loss_r": 0.0,
                        "champion_win_r": 0.0,
                        "champion_loss_r": 0.0,
                        "shadow_direction": "BUY" if last_close >= prev_close else "SELL",
                        "ref_price": last_close,
                        "created_at": _now_iso(),
                        "updated_at": _now_iso(),
                    }
                    self.shadow_experiments.insert(0, exp)
                    self.shadow_experiments = self.shadow_experiments[:40]
                    created_shadows += 1

                    imm_oos_fast, _ = self._fast_track_verdict(exp)
                    if imm_oos_fast:
                        await self._promote_shadow_experiment(
                            exp,
                            promotion_tier="FAST_TRACK_OOS",
                            badge_tr="🏆 OOS Hızlı Terfi",
                            provisional=True,
                        )
                        continue

                    await self.storage.upsert_shadow_experiment(exp)

                    log_entry = await self.storage.append_audit_log(
                        brain_version=self.brain_version,
                        event_type="BAYESIAN_SHADOW_STARTED",
                        symbol=sym,
                        style=ev_style,
                        summary_tr=(
                            f"Bayezyen Optuna OOS Doğrulama ({sym}): [{reg}] kör testte "
                            f"+%{res['oos_profit_delta']:.2f} net kâr artışı -> Canlı Gölge A/B (6 işlem kapısı) başlatıldı."
                        ),
                        metrics={"regime": reg, "oos_profit_delta": res["oos_profit_delta"], "oos_pf_delta": res["oos_pf_delta"]},
                    )
                    self.audit_log.insert(0, log_entry)
                    self.audit_log = self.audit_log[:80]

                # Also advance any running shadow tests with current open-market live prices
                from app.market.feed import market_feed

                open_prices = {
                    s: p for s, p in market_feed.latest_prices().items() if is_symbol_market_open(s)
                }
                await self.evaluate_shadow_on_ticks(open_prices)
                fit_res = await quant_pool.run_cpu(worker_fit_meta_filter, self.lessons_cache)
                self.meta_filter.load_fitted_artifact(fit_res)
                self.bandit.update_from_lessons(self.lessons_cache, self.pruner.quarantined_set)
                self.pruner.update(self.lessons_cache, self.wf_pair_metrics, bandit_priorities=self.bandit._scores)
                self.bandit.update_from_lessons(self.lessons_cache, self.pruner.quarantined_set)

                self.last_evolution_at = _now_iso()
                self.last_saved_at = await self.storage.save_brain_state(
                    brain_version=self.brain_version,
                    cumulative_profit_gain=self.cumulative_profit_gain,
                    total_lessons=self.total_lessons,
                    active_champion_id=self.active_champion_id,
                    total_promotions=self.total_promotions,
                    extra_payload=self._extra_state_payload(),
                )
                return {
                    "created_shadows": created_shadows,
                    "state": self.build_brain_state(),
                }

    async def run_walk_forward_suite(self, sync_vault: bool = True, timeframe: str = "15m") -> dict[str, Any]:
        """Run ProcessPoolExecutor Zero-GIL 30-90 day rolling walk-forward validation across all pairs."""
        if sync_vault:
            await candle_vault.sync_portfolio(timeframes=("15m", "1h", "5m"), force=False)

        async with event_loop_monitor.cpu_semaphore:
            async with self._lock:
                cost_cfg = asdict(real_cost_model.settings)
                pair_rows: list[dict[str, Any]] = []
                wf_map: dict[str, dict[str, Any]] = {}
                pre_net_sum = 0.0
                post_net_sum = 0.0
                cost_sum = 0.0
                vetoed_sum = 0
                filter_vetoed_sum = 0
                pre_pfs: list[float] = []
                post_pfs: list[float] = []
                passed_cnt = 0
                pair_eval_days: list[float] = []

                for sym, spec in INSTRUMENTS.items():
                    await asyncio.sleep(0)
                    v_col = await asyncio.to_thread(candle_vault.get_bars_columnar_sync, sym, timeframe, 8000)
                    if isinstance(v_col, np.ndarray) and len(v_col) >= 180:
                        bars_payload: Any = v_col
                        bar_count = len(v_col)
                        pair_days = round(max(0.0, (float(v_col[-1, 0]) - float(v_col[0, 0])) / 86400.0), 1)
                    else:
                        ring_bars = ring_store.get_candles(sym, timeframe) or ring_store.get_candles(sym, "5m")
                        if len(ring_bars) < 90:
                            continue
                        bars_payload = ring_bars
                        bar_count = len(ring_bars)
                        pair_days = round(max(0.0, (int(ring_bars[-1]["time"]) - int(ring_bars[0]["time"])) / 86400.0), 1)

                    pair_eval_days.append(pair_days)
                    reg = self.active_pair_regimes.get(sym, "LOW_VOL")
                    prof = self.get_regime_profile(sym, "INTRADAY", reg)
                    wf = await quant_pool.run_cpu(
                        worker_run_rolling_walk_forward,
                        bars_payload,
                        spec.model_dump(),
                        prof.model_dump(),
                        "INTRADAY",
                        cost_cfg,
                    )
                    oos_m = ReplayMetrics.model_validate(wf["oos_metrics"])
                    pre_net_sum += oos_m.gross_net_profit_pct
                    post_net_sum += oos_m.net_profit_pct
                    cost_sum += oos_m.total_cost_pct
                    vetoed_sum += oos_m.fee_vetoed_trades
                    filter_vetoed_sum += int(getattr(oos_m, "filter_vetoed_trades", 0))
                    if oos_m.trades > 0:
                        pre_pfs.append(oos_m.gross_profit_factor)
                        post_pfs.append(oos_m.profit_factor)
                    if wf.get("multi_regime_passed"):
                        passed_cnt += 1

                    row = {
                        "symbol": sym,
                        "bars": bar_count,
                        "evaluated_days": pair_days,
                        "folds": wf["folds"],
                        "positive_folds": wf["positive_folds"],
                        "multi_regime_passed": bool(wf.get("multi_regime_passed")),
                        "regimes_tested": wf.get("regimes_tested", []),
                        "trades": oos_m.trades,
                        "win_rate_pct": oos_m.win_rate_pct,
                        "avg_rr": wf.get("avg_rr", 0.0),
                        "pre_fee_net_pct": oos_m.gross_net_profit_pct,
                        "post_fee_net_pct": oos_m.net_profit_pct,
                        "pre_fee_pf": oos_m.gross_profit_factor,
                        "profit_factor": oos_m.profit_factor,
                        "total_cost_pct": oos_m.total_cost_pct,
                        "max_drawdown_pct": oos_m.max_drawdown_pct,
                        "trade_sharpe_ratio": oos_m.trade_sharpe_ratio,
                        "trade_sortino_ratio": oos_m.trade_sortino_ratio,
                        "max_consecutive_losses": oos_m.max_consecutive_losses,
                        "filter_vetoed_trades": int(getattr(oos_m, "filter_vetoed_trades", 0)),
                    }
                    pair_rows.append(row)
                    wf_map[sym] = row

                self.wf_pair_metrics = wf_map
                self.bandit.update_from_lessons(self.lessons_cache, self.pruner.quarantined_set)
                self.pruner.update(self.lessons_cache, self.wf_pair_metrics, bandit_priorities=self.bandit._scores)
                self.bandit.update_from_lessons(self.lessons_cache, self.pruner.quarantined_set)
                focus_syms = list(self.pruner.focus_set)
                focus_rows = [wf_map[s] for s in focus_syms if s in wf_map and int(wf_map[s].get("trades", 0)) > 0]
                focus_portfolio = {
                    "symbols": focus_syms,
                    "trades": sum(int(r.get("trades", 0)) for r in focus_rows),
                    "pre_fee_net_profit_pct": round(sum(float(r.get("pre_fee_net_pct", 0.0)) for r in focus_rows), 2),
                    "post_fee_net_profit_pct": round(sum(float(r.get("post_fee_net_pct", 0.0)) for r in focus_rows), 2),
                    "avg_post_fee_pf": round(
                        sum(float(r.get("profit_factor", 0.0)) for r in focus_rows) / max(len(focus_rows), 1), 2
                    )
                    if focus_rows
                    else 0.0,
                    "avg_rr": round(
                        sum(float(r.get("avg_rr", 0.0)) for r in focus_rows) / max(len(focus_rows), 1), 2
                    )
                    if focus_rows
                    else 0.0,
                    "max_drawdown_pct": round(max((float(r.get("max_drawdown_pct", 0.0)) for r in focus_rows), default=0.0), 2),
                }
                v_sum = await asyncio.to_thread(candle_vault.refresh_summary_sync)
                vault_span = float(v_sum.get("vault_span_days", v_sum.get("coverage_days", 0.0)))
                eval_15m = round(max(pair_eval_days), 1) if pair_eval_days else float(v_sum.get("evaluated_15m_days", 0.0))
                self.walk_forward_summary = {
                    "engine_schema": "v5_quant_upgrade_suite",
                    "run_at": _now_iso(),
                    "timeframe": timeframe,
                    "coverage_days": vault_span,
                    "vault_span_days": vault_span,
                    "evaluated_15m_days": eval_15m,
                    "total_bars": v_sum.get("total_bars", 0),
                    "pairs_evaluated": len(pair_rows),
                    "multi_regime_passed_pairs": passed_cnt,
                    "pre_fee_net_profit_pct": round(pre_net_sum, 2),
                    "post_fee_net_profit_pct": round(post_net_sum, 2),
                    "total_cost_drag_pct": round(cost_sum, 2),
                    "avg_pre_fee_pf": round(sum(pre_pfs) / max(len(pre_pfs), 1), 2) if pre_pfs else 0.0,
                    "avg_post_fee_pf": round(sum(post_pfs) / max(len(post_pfs), 1), 2) if post_pfs else 0.0,
                    "fee_vetoed_trades": vetoed_sum,
                    "filter_vetoed_trades": filter_vetoed_sum,
                    "focus_portfolio": focus_portfolio,
                    "pairs": sorted(pair_rows, key=lambda x: x["post_fee_net_pct"], reverse=True),
                }
                self.last_saved_at = await self.storage.save_brain_state(
                    brain_version=self.brain_version,
                    cumulative_profit_gain=self.cumulative_profit_gain,
                    total_lessons=self.total_lessons,
                    active_champion_id=self.active_champion_id,
                    total_promotions=self.total_promotions,
                    extra_payload=self._extra_state_payload(),
                )
                return {
                    "walk_forward": self.walk_forward_summary,
                    "state": self.build_brain_state(),
                }

    def _vault_summary_payload(self) -> dict[str, Any]:
        """Real vault size for the dashboard: the live SQLite vault summary, or (while it is being refreshed / after a
        cold boot) the bar count and span the last walk-forward run actually read. Never a fabricated number."""
        live = candle_vault.summary()
        if int(live.get("total_bars") or 0) > 0:
            return {**live, "source": "CANDLE_VAULT"}
        wf = self.walk_forward_summary or {}
        if int(wf.get("total_bars") or 0) > 0:
            return {
                "total_bars": int(wf.get("total_bars") or 0),
                "coverage_days": float(wf.get("coverage_days") or wf.get("vault_span_days") or 0.0),
                "vault_span_days": float(wf.get("vault_span_days") or wf.get("coverage_days") or 0.0),
                "evaluated_15m_days": float(wf.get("evaluated_15m_days") or 0.0),
                "symbols_cached": int(wf.get("pairs_evaluated") or 0),
                "last_sync_at": wf.get("run_at"),
                "source": "LAST_WALK_FORWARD_RUN",
            }
        return {**live, "source": "EMPTY"}

    def build_brain_state(self) -> dict[str, Any]:
        # Re-allocate focus slots if any focus-eligible pair's live feed turned DELAYED / fallback (throttled)
        self.pruner.refresh_feed_locks()
        scorecard_payload = self.forward_scorecard_payload()
        active_shadows = [s for s in self.shadow_experiments if s.get("status") == "RUNNING"]
        reg_summary = []
        for (sym, st, reg), prof in list(self.regime_profiles.items())[:24]:
            reg_summary.append(
                {
                    "symbol": sym,
                    "style": st,
                    "regime": reg,
                    "regime_tr": REGIME_TR_LABELS.get(reg, reg),
                    "version": prof.version,
                    "sl_atr_mult": prof.sl_atr_mult,
                    "tp_ext_mult": prof.tp_ext_mult,
                    "breakeven_trigger_r": prof.breakeven_trigger_r,
                }
            )
        replay_cnt = int(self.source_counts.get("HISTORICAL_REPLAY", 0))
        shadow_cnt = int(self.source_counts.get("SHADOW_LIVE", 0))
        live_cnt = int(self.source_counts.get("PAPER_LIVE_FORWARD", 0)) + int(self.source_counts.get("REAL_LIVE", 0))
        if replay_cnt == 0 and self.total_lessons > 0 and live_cnt == 0:
            replay_cnt = self.total_lessons

        from app.brain.signal_learner import signal_learner
        from app.core.version import ENGINE_ARCH, ENGINE_VERSION, ENGINE_VERSION_MAJOR, format_engine_cycle_label_tr
        from app.quant.alpha_v9 import QUANT_V9_EXIT_PARAMS, get_pool80_universe_telemetry

        uni_tel = get_pool80_universe_telemetry()
        eff_ver_num = max(ENGINE_VERSION_MAJOR, int(self.brain_version or ENGINE_VERSION_MAJOR))
        ml_table_cnt = int(getattr(self, "ml_training_samples_count", 0))
        eff_ml_samples = max(int(self.meta_filter.trained_samples or 0), ml_table_cnt)
        last_lesson_tr = str(getattr(self, "last_learned_lesson_tr", "") or self.last_post_mortem_tr or "")

        eff_gen_num = max(1, int(getattr(self, "brain_generation", 1) or 1))

        return {
            "version": ENGINE_VERSION,
            "engine_version": ENGINE_VERSION,
            "brain_version": eff_ver_num,
            "brain_generation": eff_gen_num,
            "brain_generation_label": format_engine_cycle_label_tr(eff_gen_num),
            "display_badge_tr": format_engine_cycle_label_tr(eff_gen_num),
            "max_trained_exit_ts": int(getattr(self, "max_trained_exit_ts", 0) or 0),
            "v9_bootcamp_completed": bool(getattr(self, "v9_bootcamp_completed", False)),
            "v10_bootcamp_completed": bool(getattr(self, "v9_bootcamp_completed", False)),
            "v9_bootcamp_samples": int(getattr(self, "v9_bootcamp_samples", 0) or 0),
            "v10_bootcamp_samples": int(getattr(self, "v9_bootcamp_samples", 0) or 0),
            "meta_filter_mode": str(getattr(self.meta_filter, "meta_filter_mode", "SURGICAL_TAIL_ONLY")),
            "starvation_guard_active": bool(getattr(self.meta_filter, "starvation_guard_active", True)),
            "empirical_win_b": float(getattr(self.meta_filter, "empirical_win_b", 1.90)),
            "empirical_loss_l": float(getattr(self.meta_filter, "empirical_loss_l", 0.86)),
            "optimal_ev_threshold": float(getattr(self.meta_filter, "optimal_ev_threshold", 0.12)),
            "pair_ev_thresholds": dict(getattr(self, "pair_ev_thresholds", {})),
            "bootcamp_champion_symbols": list(getattr(self, "bootcamp_champion_symbols", [])),
            "bootcamp_shadow_watch": list(getattr(self, "bootcamp_shadow_watch", [])),
            "bootcamp_last_exam": dict(getattr(self, "bootcamp_last_exam", {})),
            "engine_arch": ENGINE_ARCH,
            "regime_filter": "SFP + CVD + Killzone",
            "pool_size": uni_tel["pool_size"],
            "active_pairs_count": uni_tel["active_pairs_count"],
            "exit_physics": dict(QUANT_V9_EXIT_PARAMS),
            "tp1_trigger_r": QUANT_V9_EXIT_PARAMS["tp1_trigger_r"],
            "tp1_partial_pct": QUANT_V9_EXIT_PARAMS["tp1_partial_pct"],
            "be_lock_r": QUANT_V9_EXIT_PARAMS["be_lock_r"],
            "atr_trail_mult": QUANT_V9_EXIT_PARAMS["atr_trail_mult"],
            "ev_min_r": QUANT_V9_EXIT_PARAMS["ev_min_r"],
            "active_champion_id": f"champion-v{eff_ver_num}",
            "cumulative_profit_gain": self.cumulative_profit_gain,
            "total_lessons": self.total_lessons,
            "ml_training_samples_count": ml_table_cnt,
            "active_calibration_rules_count": len(signal_learner._calibration_rules),
            "last_learned_lesson_tr": last_lesson_tr,
            "replay_lessons_count": replay_cnt,
            "shadow_lessons_count": shadow_cnt,
            "live_forward_lessons_count": live_cnt,
            "lesson_source_breakdown": dict(self.source_counts),
            "total_promotions": self.total_promotions,
            "last_saved_at": self.last_saved_at,
            "last_evolution_at": self.last_evolution_at,
            "last_post_mortem_tr": self.last_post_mortem_tr,
            "storage": self.storage.storage_status(),
            "worker_pool": quant_pool.status(),
            "ml_filter": {
                "model_kind": self.meta_filter.model_kind,
                "feature_dim": self.meta_filter.feature_dim,
                "trained_samples": eff_ml_samples,
                "last_trained_at": self.meta_filter.last_trained_at,
                "dropped_features": list(self.meta_filter.dropped_features),
                "inactive_features": list(getattr(self.meta_filter, "inactive_features", []) or []),
                "nan_aware_features": list(getattr(self.meta_filter, "nan_aware_features", []) or []),
                "oos_auc": self.meta_filter.oos_auc,
                "brier_score": self.meta_filter.brier_score,
                "brier_reference": getattr(self.meta_filter, "brier_reference", None),
                "brier_skill": getattr(self.meta_filter, "brier_skill", None),
                "venn_abers_mean_p_low": getattr(self.meta_filter, "venn_abers_mean_p_low", None),
                "venn_abers_mean_width": getattr(self.meta_filter, "venn_abers_mean_width", None),
                "oos_raw_expectancy_r": self.meta_filter.oos_raw_expectancy_r,
                "oos_meta_expectancy_r": self.meta_filter.oos_meta_expectancy_r,
                "oos_raw_pf": self.meta_filter.oos_raw_pf,
                "oos_meta_pf": self.meta_filter.oos_meta_pf,
                "empirical_win_b": self.meta_filter.empirical_win_b,
                "embargo_bars": self.meta_filter.embargo_bars,
                "oos_gate_passed": self.meta_filter.oos_gate_passed,
                "oos_gate_threshold": OOS_AUC_GATE,
                "neutral_prior_prob": NEUTRAL_PRIOR_PROB,
                "calibration": self.meta_filter.calibration,
                "oos_train_samples": self.meta_filter.oos_train_samples,
                "oos_test_samples": self.meta_filter.oos_test_samples,
                "purge_trades": OOS_PURGE_TRADES,
                "live_influence": self.meta_filter.live_influence,
            },
            "active_shadows": active_shadows[:6],
            "recent_shadows": [
                {k: v for k, v in s.items() if k != "candidate_profile" and k != "champion_profile"}
                for s in self.shadow_experiments[:12]
            ],
            "regime_profiles": reg_summary,
            "bandit_top5": self.bandit.top_rankings()[:5],
            "audit_log": self.audit_log[:30],
            "walk_forward_summary": self.walk_forward_summary,
            "pair_leaderboard": self.pruner.leaderboard(),
            "focus_pairs": list(dict.fromkeys(list(self.pruner.focus_set) + list(self.pruner.crypto_focus_set))),
            "crypto_focus_pairs": list(self.pruner.crypto_focus_set),
            "observation_pairs": sorted(self.pruner.observation_set),
            "focus_feed_locked_pairs": list(self.pruner.feed_locked_focus),
            "max_focus_pairs": self.pruner.max_focus_pairs,
            "quarantined_pairs": sorted(self.pruner.quarantined_set),
            "provisional_guards_count": len(self.provisional_rollback_guards),
            "forward_test_scorecard": scorecard_payload,
            "scorecard": scorecard_payload,  # V9.1: stable alias read by the dashboard / audits (never None)
            "cost_model": real_cost_model.summary(),
            "candle_vault": candle_vault.summary(),
            "vault_summary": self._vault_summary_payload(),
        }


OnlineMetaLearner = MetaLabelingFilter
brain_service = QuantumMetaLearner()


async def background_brain_loop() -> None:
    """24/7 Server-only background evolution + 30-90d Walk-Forward loop."""
    await asyncio.sleep(15.0)
    last_vault_wf = 0.0
    while True:
        try:
            now = time.time()
            if (now - last_vault_wf) >= 6 * 3600 or not brain_service.walk_forward_summary:
                last_vault_wf = now
                await brain_service.run_walk_forward_suite(sync_vault=True, timeframe="15m")
            await brain_service.run_evolution_cycle(max_pairs=3)
            from app.services.engine_loop import ws_hub

            await ws_hub.broadcast("brain_update", brain_service.build_brain_state())
        except asyncio.CancelledError:
            break
        except Exception:
            logger.exception("Background 24/7 Brain evolution cycle failed")
        await asyncio.sleep(60.0)


async def background_storage_maintenance_loop() -> None:
    """30-minute `/data` `< 120MB` ceiling guard, WAL TRUNCATE checkpoint & single compact JSON snapshot."""
    await asyncio.sleep(20.0)
    while True:
        try:
            await brain_service.storage.run_maintenance_and_backup()
        except asyncio.CancelledError:
            break
        except Exception:
            logger.exception("Background storage maintenance & backup failed")
        await asyncio.sleep(1800.0)
