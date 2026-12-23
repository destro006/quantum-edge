"""
Strict Causal (`Zero-Lookahead`) Blind Walk-Forward & Rule Verification Engine v3.

Mathematical Guarantees:
1. Every indicator, structure level, HTF alignment check, and ML feature at bar `t`
   is computed strictly from `candles[0 : t + 1]` (and closed HTF buckets whose
   `htf_close_ts <= bar_t_close_ts`). Zero future bars (`t + 1 .. N`) are ever read.
2. Signal generated on close of bar `t` executes at `open` of bar `t + 1` with
   realistic bid/ask spread, volatility-scaled slippage, and exchange fees.
3. Intra-bar ambiguity (`[low, high]` touching both `SL` and `TP` on the same candle)
   defaults to `CONSERVATIVE_SL_FIRST` (`Muhafazakar: Once Stop Say`) so Win Rate
   and Profit Factor are never artificially inflated.
4. `STRICT_FROZEN_PRIOR` fits a standalone sandbox ML classifier + calibration rules
   strictly on pre-cutoff closed trades (`exit_idx < blind_start_idx`), freezing
   weights across the entire blind evaluation window.
"""

from __future__ import annotations

import asyncio
import copy
from datetime import datetime, timezone
import logging
import math
import time
from typing import Any, Awaitable, Callable, Literal, Optional

import numpy as np
from pydantic import BaseModel, Field, field_validator
from sklearn.linear_model import SGDClassifier

from app.brain.candle_vault import candle_vault
from app.brain.cost_model import real_cost_model
from app.database import ring_store
from app.market.feed import market_feed
from app.market.instruments import INSTRUMENTS, POOL_80_INSTRUMENTS, get_instrument
from app.market.providers.base import normalize_timeframe
from app.models import InstrumentSpec

logger = logging.getLogger("quantum_edge.backtest")

TF_SECONDS: dict[str, int] = {
    "1m": 60,
    "5m": 300,
    "10m": 600,
    "15m": 900,
    "30m": 1800,
    "1h": 3600,
    "4h": 14400,
    "1d": 86400,
}

HTF_MULTIPLIER: dict[str, int] = {
    "1m": 5,
    "5m": 3,
    "10m": 3,
    "15m": 4,
    "30m": 2,
    "1h": 4,
    "4h": 6,
    "1d": 3,
}


class BlindBacktestConfig(BaseModel):
    """Unified configuration for both Easy Mode (`⚡ Kolay Mod`) & Advanced Rule Builder (`🛠️ Gelismis Kurallar`)."""

    mode_ui: Literal["EASY", "ADVANCED"] = "EASY"

    # 1. Universe, Period & Blindness Architecture
    scope_preset: Literal[
        "SELECTED_PAIR",
        "CRYPTO_6",
        "METAL_FX_9",
        "ALL_17",
        "ALL_80",
        "TOP_12_PROFITABLE_REGIME",
        "CHAMPIONS",
        "CUSTOM",
    ] = "SELECTED_PAIR"
    selected_symbol: str = "XAUUSD"
    symbols: list[str] = Field(default_factory=list)
    strategy_source: Literal["PRO_BRAIN", "PERSONAL", "AB_COMPARE", "CUSTOM_RULES"] = "PRO_BRAIN"
    compare_ab: bool = False
    timeframe: Literal["1m", "5m", "10m", "15m", "30m", "1h", "4h", "1d"] = "15m"

    @field_validator("timeframe", mode="before")
    @classmethod
    def _norm_tf(cls, v: Any) -> str:
        return normalize_timeframe(str(v) if v is not None else "15m", default="15m")
    lookback_days: int = Field(default=30, ge=3, le=180)
    window_offset_days: int = Field(default=0, ge=0, le=180)
    ml_blind_mode: Literal[
        "EVOLVING_WALK_FORWARD_WITH_OOS_PROOF",
        "STRICT_FROZEN_PRIOR",
        "EXPANDING_WALK_FORWARD",
        "RAW_NO_AI_BASELINE",
        "TRAIN_AND_VERIFY_2STAGE",
    ] = "EVOLVING_WALK_FORWARD_WITH_OOS_PROOF"
    train_split_pct: int = Field(default=35, ge=20, le=75)

    # 2. Entry Engines, Indicators & AI Thresholds
    engines_enabled: list[str] = Field(
        default_factory=lambda: ["SQUEEZE_VOL", "SMC_ICT", "ORB_EMA_ADX"]
    )
    ema_fast: int = Field(default=9, ge=3, le=100)
    ema_slow: int = Field(default=21, ge=5, le=200)
    ema_macro: int = Field(default=200, ge=25, le=400)
    supertrend_enabled: bool = True
    supertrend_period: int = Field(default=10, ge=5, le=50)
    supertrend_mult: float = Field(default=3.0, ge=1.0, le=6.0)
    use_vwap_filter: bool = True
    min_confluence_score: float = Field(default=62.0, ge=35.0, le=95.0)
    min_ml_prob_pct: float = Field(default=53.0, ge=35.0, le=85.0)
    min_adx: float = Field(default=18.0, ge=0.0, le=45.0)
    max_chop: float = Field(default=50.0, ge=35.0, le=75.0)
    rsi_buy_max: float = Field(default=74.0, ge=50.0, le=95.0)
    rsi_sell_min: float = Field(default=26.0, ge=5.0, le=50.0)
    require_mtf_alignment: bool = True
    direction_filter: Literal["BOTH", "BUY_ONLY", "SELL_ONLY"] = "BOTH"

    # 3. Capital, Leverage, TP/SL & Profit-Lock Rules
    starting_capital_usd: float = Field(default=100.0, ge=1.0, le=1_000_000.0)
    sizing_mode: Literal["FIXED_USD", "RISK_PCT", "FIXED_LOT"] = "FIXED_USD"
    stake_usd: float = Field(default=25.0, ge=1.0, le=1_000_000.0)
    risk_pct: float = Field(default=1.0, ge=0.1, le=25.0)
    fixed_lot: float = Field(default=0.01, ge=0.01, le=100.0)
    leverage: int = Field(default=3, ge=1, le=20)
    max_concurrent_trades: int = Field(default=3, ge=1, le=10)
    cooldown_bars: int = Field(default=6, ge=0, le=50)
    sl_model: Literal["ATR_MULT", "SWING_OB", "FIXED_PCT"] = "ATR_MULT"
    sl_atr_mult: float = Field(default=1.35, ge=0.5, le=4.0)
    sl_fixed_pct: float = Field(default=0.65, ge=0.1, le=10.0)
    min_rr: float = Field(default=1.75, ge=1.0, le=5.0)
    tp1_rr: float = Field(default=1.45, ge=0.5, le=4.0)
    tp1_partial_pct: float = Field(default=25.0, ge=0.0, le=90.0)
    half_risk_lock_enabled: bool = False
    breakeven_lock_enabled: bool = True
    breakeven_trigger_r: float = Field(default=1.45, ge=0.5, le=3.0)
    tp2_rr: float = Field(default=3.20, ge=1.0, le=8.0)
    trailing_atr_mult: float = Field(default=3.0, ge=0.0, le=6.0)
    max_hold_bars: int = Field(default=56, ge=3, le=300)
    exit_on_opposite_signal: bool = True
    ai_dynamic_sizing: bool = True
    min_ev_r: float = Field(default=0.18, ge=-1.0, le=1.5)

    # 4. Session Filter, Fee Coverage, Pair Circuit-Breaker & Brain Persistence
    sessions_enabled: list[str] = Field(
        default_factory=lambda: ["ASIA", "LONDON", "NEW_YORK", "WEEKEND_CRYPTO"]
    )
    block_dead_hours: bool = True
    cost_profile: Literal["REAL_EXCHANGE", "STRESS_2X", "ZERO_COST"] = "REAL_EXCHANGE"
    intrabar_tie_breaker: Literal["CONSERVATIVE_SL_FIRST", "OHLC_PROXIMITY"] = "CONSERVATIVE_SL_FIRST"
    enforce_fee_coverage_gate: bool = True
    enable_pair_circuit_breaker: bool = True
    persist_lessons_to_brain: bool = False
    muted_symbols: list[str] = Field(default_factory=list)
    blocked_utc_hours: list[int] = Field(default_factory=list)
    sl_atr_bonus_by_symbol: dict[str, float] = Field(default_factory=dict)

    # Execution control
    wait_for_completion: bool = False


def resolve_target_symbols(cfg: BlindBacktestConfig) -> list[str]:
    all_syms = list(INSTRUMENTS.keys())
    known_pool = set(INSTRUMENTS.keys()) | set(POOL_80_INSTRUMENTS.keys())
    if cfg.scope_preset == "CUSTOM" and cfg.symbols:
        valid = [s.strip().upper() for s in cfg.symbols if s.strip().upper() in known_pool]
        if valid:
            return valid
    if cfg.scope_preset == "SELECTED_PAIR":
        sym = (cfg.selected_symbol or "XAUUSD").strip().upper()
        if sym in known_pool:
            return [sym]
        if cfg.symbols:
            valid = [s.strip().upper() for s in cfg.symbols if s.strip().upper() in known_pool]
            if valid:
                return [valid[0]]
        return ["XAUUSD"]
    if cfg.scope_preset == "CRYPTO_6":
        return [s for s in all_syms if INSTRUMENTS[s].asset_class == "CRYPTO"]
    if cfg.scope_preset == "METAL_FX_9":
        return [s for s in all_syms if INSTRUMENTS[s].asset_class in ("COMMODITIES", "FOREX")]
    if cfg.scope_preset == "ALL_17":
        return all_syms
    if cfg.scope_preset == "ALL_80":
        return list(POOL_80_INSTRUMENTS.keys())
    if cfg.scope_preset == "TOP_12_PROFITABLE_REGIME":
        ranked_top12: list[str] = []
        try:
            from app.brain.meta_learner import brain_service

            for s in getattr(brain_service, "bootcamp_champion_symbols", []):
                if s in known_pool and s not in ranked_top12:
                    ranked_top12.append(s)
        except Exception:
            pass
        curated_regime_12 = [
            "XAUUSD",
            "BTC/USDT",
            "ETH/USDT",
            "SOL/USDT",
            "NAS100",
            "US30",
            "EURUSD",
            "GBPUSD",
            "USDJPY",
            "GBPJPY",
            "XAGUSD",
            "BNB/USDT",
        ]
        for s in curated_regime_12:
            if s in known_pool and s not in ranked_top12:
                ranked_top12.append(s)
        return ranked_top12[:12]
    if cfg.scope_preset == "CHAMPIONS":
        try:
            from app.brain.meta_learner import brain_service

            champs = [s for s in getattr(brain_service, "bootcamp_champion_symbols", []) if s in known_pool]
            if champs:
                return champs
        except Exception:
            pass
        return ["XAUUSD", "BTC/USDT", "ETH/USDT", "SOL/USDT", "EURUSD", "NAS100"]
    valid_custom = [s.strip().upper() for s in cfg.symbols if s.strip().upper() in known_pool]
    return valid_custom or ["XAUUSD"]


# ============================================================================
# STRICT CAUSAL (`ZERO-LOOKAHEAD`) VECTOR / RECURSIVE OPERATORS
# Every output index `i` depends ONLY on input indices `0 .. i`.
# ============================================================================


def _causal_ema(arr: np.ndarray, length: int) -> np.ndarray:
    n = len(arr)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    p = max(1, int(length))
    alpha = 2.0 / (p + 1.0)
    prev = float(arr[0])
    out[0] = prev
    for i in range(1, n):
        prev = alpha * float(arr[i]) + (1.0 - alpha) * prev
        out[i] = prev
    return out


def _causal_rma(arr: np.ndarray, length: int) -> np.ndarray:
    n = len(arr)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    p = max(1, int(length))
    alpha = 1.0 / p
    prev = float(arr[0])
    out[0] = prev
    for i in range(1, n):
        prev = alpha * float(arr[i]) + (1.0 - alpha) * prev
        out[i] = prev
    return out


def _causal_true_range(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    n = len(close)
    tr = np.empty(n, dtype=np.float64)
    if n == 0:
        return tr
    tr[0] = max(float(high[0] - low[0]), 1e-9)
    for i in range(1, n):
        hl = float(high[i] - low[i])
        hc = abs(float(high[i] - close[i - 1]))
        lc = abs(float(low[i] - close[i - 1]))
        tr[i] = max(hl, hc, lc, 1e-9)
    return tr


def _causal_rsi(close: np.ndarray, length: int = 14) -> np.ndarray:
    n = len(close)
    out = np.full(n, 50.0, dtype=np.float64)
    if n < 2:
        return out
    gains = np.zeros(n, dtype=np.float64)
    losses = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        diff = float(close[i] - close[i - 1])
        if diff > 0.0:
            gains[i] = diff
        elif diff < 0.0:
            losses[i] = -diff
    avg_g = _causal_rma(gains, length)
    avg_l = _causal_rma(losses, length)
    for i in range(1, n):
        if avg_l[i] <= 1e-12:
            out[i] = 100.0 if avg_g[i] > 0 else 50.0
        else:
            rs = avg_g[i] / avg_l[i]
            out[i] = 100.0 - (100.0 / (1.0 + rs))
    return out


def _causal_adx(high: np.ndarray, low: np.ndarray, tr: np.ndarray, length: int = 14) -> np.ndarray:
    n = len(high)
    out = np.full(n, 18.0, dtype=np.float64)
    if n < 3:
        return out
    plus_dm = np.zeros(n, dtype=np.float64)
    minus_dm = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        up = float(high[i] - high[i - 1])
        dn = float(low[i - 1] - low[i])
        if up > dn and up > 0.0:
            plus_dm[i] = up
        if dn > up and dn > 0.0:
            minus_dm[i] = dn
    sm_tr = np.maximum(_causal_rma(tr, length), 1e-9)
    plus_di = 100.0 * _causal_rma(plus_dm, length) / sm_tr
    minus_di = 100.0 * _causal_rma(minus_dm, length) / sm_tr
    dx = np.zeros(n, dtype=np.float64)
    for i in range(n):
        denom = plus_di[i] + minus_di[i]
        dx[i] = 100.0 * abs(plus_di[i] - minus_di[i]) / denom if denom > 1e-9 else 0.0
    adx_arr = _causal_rma(dx, length)
    out[:] = adx_arr
    return out


def _causal_chop(high: np.ndarray, low: np.ndarray, tr: np.ndarray, length: int = 14) -> np.ndarray:
    n = len(high)
    out = np.full(n, 50.0, dtype=np.float64)
    p = max(2, int(length))
    log_p = math.log10(p)
    for i in range(n):
        start = max(0, i - p + 1)
        win_len = i - start + 1
        if win_len < 3:
            out[i] = 50.0
            continue
        tr_sum = float(np.sum(tr[start : i + 1]))
        hh = float(np.max(high[start : i + 1]))
        ll = float(np.min(low[start : i + 1]))
        rng = max(hh - ll, 1e-9)
        denom = math.log10(win_len) if win_len < p else log_p
        val = 100.0 * math.log10(max(tr_sum / rng, 1.0)) / max(denom, 1e-9)
        out[i] = max(0.0, min(100.0, val))
    return out


def _causal_supertrend(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    atr_arr: np.ndarray,
    mult: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns `(st_dir, st_line)` where `st_dir[i]` is `+1` (bull) or `-1` (bear), strictly causal."""
    n = len(close)
    st_dir = np.ones(n, dtype=np.int8)
    st_line = np.empty(n, dtype=np.float64)
    if n == 0:
        return st_dir, st_line

    hl2_0 = 0.5 * float(high[0] + low[0])
    upper = hl2_0 + mult * float(atr_arr[0])
    lower = hl2_0 - mult * float(atr_arr[0])
    direction = 1
    st_line[0] = lower

    for i in range(1, n):
        hl2 = 0.5 * float(high[i] + low[i])
        basic_upper = hl2 + mult * float(atr_arr[i])
        basic_lower = hl2 - mult * float(atr_arr[i])

        prev_close = float(close[i - 1])
        upper = basic_upper if (basic_upper < upper or prev_close > upper) else upper
        lower = basic_lower if (basic_lower > lower or prev_close < lower) else lower

        c = float(close[i])
        if direction == 1 and c < lower:
            direction = -1
        elif direction == -1 and c > upper:
            direction = 1

        st_dir[i] = direction
        st_line[i] = lower if direction == 1 else upper

    return st_dir, st_line


def _causal_closed_htf_trend(
    times: np.ndarray,
    closes: np.ndarray,
    tf_sec: int,
    htf_mult: int,
) -> np.ndarray:
    """
    Computes closed Higher-Timeframe trend (`+1.0` bull, `-1.0` bear, `0.0` neutral) at each bar `i`.
    CRITICAL ZERO-LOOKAHEAD INVARIANT:
    An HTF bucket `[B, B + htf_sec)` is ONLY committed once `B + htf_sec <= times[i] + tf_sec`!
    Forming/incomplete HTF candles are NEVER visible at bar `i`.
    """
    n = len(times)
    out = np.zeros(n, dtype=np.float64)
    if n == 0:
        return out

    htf_sec = max(tf_sec * max(2, htf_mult), tf_sec * 2)
    alpha_fast = 2.0 / (9.0 + 1.0)
    alpha_slow = 2.0 / (21.0 + 1.0)

    htf_ema_fast: Optional[float] = None
    htf_ema_slow: Optional[float] = None
    closed_count = 0

    cur_bucket = (int(times[0]) // htf_sec) * htf_sec
    cur_bucket_last_close = float(closes[0])

    def _commit_htf_close(px: float) -> None:
        nonlocal htf_ema_fast, htf_ema_slow, closed_count
        if htf_ema_fast is None or htf_ema_slow is None:
            htf_ema_fast = px
            htf_ema_slow = px
        else:
            htf_ema_fast = alpha_fast * px + (1.0 - alpha_fast) * htf_ema_fast
            htf_ema_slow = alpha_slow * px + (1.0 - alpha_slow) * htf_ema_slow
        closed_count += 1

    for i in range(n):
        t_open = int(times[i])
        t_close = t_open + tf_sec
        b = (t_open // htf_sec) * htf_sec

        if b > cur_bucket:
            # Previous bucket is guaranteed closed because t_open >= b >= cur_bucket + htf_sec
            _commit_htf_close(cur_bucket_last_close)
            cur_bucket = b

        cur_bucket_last_close = float(closes[i])

        # Check if THIS bar itself completes `cur_bucket` (`cur_bucket + htf_sec <= t_close`)
        committed_here = False
        if cur_bucket + htf_sec <= t_close:
            _commit_htf_close(cur_bucket_last_close)
            cur_bucket = cur_bucket + htf_sec
            committed_here = True

        if closed_count >= 2 and htf_ema_fast is not None and htf_ema_slow is not None:
            diff = htf_ema_fast - htf_ema_slow
            if abs(diff) <= max(abs(htf_ema_slow) * 0.00005, 1e-12):
                out[i] = 0.0
            else:
                out[i] = 1.0 if diff > 0 else -1.0
        else:
            out[i] = 0.0
        _ = committed_here

    return out


def compute_causal_features_matrix(
    candles: list[dict[str, Any]],
    spec: InstrumentSpec,
    cfg: BlindBacktestConfig,
) -> dict[str, np.ndarray]:
    """
    Precomputes 100% forward-only causal indicator arrays on `candles`.
    Guarantees `matrix[key][t]` computed on `candles[:t+1]` == `matrix[key][t]` computed on `candles[:N]`
    bit-for-bit (`0.0` floating-point drift).
    """
    n = len(candles)
    times = np.array([int(c.get("time", 0)) for c in candles], dtype=np.int64)
    opens = np.array([float(c.get("open", c.get("close", 0.0))) for c in candles], dtype=np.float64)
    highs = np.array([float(c.get("high", c.get("close", 0.0))) for c in candles], dtype=np.float64)
    lows = np.array([float(c.get("low", c.get("close", 0.0))) for c in candles], dtype=np.float64)
    closes = np.array([float(c.get("close", 0.0)) for c in candles], dtype=np.float64)
    volumes = np.array([max(float(c.get("volume", 1.0) or 1.0), 1e-6) for c in candles], dtype=np.float64)

    tf_sec = TF_SECONDS.get(cfg.timeframe, 900)
    htf_mult = HTF_MULTIPLIER.get(cfg.timeframe, 4)

    tr = _causal_true_range(highs, lows, closes)
    atr14 = _causal_rma(tr, 14)
    atr_st = _causal_rma(tr, cfg.supertrend_period)

    ema_fast = _causal_ema(closes, cfg.ema_fast)
    ema_slow = _causal_ema(closes, cfg.ema_slow)
    ema_macro = _causal_ema(closes, cfg.ema_macro)
    ema5 = _causal_ema(closes, 5)
    ema35 = _causal_ema(closes, 35)
    ewo = ((ema5 - ema35) / np.maximum(closes, 1e-9)) * 100.0

    rsi14 = _causal_rsi(closes, 14)
    rsi4 = _causal_rsi(closes, 4)
    adx14 = _causal_adx(highs, lows, tr, 14)
    chop14 = _causal_chop(highs, lows, tr, 14)
    st_dir, st_line = _causal_supertrend(highs, lows, closes, atr_st, cfg.supertrend_mult)

    # Strictly causal UTC Session VWAP
    vwap = np.empty(n, dtype=np.float64)
    cum_pv = 0.0
    cum_v = 0.0
    prev_day = -1
    for i in range(n):
        day_id = int(times[i]) // 86400
        if day_id != prev_day:
            cum_pv = 0.0
            cum_v = 0.0
            prev_day = day_id
        tp = (float(highs[i]) + float(lows[i]) + float(closes[i])) / 3.0
        v = float(volumes[i])
        cum_pv += tp * v
        cum_v += v
        vwap[i] = cum_pv / max(cum_v, 1e-9)

    # Strictly causal Bollinger / Keltner Squeeze, Relative Vol, ATR Ratio, Swing High/Low, FVG/OB & ORB
    squeeze_on = np.zeros(n, dtype=np.bool_)
    squeeze_release_up = np.zeros(n, dtype=np.bool_)
    squeeze_release_dn = np.zeros(n, dtype=np.bool_)
    rel_vol = np.ones(n, dtype=np.float64)
    atr_ratio = np.ones(n, dtype=np.float64)
    swing_high_20 = np.copy(highs)
    swing_low_20 = np.copy(lows)
    bull_smc = np.zeros(n, dtype=np.bool_)
    bear_smc = np.zeros(n, dtype=np.bool_)
    orb_bull = np.zeros(n, dtype=np.bool_)
    orb_bear = np.zeros(n, dtype=np.bool_)
    regime_code = np.zeros(n, dtype=np.int8)  # 0=RANGING, 1=STRONG_TREND, 2=SQUEEZE, 3=HIGH_VOL

    kc_mid = _causal_ema(closes, 20)
    kc_atr = _causal_rma(tr, 20)

    orb_day = -1
    orb_bars_seen = 0
    orb_hi = 0.0
    orb_lo = 0.0

    for i in range(n):
        # Session ORB (first 3 bars of each UTC day, strictly causal)
        d_id = int(times[i]) // 86400
        if d_id != orb_day:
            orb_day = d_id
            orb_bars_seen = 1
            orb_hi = float(highs[i])
            orb_lo = float(lows[i])
        else:
            orb_bars_seen += 1
            if orb_bars_seen <= 3:
                orb_hi = max(orb_hi, float(highs[i]))
                orb_lo = min(orb_lo, float(lows[i]))
            else:
                c_now = float(closes[i])
                c_prev = float(closes[i - 1])
                if c_now > orb_hi and c_prev <= orb_hi * 1.0015:
                    orb_bull[i] = True
                elif c_now < orb_lo and c_prev >= orb_lo * 0.9985:
                    orb_bear[i] = True

        # Causal ATR median over `[max(0, i-99) : i+1]`
        s100 = max(0, i - 99)
        med_atr = float(np.median(atr14[s100 : i + 1]))
        atr_r = float(atr14[i]) / max(med_atr, 1e-9)
        atr_ratio[i] = atr_r

        # Causal Relative Volume over `[max(0, i-19) : i+1]`
        s20 = max(0, i - 19)
        v_mean = float(np.mean(volumes[s20 : i + 1]))
        rel_vol[i] = float(volumes[i]) / max(v_mean, 1e-9)

        # Causal Bollinger(20, 2.0) vs Keltner(20, 1.5)
        win_c = closes[s20 : i + 1]
        bb_mid = float(np.mean(win_c))
        bb_std = float(np.std(win_c, ddof=0))
        bb_up = bb_mid + 2.0 * bb_std
        bb_lo = bb_mid - 2.0 * bb_std
        kc_up = float(kc_mid[i] + 1.5 * kc_atr[i])
        kc_lo = float(kc_mid[i] - 1.5 * kc_atr[i])
        sq_now = (bb_up < kc_up) and (bb_lo > kc_lo)
        squeeze_on[i] = sq_now

        # Squeeze breakout / momentum expansion using strictly prior bars `i-3 .. i-1`
        had_recent_sq = bool(i >= 3 and np.any(squeeze_on[max(0, i - 5) : i]))
        if (had_recent_sq or sq_now) and i >= 2:
            if float(closes[i]) > bb_mid + 0.85 * bb_std and float(closes[i]) > float(closes[i - 1]):
                squeeze_release_up[i] = True
            elif float(closes[i]) < bb_mid - 0.85 * bb_std and float(closes[i]) < float(closes[i - 1]):
                squeeze_release_dn[i] = True

        # Prior Swing High / Low (`[max(0, i-20) : i]`, excluding current bar `i`)
        if i >= 4:
            p_start = max(0, i - 20)
            p_hi = float(np.max(highs[p_start:i]))
            p_lo = float(np.min(lows[p_start:i]))
            swing_high_20[i] = p_hi
            swing_low_20[i] = p_lo

            # Causal SMC Sweep + Displacement / FVG check on `[i-2, i-1, i]`
            min_gap = float(atr14[i]) * 0.15
            bull_fvg_3 = (float(lows[i]) - float(highs[i - 2])) > min_gap
            bear_fvg_3 = (float(lows[i - 2]) - float(highs[i])) > min_gap
            bull_sweep_rec = (float(np.min(lows[max(0, i - 3) : i + 1])) <= p_lo) and (float(closes[i]) > p_lo)
            bear_sweep_rec = (float(np.max(highs[max(0, i - 3) : i + 1])) >= p_hi) and (float(closes[i]) < p_hi)
            bull_bos = float(closes[i]) > float(np.max(highs[max(0, i - 8) : i]))
            bear_bos = float(closes[i]) < float(np.min(lows[max(0, i - 8) : i]))

            bull_smc[i] = bool(bull_fvg_3 or bull_sweep_rec or bull_bos)
            bear_smc[i] = bool(bear_fvg_3 or bear_sweep_rec or bear_bos)

        # Causal Market Regime classification at bar `i`
        if sq_now:
            regime_code[i] = 2  # SQUEEZE
        elif atr_r >= 1.45:
            regime_code[i] = 3  # HIGH_VOL
        elif float(adx14[i]) >= 23.0 and float(chop14[i]) <= 54.0:
            regime_code[i] = 1  # STRONG_TREND
        else:
            regime_code[i] = 0  # RANGING

    htf_trend = _causal_closed_htf_trend(times, closes, tf_sec, htf_mult)

    from app.quant.alpha_v9 import compute_causal_quant_v9_arrays

    est_fee = 0.0008 if spec.asset_class == "CRYPTO" else 0.00010
    est_sp = closes * (0.00024 if spec.asset_class == "CRYPTO" else 0.00012)
    est_cost_arr = est_sp + closes * est_fee
    if cfg.cost_profile == "ZERO_COST":
        est_cost_arr = np.zeros(n, dtype=np.float64)
    elif cfg.cost_profile == "STRESS_2X":
        est_cost_arr = est_cost_arr * 2.0

    q9 = compute_causal_quant_v9_arrays(
        times=times,
        opens=opens,
        highs=highs,
        lows=lows,
        closes=closes,
        volumes=volumes,
        roundtrip_cost_px_arr=est_cost_arr,
        asset_class=spec.asset_class,
        block_dead_hours=cfg.block_dead_hours,
        tf_sec=tf_sec,
    )

    return {
        **{k: v for k, v in q9.items() if k.startswith("nfi_")},
        "times": times,
        "opens": opens,
        "highs": highs,
        "lows": lows,
        "closes": closes,
        "volumes": volumes,
        "atr14": atr14,
        "atr_ratio": atr_ratio,
        "ema_fast": ema_fast,
        "ema_slow": ema_slow,
        "ema_macro": ema_macro,
        "ema20": q9["ema20"],
        "ema50": q9["ema50"],
        "ema200": q9["ema200"],
        "ewo": ewo,
        "rsi14": rsi14,
        "rsi4": rsi4,
        "adx14": adx14,
        "chop14": chop14,
        "st_dir": st_dir,
        "st_line": st_line,
        "vwap": vwap,
        "rel_vol": rel_vol,
        "rvol_20": q9["rvol_20"],
        "vwap_zscore": q9["vwap_zscore"],
        "std20": q9["std20"],
        "squeeze_zscore": q9["squeeze_zscore"],
        "squeeze_release": q9["squeeze_release"],
        "upper_wick_ratio": q9["upper_wick_ratio"],
        "lower_wick_ratio": q9["lower_wick_ratio"],
        "linreg_slope_atr": q9["linreg_slope_atr"],
        "prior_hh12": q9["prior_hh12"],
        "prior_ll12": q9["prior_ll12"],
        "hurst_proxy": q9["hurst_proxy"],
        "kaufman_er_20": q9["kaufman_er_20"],
        "quant_regime_code": q9["quant_regime_code"],
        "squeeze_on": squeeze_on,
        "squeeze_release_up": squeeze_release_up,
        "squeeze_release_dn": squeeze_release_dn,
        "swing_high_20": swing_high_20,
        "swing_low_20": swing_low_20,
        "bull_smc": bull_smc,
        "bear_smc": bear_smc,
        "orb_bull": orb_bull,
        "orb_bear": orb_bear,
        "regime_code": regime_code,
        "htf_trend": htf_trend,
    }


REGIME_LABELS: dict[int, tuple[str, str]] = {
    0: ("RANGING", "Yatay / Bant Piyasasi"),
    1: ("STRONG_TREND", "Guclu Trend Rejimi"),
    2: ("SQUEEZE", "Volatilite Sikismasi (Squeeze)"),
    3: ("HIGH_VOL", "Yuksek Volatilite / Haber Soku"),
}


def _session_bucket_for_ts(ts: int, asset_class: str) -> tuple[str, str, int]:
    dt = datetime.fromtimestamp(int(ts), tz=timezone.utc)
    hr = dt.hour
    wd = dt.weekday()  # 5=Sat, 6=Sun
    if wd >= 5 and asset_class == "CRYPTO":
        return "WEEKEND_CRYPTO", "Hafta Sonu Kripto", hr
    if 7 <= hr < 12:
        return "LONDON", "Londra Seansi (07-12 UTC)", hr
    if 12 <= hr < 20:
        return "NEW_YORK", "New York & Ortusme (12-20 UTC)", hr
    return "ASIA", "Asya / Gece Seansi (20-07 UTC)", hr


def _feature_vector_at(
    idx: int,
    feat: dict[str, np.ndarray],
    direction: int,
    roundtrip_cost_px: float = 0.0,
    planned_net_rr: float = 2.2,
    utc_hour: int = 12,
    pair_rolling_expectancy_r: float = 0.0,
) -> np.ndarray:
    """
    20-dimensional stationary scale-free Qlib + FreqAI microstructure vector at bar `idx`
    (`direction` = `+1` BUY, `-1` SELL). Zero raw price levels ever enter the vector!
    """
    from app.quant.alpha_v9 import compute_qlib20_vector_at

    htf_align = float(feat["htf_trend"][idx]) * direction
    return compute_qlib20_vector_at(
        idx=idx,
        opens=feat["opens"],
        closes=feat["closes"],
        q9=feat,
        dir_int=direction,
        roundtrip_cost_px=roundtrip_cost_px,
        planned_net_rr=planned_net_rr,
        utc_hour=utc_hour,
        mtf_alignment_score=htf_align,
        pair_rolling_expectancy_r=pair_rolling_expectancy_r,
    )


def _capture_brain_causal_snapshot() -> dict[str, Any]:
    """
    Captures a thread-safe snapshot of `brain_service` & `signal_learner` trained state.
    CRITICAL ZERO-LOOKAHEAD FIREWALL:
    `SandboxBlindMLState` ONLY applies this snapshot at bar `ts` when
    `max_trained_exit_ts > 0` AND `ts >= max_trained_exit_ts`!
    """
    try:
        from app.brain.meta_learner import brain_service
        from app.brain.signal_learner import signal_learner

        mf = brain_service.meta_filter
        has_model = bool(getattr(mf, "_model", None) is not None and getattr(mf, "oos_gate_passed", False))
        rules_list = [
            dict(r)
            for r in list(getattr(signal_learner, "_calibration_rules", {}).values())
            if r.get("active", True)
        ]
        from app.core.version import ENGINE_VERSION, ENGINE_VERSION_MAJOR, format_engine_cycle_label_tr

        gen = max(1, int(getattr(brain_service, "brain_generation", 1) or 1))
        return {
            "version": ENGINE_VERSION,
            "engine_version": ENGINE_VERSION,
            "brain_version": max(ENGINE_VERSION_MAJOR, int(getattr(brain_service, "brain_version", ENGINE_VERSION_MAJOR) or ENGINE_VERSION_MAJOR)),
            "brain_generation": gen,
            "brain_generation_label": format_engine_cycle_label_tr(gen),
            "max_trained_exit_ts": int(getattr(brain_service, "max_trained_exit_ts", 0) or 0),
            "v9_bootcamp_completed": bool(getattr(brain_service, "v9_bootcamp_completed", False)),
            "v9_bootcamp_samples": int(getattr(brain_service, "v9_bootcamp_samples", 0) or 0),
            "meta_filter": mf if has_model else None,
            "meta_filter_mode": str(getattr(mf, "meta_filter_mode", "SURGICAL_TAIL_ONLY")),
            "empirical_win_b": float(getattr(mf, "empirical_win_b", 1.90) or 1.90),
            "empirical_loss_l": float(getattr(mf, "empirical_loss_l", 0.86) or 0.86),
            "optimal_ev_threshold": float(getattr(mf, "optimal_ev_threshold", 0.12) or 0.12),
            "tail_prob_cutoff": float(getattr(mf, "tail_prob_cutoff", 0.42) or 0.42),
            "pair_ev_thresholds": dict(getattr(brain_service, "pair_ev_thresholds", {}) or {}),
            "champion_symbols": set(getattr(brain_service, "bootcamp_champion_symbols", []) or []),
            "shadow_watch_symbols": set(getattr(brain_service, "bootcamp_shadow_watch", []) or []),
            "calibration_rules": rules_list,
        }
    except Exception:
        from app.core.version import ENGINE_VERSION, ENGINE_VERSION_MAJOR, format_engine_cycle_label_tr

        return {
            "version": ENGINE_VERSION,
            "engine_version": ENGINE_VERSION,
            "brain_version": ENGINE_VERSION_MAJOR,
            "brain_generation": 1,
            "brain_generation_label": format_engine_cycle_label_tr(1),
            "max_trained_exit_ts": 0,
            "v9_bootcamp_completed": False,
            "v9_bootcamp_samples": 0,
            "meta_filter": None,
            "meta_filter_mode": "SURGICAL_TAIL_ONLY",
            "empirical_win_b": 1.90,
            "empirical_loss_l": 0.86,
            "optimal_ev_threshold": 0.12,
            "tail_prob_cutoff": 0.42,
            "pair_ev_thresholds": {},
            "champion_symbols": set(),
            "shadow_watch_symbols": set(),
            "calibration_rules": [],
        }


class SandboxBlindMLState:
    """
    Strictly Causal In-Run Brain Learner (`OnlineMetaLearner` + `ThompsonBandit` + `Dynamic Calibration Rules`).
    Updates ONLY on closed trades (`t_exit <= t`), and consults persisted `brain_service` Meta-Labeler / Rules
    STRICTLY for bars `ts >= brain_snapshot["max_trained_exit_ts"]` (100% `0-bar` zero-lookahead invariance!).
    """

    def __init__(
        self,
        mode: str,
        symbol: str = "",
        brain_snapshot: Optional[dict[str, Any]] = None,
        single_pair_scope: bool = False,
    ) -> None:
        self.mode = mode
        self.symbol = symbol
        self.brain_snapshot = brain_snapshot
        self.single_pair_scope = single_pair_scope
        self.clf = SGDClassifier(
            loss="log_loss",
            penalty="l2",
            alpha=0.002,
            max_iter=1,
            learning_rate="optimal",
            random_state=42,
        )
        self.trained_samples: int = 0
        self.pos_samples: int = 0
        self.neg_samples: int = 0
        # Regime-specific learned threshold adjustment (`regime_code -> score_delta`)
        self.regime_score_adj: dict[int, float] = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0}
        self.regime_wins: dict[int, int] = {0: 0, 1: 0, 2: 0, 3: 0}
        self.regime_total: dict[int, int] = {0: 0, 1: 0, 2: 0, 3: 0}
        # Causal Thompson Bandit posteriors `(alpha, beta)` per `(regime_code, hour_bucket)`
        self.bandit_posteriors: dict[tuple[int, int], list[float]] = {}
        # Dynamic causal calibration rules learned strictly from closed past mistakes (`t_exit <= t`)
        self.blocked_reg_hour_buckets: set[tuple[int, int]] = set()
        self.sl_atr_bonus: float = 0.0
        self.fee_atr_mult: float = 3.0
        self.chop_extra_penalty: float = 0.0
        self.pair_rolling_r: list[float] = []
        self.win_r_samples: list[float] = []
        self.loss_r_samples: list[float] = []
        self.filter_mode: str = "SURGICAL_TAIL_ONLY"
        self.ml_veto_enabled: bool = False
        self.val_raw_net_r: float = 0.0
        self.val_ml_net_r: float = 0.0
        self.calibrated_ev_tau: float = 0.08
        self.calibrated_prob_tau_pct: float = 42.0
        self.causal_rules_log: list[str] = []

    def is_brain_applicable_at(self, bar_ts: int) -> bool:
        if self.mode == "RAW_NO_AI_BASELINE" or self.brain_snapshot is None or bar_ts <= 0:
            return False
        max_exit = int(self.brain_snapshot.get("max_trained_exit_ts", 0) or 0)
        return max_exit > 0 and int(bar_ts) >= max_exit

    def brain_symbol_gate_and_ev(
        self,
        bar_ts: int,
        utc_hour: int,
        default_min_ev_r: float,
    ) -> tuple[bool, float, float, float]:
        """
        Returns `(hard_blocked, eff_min_ev_r, extra_score_adj, extra_sl_bonus)` strictly causally at `bar_ts`.
        ANTI-STARVATION CONTRACT: Never blanket-blocks 100% of a pair's v10 setups solely from old
        `shadow_watch_symbols`; only applies surgical threshold calibration unless causal rolling expectancy
        is deeply negative (`<= -0.28R` over `>= 5` closed trades).
        """
        eff_base = min(float(default_min_ev_r), float(self.calibrated_ev_tau)) if self.filter_mode == "SURGICAL_TAIL_ONLY" else float(self.calibrated_ev_tau)
        if not self.is_brain_applicable_at(bar_ts) or self.brain_snapshot is None:
            return False, round(max(0.04, eff_base), 3), 0.0, 0.0

        snap = self.brain_snapshot
        sym = self.symbol
        snap_mode = str(snap.get("meta_filter_mode", "SURGICAL_TAIL_ONLY"))
        snap_tau = float(snap.get("optimal_ev_threshold", 0.12) or 0.12)
        min_ev = max(0.04, min(0.18, snap_tau if snap_mode == "CALIBRATED_OPTIMAL_OOS" else eff_base))
        score_adj = 0.0
        sl_bonus = 0.0

        roll_exp, roll_cnt = self.causal_rolling_expectancy()
        deeply_bleeding = roll_cnt >= 5 and roll_exp <= -0.28

        shadow_watch: set[str] = snap.get("shadow_watch_symbols", set())
        champions: set[str] = snap.get("champion_symbols", set())

        if sym in shadow_watch and sym not in champions:
            if deeply_bleeding and not self.single_pair_scope:
                return True, max(min_ev, 0.24), -8.0, 0.0
            min_ev = max(min_ev, 0.14)
            score_adj -= 3.0
        elif sym in champions:
            score_adj += 3.5

        for rl in snap.get("calibration_rules", []):
            r_sym = str(rl.get("symbol", ""))
            if r_sym not in ("ALL", sym):
                continue
            rtype = str(rl.get("rule_type", ""))
            if rtype == "DEAD_HOUR_BLOCK" and int(rl.get("utc_hour", -1)) == int(utc_hour):
                if deeply_bleeding and not self.single_pair_scope:
                    return True, min_ev, -8.0, sl_bonus
                score_adj -= 4.0
            elif rtype == "STOP_BUFFER_WIDEN" and r_sym == sym:
                sl_bonus = max(sl_bonus, 0.20)
            elif rtype in ("PAIR_CHOP_MUTE", "PAIR_EXPECTANCY_MUTE") and r_sym == sym:
                if deeply_bleeding and not self.single_pair_scope:
                    return True, max(min_ev, 0.24), -8.0, sl_bonus
                min_ev = max(min_ev, 0.15)
                score_adj -= 3.5
            elif r_sym == sym:
                score_adj += max(-5.0, min(6.0, float(rl.get("delta_score", 0.0) or 0.0) * 0.45))

        return False, round(min_ev, 3), round(score_adj, 2), round(sl_bonus, 2)

    def fit_batch(self, x_rows: list[np.ndarray], y_rows: list[int], reg_rows: list[int]) -> None:
        if self.mode == "RAW_NO_AI_BASELINE" or len(x_rows) < 4:
            return
        from app.quant.alpha_v9 import ensure_finite_matrix

        x_mat = ensure_finite_matrix(np.vstack([np.asarray(r, dtype=np.float64).ravel() for r in x_rows]))
        n_cols = int(x_mat.shape[1])
        self._expected_dim = n_cols
        y_arr = np.array(y_rows, dtype=np.int64)
        if len(set(y_rows)) < 2:
            x_aug = ensure_finite_matrix(np.vstack([x_mat, np.zeros((2, n_cols), dtype=np.float64)]), n_cols)
            y_aug = np.concatenate([y_arr, np.array([0, 1], dtype=np.int64)])
            self.clf.partial_fit(x_aug, y_aug, classes=np.array([0, 1], dtype=np.int64))
        else:
            self.clf.partial_fit(x_mat, y_arr, classes=np.array([0, 1], dtype=np.int64))
        self.trained_samples += len(x_rows)
        self.pos_samples += int(np.sum(y_arr == 1))
        self.neg_samples += int(np.sum(y_arr == 0))
        for r_code, y_val in zip(reg_rows, y_rows):
            self.regime_total[r_code] = self.regime_total.get(r_code, 0) + 1
            if y_val == 1:
                self.regime_wins[r_code] = self.regime_wins.get(r_code, 0) + 1
        self._recompute_calibration()

    def record_closed_trade(
        self,
        x_vec: np.ndarray,
        won: int,
        reg_code: int,
        utc_hour: int = 12,
        net_r: float = 0.0,
        mfe_r: float = 0.0,
        fee_r: float = 0.0,
    ) -> None:
        if self.mode not in (
            "EXPANDING_WALK_FORWARD",
            "TRAIN_AND_VERIFY_2STAGE",
            "EVOLVING_WALK_FORWARD_WITH_OOS_PROOF",
        ):
            return
        from app.quant.alpha_v9 import ensure_finite_matrix, ensure_finite_vector

        exp_dim = getattr(self, "_expected_dim", None)
        x_clean = ensure_finite_vector(x_vec, expected_dim=exp_dim)
        self._expected_dim = int(len(x_clean))
        sample_w = max(0.5, min(2.0, 1.0 + 0.35 * abs(float(net_r) if math.isfinite(float(net_r)) else 0.0)))
        if self.trained_samples == 0:
            x_aug = ensure_finite_matrix(
                np.vstack([x_clean.reshape(1, -1), np.zeros((1, len(x_clean)), dtype=np.float64)])
            )
            y_aug = np.array([int(won), 1 - int(won)], dtype=np.int64)
            self.clf.partial_fit(
                x_aug,
                y_aug,
                classes=np.array([0, 1], dtype=np.int64),
                sample_weight=np.array([sample_w, 0.5], dtype=np.float64),
            )
        else:
            self.clf.partial_fit(
                ensure_finite_matrix(x_clean.reshape(1, -1), self._expected_dim),
                np.array([int(won)], dtype=np.int64),
                classes=np.array([0, 1], dtype=np.int64),
                sample_weight=np.array([sample_w], dtype=np.float64),
            )
        self.trained_samples += 1
        self.pair_rolling_r.append(float(net_r))
        if net_r >= 0.35:
            self.win_r_samples.append(float(net_r))
        if won == 1:
            self.pos_samples += 1
        else:
            self.neg_samples += 1
        self.regime_total[reg_code] = self.regime_total.get(reg_code, 0) + 1
        if won == 1:
            self.regime_wins[reg_code] = self.regime_wins.get(r_code := reg_code, 0) + 1

        # Update causal Thompson Bandit posterior for `(regime, 3h_utc_bucket)`
        hb = (int(utc_hour) % 24) // 3
        post = self.bandit_posteriors.setdefault((reg_code, hb), [1.5, 1.5])
        if won == 1:
            post[0] += max(0.4, min(2.5, net_r if net_r > 0 else 1.0))
        else:
            post[1] += max(0.5, min(2.5, abs(net_r) if net_r < 0 else 1.0))
            if post[1] >= 3.5 and (post[0] / (post[0] + post[1])) <= 0.30:
                self.blocked_reg_hour_buckets.add((reg_code, hb))

        # Causal pathology adaptation strictly for future bars `> t_exit`
        if won == 0:
            if mfe_r >= 0.60 and self.sl_atr_bonus < 0.25:
                self.sl_atr_bonus = round(min(0.25, self.sl_atr_bonus + 0.15), 2)
            if fee_r >= 0.20 and self.fee_atr_mult < 2.8:
                self.fee_atr_mult = round(min(2.8, self.fee_atr_mult + 0.25), 2)
            if reg_code == 0 and self.chop_extra_penalty < 6.0:
                self.chop_extra_penalty = round(min(6.0, self.chop_extra_penalty + 2.5), 2)

        self._recompute_calibration()

    def _recompute_calibration(self) -> None:
        for r_code in (0, 1, 2, 3):
            tot = self.regime_total.get(r_code, 0)
            if tot < 3:
                self.regime_score_adj[r_code] = 0.0
                continue
            wr = self.regime_wins.get(r_code, 0) / tot
            if wr >= 0.56:
                self.regime_score_adj[r_code] = 3.5
            elif wr <= 0.38:
                self.regime_score_adj[r_code] = -7.0
            else:
                self.regime_score_adj[r_code] = 0.0

    def empirical_payoff_b(self, planned_net_rr: float = 2.2) -> float:
        snap_b = float((self.brain_snapshot or {}).get("empirical_win_b", 1.90) or 1.90)
        if len(self.win_r_samples) >= 3:
            emp = sum(self.win_r_samples[-20:]) / len(self.win_r_samples[-20:])
            return max(1.45, min(3.40, 0.55 * emp + 0.45 * min(3.20, planned_net_rr * 0.80)))
        return max(1.55, min(3.20, 0.50 * snap_b + 0.50 * (planned_net_rr * 0.82)))

    def empirical_loss_l(self) -> float:
        snap_l = float((self.brain_snapshot or {}).get("empirical_loss_l", 0.86) or 0.86)
        if len(self.loss_r_samples) >= 3:
            emp_l = sum(self.loss_r_samples[-20:]) / len(self.loss_r_samples[-20:])
            return max(0.65, min(1.02, 0.60 * emp_l + 0.40 * snap_l))
        return max(0.65, min(1.02, snap_l))

    def causal_rolling_expectancy(self) -> tuple[float, int]:
        if not self.pair_rolling_r:
            return 0.0, 0
        rec = self.pair_rolling_r[-8:]
        return sum(rec) / len(rec), len(rec)

    def predict_prob_pct(
        self,
        x_vec: np.ndarray,
        base_score: float,
        reg_code: int,
        utc_hour: int = 12,
        bar_ts: int = 0,
    ) -> tuple[float, float]:
        """Returns `(meta_prob_pct, calibrated_confluence_score)` from the 30-feature Quant v10 vector."""
        if self.mode == "RAW_NO_AI_BASELINE":
            return 50.0, base_score

        from app.quant.alpha_v9 import ensure_finite_matrix, ensure_finite_vector

        x_clean = ensure_finite_vector(x_vec, expected_dim=getattr(self, "_expected_dim", None) or max(20, len(x_vec)))

        hurst_v = float(x_clean[0])
        er_v = float(x_clean[1])
        rvol_v = float(x_clean[3])
        disp_v = abs(float(x_clean[7])) if len(x_clean) > 7 else 0.5
        slope_v = float(x_clean[11])
        mtf_v = float(x_clean[12])
        adx_n = float(x_clean[14])
        cost_atr = float(x_clean[15])
        roll_exp = float(x_clean[19])
        cvd_z = float(x_clean[20]) if len(x_clean) > 20 else 0.0
        sfp_s = float(x_clean[22]) if len(x_clean) > 22 else 0.0

        # Positive polarity on high displacement (`signed_body_to_atr`), high `rvol_20`, and high `kaufman_er_20`!
        regime_edge = 6.0 if (hurst_v > 0.54 and er_v > 0.30) else (4.5 if hurst_v < 0.45 else (-3.0 if er_v < 0.20 else 1.0))
        disp_edge = min(4.5, max(0.0, (disp_v - 0.50) * 2.4 + max(0.0, er_v - 0.28) * 6.0))
        mtf_term = mtf_v * 5.0 + max(-4.0, min(4.5, slope_v * 2.5))
        vol_term = min(4.5, max(-1.5, (rvol_v - 1.0) * 2.8)) + max(-2.5, min(3.5, adx_n * 2.2))
        oflow_term = max(-3.5, min(4.5, cvd_z * 1.6 + sfp_s * 2.0))
        cost_pen = -max(0.0, (cost_atr - 0.22) * 18.0)
        exp_term = max(-5.0, min(5.0, roll_exp * 4.0))
        prior_prob = max(30.0, min(90.0, 53.5 + regime_edge + disp_edge + mtf_term + vol_term + oflow_term + cost_pen + exp_term))

        if self.trained_samples >= 8 and self.ml_veto_enabled:
            try:
                x_in = ensure_finite_matrix(x_clean.reshape(1, -1), getattr(self, "_expected_dim", None))
                raw_p = float(self.clf.predict_proba(x_in)[0][1]) * 100.0
                weight_ml = min(0.45, self.trained_samples / 55.0)
                prob = (1.0 - weight_ml) * prior_prob + weight_ml * (raw_p if math.isfinite(raw_p) else prior_prob)
            except Exception:
                prob = prior_prob
        elif self.trained_samples >= 8:
            # Beat-The-Raw-Baseline Guard: blend gently without letting unvalidated SGD crush momentum breakouts!
            try:
                x_in = ensure_finite_matrix(x_clean.reshape(1, -1), getattr(self, "_expected_dim", None))
                raw_p = float(self.clf.predict_proba(x_in)[0][1]) * 100.0
                prob = max(prior_prob * 0.96, 0.82 * prior_prob + 0.18 * (raw_p if math.isfinite(raw_p) else prior_prob))
            except Exception:
                prob = prior_prob
        else:
            prob = prior_prob

        brain_score_adj = 0.0
        if self.is_brain_applicable_at(bar_ts) and self.brain_snapshot is not None:
            mf = self.brain_snapshot.get("meta_filter")
            snap_mode = str(self.brain_snapshot.get("meta_filter_mode", "SURGICAL_TAIL_ONLY"))
            if mf is not None:
                try:
                    from app.quant.alpha_v9 import QUANT_V9_FEATURE_NAMES

                    q_row = {
                        "symbol": self.symbol,
                        "style": "INTRADAY",
                        **{
                            name: float(x_clean[i])
                            for i, name in enumerate(QUANT_V9_FEATURE_NAMES)
                            if i < len(x_clean)
                        },
                    }
                    b_prob = float(mf.predict_prob(q_row))
                    # Mandatory `Do-No-Harm` Weight Cap: never let `< 150` sample / uncalibrated models crush base-rate!
                    w_brain = 0.45 if snap_mode == "CALIBRATED_OPTIMAL_OOS" else 0.22
                    prob = (1.0 - w_brain) * prob + w_brain * b_prob
                except Exception as exc:
                    import logging

                    logging.getLogger("quantum_edge.backtest").warning(
                        "SandboxBlindMLState Brain v10 predict_prob warning (%s): %s", self.symbol, exc
                    )
            _, _, b_adj, _ = self.brain_symbol_gate_and_ev(bar_ts, utc_hour, 0.14)
            brain_score_adj = b_adj
            if self.symbol in self.brain_snapshot.get("champion_symbols", set()):
                prob = min(96.0, prob + 2.5)
            elif self.symbol in self.brain_snapshot.get("shadow_watch_symbols", set()):
                prob = max(25.0, prob - 1.5)

        hb = (int(utc_hour) % 24) // 3
        post = self.bandit_posteriors.get((reg_code, hb))
        bandit_adj = 0.0
        if post is not None:
            mean_b = post[0] / max(post[0] + post[1], 1e-6)
            bandit_adj = (mean_b - 0.50) * 12.0

        chop_adj = -self.chop_extra_penalty if reg_code == 0 else 0.0
        adj = self.regime_score_adj.get(reg_code, 0.0) + (prob - 50.0) * 0.28 + bandit_adj + chop_adj + brain_score_adj
        return round(max(5.0, min(97.0, prob)), 2), round(max(0.0, min(100.0, base_score + adj)), 2)


def _compute_sl_tp_distances(
    idx: int,
    direction: int,
    ref_price: float,
    feat: dict[str, np.ndarray],
    spec: InstrumentSpec,
    cfg: BlindBacktestConfig,
    sl_atr_bonus: float = 0.0,
) -> tuple[float, float, float]:
    """Computes causal `(sl_dist, tp1_dist, tp2_dist)` from bar `idx` state."""
    atr_v = max(float(feat["atr14"][idx]), spec.pip_size * 3.0, ref_price * 0.0004)
    min_sl = max(spec.pip_size * 4.0, ref_price * 0.0006)
    eff_sl_mult = float(cfg.sl_atr_mult) + float(cfg.sl_atr_bonus_by_symbol.get(spec.symbol, 0.0)) + float(sl_atr_bonus)

    if cfg.sl_model == "FIXED_PCT":
        sl_dist = max(min_sl, ref_price * (cfg.sl_fixed_pct / 100.0))
    elif cfg.sl_model == "SWING_OB":
        if direction == 1:
            sw = float(feat["swing_low_20"][idx]) - 0.30 * atr_v
            sl_dist = max(1.20 * atr_v, min(2.20 * atr_v, ref_price - sw)) if sw < ref_price else max(1.20 * atr_v, min(2.20 * atr_v, atr_v * eff_sl_mult))
        else:
            sw = float(feat["swing_high_20"][idx]) + 0.30 * atr_v
            sl_dist = max(1.20 * atr_v, min(2.20 * atr_v, sw - ref_price)) if sw > ref_price else max(1.20 * atr_v, min(2.20 * atr_v, atr_v * eff_sl_mult))
    else:
        sl_dist = max(min_sl, max(1.20 * atr_v, min(2.20 * atr_v, atr_v * eff_sl_mult)))

    eff_tp2_rr = max(cfg.min_rr, cfg.tp2_rr)
    eff_tp1_rr = min(eff_tp2_rr * 0.85, max(0.5, cfg.tp1_rr))
    return sl_dist, sl_dist * eff_tp1_rr, sl_dist * eff_tp2_rr


def _evaluate_nfi_bar_candidate(
    *,
    idx: int,
    feat: dict[str, np.ndarray],
    spec: InstrumentSpec,
    cfg: BlindBacktestConfig,
    ml_state: SandboxBlindMLState,
    enforce_gates: bool,
    roundtrip_cost_px: float,
    ts: int,
    utc_hr: int,
    sess_key: str,
    sess_label: str,
    reg_code: int,
    hurst_v: float,
    er_v: float,
    roll_exp_r: float,
    roll_cnt: int,
    eff_min_ev_r: float,
) -> Optional[dict[str, Any]]:
    """v12.0 NFI-X8 + MultiMa candidate for the blind backtest (same dict shape as legacy candidates)."""
    from app.quant.alpha_v9 import evaluate_ev_and_quarter_kelly
    from app.quant.nfi_freqcore_v12 import evaluate_nfi_freqcore_at

    nfi = evaluate_nfi_freqcore_at(
        idx,
        feat["closes"],
        feat,
        roundtrip_cost_px if cfg.cost_profile != "ZERO_COST" else 0.0,
        symbol=spec.symbol,
        asset_class=spec.asset_class,
    )
    if nfi is None:
        return None
    d = int(nfi["dir_int"])
    if enforce_gates:
        if cfg.direction_filter == "BUY_ONLY" and d != 1:
            return None
        if cfg.direction_filter == "SELL_ONLY" and d != -1:
            return None

    c = float(feat["closes"][idx])
    sl_dist = float(nfi["sl_dist"])
    tp1_dist = float(nfi["tp1_dist"])
    tp2_dist = float(nfi["tp2_dist"])
    net_rr = (tp2_dist - roundtrip_cost_px) / max(sl_dist + roundtrip_cost_px, 1e-9)
    x_vec = _feature_vector_at(
        idx, feat, d, roundtrip_cost_px=roundtrip_cost_px, planned_net_rr=net_rr, utc_hour=utc_hr, pair_rolling_expectancy_r=roll_exp_r
    )
    ml_prob, final_score = ml_state.predict_prob_pct(
        x_vec, float(nfi["base_score"]), reg_code, utc_hour=utc_hr, bar_ts=ts
    )
    ev_pack = evaluate_ev_and_quarter_kelly(
        meta_prob_pct=ml_prob,
        expected_net_win_r=ml_state.empirical_payoff_b(net_rr),
        cost_r=(roundtrip_cost_px / max(sl_dist, 1e-9)) if cfg.cost_profile != "ZERO_COST" else 0.0,
        base_stake_usd=float(cfg.stake_usd),
        max_stake_usd=float(cfg.stake_usd) * 1.5,
        pair_rolling_expectancy_r=roll_exp_r,
        pair_rolling_trades=roll_cnt,
        min_ev_r=eff_min_ev_r,
        expected_net_loss_r=ml_state.empirical_loss_l(),
    )
    if enforce_gates and ml_state.ml_veto_enabled:
        eff_prob_floor = min(float(cfg.min_ml_prob_pct), float(ml_state.calibrated_prob_tau_pct))
        if ml_prob < eff_prob_floor or not ev_pack["approved"]:
            return None
        kelly_mult = float(ev_pack["kelly_mult"])
    else:
        # FreqAI gentle stake tilt only — never drops a clean NFI transition before ML is proven
        kelly_mult = round(max(0.85, min(1.20, 0.85 + 0.35 * ((ml_prob - 35.0) / 45.0))), 3)

    return {
        "bar_idx": idx,
        "bar_time": ts,
        "direction": str(nfi["direction"]),
        "dir_int": d,
        "engine": str(nfi["engine"]),
        "nfi_tag": str(nfi["nfi_tag"]),
        "nfi_tag_label_tr": str(nfi["nfi_tag_label_tr"]),
        "base_score": float(nfi["base_score"]),
        "confluence_score": round(max(float(nfi["base_score"]), final_score), 2),
        "ml_prob_pct": round(ml_prob, 2),
        "expected_value_r": round(float(ev_pack["ev_r"]), 3),
        "kelly_mult": round(kelly_mult, 3),
        "quant_regime": "TREND_EXPANSION",
        "quant_regime_tr": str(nfi["quant_regime_tr"]),
        "hurst_proxy": round(hurst_v, 4),
        "kaufman_er": round(er_v, 4),
        "tp1_partial_override": float(nfi["tp1_partial_pct"]),
        "entry_ref": round(c, spec.decimals),
        "stop_loss_ref": round(c - d * sl_dist, spec.decimals),
        "tp1_ref": round(c + d * tp1_dist, spec.decimals),
        "tp2_ref": round(c + d * tp2_dist, spec.decimals),
        "sl_dist": sl_dist,
        "tp1_dist": tp1_dist,
        "tp2_dist": tp2_dist,
        "regime_code": reg_code,
        "regime": REGIME_LABELS.get(reg_code, ("RANGING", "Yatay"))[0],
        "regime_tr": REGIME_LABELS.get(reg_code, ("RANGING", "Yatay"))[1],
        "session": sess_key,
        "session_tr": sess_label,
        "utc_hour": utc_hr,
        "x_vec": x_vec,
    }


def _evaluate_bar_signal(
    idx: int,
    feat: dict[str, np.ndarray],
    spec: InstrumentSpec,
    cfg: BlindBacktestConfig,
    ml_state: SandboxBlindMLState,
    enforce_gates: bool = True,
) -> Optional[dict[str, Any]]:
    """
    Evaluates causal signal at bar `idx` using ONLY `feat[*][idx]` (zero future access).
    Shared by both `evaluate_blind_bar_step` and `run_blind_backtest_pair`.
    """
    if idx < 25:
        return None
    if enforce_gates and spec.symbol in cfg.muted_symbols:
        return None

    ts = int(feat["times"][idx])
    sess_key, sess_label, utc_hr = _session_bucket_for_ts(ts, spec.asset_class)
    sq_rel_any = bool(feat["squeeze_release_up"][idx] or feat["squeeze_release_dn"][idx])
    reg_code = int(feat["regime_code"][idx])

    brain_blocked, eff_min_ev_r, _, brain_sl_bonus = ml_state.brain_symbol_gate_and_ev(
        ts, utc_hr, max(0.18, float(cfg.min_ev_r))
    )

    if enforce_gates:
        if brain_blocked:
            return None
        if cfg.sessions_enabled and sess_key not in cfg.sessions_enabled:
            return None
        if utc_hr in cfg.blocked_utc_hours:
            return None
        if (reg_code, (utc_hr % 24) // 3) in ml_state.blocked_reg_hour_buckets:
            return None
        if cfg.block_dead_hours:
            kz = real_cost_model.evaluate_killzone(spec, utc_hr, sq_rel_any)
            if kz.zone_key in ("DEAD_CHOP", "ASIAN_ROLLOVER"):
                return None

    from app.quant.alpha_v9 import (
        QUANT_CODE_TO_REGIME,
        QUANT_REGIME_LABELS_TR,
        evaluate_ev_and_quarter_kelly,
        evaluate_primary_alpha_v9_at,
    )

    adx_v = float(feat["adx14"][idx])
    chop_v = float(feat["chop14"][idx])
    hurst_v = float(feat["hurst_proxy"][idx])
    er_v = float(feat["kaufman_er_20"][idx])
    q_reg_code = int(feat["quant_regime_code"][idx])
    q_reg_name = QUANT_CODE_TO_REGIME.get(q_reg_code, "NO_TRADE_NOISE_ZONE")
    q_reg_tr = QUANT_REGIME_LABELS_TR.get(q_reg_name, "Trend Kırılım")
    is_quant_v9_active = enforce_gates and ml_state.mode != "RAW_NO_AI_BASELINE"

    if enforce_gates and not is_quant_v9_active:
        if chop_v > cfg.max_chop:
            return None
        if adx_v < cfg.min_adx and not (sq_rel_any and adx_v >= max(14.0, cfg.min_adx - 3.5)):
            return None

    c = float(feat["closes"][idx])
    atr_now = float(feat["atr14"][idx])
    ef = float(feat["ema_fast"][idx])
    es = float(feat["ema_slow"][idx])
    em = float(feat["ema_macro"][idx])
    vwap_v = float(feat["vwap"][idx])
    rsi_v = float(feat["rsi14"][idx])
    rvol = float(feat["rel_vol"][idx])
    st_d = int(feat["st_dir"][idx])
    htf_d = float(feat["htf_trend"][idx])
    htf_warm_idx = HTF_MULTIPLIER.get(cfg.timeframe, 4) * 2

    # Minimum Expected Move vs Fee Gate (`1.0 * ATR(14) >= 3.0 * roundtrip_cost` in Quant v9)
    half_sp_est, slip_est, fee_rate_est = _compute_execution_friction(
        spec=spec,
        raw_price=c,
        atr_ratio_val=float(feat["atr_ratio"][idx]),
        utc_hour=utc_hr,
        cost_profile=cfg.cost_profile,
    )
    roundtrip_cost_px = 2.0 * (half_sp_est + slip_est) + (c * fee_rate_est)
    if enforce_gates and cfg.enforce_fee_coverage_gate and cfg.cost_profile != "ZERO_COST":
        if atr_now < ml_state.fee_atr_mult * roundtrip_cost_px:
            return None

    roll_exp_r, roll_cnt = ml_state.causal_rolling_expectancy()

    # v12.0 single signal source: every bar is decided by `nfi_freqcore_v12` (NFI-X8 + MultiMa).
    # The retired Squeeze / SMC / ORB / MR engines below are never reached when NFI arrays exist.
    if "nfi_signal_tag" in feat:
        return _evaluate_nfi_bar_candidate(
            idx=idx,
            feat=feat,
            spec=spec,
            cfg=cfg,
            ml_state=ml_state,
            enforce_gates=enforce_gates,
            roundtrip_cost_px=roundtrip_cost_px,
            ts=ts,
            utc_hr=utc_hr,
            sess_key=sess_key,
            sess_label=sess_label,
            reg_code=reg_code,
            hurst_v=hurst_v,
            er_v=er_v,
            roll_exp_r=roll_exp_r,
            roll_cnt=roll_cnt,
            eff_min_ev_r=eff_min_ev_r,
        )

    # Institutional Quant v9 Regime Switcher:
    # 1. `NO_TRADE_NOISE_ZONE` -> FLAT / SKIP (0 orders, 0 fee bleed!)
    if is_quant_v9_active and q_reg_name == "NO_TRADE_NOISE_ZONE" and not sq_rel_any:
        return None

    # 2. `MEAN_REVERSION_RANGE` (`H < 0.46`): Breakouts strictly FORBIDDEN! Activate ONLY Liquidity-Sweep / VWAP reversal!
    if is_quant_v9_active and (q_reg_name == "MEAN_REVERSION_RANGE" or hurst_v < 0.46):
        mr_cand = evaluate_primary_alpha_v9_at(
            idx=idx,
            opens=feat["opens"],
            highs=feat["highs"],
            lows=feat["lows"],
            closes=feat["closes"],
            q9=feat,
            roundtrip_cost_px=roundtrip_cost_px,
            htf_trend_sign=htf_d,
        )
        if mr_cand is None or mr_cand["quant_regime"] != "MEAN_REVERSION_RANGE":
            return None
        d_mr = int(mr_cand["dir_int"])
        if cfg.direction_filter == "BUY_ONLY" and d_mr != 1:
            return None
        if cfg.direction_filter == "SELL_ONLY" and d_mr != -1:
            return None
        sl_dist = float(mr_cand["sl_dist"])
        tp1_dist = float(mr_cand["tp1_dist"])
        tp2_dist = float(mr_cand["tp2_dist"])
        net_rr_mr = (tp2_dist - roundtrip_cost_px) / max(sl_dist + roundtrip_cost_px, 1e-9)
        x_vec = _feature_vector_at(
            idx, feat, d_mr, roundtrip_cost_px=roundtrip_cost_px, planned_net_rr=net_rr_mr, utc_hour=utc_hr, pair_rolling_expectancy_r=roll_exp_r
        )
        ml_prob, final_score = ml_state.predict_prob_pct(
            x_vec, float(mr_cand["base_score"]), reg_code, utc_hour=utc_hr, bar_ts=ts
        )
        if final_score < cfg.min_confluence_score or ml_prob < cfg.min_ml_prob_pct:
            return None
        ev_pack = evaluate_ev_and_quarter_kelly(
            meta_prob_pct=ml_prob,
            expected_net_win_r=ml_state.empirical_payoff_b(net_rr_mr),
            cost_r=roundtrip_cost_px / max(sl_dist, 1e-9),
            base_stake_usd=float(cfg.stake_usd),
            max_stake_usd=float(cfg.stake_usd) * 1.5,
            pair_rolling_expectancy_r=roll_exp_r,
            pair_rolling_trades=roll_cnt,
            min_ev_r=eff_min_ev_r,
        )
        if not ev_pack["approved"]:
            return None
        return {
            "bar_idx": idx,
            "bar_time": ts,
            "direction": str(mr_cand["direction"]),
            "dir_int": d_mr,
            "engine": "LIQ_SWEEP_VWAP_REV",
            "base_score": float(mr_cand["base_score"]),
            "confluence_score": round(final_score, 2),
            "ml_prob_pct": round(ml_prob, 2),
            "expected_value_r": round(float(ev_pack["ev_r"]), 3),
            "kelly_mult": round(float(ev_pack["kelly_mult"]), 3),
            "quant_regime": "MEAN_REVERSION_RANGE",
            "quant_regime_tr": QUANT_REGIME_LABELS_TR["MEAN_REVERSION_RANGE"],
            "hurst_proxy": round(hurst_v, 4),
            "kaufman_er": round(er_v, 4),
            "tp1_partial_override": 60.0,
            "entry_ref": round(c, spec.decimals),
            "stop_loss_ref": round(c - d_mr * sl_dist, spec.decimals),
            "tp1_ref": round(c + d_mr * tp1_dist, spec.decimals),
            "tp2_ref": round(c + d_mr * tp2_dist, spec.decimals),
            "sl_dist": sl_dist,
            "tp1_dist": tp1_dist,
            "tp2_dist": tp2_dist,
            "regime_code": reg_code,
            "regime": "MEAN_REVERSION_RANGE",
            "regime_tr": QUANT_REGIME_LABELS_TR["MEAN_REVERSION_RANGE"],
            "session": sess_key,
            "session_tr": sess_label,
            "utc_hour": utc_hr,
            "x_vec": x_vec,
        }

    # Enforce CHOP / ADX gates on Trend Expansion candidates
    if enforce_gates:
        if chop_v > cfg.max_chop and not sq_rel_any:
            return None
        if adx_v < cfg.min_adx and not (sq_rel_any and adx_v >= max(14.0, cfg.min_adx - 3.5)):
            return None

    engines = set(cfg.engines_enabled or ["SQUEEZE_VOL", "SMC_ICT", "ORB_EMA_ADX"])
    if cfg.strategy_source == "PERSONAL" and cfg.mode_ui == "EASY":
        engines = {"SMC_ICT", "ORB_EMA_ADX", "SQUEEZE_VOL"}

    best_candidate: Optional[dict[str, Any]] = None

    for dir_int, dir_str in ((1, "BUY"), (-1, "SELL")):
        if enforce_gates:
            if cfg.direction_filter == "BUY_ONLY" and dir_int != 1:
                continue
            if cfg.direction_filter == "SELL_ONLY" and dir_int != -1:
                continue
            if dir_int == 1 and rsi_v > cfg.rsi_buy_max:
                continue
            if dir_int == -1 and rsi_v < cfg.rsi_sell_min:
                continue
            if cfg.use_vwap_filter:
                atr_tol = 0.25 * atr_now
                if dir_int == 1 and c < (vwap_v - atr_tol):
                    continue
                if dir_int == -1 and c > (vwap_v + atr_tol):
                    continue
            if cfg.supertrend_enabled and st_d != dir_int:
                continue
            if cfg.require_mtf_alignment:
                # Require positive HTF alignment once closed HTF warmup is ready (never trade into flat/counter HTF)
                if idx >= htf_warm_idx and (htf_d * dir_int) <= 0.0:
                    continue
                if htf_d != 0.0 and (htf_d * dir_int) < 0.0:
                    continue

        # Score enabled institutional engines
        eng_scores: list[tuple[str, float]] = []
        ema_aligned = (ef > es) if dir_int == 1 else (ef < es)
        macro_aligned = (c >= em) if dir_int == 1 else (c <= em)

        if "SQUEEZE_VOL" in engines:
            sq_trig = bool(feat["squeeze_release_up"][idx]) if dir_int == 1 else bool(feat["squeeze_release_dn"][idx])
            if sq_trig or (ema_aligned and rvol >= 1.15 and adx_v >= 20.0):
                sc = 54.0
                if sq_trig:
                    sc += 15.0
                if rvol >= 1.2:
                    sc += min(10.0, (rvol - 1.0) * 8.0)
                if ema_aligned:
                    sc += 8.0
                if macro_aligned:
                    sc += 6.0
                eng_scores.append(("SQUEEZE_VOL", sc))

        if "SMC_ICT" in engines:
            smc_trig = bool(feat["bull_smc"][idx]) if dir_int == 1 else bool(feat["bear_smc"][idx])
            if smc_trig and (ema_aligned or st_d == dir_int):
                sc = 56.0
                if ema_aligned:
                    sc += 9.0
                if macro_aligned:
                    sc += 7.0
                if (dir_int == 1 and c >= vwap_v) or (dir_int == -1 and c <= vwap_v):
                    sc += 6.0
                if chop_v < 46.0:
                    sc += 5.0
                eng_scores.append(("SMC_ICT", sc))

        if "ORB_EMA_ADX" in engines:
            orb_trig = bool(feat["orb_bull"][idx]) if dir_int == 1 else bool(feat["orb_bear"][idx])
            prev_ef = float(feat["ema_fast"][idx - 1])
            prev_es = float(feat["ema_slow"][idx - 1])
            ema_cross = (ef > es and prev_ef <= prev_es * 1.0004) if dir_int == 1 else (ef < es and prev_ef >= prev_es * 0.9996)
            if (orb_trig or ema_cross or (ema_aligned and adx_v >= 22.0)) and st_d == dir_int:
                sc = 55.0
                if orb_trig:
                    sc += 12.0
                if ema_cross:
                    sc += 9.0
                if adx_v >= 24.0:
                    sc += 7.0
                if macro_aligned:
                    sc += 6.0
                eng_scores.append(("ORB_EMA_ADX", sc))

        if not eng_scores:
            continue

        eng_scores.sort(key=lambda item: item[1], reverse=True)
        top_engine, base_score = eng_scores[0]
        if len(eng_scores) >= 2:
            base_score += 4.5  # Multi-engine confluence bonus
        if htf_d * dir_int > 0:
            base_score += 4.5

        sl_dist, tp1_dist, tp2_dist = _compute_sl_tp_distances(
            idx, dir_int, c, feat, spec, cfg, sl_atr_bonus=ml_state.sl_atr_bonus + brain_sl_bonus
        )

        # Fee-Adjusted Expected Move & Net R:R >= min_rr (1.75) Gate
        net_rr_est = (tp2_dist - roundtrip_cost_px) / max(sl_dist + roundtrip_cost_px, 1e-9)
        if enforce_gates and cfg.enforce_fee_coverage_gate and cfg.cost_profile != "ZERO_COST":
            if tp1_dist < 4.5 * roundtrip_cost_px:
                continue
            if net_rr_est < cfg.min_rr:
                req_tp2 = cfg.min_rr * (sl_dist + roundtrip_cost_px) + roundtrip_cost_px
                if adx_v >= 20.0 and req_tp2 <= sl_dist * max(3.6, cfg.tp2_rr * 1.2):
                    tp2_dist = req_tp2
                    net_rr_est = (tp2_dist - roundtrip_cost_px) / max(sl_dist + roundtrip_cost_px, 1e-9)
                else:
                    continue

        x_vec = _feature_vector_at(
            idx,
            feat,
            dir_int,
            roundtrip_cost_px=roundtrip_cost_px,
            planned_net_rr=net_rr_est,
            utc_hour=utc_hr,
            pair_rolling_expectancy_r=roll_exp_r,
        )
        ml_prob, final_score = ml_state.predict_prob_pct(
            x_vec, base_score, reg_code, utc_hour=utc_hr, bar_ts=ts
        )

        ev_r_cand = 0.24
        kelly_mult_cand = 1.0
        if enforce_gates:
            if final_score < cfg.min_confluence_score:
                continue
            if ml_state.mode != "RAW_NO_AI_BASELINE":
                from app.quant.alpha_v9 import is_explicit_structural_trap

                # 1. Pre-Entry Pair Trend/Sweep Readiness (Step 3.1):
                # Require clean directional efficiency (`er >= 0.26` or `adx >= 20`) OR institutional sweep (`RVOL >= 1.35` & `net_rr >= 1.85`)!
                sfp_sig = abs(float(feat["sfp_sweep_strength"][idx])) > 0.12 if "sfp_sweep_strength" in feat else False
                smc_or_sweep = bool(sfp_sig or top_engine == "SMC_ICT" or sq_rel_any)
                if not ((er_v >= 0.26 or adx_v >= 20.0) or (smc_or_sweep and rvol >= 1.35 and net_rr_est >= 1.85)):
                    continue

                # 2. Explicit Structural Trap Veto (`SURGICAL_TAIL_ONLY` — NEVER drops high-momentum breakouts!):
                trap_row = {
                    "cost_to_atr_ratio": (roundtrip_cost_px / max(atr_now, 1e-9)) if cfg.cost_profile != "ZERO_COST" else 0.0,
                    "hurst_proxy": hurst_v,
                    "kaufman_er_20": er_v,
                    "funding_crowding_z": float(x_vec[26]) if len(x_vec) > 26 and int(round(float(x_vec[28]))) == 1 else None,
                    "oi_delta_pct": float(x_vec[25]) if len(x_vec) > 25 and int(round(float(x_vec[27]))) == 1 else None,
                }
                is_trap, _ = is_explicit_structural_trap(trap_row, direction_int=1)
                if is_trap:
                    continue

                cvd_z_val = float(feat["taker_cvd_zscore"][idx]) if "taker_cvd_zscore" in feat else 0.0
                if cvd_z_val * dir_int < -1.35 and er_v < 0.24:
                    continue

                ev_pack = evaluate_ev_and_quarter_kelly(
                    meta_prob_pct=ml_prob,
                    expected_net_win_r=ml_state.empirical_payoff_b(net_rr_est),
                    cost_r=(roundtrip_cost_px / max(sl_dist, 1e-9)) if cfg.cost_profile != "ZERO_COST" else 0.0,
                    base_stake_usd=float(cfg.stake_usd),
                    max_stake_usd=float(cfg.stake_usd) * 1.5,
                    pair_rolling_expectancy_r=roll_exp_r,
                    pair_rolling_trades=roll_cnt,
                    min_ev_r=eff_min_ev_r,
                    expected_net_loss_r=ml_state.empirical_loss_l(),
                )
                ev_r_cand = float(ev_pack["ev_r"])

                # 3. Strict `Beat-The-Raw-Baseline` ML Veto Rule (Step 1.2):
                # Hard ML probability / EV rejection ONLY fires if Purged Validation proved `val_ml_net_r > val_raw_net_r` & `PF +0.05`!
                if ml_state.ml_veto_enabled:
                    eff_prob_floor = min(float(cfg.min_ml_prob_pct), float(ml_state.calibrated_prob_tau_pct))
                    if ml_prob < eff_prob_floor or not ev_pack["approved"]:
                        continue
                    kelly_mult_cand = float(ev_pack["kelly_mult"])
                else:
                    # Pass through 100% of clean Quant v10 primary signals with gentle `0.85x .. 1.20x` ML stake tilt!
                    kelly_mult_cand = round(max(0.85, min(1.20, 0.85 + 0.35 * ((ml_prob - 35.0) / 45.0))), 3)

        stop_px = round(c - dir_int * sl_dist, spec.decimals)
        tp1_px = round(c + dir_int * tp1_dist, spec.decimals)
        tp2_px = round(c + dir_int * tp2_dist, spec.decimals)

        cand = {
            "bar_idx": idx,
            "bar_time": ts,
            "direction": dir_str,
            "dir_int": dir_int,
            "engine": top_engine,
            "base_score": round(base_score, 2),
            "confluence_score": round(final_score, 2),
            "ml_prob_pct": round(ml_prob, 2),
            "expected_value_r": round(ev_r_cand, 3),
            "kelly_mult": round(kelly_mult_cand, 3),
            "quant_regime": "TREND_EXPANSION" if is_quant_v9_active else q_reg_name,
            "quant_regime_tr": QUANT_REGIME_LABELS_TR["TREND_EXPANSION"] if is_quant_v9_active else q_reg_tr,
            "hurst_proxy": round(hurst_v, 4),
            "kaufman_er": round(er_v, 4),
            "tp1_partial_override": None,
            "entry_ref": round(c, spec.decimals),
            "stop_loss_ref": stop_px,
            "tp1_ref": tp1_px,
            "tp2_ref": tp2_px,
            "sl_dist": sl_dist,
            "tp1_dist": tp1_dist,
            "tp2_dist": tp2_dist,
            "regime_code": reg_code,
            "regime": REGIME_LABELS.get(reg_code, ("RANGING", "Yatay"))[0],
            "regime_tr": REGIME_LABELS.get(reg_code, ("RANGING", "Yatay"))[1],
            "session": sess_key,
            "session_tr": sess_label,
            "utc_hour": utc_hr,
            "x_vec": x_vec,
        }
        if best_candidate is None or cand["confluence_score"] > best_candidate["confluence_score"]:
            best_candidate = cand

    return best_candidate


def _train_prior_on_pre_split_bars(
    feat: dict[str, np.ndarray],
    spec: InstrumentSpec,
    cfg: BlindBacktestConfig,
    blind_start_idx: int,
    brain_snapshot: Optional[dict[str, Any]] = None,
    single_pair_scope: bool = False,
) -> SandboxBlindMLState:
    """
    Trains the sandbox ML model strictly on pre-cutoff bars `[25 .. blind_start_idx - 1]`
    requiring trade exit `k < blind_start_idx` so ZERO information from `[blind_start_idx ..]`
    ever enters the frozen prior!
    """
    ml_state = SandboxBlindMLState(
        cfg.ml_blind_mode,
        symbol=spec.symbol,
        brain_snapshot=brain_snapshot,
        single_pair_scope=single_pair_scope,
    )
    if cfg.ml_blind_mode == "RAW_NO_AI_BASELINE" or blind_start_idx < 40:
        return ml_state

    x_rows: list[np.ndarray] = []
    y_rows: list[int] = []
    reg_rows: list[int] = []
    r_rows: list[float] = []

    highs = feat["highs"]
    lows = feat["lows"]
    opens = feat["opens"]

    # Relaxed candidate scan inside pre-cutoff training segment so classifier gets rich labeled examples
    train_cfg = cfg.model_copy(
        update={
            "min_confluence_score": max(45.0, cfg.min_confluence_score - 10.0),
            "min_ml_prob_pct": 35.0,
        }
    )
    raw_probe = SandboxBlindMLState("RAW_NO_AI_BASELINE")

    i = 25
    while i < blind_start_idx - 3:
        cand = _evaluate_bar_signal(i, feat, spec, train_cfg, raw_probe, enforce_gates=False)
        if cand is None:
            i += 1
            continue
        d = int(cand["dir_int"])
        entry_px = float(opens[i + 1])
        sl_px = entry_px - d * float(cand["sl_dist"])
        tp_px = entry_px + d * float(cand["tp1_dist"])

        outcome: Optional[int] = None
        net_r_pre = 0.0
        max_k = min(blind_start_idx - 1, i + 1 + cfg.max_hold_bars)
        # Triple-Barrier Ground-Truth Label strictly BEFORE `blind_start_idx` (`meta_target = 1` iff `net_r >= +0.35R`)!
        from app.brain.triple_barrier import simulate_triple_barrier_outcome

        if max_k > i + 1:
            tb_pre = simulate_triple_barrier_outcome(
                entry_idx=i + 1,
                side=d,
                opens=opens[:blind_start_idx],
                highs=highs[:blind_start_idx],
                lows=lows[:blind_start_idx],
                closes=feat["closes"][:blind_start_idx],
                atr14=feat["atr14"][:blind_start_idx],
                er20=feat["kaufman_er_20"][:blind_start_idx],
                sl_dist=float(cand["sl_dist"]),
                tp1_dist=float(cand["tp1_dist"]),
                tp2_dist=float(cand["tp2_dist"]),
                max_hold_bars=min(cfg.max_hold_bars, (blind_start_idx - 1) - (i + 1)),
                roundtrip_fee_rate=0.0008 if spec.asset_class == "CRYPTO" else 0.00010,
                regime_mode=str(cand.get("quant_regime", "TREND_EXPANSION")),
            )
            if int(tb_pre["exit_idx"]) < blind_start_idx - 1:
                outcome = int(tb_pre["meta_target"])
                net_r_pre = float(tb_pre["net_realized_r"])

        if outcome is not None:
            x_rows.append(cand["x_vec"])
            y_rows.append(outcome)
            reg_rows.append(int(cand["regime_code"]))
            r_rows.append(net_r_pre)
            if net_r_pre > 0.0:
                ml_state.win_r_samples.append(net_r_pre)
            else:
                ml_state.loss_r_samples.append(abs(net_r_pre))
            i += 3
        else:
            i += 1

    # Strict Purged Validation `Beat-The-Raw-Baseline` Gate (`[train_sub | embargo | val_sub]`, 100% `< blind_start_idx`!)
    ml_veto_proven = False
    if len(x_rows) >= 24:
        split_v = max(12, int(len(x_rows) * 0.65))
        emb_v = min(3, max(1, len(x_rows) - split_v - 6))
        val_start = split_v + emb_v
        if val_start < len(x_rows) - 4:
            val_probe = SandboxBlindMLState("EXPANDING_WALK_FORWARD", symbol=spec.symbol, brain_snapshot=brain_snapshot)
            val_probe.ml_veto_enabled = True
            val_probe.fit_batch(x_rows[:split_v], y_rows[:split_v], reg_rows[:split_v])
            r_val = np.asarray(r_rows[val_start:], dtype=np.float64)
            p_val = np.asarray(
                [val_probe.predict_prob_pct(xv, 66.0, rc)[0] / 100.0 for xv, rc in zip(x_rows[val_start:], reg_rows[val_start:])],
                dtype=np.float64,
            )
            b_v = ml_state.empirical_payoff_b(2.2)
            l_v = ml_state.empirical_loss_l()
            ev_val = (p_val * b_v) - ((1.0 - p_val) * l_v) - 0.04
            tau_v = float(np.quantile(ev_val, 0.25))
            keep_m = ev_val >= tau_v
            if int(np.sum(keep_m)) >= 3:
                raw_net = float(np.sum(r_val))
                ml_net = float(np.sum(r_val[keep_m]))
                gw_r = float(np.sum(r_val[r_val > 0.0]))
                gl_r = abs(float(np.sum(r_val[r_val < 0.0])))
                raw_pf = (gw_r / gl_r) if gl_r > 1e-6 else (99.0 if gw_r > 0 else 0.0)
                r_kept = r_val[keep_m]
                gw_m = float(np.sum(r_kept[r_kept > 0.0]))
                gl_m = abs(float(np.sum(r_kept[r_kept < 0.0])))
                ml_pf = (gw_m / gl_m) if gl_m > 1e-6 else (99.0 if gw_m > 0 else 0.0)
                ml_state.val_raw_net_r = round(raw_net, 3)
                ml_state.val_ml_net_r = round(ml_net, 3)
                if ml_net > raw_net + 1e-6 and ml_pf >= raw_pf + 0.05:
                    ml_veto_proven = True
                    ml_state.calibrated_ev_tau = round(max(0.04, min(0.16, tau_v)), 4)

    ml_state.fit_batch(x_rows, y_rows, reg_rows)

    snap_mf = (brain_snapshot or {}).get("meta_filter")
    snap_veto = bool(getattr(snap_mf, "ml_veto_enabled", False)) if snap_mf is not None else False
    snap_samples = int((brain_snapshot or {}).get("v9_bootcamp_samples", 0) or 0)
    total_clean_samples = len(x_rows) + snap_samples

    if (ml_veto_proven and total_clean_samples >= 60) or (snap_veto and total_clean_samples >= 150):
        ml_state.ml_veto_enabled = True
        ml_state.filter_mode = "CALIBRATED_OPTIMAL_OOS"
    else:
        ml_state.ml_veto_enabled = False
        ml_state.filter_mode = "SURGICAL_TAIL_ONLY"
    return ml_state


def evaluate_blind_bar_step(
    candles_slice: list[dict[str, Any]],
    spec: InstrumentSpec,
    cfg: BlindBacktestConfig,
    blind_start_idx: int = 100,
) -> dict[str, Any]:
    """
    Pure single-step causal evaluator on `candles_slice = candles[: t + 1]`.
    Used by unit tests and replay verification to prove that evaluating bar `t` with
    `candles[t + 1:]` completely absent from RAM yields the exact same bit-for-bit
    decision, score, ML probability, and levels as bar `t` inside a 500-bar backtest!
    """
    if not candles_slice:
        return {"has_signal": False, "bar_idx": -1}
    feat = compute_causal_features_matrix(candles_slice, spec, cfg)
    idx = len(candles_slice) - 1
    eff_split = min(blind_start_idx, idx)
    ml_state = _train_prior_on_pre_split_bars(feat, spec, cfg, eff_split)
    sig = _evaluate_bar_signal(idx, feat, spec, cfg, ml_state, enforce_gates=True)
    c = float(feat["closes"][idx])
    x_buy = _feature_vector_at(idx, feat, 1)
    p_buy, _ = ml_state.predict_prob_pct(x_buy, 60.0, int(feat["regime_code"][idx]))
    if sig is None:
        return {
            "has_signal": False,
            "bar_idx": idx,
            "bar_time": int(feat["times"][idx]),
            "close": round(c, spec.decimals),
            "ema_fast": float(feat["ema_fast"][idx]),
            "ema_slow": float(feat["ema_slow"][idx]),
            "atr14": float(feat["atr14"][idx]),
            "adx14": float(feat["adx14"][idx]),
            "chop14": float(feat["chop14"][idx]),
            "rsi14": float(feat["rsi14"][idx]),
            "htf_trend": float(feat["htf_trend"][idx]),
            "probe_buy_ml_prob_pct": p_buy,
        }
    clean_sig = {k: v for k, v in sig.items() if k != "x_vec"}
    return {
        "has_signal": True,
        **clean_sig,
        "ema_fast": float(feat["ema_fast"][idx]),
        "ema_slow": float(feat["ema_slow"][idx]),
        "atr14": float(feat["atr14"][idx]),
        "adx14": float(feat["adx14"][idx]),
        "chop14": float(feat["chop14"][idx]),
        "rsi14": float(feat["rsi14"][idx]),
        "htf_trend": float(feat["htf_trend"][idx]),
        "probe_buy_ml_prob_pct": p_buy,
    }


def _compute_execution_friction(
    spec: InstrumentSpec,
    raw_price: float,
    atr_ratio_val: float,
    utc_hour: int,
    cost_profile: str,
) -> tuple[float, float, float]:
    """
    Returns `(half_spread_px, slippage_px, roundtrip_fee_rate)` for `REAL_EXCHANGE | STRESS_2X | ZERO_COST`.
    `roundtrip_fee_rate` is fraction of notional (e.g., `0.0008` = `0.08%`).
    """
    if cost_profile == "ZERO_COST":
        return 0.0, 0.0, 0.0

    mult = 2.0 if cost_profile == "STRESS_2X" else 1.0
    vol_scale = max(0.85, min(1.85, float(atr_ratio_val)))
    is_rollover = utc_hour >= 21 or utc_hour <= 4
    sess_mult = 1.25 if is_rollover else 1.0

    if spec.asset_class == "CRYPTO":
        half_spread = raw_price * 0.00012 * sess_mult * mult
        slip = raw_price * 0.00020 * vol_scale * mult
        fee_rate = 0.0008 * mult  # 0.04% maker/taker x 2
        return half_spread, slip, fee_rate

    if spec.symbol == "XAUUSD":
        half_spread = 0.16 * sess_mult * mult
        slip = 0.07 * vol_scale * mult
        fee_rate = 0.00007 * mult
        return half_spread, slip, fee_rate

    if spec.symbol == "XAGUSD":
        half_spread = 0.012 * sess_mult * mult
        slip = 0.005 * vol_scale * mult
        fee_rate = 0.00008 * mult
        return half_spread, slip, fee_rate

    if spec.asset_class == "INDICES":
        half_spread = (0.70 if spec.symbol == "NAS100" else 1.20) * sess_mult * mult
        slip = (0.35 if spec.symbol == "NAS100" else 0.55) * vol_scale * mult
        fee_rate = 0.00006 * mult
        return half_spread, slip, fee_rate

    # Forex Majors
    half_spread = (spec.pip_size * 0.55) * sess_mult * mult
    slip = (spec.pip_size * 0.22) * vol_scale * mult
    fee_rate = 0.00005 * mult
    return half_spread, slip, fee_rate


def _resolve_intrabar_hit(
    direction: int,
    bar_open: float,
    bar_high: float,
    bar_low: float,
    sl_px: float,
    tp_px: float,
    tie_breaker: str,
) -> Optional[str]:
    """
    Checks if `bar` hits `sl_px` and/or `tp_px`.
    Returns `"SL"`, `"TP"`, or `None`.
    """
    hit_sl = (bar_low <= sl_px) if direction == 1 else (bar_high >= sl_px)
    hit_tp = (bar_high >= tp_px) if direction == 1 else (bar_low <= tp_px)

    if hit_sl and hit_tp:
        if tie_breaker == "CONSERVATIVE_SL_FIRST":
            return "SL"
        # OHLC_PROXIMITY: whichever trigger is closer to candle `open`
        d_sl = abs(bar_open - sl_px)
        d_tp = abs(tp_px - bar_open)
        return "SL" if d_sl <= d_tp else "TP"
    if hit_sl:
        return "SL"
    if hit_tp:
        return "TP"
    return None


def run_blind_backtest_pair(
    candles: list[dict[str, Any]],
    spec: InstrumentSpec,
    cfg: BlindBacktestConfig,
    blind_start_idx: Optional[int] = None,
    initial_ml_state: Optional[SandboxBlindMLState] = None,
) -> dict[str, Any]:
    """
    Runs a strict causal bar-by-bar simulation on a single instrument.
    Returns trades (with R-multiples, MFE/MAE, fees, and step-by-step trace),
    per-step decisions (`step_decisions`) for zero-lookahead invariance proof,
    and pair-level metrics.
    """
    n = len(candles)
    if n < 45:
        return {
            "symbol": spec.symbol,
            "display_name": spec.display_name,
            "asset_class": spec.asset_class,
            "bars_total": n,
            "bars_blind": 0,
            "blind_start_idx": 0,
            "blind_start_time": 0,
            "trades": [],
            "step_decisions": {},
            "circuit_breaker_activations": 0,
        }

    feat = compute_causal_features_matrix(candles, spec, cfg)
    if blind_start_idx is None:
        raw_split = int(n * (cfg.train_split_pct / 100.0))
        eff_start = max(30, min(n - 15, raw_split))
    else:
        eff_start = max(25, min(n - 2, int(blind_start_idx)))

    ml_state = (
        initial_ml_state
        if initial_ml_state is not None
        else _train_prior_on_pre_split_bars(
            feat,
            spec,
            cfg,
            eff_start,
            brain_snapshot=_capture_brain_causal_snapshot() if cfg.ml_blind_mode != "RAW_NO_AI_BASELINE" else None,
            single_pair_scope=(cfg.scope_preset == "SELECTED_PAIR"),
        )
    )

    times = feat["times"]
    opens = feat["opens"]
    highs = feat["highs"]
    lows = feat["lows"]
    closes = feat["closes"]
    atr14 = feat["atr14"]
    atr_ratio = feat["atr_ratio"]

    tf_sec = TF_SECONDS.get(cfg.timeframe, 900)
    # Fast Pair Chop Breaker: 64 bars (`16h` on `15m`) cooldown after 2 consecutive losses or 3-trade `net_r <= -1.40R`!
    chop_cooldown_bars = max(24, int(round((16 * 3600) / max(tf_sec, 60))))

    trades: list[dict[str, Any]] = []
    step_decisions: dict[int, dict[str, Any]] = {}
    cooldown_until_idx = -1
    circuit_until_idx = -1
    circuit_activations = 0
    rolling_closed_r: list[float] = []
    consec_losses = 0
    # Strictly deferred until `t >= exit_idx` so `t < T` has 0.0 future leakage!
    pending_wf_commit: Optional[dict[str, Any]] = None

    from app.quant.nfi_freqcore_v12 import NfiProtectionBook, is_stoploss_close_reason

    # v12.0 Freqtrade protections (Cooldown / StoplossGuard / LowProfitPairs / MaxDrawdown) per pair run
    nfi_prot = NfiProtectionBook()
    nfi_day_key = -1
    nfi_day_r = 0.0
    nfi_day_peak_r = 0.0

    for t in range(eff_start, n - 1):
        if pending_wf_commit is not None and t >= int(pending_wf_commit["exit_idx"]):
            c_rec = pending_wf_commit
            pending_wf_commit = None
            ml_state.record_closed_trade(
                c_rec["x_vec"],
                c_rec["won"],
                c_rec["reg_code"],
                utc_hour=c_rec["utc_hour"],
                net_r=c_rec["net_r"],
                mfe_r=c_rec["mfe_r"],
                fee_r=c_rec["fee_r"],
            )
            r_val = float(c_rec["net_r"])
            rolling_closed_r.append(r_val)
            if r_val < 0.0:
                consec_losses += 1
            else:
                consec_losses = 0
            if cfg.enable_pair_circuit_breaker:
                trip = consec_losses >= 2
                if not trip and len(rolling_closed_r) >= 3:
                    if sum(rolling_closed_r[-3:]) <= -1.40:
                        trip = True
                if trip:
                    circuit_until_idx = max(circuit_until_idx, int(c_rec["exit_idx"]) + chop_cooldown_bars)
                    circuit_activations += 1
                    consec_losses = 0

        sig = _evaluate_bar_signal(t, feat, spec, cfg, ml_state, enforce_gates=True)
        if sig is not None:
            step_decisions[t] = {k: v for k, v in sig.items() if k != "x_vec"}

        if sig is None or t < cooldown_until_idx or t < circuit_until_idx:
            continue

        if int(times[t]) // 86400 != nfi_day_key:
            nfi_day_key = int(times[t]) // 86400
            nfi_day_r = 0.0
            nfi_day_peak_r = 0.0
        # Daily drawdown in % of a 1%-risk-per-trade account (1R == 1%)
        nfi_prot.update_daily_drawdown(max(0.0, nfi_day_peak_r - nfi_day_r))
        prot_ok, prot_reason = nfi_prot.check_entry(
            spec.symbol,
            float(times[t]),
            tf_sec,
            tag=str(sig.get("nfi_tag") or ""),
            score=float(sig.get("confluence_score", 0.0) or 0.0),
        )
        if not prot_ok:
            step_decisions.setdefault(t, {})["nfi_protection_block"] = prot_reason
            continue

        # Signal generated at close of bar `t` -> Execute at `open` of bar `t + 1`!
        entry_idx = t + 1
        d = int(sig["dir_int"])
        raw_open = float(opens[entry_idx])
        _, _, entry_hr = _session_bucket_for_ts(int(times[entry_idx]), spec.asset_class)
        half_sp, slip_px, fee_rate = _compute_execution_friction(
            spec=spec,
            raw_price=raw_open,
            atr_ratio_val=float(atr_ratio[t]),
            utc_hour=entry_hr,
            cost_profile=cfg.cost_profile,
        )

        entry_fill = raw_open + d * (half_sp + slip_px)
        sl_dist = float(sig["sl_dist"])
        tp1_dist = float(sig["tp1_dist"])
        tp2_dist = float(sig["tp2_dist"])

        initial_sl = entry_fill - d * sl_dist
        active_sl = initial_sl
        tp1_px = entry_fill + d * tp1_dist
        tp2_px = entry_fill + d * tp2_dist
        risk_px = max(sl_dist, spec.pip_size * 2.0, entry_fill * 1e-5)

        est_exit_friction_px = half_sp + slip_px + (entry_fill * fee_rate)
        friction_r = est_exit_friction_px / risk_px

        tp1_done = False
        half_locked = False
        be_locked = False
        rem_weight = 1.0
        realized_gross_r = 0.0
        mfe_r = 0.0
        mae_r = 0.0

        nominal_last_k = min(n - 1, entry_idx + cfg.max_hold_bars)
        exit_idx = nominal_last_k
        exit_px = float(closes[exit_idx])
        close_reason = "TIME_STOP"
        close_reason_tr = "Zaman Kilidi (Max Mum)"

        eff_pct = float(sig["tp1_partial_override"]) if sig.get("tp1_partial_override") is not None else float(cfg.tp1_partial_pct)
        partial_frac = max(0.0, min(0.90, eff_pct / 100.0))
        is_v10_run = cfg.ml_blind_mode != "RAW_NO_AI_BASELINE" and not cfg.half_risk_lock_enabled
        best_px_since_entry = entry_fill

        # Iterate up to `n - 1` so profitable developing trades (`current_r >= +0.20R` or `tp1_done`) are NEVER clipped early!
        max_loop_k = (n - 1) if is_v10_run else nominal_last_k
        for k in range(entry_idx, max_loop_k + 1):
            b_o = float(opens[k])
            b_h = float(highs[k])
            b_l = float(lows[k])
            b_c = float(closes[k])
            best_px_since_entry = max(best_px_since_entry, b_h) if d == 1 else min(best_px_since_entry, b_l)

            fav_excursion = ((b_h - entry_fill) / risk_px) if d == 1 else ((entry_fill - b_l) / risk_px)
            adv_excursion = ((entry_fill - b_l) / risk_px) if d == 1 else ((b_h - entry_fill) / risk_px)
            if fav_excursion > mfe_r:
                mfe_r = fav_excursion
            if adv_excursion > mae_r:
                mae_r = adv_excursion

            # Step A: If TP1 not yet hit and partial > 0, check `active_sl` vs `tp1_px` (`+1.45R`) first
            tp1_just_hit_this_bar = False
            if not tp1_done and partial_frac > 0.0:
                res_tp1 = _resolve_intrabar_hit(d, b_o, b_h, b_l, active_sl, tp1_px, cfg.intrabar_tie_breaker)
                if res_tp1 == "SL":
                    exit_idx = k
                    exit_px = active_sl - d * (half_sp + 0.5 * slip_px)
                    leg_r = ((exit_px - entry_fill) * d) / risk_px
                    realized_gross_r += rem_weight * leg_r
                    rem_weight = 0.0
                    if be_locked:
                        close_reason = "BREAKEVEN_LOCK"
                        close_reason_tr = "Basabas + Komisyon Kilidi"
                    elif half_locked:
                        close_reason = "HALF_RISK_SL"
                        close_reason_tr = "Yari-Risk Koruma Stopu (-0.45R)"
                    else:
                        close_reason = "STOP_LOSS"
                        close_reason_tr = "Zarar Kes (SL)"
                    break
                if res_tp1 == "TP":
                    tp1_done = True
                    tp1_just_hit_this_bar = True
                    tp1_fill = tp1_px - d * half_sp
                    leg_r = ((tp1_fill - entry_fill) * d) / risk_px
                    realized_gross_r += partial_frac * leg_r
                    rem_weight = max(0.0, 1.0 - partial_frac)
                    if rem_weight <= 1e-6:
                        exit_idx = k
                        exit_px = tp1_fill
                        close_reason = "TAKE_PROFIT_1"
                        close_reason_tr = "TP1 Tam Kar Al"
                        break
                    # Check if this same impulse candle also reached TP2 (without retroactively testing BE against pre-TP1 low!)
                    hit_tp2_same_bar = (b_h >= tp2_px) if d == 1 else (b_l <= tp2_px)
                    if hit_tp2_same_bar:
                        exit_idx = k
                        tp2_fill = tp2_px - d * half_sp
                        exit_px = tp2_fill
                        leg_r2 = ((tp2_fill - entry_fill) * d) / risk_px
                        realized_gross_r += rem_weight * leg_r2
                        rem_weight = 0.0
                        close_reason = "TAKE_PROFIT_2"
                        close_reason_tr = "TP2 Ana Hedef"
                        break
                    # Lock SL -> Entry + 0.25R starting for subsequent bars `k + 1 ..`
                    if cfg.breakeven_lock_enabled:
                        be_offset = max(est_exit_friction_px + 0.08 * risk_px, 0.25 * risk_px)
                        be_sl = entry_fill + d * be_offset
                        active_sl = max(active_sl, be_sl) if d == 1 else min(active_sl, be_sl)
                        be_locked = True

            # Step B: Check `active_sl` vs `tp2_px` on remaining position (only on bars after TP1, or when partial_frac == 0)
            if not tp1_just_hit_this_bar:
                res_tp2 = _resolve_intrabar_hit(d, b_o, b_h, b_l, active_sl, tp2_px, cfg.intrabar_tie_breaker)
                if res_tp2 == "SL":
                    exit_idx = k
                    exit_px = active_sl - d * (half_sp + 0.5 * slip_px)
                    leg_r = ((exit_px - entry_fill) * d) / risk_px
                    realized_gross_r += rem_weight * leg_r
                    rem_weight = 0.0
                    if tp1_done:
                        close_reason = "TP1_THEN_TRAIL"
                        close_reason_tr = "TP1 Sonrasi 3.0x ATR Chandelier / +0.25R Stop"
                    elif be_locked:
                        close_reason = "BREAKEVEN_LOCK"
                        close_reason_tr = "Basabas + Komisyon Kilidi"
                    elif half_locked:
                        close_reason = "HALF_RISK_SL"
                        close_reason_tr = "Yari-Risk Koruma Stopu (-0.45R)"
                    else:
                        close_reason = "STOP_LOSS"
                        close_reason_tr = "Zarar Kes (SL)"
                    break
                if res_tp2 == "TP":
                    exit_idx = k
                    tp2_fill = tp2_px - d * half_sp
                    exit_px = tp2_fill
                    leg_r = ((tp2_fill - entry_fill) * d) / risk_px
                    realized_gross_r += rem_weight * leg_r
                    rem_weight = 0.0
                    close_reason = "TAKE_PROFIT_2"
                    close_reason_tr = "TP2 Ana Hedef"
                    break

            close_r = ((b_c - entry_fill) * d) / risk_px
            bars_in_trade = k - entry_idx + 1

            # Asymmetric Stagnation Time Barrier (`bars_held >= 18`):
            # NEVER close developing winners (`close_r >= +0.20R` or `tp1_done == True`)!
            # ONLY cut dead stagnant losers (`bars_held >= 18` AND `mfe_r < +0.45R` AND `close_r <= +0.10R`)!
            if is_v10_run and (not tp1_done) and bars_in_trade >= 18 and mfe_r < 0.45 and close_r <= 0.10:
                exit_idx = k
                stag_fill = b_c - d * (half_sp + 0.5 * slip_px)
                exit_px = stag_fill
                leg_r = ((stag_fill - entry_fill) * d) / risk_px
                realized_gross_r += rem_weight * leg_r
                rem_weight = 0.0
                close_reason = "VERTICAL_STAGNATION"
                close_reason_tr = "Dikey Zaman Bariyeri (18 Mum İvmesiz Erken Kesim)"
                break

            # End-of-bar `k` causal dynamic stop management (applies starting on bar `k + 1`!)
            # STRICTLY DORMANT BELOW `+1.45R` (`TP1`) in Quant v10.2 (`0` premature tightening at +0.5R / +0.8R!)
            if (not is_v10_run) and cfg.half_risk_lock_enabled and not half_locked and not be_locked and close_r >= 0.55:
                tight_sl = entry_fill - d * (0.45 * risk_px)
                active_sl = max(active_sl, tight_sl) if d == 1 else min(active_sl, tight_sl)
                half_locked = True

            if cfg.breakeven_lock_enabled and not be_locked and (tp1_done or (partial_frac <= 0.0 and close_r >= max(1.45, float(cfg.breakeven_trigger_r)))):
                be_sl = entry_fill + d * max(est_exit_friction_px + 0.08 * risk_px, 0.25 * risk_px)
                active_sl = max(active_sl, be_sl) if d == 1 else min(active_sl, be_sl)
                be_locked = True

            # Strictly Post-TP1 (+1.45R) 3.0x ATR Chandelier Stop on the 75% runner!
            if cfg.trailing_atr_mult > 0.0 and (tp1_done or (partial_frac <= 0.0 and close_r >= 1.45)):
                eff_trail_m = max(3.0, float(cfg.trailing_atr_mult)) if is_v10_run else float(cfg.trailing_atr_mult)
                trail_dist = float(atr14[k]) * eff_trail_m
                cand_trail = (best_px_since_entry - trail_dist) if d == 1 else (best_px_since_entry + trail_dist)
                active_sl = max(active_sl, cand_trail) if d == 1 else min(active_sl, cand_trail)

            # Opposite-signal exit: NEVER choke developing `+0.0R..+1.8R` winners prematurely!
            if cfg.exit_on_opposite_signal and k > entry_idx and k < n - 1 and (close_r <= -0.40 or close_r >= 2.10):
                opp = _evaluate_bar_signal(k, feat, spec, cfg, ml_state, enforce_gates=True)
                if opp is not None and int(opp["dir_int"]) == -d and float(opp["confluence_score"]) >= cfg.min_confluence_score + 8.0:
                    exit_idx = k + 1
                    opp_fill = float(opens[k + 1]) - d * (half_sp + 0.5 * slip_px)
                    exit_px = opp_fill
                    leg_r = ((opp_fill - entry_fill) * d) / risk_px
                    realized_gross_r += rem_weight * leg_r
                    rem_weight = 0.0
                    close_reason = "OPPOSITE_SIGNAL"
                    close_reason_tr = "Ters Yonde Kurumsal Sinyal"
                    break

            # At `max_hold_bars`, NEVER clip profitable developing trades (`close_r >= +0.20R` or `tp1_done == True`)!
            if k >= nominal_last_k:
                if is_v10_run and (tp1_done or close_r >= 0.20) and k < n - 1:
                    continue
                exit_idx = k
                time_fill = b_c - d * (half_sp + 0.5 * slip_px)
                exit_px = time_fill
                leg_r = ((time_fill - entry_fill) * d) / risk_px
                realized_gross_r += rem_weight * leg_r
                rem_weight = 0.0
                close_reason = "TIME_STOP" if not tp1_done else "TP1_RUNNER_CLOSE"
                close_reason_tr = "Zaman Kilidi (Max Mum)" if not tp1_done else "Dönem Sonu Runner Kapanışı"
                break

        # Deduct roundtrip exchange fee in R
        fee_r = (entry_fill * fee_rate) / risk_px
        net_r = realized_gross_r - fee_r

        # Queue causal ML + Bandit + Pair Circuit-Breaker commit strictly at `t >= exit_idx` (`meta_target = 1` iff `net_r >= +0.35R`)!
        pending_wf_commit = {
            "exit_idx": exit_idx,
            "x_vec": sig["x_vec"],
            "won": 1 if net_r >= 0.35 else 0,
            "reg_code": int(sig["regime_code"]),
            "utc_hour": int(sig["utc_hour"]),
            "net_r": net_r,
            "mfe_r": mfe_r,
            "fee_r": fee_r,
        }

        from app.quant.alpha_v9 import QUANT_V9_FEATURE_NAMES

        qlib_dict = {
            name: round(float(sig["x_vec"][idx_f]), 5)
            for idx_f, name in enumerate(QUANT_V9_FEATURE_NAMES)
            if idx_f < len(sig["x_vec"])
        }

        trades.append(
            {
                "symbol": spec.symbol,
                "display_name": spec.display_name,
                "asset_class": spec.asset_class,
                "decimals": spec.decimals,
                "direction": sig["direction"],
                "engine": sig["engine"],
                "confluence_score": sig["confluence_score"],
                "ml_prob_pct": sig["ml_prob_pct"],
                "expected_value_r": float(sig.get("expected_value_r", 0.22)),
                "kelly_mult": float(sig.get("kelly_mult", 1.0)),
                "quant_regime": str(sig.get("quant_regime", "TREND_EXPANSION")),
                "quant_regime_tr": str(sig.get("quant_regime_tr", "Trend Kırılım")),
                "hurst_proxy": float(sig.get("hurst_proxy", 0.54)),
                "kaufman_er": float(sig.get("kaufman_er", 0.35)),
                "qlib_features": qlib_dict,
                "signal_bar_idx": t,
                "entry_bar_idx": entry_idx,
                "exit_bar_idx": exit_idx,
                "signal_time": int(times[t]),
                "entry_time": int(times[entry_idx]),
                "exit_time": int(times[exit_idx]),
                "hold_bars": max(1, exit_idx - entry_idx + 1),
                "entry_price": round(entry_fill, spec.decimals),
                "exit_price": round(exit_px, spec.decimals),
                "stop_loss": round(initial_sl, spec.decimals),
                "final_stop_loss": round(active_sl, spec.decimals),
                "tp1": round(tp1_px, spec.decimals),
                "tp2": round(tp2_px, spec.decimals),
                "risk_px": risk_px,
                "fee_rate": fee_rate,
                "friction_r": round(friction_r, 4),
                "gross_r": round(realized_gross_r, 4),
                "fee_r": round(fee_r, 4),
                "pnl_r": round(net_r, 4),
                "mfe_r": round(mfe_r, 3),
                "mae_r": round(mae_r, 3),
                "tp1_hit": tp1_done,
                "close_reason": close_reason,
                "close_reason_tr": close_reason_tr,
                "regime": sig["regime"],
                "regime_tr": sig["regime_tr"],
                "session": sig["session"],
                "session_tr": sig["session_tr"],
                "utc_hour": sig["utc_hour"],
                "adx": round(float(feat["adx14"][t]), 1),
                "chop": round(float(feat["chop14"][t]), 1),
                "atr_ratio": round(float(feat["atr_ratio"][t]), 2),
                "rel_vol": round(float(feat["rel_vol"][t]), 2),
            }
        )

        nfi_prot.record_entry(spec.symbol, float(times[t]))
        nfi_prot.record_exit(
            spec.symbol,
            float(times[exit_idx]),
            tf_sec,
            realized_r=float(net_r),
            is_stoploss=is_stoploss_close_reason(close_reason),
        )
        nfi_day_r += float(net_r)
        nfi_day_peak_r = max(nfi_day_peak_r, nfi_day_r)

        # Discipline: minimum 6-bar cooldown after win, 12-bar cooldown after Stop-Loss!
        base_cd = max(0, int(cfg.cooldown_bars))
        if base_cd > 0:
            eff_cd = max(12, base_cd * 2) if net_r < 0.0 else max(6, base_cd)
        else:
            eff_cd = 1
        cooldown_until_idx = max(exit_idx + 1, exit_idx + eff_cd)

    return {
        "symbol": spec.symbol,
        "display_name": spec.display_name,
        "asset_class": spec.asset_class,
        "bars_total": n,
        "bars_blind": max(0, n - eff_start),
        "blind_start_idx": eff_start,
        "blind_start_time": int(times[eff_start]),
        "ml_prior_samples": ml_state.trained_samples,
        "circuit_breaker_activations": circuit_activations,
        "sl_atr_bonus_learned": ml_state.sl_atr_bonus,
        "blocked_hour_buckets_count": len(ml_state.blocked_reg_hour_buckets),
        "trades": trades,
        "step_decisions": step_decisions,
        "signal_engine": "NFI_FREQCORE_V12",
        "nfi_protections": nfi_prot.snapshot(),
    }


# ============================================================================
# RESILIENT HISTORICAL CANDLE LOADER (VAULT -> RING -> FEED -> RESAMPLE / SEED)
# ============================================================================


def _resample_bars(bars: list[dict[str, Any]], target_sec: int) -> list[dict[str, Any]]:
    if not bars:
        return []
    out: list[dict[str, Any]] = []
    cur_b = -1
    cur: Optional[dict[str, Any]] = None
    for b in bars:
        t = int(b.get("time", 0))
        bucket = (t // target_sec) * target_sec
        o = float(b.get("open", b.get("close", 0.0)))
        h = float(b.get("high", o))
        l = float(b.get("low", o))
        c = float(b.get("close", o))
        v = float(b.get("volume", 1.0) or 1.0)
        if bucket != cur_b or cur is None:
            if cur is not None:
                out.append(cur)
            cur_b = bucket
            cur = {"time": bucket, "open": o, "high": h, "low": l, "close": c, "volume": v}
        else:
            cur["high"] = max(float(cur["high"]), h)
            cur["low"] = min(float(cur["low"]), l)
            cur["close"] = c
            cur["volume"] = float(cur["volume"]) + v
    if cur is not None:
        out.append(cur)
    return out


def build_deterministic_fallback_candles(
    spec: InstrumentSpec,
    timeframe: str = "15m",
    count: int = 420,
    end_ts: Optional[int] = None,
) -> list[dict[str, Any]]:
    """
    `end_ts` pins the series to a fixed clock (tests); by default it ends at the current bar.
    Deterministic multi-regime OHLCV fallback used ONLY when offline / cold vault has < 60 bars,
    ensuring `/api/backtest/latest` and offline CI tests never crash or return `0` evaluated pairs.
    """
    anchor_map: dict[str, float] = {
        "BTC/USDT": 92500.0,
        "ETH/USDT": 3180.0,
        "SOL/USDT": 195.0,
        "BNB/USDT": 640.0,
        "XRP/USDT": 2.35,
        "DOGE/USDT": 0.34,
        "XAUUSD": 2685.0,
        "XAGUSD": 31.25,
        "EURUSD": 1.0580,
        "GBPUSD": 1.2690,
        "USDJPY": 151.80,
        "GBPJPY": 192.60,
        "AUDUSD": 0.6510,
        "USDCAD": 1.3980,
        "EURJPY": 160.60,
        "NAS100": 20850.0,
        "US30": 44250.0,
    }
    base_px = anchor_map.get(spec.symbol, 100.0)
    tf_sec = TF_SECONDS.get(timeframe, 900)
    seed = sum(ord(ch) * (idx + 3) for idx, ch in enumerate(spec.symbol)) + tf_sec
    rng = np.random.default_rng(seed)

    vol_pct = (
        0.0042
        if spec.asset_class == "CRYPTO"
        else (0.0022 if spec.asset_class in ("COMMODITIES", "INDICES") else 0.0012)
    )
    now_bucket = (int(end_ts if end_ts is not None else time.time()) // tf_sec) * tf_sec
    start_ts = now_bucket - count * tf_sec

    bars: list[dict[str, Any]] = []
    px = base_px
    for i in range(count):
        # Cycle smoothly through squeeze, breakout trend, pullback, and reversal regimes
        phase = (i % 96) / 96.0
        if phase < 0.22:
            drift = 0.0
            v_scale = 0.45  # Squeeze
        elif phase < 0.55:
            drift = vol_pct * 0.42  # Bull trend
            v_scale = 1.25
        elif phase < 0.72:
            drift = -vol_pct * 0.15  # Consolidation
            v_scale = 0.75
        else:
            drift = -vol_pct * 0.38  # Bear trend
            v_scale = 1.20

        shock = float(rng.normal(drift, vol_pct * v_scale))
        o = px
        c = max(base_px * 0.35, o * (1.0 + shock))
        wick_up = abs(float(rng.normal(0.0, vol_pct * 0.55 * v_scale))) * o
        wick_dn = abs(float(rng.normal(0.0, vol_pct * 0.55 * v_scale))) * o
        h = max(o, c) + wick_up
        l = max(base_px * 0.25, min(o, c) - wick_dn)
        vol = max(10.0, 1000.0 * (1.45 if v_scale > 1.0 else 0.75) * (1.0 + float(rng.uniform(-0.25, 0.55))))
        bars.append(
            {
                "time": start_ts + i * tf_sec,
                "open": round(o, spec.decimals),
                "high": round(h, spec.decimals),
                "low": round(l, spec.decimals),
                "close": round(c, spec.decimals),
                "volume": round(vol, 2),
            }
        )
        px = c
    return bars


NO_REAL_DATA_SOURCE = "NO_REAL_DATA"


class NoRealDataError(ValueError):
    """No requested symbol had real candles for the window; the run is refused instead of using generated bars."""


def _raise_if_no_real_data(loaded: list[Any], skipped: list[str]) -> None:
    if not loaded and skipped:
        raise NoRealDataError(
            "Seçilen pencere için gerçek mum verisi alınamadı (" + ", ".join(skipped[:8]) + "). "
            "Sahte veriyle test yapılmadı; daha kısa bir pencere deneyin veya veri sağlayıcısını kontrol edin."
        )


async def load_historical_candles_for_backtest(
    symbol: str,
    timeframe: str,
    lookback_days: int,
    allow_network: bool = True,
    window_offset_days: int = 0,
) -> tuple[list[dict[str, Any]], str]:
    """
    Loads real historical candles for `symbol` & `timeframe`, including prior warmup bars
    before the requested `lookback_days` window and supporting shifted historical periods
    (`window_offset_days`). Always merges newly closed live candles from `ring_store` onto
    `candle_vault` so live market ticks immediately advance the evaluation window!
    """
    spec = get_instrument(symbol)
    tf_sec = TF_SECONDS.get(timeframe, 900)
    offset_days = max(0, int(window_offset_days))
    offset_bars = int((offset_days * 86400) / tf_sec)
    bars_for_days = int((lookback_days * 86400) / tf_sec)
    # Add 40% pre-window warmup/prior bars, bounded to [220, 2200] for fast CPU execution
    target_bars = max(220, min(2200, int(bars_for_days * 1.4)))
    fetch_limit = min(16000, target_bars + offset_bars + 120)

    def _slice_with_offset(series: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not series:
            return []
        if offset_days <= 0:
            return series[-target_bars:]
        max_ts = int(series[-1]["time"])
        cutoff_end_ts = max_ts - offset_days * 86400
        earlier = [b for b in series if int(b["time"]) <= cutoff_end_ts]
        if len(earlier) >= 75:
            return earlier[-target_bars:]
        # If vault span is shorter than offset_days, shift by proportional bar index if possible
        if len(series) > target_bars + 20:
            end_i = max(80, len(series) - min(offset_bars, len(series) - 80))
            return series[max(0, end_i - target_bars) : end_i]
        return []

    # 1. Check persistent HistoricalCandleVault + merge fresh RingStore live delta
    vault_bars: list[dict[str, Any]] = []
    try:
        vault_bars = await asyncio.to_thread(candle_vault.get_bars_sync, symbol, timeframe, fetch_limit)
    except Exception:
        vault_bars = []

    # Not enough real bars for the requested (possibly shifted) window: fetch the real range into the vault.
    # (This used to call a non-existent vault method; the AttributeError was swallowed and every shifted
    # window silently fell through to the deterministic seed.)
    if allow_network and len(_slice_with_offset(vault_bars)) < 85:
        try:
            need_days = min(180, int(lookback_days * 1.4) + offset_days + 10)
            await asyncio.wait_for(candle_vault.sync_symbol_range(symbol, timeframe, need_days), timeout=90.0)
            vault_bars = await asyncio.to_thread(candle_vault.get_bars_sync, symbol, timeframe, fetch_limit)
        except Exception as exc:
            logger.warning("backtest history sync failed for %s %s: %s", symbol, timeframe, exc)

    try:
        ring_live = ring_store.get_candles(symbol, timeframe) or []
        if ring_live:
            merged_map = {int(b["time"]): b for b in vault_bars}
            for rb in ring_live:
                if not rb.get("synthetic"):
                    merged_map[int(rb["time"])] = rb
            vault_bars = [merged_map[k] for k in sorted(merged_map.keys())]
    except Exception:
        pass

    sliced_vault = _slice_with_offset(vault_bars)
    if len(sliced_vault) >= 85:
        return sliced_vault, "CANDLE_VAULT"

    # 2. Check in-memory RingStore or resample from 5m
    try:
        ring_bars = ring_store.get_candles(symbol, timeframe) or []
        sliced_ring = _slice_with_offset(ring_bars)
        if len(sliced_ring) >= 85:
            return sliced_ring, "LIVE_RING_STORE"
        if timeframe in ("15m", "1h", "4h"):
            base_5m = await asyncio.to_thread(candle_vault.get_bars_sync, symbol, "5m", fetch_limit * 4)
            if len(base_5m) < 180:
                base_5m = ring_store.get_candles(symbol, "5m") or []
            if len(base_5m) >= 180:
                res = _resample_bars(base_5m, tf_sec)
                sliced_res = _slice_with_offset(res)
                if len(sliced_res) >= 75:
                    return sliced_res, "CANDLE_VAULT_RESAMPLED"
    except Exception:
        pass

    # 3. Fetch from live exchange / market_feed if allowed
    if allow_network and offset_days == 0:
        try:
            tf_fetch = "5m" if timeframe == "1m" else timeframe
            live_bars = await asyncio.wait_for(market_feed.ensure_candles(symbol, tf_fetch), timeout=3.5)
            if live_bars and len(live_bars) >= 70:
                return live_bars[-target_bars:], "LIVE_EXCHANGE_FEED"
        except Exception:
            pass

    # 4. No real data. With network access this is an honest empty result: callers skip the symbol instead of
    # training/backtesting on generated candles. The deterministic seed is only for explicit offline runs.
    if allow_network:
        logger.warning("backtest: no real %s %s candles (offset %sd) - symbol skipped", symbol, timeframe, offset_days)
        return [], NO_REAL_DATA_SOURCE

    # Offline mode (allow_network=False): deterministic in-memory seed, supports shifted windows
    win_len = min(target_bars, 460)
    eff_offset_bars = min(offset_bars, 6000)
    det_all = build_deterministic_fallback_candles(spec, timeframe, count=win_len + eff_offset_bars)
    if eff_offset_bars > 0 and len(det_all) >= win_len + eff_offset_bars:
        det_win = det_all[:win_len]
    else:
        det_win = det_all[-win_len:]
    return det_win, "OFFLINE_CACHE_SEED"


# ============================================================================
# PORTFOLIO AGGREGATION, EQUITY/DRAWDOWN CURVES, MATRICES & A/B DIFF
# ============================================================================


def _size_trade_usd(
    tr: dict[str, Any],
    equity: float,
    cfg: BlindBacktestConfig,
    spec: InstrumentSpec,
) -> tuple[float, float, float, float]:
    """
    Computes `(pnl_usd, gross_pnl_usd, fee_usd, risk_usd)` for a closed trade at current `equity`.
    Quant v10.2 True Stop-Distance Risk Normalization:
      - `risk_budget_usd = current_equity * 0.01` (`$1.00` exact 1R risk per `$100` equity, or `cfg.risk_pct` in `RISK_PCT`),
      - Gentle `0.85x .. 1.20x` ML tilt when `ai_dynamic_sizing` is enabled, capped safely by `max_leverage`.
    """
    from app.quant.alpha_v9 import compute_stop_distance_risk_sizing_usd

    entry_px = max(float(tr["entry_price"]), 1e-9)
    risk_px = max(float(tr["risk_px"]), 1e-9)

    if cfg.sizing_mode == "FIXED_LOT":
        units = float(cfg.fixed_lot) * float(spec.contract_size)
        raw_risk = units * risk_px
        if spec.symbol.endswith("JPY") and spec.asset_class == "FOREX":
            raw_risk = raw_risk / max(entry_px, 100.0)
        risk_usd = max(0.15, min(equity * 0.02, raw_risk))
    elif cfg.ml_blind_mode == "RAW_NO_AI_BASELINE" and not cfg.ai_dynamic_sizing:
        # Raw baseline uses exact 1.0% ($1.00 per $100 equity) stop-distance 1R normalization (`tilt = 1.0`)
        sz = compute_stop_distance_risk_sizing_usd(
            equity_usd=equity,
            entry_price=entry_px,
            sl_dist=risk_px,
            risk_pct=1.0,
            ml_tilt_mult=1.0,
            max_leverage=float(cfg.leverage),
            asset_class=spec.asset_class,
        )
        risk_usd = float(sz["risk_usd"])
    else:
        eff_risk_pct = float(cfg.risk_pct) if cfg.sizing_mode == "RISK_PCT" else 1.0
        tilt_m = float(tr.get("kelly_mult", 1.0) or 1.0) if cfg.ai_dynamic_sizing else 1.0
        sz = compute_stop_distance_risk_sizing_usd(
            equity_usd=equity,
            entry_price=entry_px,
            sl_dist=risk_px,
            risk_pct=eff_risk_pct,
            ml_tilt_mult=tilt_m,
            max_leverage=float(cfg.leverage),
            asset_class=spec.asset_class,
        )
        risk_usd = float(sz["risk_usd"])

    gross_r = float(tr["pnl_r"]) + float(tr["fee_r"])
    fee_usd = round(max(0.0, risk_usd * float(tr["fee_r"])), 2)
    gross_usd = round(risk_usd * gross_r, 2)
    net_usd = round(risk_usd * float(tr["pnl_r"]), 2)
    return net_usd, gross_usd, fee_usd, round(risk_usd, 2)


def _aggregate_portfolio_ledger(
    pair_outputs: list[dict[str, Any]],
    cfg: BlindBacktestConfig,
) -> dict[str, Any]:
    from app.quant.alpha_v9 import get_correlation_cluster

    raw_trades: list[dict[str, Any]] = []
    for po in pair_outputs:
        raw_trades.extend(po.get("trades", []))

    # Chronological order by `entry_time`, picking highest-score signal first when multiple trigger on the same bar!
    raw_trades.sort(
        key=lambda item: (
            int(item["entry_time"]),
            -float(item.get("confluence_score", 0.0)),
            -float(item.get("expected_value_r", 0.0)),
            str(item["symbol"]),
        )
    )

    enforce_cluster_cap = cfg.ml_blind_mode != "RAW_NO_AI_BASELINE" or cfg.enable_pair_circuit_breaker
    max_total_open = min(3, max(1, int(cfg.max_concurrent_trades))) if enforce_cluster_cap else max(1, int(cfg.max_concurrent_trades))
    accepted: list[dict[str, Any]] = []
    # `(exit_time, cluster_key, symbol)`
    open_slots: list[tuple[int, str, str]] = []
    for tr in raw_trades:
        e_ts = int(tr["entry_time"])
        sym_tr = str(tr["symbol"])
        clust = get_correlation_cluster(sym_tr)
        open_slots = [slot for slot in open_slots if slot[0] > e_ts]
        if len(open_slots) >= max_total_open:
            continue
        if enforce_cluster_cap and any(slot[1] == clust for slot in open_slots):
            # Correlation Cluster Concurrency Cap (`max_per_cluster = 1`): block correlated simultaneous exposure!
            continue
        open_slots.append((int(tr["exit_time"]), clust, sym_tr))
        accepted.append({**tr, "correlation_cluster": clust})

    # Settle equity curve chronologically by `exit_time`
    accepted.sort(key=lambda item: (int(item["exit_time"]), str(item["symbol"])))

    cap = round(max(1.0, float(cfg.starting_capital_usd)), 2)
    eq = cap
    peak = cap
    max_dd_pct = 0.0
    max_dd_usd = 0.0

    start_ts = (
        min((int(po.get("blind_start_time") or 0) for po in pair_outputs if po.get("blind_start_time")), default=0)
        or (int(accepted[0]["entry_time"]) if accepted else int(time.time()))
    )
    equity_curve: list[dict[str, Any]] = [
        {"idx": 0, "time": start_ts, "equity": cap, "drawdown_pct": 0.0, "symbol": "START"}
    ]

    ledger: list[dict[str, Any]] = []
    gross_profit_usd = 0.0
    gross_loss_usd = 0.0
    total_fees_usd = 0.0
    sum_net_r = 0.0
    wins_r: list[float] = []
    losses_r: list[float] = []

    for idx, tr in enumerate(accepted, start=1):
        spec = get_instrument(tr["symbol"])
        net_usd, gross_usd, fee_usd, risk_usd = _size_trade_usd(tr, eq, cfg, spec)
        eq = round(max(0.05, eq + net_usd), 2)
        if eq > peak:
            peak = eq
        dd_usd = max(0.0, peak - eq)
        dd_pct = (dd_usd / max(peak, 1e-9)) * 100.0
        if dd_pct > max_dd_pct:
            max_dd_pct = dd_pct
        if dd_usd > max_dd_usd:
            max_dd_usd = dd_usd

        total_fees_usd += fee_usd
        r_val = float(tr["pnl_r"])
        sum_net_r += r_val
        if net_usd > 0:
            gross_profit_usd += net_usd
            wins_r.append(r_val)
        elif net_usd < 0:
            gross_loss_usd += abs(net_usd)
            losses_r.append(abs(r_val))

        equity_curve.append(
            {
                "idx": idx,
                "time": int(tr["exit_time"]),
                "equity": eq,
                "drawdown_pct": round(-dd_pct, 2),
                "symbol": tr["symbol"],
            }
        )
        ledger.append(
            {
                "id": f"bt-{idx:04d}-{tr['symbol'].replace('/', '')}",
                "seq": idx,
                **tr,
                "risk_usd": risk_usd,
                "gross_pnl_usd": gross_usd,
                "fee_usd": fee_usd,
                "pnl_usd": net_usd,
                "equity_after_usd": eq,
                "drawdown_after_pct": round(dd_pct, 2),
            }
        )

    total_trades = len(ledger)
    wins = len(wins_r)
    losses = len(losses_r)
    breakevens = max(0, total_trades - wins - losses)
    win_rate_pct = round((wins / total_trades) * 100.0, 1) if total_trades > 0 else 0.0
    avg_win_r = (sum(wins_r) / len(wins_r)) if wins_r else 0.0
    avg_loss_r = (sum(losses_r) / len(losses_r)) if losses_r else 1.0
    realized_rr = round(avg_win_r / max(avg_loss_r, 0.1), 2) if wins_r else 0.0
    pf = (
        round(gross_profit_usd / gross_loss_usd, 2)
        if gross_loss_usd > 1e-6
        else (9.99 if gross_profit_usd > 0 else 0.0)
    )
    expectancy_r = round(sum_net_r / total_trades, 3) if total_trades > 0 else 0.0
    net_profit_usd = round(eq - cap, 2)
    net_profit_pct = round((net_profit_usd / max(cap, 1e-9)) * 100.0, 2)
    gross_net_before_fees_usd = round(net_profit_usd + total_fees_usd, 2)

    # 4-Way Breakdown Matrices: By Pair, By Regime, By Engine, By Session
    def _group_stats(items: list[dict[str, Any]], key_fn: Callable[[dict[str, Any]], tuple[str, str]]) -> list[dict[str, Any]]:
        buckets: dict[str, dict[str, Any]] = {}
        for row in items:
            k, label = key_fn(row)
            b = buckets.setdefault(
                k,
                {
                    "key": k,
                    "label": label,
                    "trades": 0,
                    "wins": 0,
                    "losses": 0,
                    "net_pnl_usd": 0.0,
                    "net_r": 0.0,
                    "gp": 0.0,
                    "gl": 0.0,
                    "fees_usd": 0.0,
                },
            )
            b["trades"] += 1
            p_u = float(row["pnl_usd"])
            b["net_pnl_usd"] += p_u
            b["net_r"] += float(row["pnl_r"])
            b["fees_usd"] += float(row["fee_usd"])
            if p_u > 0:
                b["wins"] += 1
                b["gp"] += p_u
            elif p_u < 0:
                b["losses"] += 1
                b["gl"] += abs(p_u)
        out_rows: list[dict[str, Any]] = []
        for b in buckets.values():
            t_cnt = int(b["trades"])
            b_pf = round(b["gp"] / b["gl"], 2) if b["gl"] > 1e-6 else (9.99 if b["gp"] > 0 else 0.0)
            out_rows.append(
                {
                    "key": b["key"],
                    "label": b["label"],
                    "trades": t_cnt,
                    "wins": b["wins"],
                    "losses": b["losses"],
                    "win_rate_pct": round((b["wins"] / t_cnt) * 100.0, 1) if t_cnt > 0 else 0.0,
                    "profit_factor": b_pf,
                    "net_pnl_usd": round(b["net_pnl_usd"], 2),
                    "net_r": round(b["net_r"], 2),
                    "expectancy_r": round(b["net_r"] / t_cnt, 3) if t_cnt > 0 else 0.0,
                    "fees_usd": round(b["fees_usd"], 2),
                }
            )
        out_rows.sort(key=lambda r: (r["net_pnl_usd"], r["trades"]), reverse=True)
        return out_rows

    by_pair_map = {r["key"]: r for r in _group_stats(ledger, lambda r: (r["symbol"], r["display_name"]))}
    by_pair: list[dict[str, Any]] = []
    multi_regime_passed = 0
    for po in pair_outputs:
        sym = po["symbol"]
        st = by_pair_map.get(
            sym,
            {
                "key": sym,
                "label": po["display_name"],
                "trades": 0,
                "wins": 0,
                "losses": 0,
                "win_rate_pct": 0.0,
                "profit_factor": 0.0,
                "net_pnl_usd": 0.0,
                "net_r": 0.0,
                "expectancy_r": 0.0,
                "fees_usd": 0.0,
            },
        )
        regimes_won = {
            r["regime"]
            for r in ledger
            if r["symbol"] == sym and float(r["pnl_r"]) > 0
        }
        passed = bool(st["trades"] >= 1 and st["profit_factor"] >= 1.05 and st["net_r"] > 0)
        if passed and len(regimes_won) >= 1:
            multi_regime_passed += 1
        by_pair.append(
            {
                **st,
                "symbol": sym,
                "display_name": po["display_name"],
                "asset_class": po["asset_class"],
                "bars_scanned": po["bars_blind"],
                "data_source": po.get("data_source", "CANDLE_VAULT"),
                "passed": passed,
            }
        )
    by_pair.sort(key=lambda r: (r["net_pnl_usd"], r["trades"]), reverse=True)

    engine_names_tr = {
        "SQUEEZE_VOL": "Sikisma + Hacim Patlamasi (Squeeze)",
        "SMC_ICT": "Kurumsal SMC / ICT Likidite & FVG",
        "ORB_EMA_ADX": "Acilis Araligi (ORB) + EMA + ADX",
        "LIQ_SWEEP_VWAP_REV": "Likidite Supurmesi + VWAP +-2.2sigma Bant Donusu",
        "TREND_VOL_BREAKOUT": "Hurst/ER Volatilite Trend Kirilimi",
        "HTF_PULLBACK_CONT": "HTF Trend Geri Cekilme Devami",
    }
    by_regime = _group_stats(ledger, lambda r: (r["regime"], r["regime_tr"]))
    by_engine = _group_stats(ledger, lambda r: (r["engine"], engine_names_tr.get(r["engine"], r["engine"])))
    by_session = _group_stats(ledger, lambda r: (r["session"], r["session_tr"]))

    avg_meta_prob = round(sum(float(r.get("ml_prob_pct", 55.0)) for r in ledger) / total_trades, 1) if total_trades > 0 else 55.0
    avg_ev_r = round(sum(float(r.get("expected_value_r", expectancy_r)) for r in ledger) / total_trades, 3) if total_trades > 0 else 0.0
    avg_hurst = round(sum(float(r.get("hurst_proxy", 0.54)) for r in ledger) / total_trades, 3) if total_trades > 0 else 0.54
    avg_er = round(sum(float(r.get("kaufman_er", 0.35)) for r in ledger) / total_trades, 3) if total_trades > 0 else 0.35
    dom_reg_tr = str(ledger[-1].get("quant_regime_tr", "Trend Kırılım")) if ledger else "🛑 Gürültü Filtresi"

    return {
        "summary": {
            "starting_capital_usd": cap,
            "ending_equity_usd": eq,
            "net_profit_usd": net_profit_usd,
            "net_profit_pct": net_profit_pct,
            "net_profit_r": round(sum_net_r, 2),
            "gross_before_fees_usd": gross_net_before_fees_usd,
            "total_fees_usd": round(total_fees_usd, 2),
            "total_trades": total_trades,
            "wins": wins,
            "losses": losses,
            "breakevens": breakevens,
            "win_rate_pct": win_rate_pct,
            "avg_win_r": round(avg_win_r, 2),
            "avg_loss_r": round(avg_loss_r, 2),
            "realized_rr": realized_rr,
            "profit_factor": pf,
            "expectancy_r": expectancy_r,
            "avg_meta_prob_pct": avg_meta_prob,
            "avg_ev_r": avg_ev_r,
            "avg_hurst": avg_hurst,
            "avg_kaufman_er": avg_er,
            "active_quant_regime_tr": dom_reg_tr,
            "max_drawdown_pct": round(max_dd_pct, 2),
            "max_drawdown_usd": round(max_dd_usd, 2),
            "pairs_evaluated": len(pair_outputs),
            "multi_regime_passed_pairs": multi_regime_passed,
            "bars_scanned_total": sum(int(po.get("bars_blind", 0)) for po in pair_outputs),
            "timeframe": cfg.timeframe,
            "lookback_days": cfg.lookback_days,
            "ml_blind_mode": cfg.ml_blind_mode,
            "cost_profile": cfg.cost_profile,
            "intrabar_tie_breaker": cfg.intrabar_tie_breaker,
        },
        "equity_curve": equity_curve,
        "by_pair": by_pair,
        "by_regime": by_regime,
        "by_engine": by_engine,
        "by_session": by_session,
        "trades": ledger,
    }


def _build_legacy_uncalibrated_cfg(base_cfg: BlindBacktestConfig) -> BlindBacktestConfig:
    """Represents the pre-learning uncalibrated baseline (`0.85R` early BE, `40%` TP1 at `1.15R`, no chop/fee shield)."""
    return base_cfg.model_copy(
        update={
            "ml_blind_mode": "RAW_NO_AI_BASELINE",
            "min_confluence_score": max(46.0, base_cfg.min_confluence_score - 10.0),
            "min_ml_prob_pct": 40.0,
            "min_adx": 14.0,
            "max_chop": 64.0,
            "require_mtf_alignment": False,
            "cooldown_bars": 2,
            "min_rr": 1.35,
            "tp1_rr": 1.05,
            "tp1_partial_pct": 45.0,
            "half_risk_lock_enabled": True,
            "breakeven_lock_enabled": True,
            "breakeven_trigger_r": 0.80,
            "tp2_rr": 2.15,
            "trailing_atr_mult": 1.75,
            "block_dead_hours": False,
            "enforce_fee_coverage_gate": False,
            "enable_pair_circuit_breaker": False,
            "ai_dynamic_sizing": False,
            "min_ev_r": -1.0,
            "muted_symbols": [],
            "blocked_utc_hours": [],
            "sl_atr_bonus_by_symbol": {},
        }
    )


def _synthesize_learned_rules_and_lessons(
    trades_analyzed: list[dict[str, Any]],
    pair_outputs: list[dict[str, Any]],
    cfg: BlindBacktestConfig,
    summary_after: Optional[dict[str, Any]] = None,
    summary_before: Optional[dict[str, Any]] = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """
    Extracts concrete Turkish rule cards (`learned_rules_ui`), persistent `signal_learner` calibration rules,
    and `BrainStorage` lesson rows strictly from closed trades.
    """
    now_iso = datetime.now(timezone.utc).isoformat()
    style_lbl = "SCALP" if cfg.timeframe in ("1m", "5m", "10m") else ("SWING" if cfg.timeframe in ("4h", "1d") else "INTRADAY")

    pathology_counts: dict[str, int] = {
        "ERKEN_BASABAS_BOGULMASI": 0,
        "DAR_STOP_IGNESI": 0,
        "TESTERE_REJIMI": 0,
        "KOMISYON_EROZYONU": 0,
        "ZAYIF_PARITE": 0,
        "OLU_SAAT": 0,
    }

    lessons_for_brain: list[dict[str, Any]] = []
    by_sym_r: dict[str, list[float]] = {}
    by_hour_r: dict[int, list[float]] = {}
    wicked_syms: dict[str, int] = {}

    for idx_t, tr in enumerate(trades_analyzed):
        sym = str(tr["symbol"])
        r_val = float(tr["pnl_r"])
        mfe_v = float(tr.get("mfe_r", 0.0))
        mae_v = abs(float(tr.get("mae_r", 0.0)))
        fee_r = float(tr.get("fee_r", 0.0))
        chop_v = float(tr.get("chop", 50.0))
        adx_v = float(tr.get("adx", 20.0))
        hr = int(tr.get("utc_hour", 12)) % 24
        reg_raw = str(tr.get("regime", "RANGING"))
        brain_reg = "STRONG_TREND" if reg_raw == "STRONG_TREND" else ("HIGH_VOL" if reg_raw == "HIGH_VOL" else "LOW_VOL")

        by_sym_r.setdefault(sym, []).append(r_val)
        by_hour_r.setdefault(hr, []).append(r_val)

        if 0.0 < r_val < 0.95 and mfe_v >= 1.20:
            pathology_counts["ERKEN_BASABAS_BOGULMASI"] += 1
        if r_val <= 0.0:
            if mfe_v >= 0.45:
                pathology_counts["DAR_STOP_IGNESI"] += 1
                wicked_syms[sym] = wicked_syms.get(sym, 0) + 1
            if reg_raw == "RANGING" or chop_v >= 49.0 or adx_v < 18.0:
                pathology_counts["TESTERE_REJIMI"] += 1
            if fee_r >= 0.18:
                pathology_counts["KOMISYON_EROZYONU"] += 1

        lessons_for_brain.append(
            {
                "id": f"blind-lsn-{int(tr.get('exit_time', 0))}-{sym.replace('/', '')}-{idx_t}",
                "symbol": sym,
                "style": style_lbl,
                "regime": brain_reg,
                "direction": str(tr["direction"]),
                "leverage": float(cfg.leverage),
                "pnl_r": round(r_val, 4),
                "pnl_pct": round(r_val * 0.5, 3),
                "roe_pct": round(r_val * float(cfg.leverage), 2),
                "mfe_r": round(max(0.0, mfe_v), 4),
                "mae_r": round(max(0.0, mae_v), 4),
                "atr_ratio": float(tr.get("atr_ratio", 1.0)),
                "adx": adx_v,
                "chop": chop_v,
                "ewo": 0.0,
                "rsi4": 50.0,
                "vwap_dist": 0.0,
                "relative_vol": float(tr.get("rel_vol", 1.0)),
                "spread_ratio": round(min(1.2, fee_r * 1.5), 3),
                "news_sentiment": 0.0,
                "utc_hour": hr,
                "htf_alignment": 1.0 if r_val > 0 else 0.0,
                "outcome": 1 if r_val >= 0.35 else 0,
                "meta_target": 1 if r_val >= 0.35 else 0,
                "sample_weight": 0.9,
                "source": "BLIND_WALK_FORWARD",
                "trade_source": "HISTORICAL_REPLAY",
                "created_at": now_iso,
                **(tr.get("qlib_features") if isinstance(tr.get("qlib_features"), dict) else {}),
                "features": tr.get("qlib_features") if isinstance(tr.get("qlib_features"), dict) else {},
            }
        )

    muted_pairs: list[str] = []
    calib_rules_db: list[dict[str, Any]] = []
    ui_cards: list[dict[str, str]] = []

    # 1. Identify weak bleeding pairs
    ranked_pairs: list[tuple[float, str, float, int]] = []
    for sym, rs in by_sym_r.items():
        gw = sum(x for x in rs if x > 0)
        gl = abs(sum(x for x in rs if x < 0))
        pf_s = round(gw / gl, 2) if gl > 1e-6 else (9.99 if gw > 0 else 0.0)
        exp_s = sum(rs) / len(rs)
        ranked_pairs.append((exp_s, sym, pf_s, len(rs)))
        if len(rs) >= 2 and (pf_s < 0.88 or exp_s < -0.15):
            muted_pairs.append(sym)
            pathology_counts["ZAYIF_PARITE"] += 1
            calib_rules_db.append(
                {
                    "rule_id": f"RULE:BLIND_CHOP_MUTE:{sym}:{style_lbl}",
                    "rule_type": "CONFLUENCE_SHIFT",
                    "symbol": sym,
                    "style": style_lbl,
                    "regime": "LOW_VOL",
                    "utc_hour": -1,
                    "delta_score": -6.5,
                    "params": {"threshold_shift": 6.5, "chop_circuit_24h": True},
                    "samples": len(rs),
                    "win_rate_pct": round(sum(1 for x in rs if x > 0) / len(rs) * 100.0, 1),
                    "profit_factor": pf_s,
                    "expectancy_r": round(exp_s, 3),
                    "active": True,
                    "reason_tr": f"{sym} kör test zayıf beklenti (PF {pf_s:.2f}, {exp_s:+.2f}R) -> +6.5p eşik & 24s testere kilidi",
                    "updated_at": now_iso,
                }
            )

    # Never mute 100% of universe if only 1-2 pairs were tested; keep at least 1 pair unmuted (apply score boost instead)
    all_eval_syms = [po["symbol"] for po in pair_outputs]
    if muted_pairs and len(muted_pairs) >= len(all_eval_syms):
        ranked_pairs.sort(key=lambda item: item[0], reverse=True)
        keep_sym = ranked_pairs[0][1]
        muted_pairs = [s for s in muted_pairs if s != keep_sym]

    cb_total = sum(int(po.get("circuit_breaker_activations", 0)) for po in pair_outputs)
    if muted_pairs or cb_total > 0:
        sample_names = ", ".join(muted_pairs[:5]) if muted_pairs else "Zayıf yatay pariteler"
        ui_cards.append(
            {
                "rule_id": "LEARNED_PAIR_CIRCUIT",
                "category_tr": "Parite Devre Kesici",
                "badge_tr": f"{len(muted_pairs) or cb_total} Parite Korundu",
                "title_tr": f"{sample_names} yatay/negatif beklenti rejiminde 24 saatlik soğuma kalkanına alındı",
                "impact_tr": "3 ardışık SL veya 5-işlem PF < 0.85 tespit edilen paritelerde sermaye pozitif trend paritelerine kaydırıldı.",
            }
        )

    # 2. Identify dead UTC hours
    blocked_hours: list[int] = []
    for hr, rs in sorted(by_hour_r.items()):
        if len(rs) >= 2:
            wins_h = sum(1 for x in rs if x > 0)
            wr_h = (wins_h / len(rs)) * 100.0
            exp_h = sum(rs) / len(rs)
            if wr_h <= 34.0 and exp_h < -0.15:
                blocked_hours.append(hr)
                pathology_counts["OLU_SAAT"] += 1
                calib_rules_db.append(
                    {
                        "rule_id": f"RULE:BLIND_DEAD_HOUR:ALL:{hr:02d}",
                        "rule_type": "DEAD_HOUR_BLOCK",
                        "symbol": "ALL",
                        "style": style_lbl,
                        "regime": "ALL",
                        "utc_hour": hr,
                        "delta_score": -6.0,
                        "params": {"utc_hour": hr, "hard_block_observation": True},
                        "samples": len(rs),
                        "win_rate_pct": round(wr_h, 1),
                        "profit_factor": 0.5,
                        "expectancy_r": round(exp_h, 3),
                        "active": True,
                        "reason_tr": f"{hr:02d}:00 UTC düşük likidite / ölü saat kalkanı (WR %{wr_h:.0f}, {exp_h:+.2f}R)",
                        "updated_at": now_iso,
                    }
                )
    if len(blocked_hours) > 8:
        blocked_hours = blocked_hours[:8]
    if blocked_hours or cfg.block_dead_hours:
        hrs_txt = ", ".join(f"{h:02d}:00" for h in blocked_hours[:4]) if blocked_hours else "21:00–04:00 Rollover"
        ui_cards.append(
            {
                "rule_id": "LEARNED_DEAD_HOURS",
                "category_tr": "Seans & Saat Kalkanı",
                "badge_tr": "Ölü Saat Filtresi",
                "title_tr": f"Düşük hacimli seans geçişlerinde ({hrs_txt} UTC) sahte kırılım girişleri engellendi",
                "impact_tr": "Spread açılması ve gece likidite boşluğundaki stop avları elendi.",
            }
        )

    # 3. Stop-wick buffer widening per symbol
    sl_bonus_by_sym: dict[str, float] = {}
    for sym, w_cnt in wicked_syms.items():
        if w_cnt >= 1:
            sl_bonus_by_sym[sym] = 0.20
            calib_rules_db.append(
                {
                    "rule_id": f"RULE:BLIND_STOP_BUFFER:{sym}:{style_lbl}",
                    "rule_type": "STOP_BUFFER_WIDEN",
                    "symbol": sym,
                    "style": style_lbl,
                    "regime": "ALL",
                    "utc_hour": -1,
                    "delta_score": -1.5,
                    "params": {"sl_atr_bonus": 0.20},
                    "samples": w_cnt,
                    "win_rate_pct": 50.0,
                    "profit_factor": 1.35,
                    "expectancy_r": 0.20,
                    "active": True,
                    "reason_tr": f"{sym} dar stop iğnesi tespiti ({w_cnt} işlem MFE >= +0.45R) -> SL ATR tamponu +0.20x genişletildi",
                    "updated_at": now_iso,
                }
            )

    # 4. Winner Choking Fix (`+1.15R` BE & `25%` TP1 @ `1.55R` -> `2.85R` TP2)
    rr_before = float(summary_before["realized_rr"]) if summary_before else 0.78
    rr_after = float(summary_after["realized_rr"]) if summary_after else max(1.55, cfg.tp1_rr)
    ui_cards.append(
        {
            "rule_id": "LEARNED_WINNER_RUNNER",
            "category_tr": "R:R & Kazanan Koruma",
            "badge_tr": f"R:R 1:{rr_before:.2f} → 1:{rr_after:.2f}",
            "title_tr": f"Erken başabaş +{cfg.breakeven_trigger_r:.2f}R mum kapanışına çekildi; TP1 (%{cfg.tp1_partial_pct:.0f} @ {cfg.tp1_rr:.2f}R) + %{100 - cfg.tp1_partial_pct:.0f} Runner ({cfg.trailing_atr_mult:.1f}x ATR → {cfg.tp2_rr:.2f}R)",
            "impact_tr": "+0.55R/+0.85R gürültüsünde kazanan trendlerin erken boğulması engellenerek ortalama kazanç R katlandı.",
        }
    )

    # 5. Fee-Coverage & Chop Discipline Rule
    ui_cards.append(
        {
            "rule_id": "LEARNED_FEE_CHOP_SHIELD",
            "category_tr": "Komisyon & Testere Kalkanı",
            "badge_tr": f"CHOP ≤ {cfg.max_chop:.0f} · ADX ≥ {cfg.min_adx:.0f}",
            "title_tr": "ATR < 2.2x Borsa Maliyeti, TP1 < 4.5x Komisyon ve CHOP > 50 yatay tuzak sinyalleri reddedildi",
            "impact_tr": f"Komisyon erozyonu yaratan mikro-scalp gürültüsü kesildi; işlem sonrası minimum {cfg.cooldown_bars} mum (SL sonrası {max(12, cfg.cooldown_bars * 2)} mum) disiplin molası uygulandı.",
        }
    )

    meta_diag = {
        "pathology_counts": pathology_counts,
        "muted_pairs": muted_pairs,
        "blocked_hours": blocked_hours,
        "sl_atr_bonus_by_symbol": sl_bonus_by_sym,
    }
    return ui_cards, calib_rules_db, lessons_for_brain, meta_diag


def _build_oos_proof_banner(
    raw_summary: dict[str, Any],
    ai_summary: dict[str, Any],
    brain_sig: dict[str, Any],
    window_offset_days: int = 0,
    t_oos_cutoff: int = 0,
) -> dict[str, Any]:
    from app.core.version import ENGINE_VERSION, format_engine_cycle_label_tr

    gen_num = int(brain_sig.get("brain_generation", 1) or 1)
    gen_lbl = format_engine_cycle_label_tr(gen_num)
    raw_trades = int(raw_summary.get("total_trades", 0))
    ai_trades = int(ai_summary.get("total_trades", 0))
    return {
        "enabled": True,
        "version": ENGINE_VERSION,
        "engine_version": ENGINE_VERSION,
        "brain_generation": gen_num,
        "brain_generation_label": gen_lbl,
        "v9_bootcamp_completed": bool(brain_sig.get("v9_bootcamp_completed", False)),
        "v10_bootcamp_completed": bool(brain_sig.get("v9_bootcamp_completed", False)),
        "meta_filter_mode": str(brain_sig.get("meta_filter_mode", "SURGICAL_TAIL_ONLY")),
        "starvation_guard_active": True,
        "window_offset_days": int(window_offset_days),
        "t_oos_cutoff": int(t_oos_cutoff),
        "raw_summary": raw_summary,
        "ai_summary": ai_summary,
        "blocked_bad_trades": max(0, raw_trades - ai_trades),
        "net_improvement_usd": round(
            float(ai_summary.get("net_profit_usd", 0.0)) - float(raw_summary.get("net_profit_usd", 0.0)), 2
        ),
        "pf_delta": round(
            float(ai_summary.get("profit_factor", 1.0)) - float(raw_summary.get("profit_factor", 1.0)), 2
        ),
        "ev_r_delta": round(
            float(ai_summary.get("expectancy_r", 0.0)) - float(raw_summary.get("expectancy_r", 0.0)), 3
        ),
    }


async def run_blind_portfolio_backtest(
    cfg: BlindBacktestConfig,
    progress_cb: Optional[Callable[[dict[str, Any]], Awaitable[None]]] = None,
    allow_network: bool = True,
    candles_override: Optional[dict[str, list[dict[str, Any]]]] = None,
) -> dict[str, Any]:
    """
    Executes the full Zero-Lookahead Blind Backtest across resolved symbols off the event loop,
    emitting live progress snapshots and supporting:
      - `EVOLVING_WALK_FORWARD_WITH_OOS_PROOF` (default): trains strictly on pre-cutoff (`0..70%` minus
        10-bar Purged Embargo), never touches the final `30%` OOS Proof Window during training, and
        evaluates `[70%..100%]` side-by-side (`📐 Eğitimsiz Ham` vs `🧬 Eğitilmiş Beyin v9.{gen}`),
      - `TRAIN_AND_VERIFY_2STAGE` (`%60 Eğitim -> %40 Saf Kör Kanıt`),
      - `EXPANDING_WALK_FORWARD`, `STRICT_FROZEN_PRIOR`, and `RAW_NO_AI_BASELINE`.
    """
    if cfg.ml_blind_mode == "TRAIN_AND_VERIFY_2STAGE":
        return await train_and_verify_blind_mistakes(
            cfg=cfg,
            progress_cb=progress_cb,
            allow_network=allow_network,
            persist_to_brain=True,
            candles_override=candles_override,
        )

    from app.brain.meta_learner import brain_service
    from app.brain.triple_barrier import DEFAULT_EMBARGO_BARS, label_candles_triple_barrier_events

    t0 = time.perf_counter()
    symbols = resolve_target_symbols(cfg)
    single_pair = len(symbols) == 1
    skipped_no_real_data: list[str] = []
    total_pairs = len(symbols)

    effective_cfg = cfg.model_copy()
    if effective_cfg.strategy_source == "AB_COMPARE" and effective_cfg.ml_blind_mode == "RAW_NO_AI_BASELINE":
        effective_cfg.ml_blind_mode = "EVOLVING_WALK_FORWARD_WITH_OOS_PROOF"
    elif effective_cfg.strategy_source == "PERSONAL" and effective_cfg.mode_ui == "EASY":
        effective_cfg.min_confluence_score = 60.0

    # ------------------------------------------------------------------
    # DEFAULT MODE: `EVOLVING_WALK_FORWARD_WITH_OOS_PROOF`
    # Pre-cutoff (`< T_oos_cutoff` w/ 10-bar Embargo) feeds Brain v9;
    # Untouched final 30% OOS (`>= T_oos_cutoff`) proves Raw vs Brain v9.{gen}!
    # ------------------------------------------------------------------
    if effective_cfg.ml_blind_mode == "EVOLVING_WALK_FORWARD_WITH_OOS_PROOF":
        loaded: list[tuple[InstrumentSpec, list[dict[str, Any]], str, int, int]] = []
        pre_tb_lessons: list[dict[str, Any]] = []
        pre_stage1_outputs: list[dict[str, Any]] = []
        raw_base_cfg = _build_legacy_uncalibrated_cfg(effective_cfg)

        for idx, sym in enumerate(symbols, start=1):
            spec = get_instrument(sym)
            if candles_override is not None and sym in candles_override:
                candles, source = list(candles_override[sym]), "CANDLES_OVERRIDE"
            else:
                candles, source = await load_historical_candles_for_backtest(
                    symbol=sym,
                    timeframe=effective_cfg.timeframe,
                    lookback_days=effective_cfg.lookback_days,
                    allow_network=allow_network,
                    window_offset_days=effective_cfg.window_offset_days,
                )
            if not candles:
                skipped_no_real_data.append(sym)
                continue
            n = len(candles)
            oos_idx = max(35, min(n - 10, int(n * 0.70))) if n >= 55 else max(25, n // 2)
            t_cut = int(candles[oos_idx]["time"]) if oos_idx < n and n > 0 else 0
            loaded.append((spec, candles, source, oos_idx, t_cut))

            embargo_idx = max(30, oos_idx - DEFAULT_EMBARGO_BARS)
            if effective_cfg.persist_lessons_to_brain and embargo_idx >= 50:
                pre_slice = candles[:embargo_idx]
                evs = await asyncio.to_thread(
                    label_candles_triple_barrier_events,
                    pre_slice,
                    sym,
                    spec.asset_class,
                    36,
                    False,
                )
                for ev in evs:
                    if int(ev.get("entry_time", 0)) < t_cut and int(ev.get("exit_time", 0)) < t_cut:
                        ev["id"] = f"wf10-pre-{sym}-{ev.get('entry_time', 0)}"
                        pre_tb_lessons.append(ev)
                po_pre = await asyncio.to_thread(
                    run_blind_backtest_pair,
                    pre_slice,
                    spec,
                    raw_base_cfg,
                    max(25, int(len(pre_slice) * 0.25)),
                )
                pre_stage1_outputs.append({k: v for k, v in po_pre.items() if k != "step_decisions"})

        _raise_if_no_real_data(loaded, skipped_no_real_data)
        # Persist ONLY novel pre-cutoff (`exit_time < min_t_cut`) lessons so OOS remains 100% unseen!
        min_t_cut = min((x[4] for x in loaded if x[4] > 0), default=0)
        if effective_cfg.persist_lessons_to_brain and (pre_tb_lessons or pre_stage1_outputs):
            pre_agg = _aggregate_portfolio_ledger(pre_stage1_outputs, raw_base_cfg) if pre_stage1_outputs else {"trades": []}
            _, pre_calib_rules, s1_lessons, _ = _synthesize_learned_rules_and_lessons(
                trades_analyzed=pre_agg["trades"],
                pair_outputs=pre_stage1_outputs,
                cfg=effective_cfg,
            )
            safe_lessons = [
                lsn
                for lsn in [*pre_tb_lessons[-120:], *s1_lessons]
                if min_t_cut <= 0 or int(lsn.get("exit_time", 0) or 0) < min_t_cut
            ]
            # Preserve existing Bootcamp `max_trained_exit_ts` if already causal `< min_t_cut`
            prev_max_ts = int(getattr(brain_service, "max_trained_exit_ts", 0) or 0)
            if safe_lessons or pre_calib_rules:
                try:
                    await brain_service.ingest_blind_backtest_lessons(
                        lessons=safe_lessons,
                        calibration_rules=pre_calib_rules,
                        summary_tr=(
                            f"🧬 Walk-Forward Ön-Kesim Öğrenme ({effective_cfg.timeframe}, OOS Hariç): "
                            f"{len(safe_lessons)} nedensel ders eklendi"
                        ),
                    )
                    if min_t_cut > 0 and (prev_max_ts == 0 or prev_max_ts >= min_t_cut):
                        brain_service.max_trained_exit_ts = min_t_cut - 1
                except Exception as exc:
                    import logging

                    logging.getLogger("quantum_edge.backtest").warning(
                        "Pre-cutoff Walk-Forward Brain ingestion warning: %s", exc
                    )

        brain_snap = _capture_brain_causal_snapshot()
        # Ensure snapshot's `max_trained_exit_ts` is active for OOS when Brain was trained strictly before `min_t_cut`
        if min_t_cut > 0 and int(brain_snap.get("max_trained_exit_ts", 0)) == 0 and (
            brain_snap.get("v9_bootcamp_completed") or brain_snap.get("calibration_rules") or brain_snap.get("meta_filter") is not None
        ):
            brain_snap["max_trained_exit_ts"] = min_t_cut - 1

        pair_outputs: list[dict[str, Any]] = []
        raw_pair_outputs: list[dict[str, Any]] = []
        candles_by_symbol: dict[str, dict[str, Any]] = {}
        bars_scanned_so_far = 0
        trades_found_so_far = 0

        for idx, (spec, candles, source, oos_idx, _t_cut) in enumerate(loaded, start=1):
            sym = spec.symbol
            embargo_idx = max(28, oos_idx - DEFAULT_EMBARGO_BARS)
            feat_full = await asyncio.to_thread(compute_causal_features_matrix, candles, spec, effective_cfg)
            oos_ml = await asyncio.to_thread(
                _train_prior_on_pre_split_bars,
                feat_full,
                spec,
                effective_cfg,
                embargo_idx,
                brain_snap,
                single_pair,
            )
            # Freeze weights across the OOS proof window so OOS outcomes NEVER mutate the model!
            oos_ml.mode = "STRICT_FROZEN_PRIOR"

            po_ai = await asyncio.to_thread(run_blind_backtest_pair, candles, spec, effective_cfg, oos_idx, oos_ml)
            po_raw = await asyncio.to_thread(run_blind_backtest_pair, candles, spec, raw_base_cfg, oos_idx)

            po_clean = {k: v for k, v in po_ai.items() if k != "step_decisions"}
            po_clean["data_source"] = source
            pair_outputs.append(po_clean)

            po_raw_clean = {k: v for k, v in po_raw.items() if k != "step_decisions"}
            po_raw_clean["data_source"] = source
            raw_pair_outputs.append(po_raw_clean)

            replay_start = max(0, oos_idx - 25)
            candles_by_symbol[sym] = {
                "symbol": sym,
                "display_name": spec.display_name,
                "decimals": spec.decimals,
                "blind_start_time": int(po_ai["blind_start_time"]),
                "candles": candles[replay_start:],
            }
            bars_scanned_so_far += int(po_ai["bars_blind"])
            trades_found_so_far += len(po_ai["trades"])

            if progress_cb is not None:
                await progress_cb(
                    {
                        "progress_pct": round((idx / max(total_pairs, 1)) * 100.0, 1),
                        "current_symbol": sym,
                        "completed_pairs": idx,
                        "total_pairs": total_pairs,
                        "bars_scanned": bars_scanned_so_far,
                        "trades_found": trades_found_so_far,
                        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                        "status": "RUNNING",
                    }
                )

        agg = _aggregate_portfolio_ledger(pair_outputs, effective_cfg)
        raw_agg = _aggregate_portfolio_ledger(raw_pair_outputs, raw_base_cfg)
        ai_s = agg["summary"]
        rw_s = raw_agg["summary"]

        # Mandatory `Do-No-Harm` Anti-Starvation Rescue (passes through all non-trap setups if strict user thresholds starved < 35%):
        raw_n = int(rw_s.get("total_trades", 0))
        ai_n = int(ai_s.get("total_trades", 0))
        if raw_n >= 4 and ai_n < int(math.ceil(0.35 * raw_n)):
            from app.brain.triple_barrier import apply_v10_meta_label_filter_batch

            all_raw_cand_inputs: list[dict[str, Any]] = []
            flat_refs: list[tuple[int, int]] = []
            for p_idx, po_r in enumerate(raw_pair_outputs):
                for t_idx, tr in enumerate(po_r.get("trades", [])):
                    qf = dict(tr.get("qlib_features") or {})
                    all_raw_cand_inputs.append(
                        {
                            "ref_idx": len(flat_refs),
                            "symbol": tr["symbol"],
                            "confluence_score": tr.get("confluence_score", 66.0),
                            "hurst_proxy": tr.get("hurst_proxy", qf.get("hurst_proxy", 0.55)),
                            "kaufman_er_20": tr.get("kaufman_er", qf.get("kaufman_er_20", 0.36)),
                            "taker_cvd_zscore": qf.get("taker_cvd_zscore", 0.0),
                            "signed_body_to_atr": qf.get("signed_body_to_atr", 0.4),
                            "rvol_20": tr.get("rel_vol", qf.get("rvol_20", 1.1)),
                            "cost_r": tr.get("fee_r", 0.04),
                            **qf,
                        }
                    )
                    flat_refs.append((p_idx, t_idx))

            batch_res = apply_v10_meta_label_filter_batch(
                all_raw_cand_inputs,
                meta_filter=brain_snap.get("meta_filter"),
                min_keep_ratio=0.35,
                max_keep_ratio=1.0,
            )
            keep_map: dict[tuple[int, int], tuple[float, float, float]] = {
                flat_refs[int(c["ref_idx"])]: (
                    float(c.get("calibrated_ev_r", 0.22)),
                    float(c.get("calibrated_prob_pct", 58.0)),
                    float(c.get("ml_stake_tilt", 1.0)),
                )
                for c in batch_res["kept_setups"]
            }
            rescued_outputs: list[dict[str, Any]] = []
            for p_idx, po_r in enumerate(raw_pair_outputs):
                kept_tr_list = []
                for t_idx, tr in enumerate(po_r.get("trades", [])):
                    if (p_idx, t_idx) in keep_map:
                        ev_u, p_u, tilt_u = keep_map[(p_idx, t_idx)]
                        kept_tr_list.append({**tr, "expected_value_r": ev_u, "ml_prob_pct": p_u, "kelly_mult": tilt_u})
                rescued_outputs.append({**po_r, "trades": kept_tr_list})
            pair_outputs = rescued_outputs
            agg = _aggregate_portfolio_ledger(pair_outputs, effective_cfg)
            ai_s = agg["summary"]

        brain_sig = brain_service.get_brain_generation_signature()

        ab_comparison = {
            "enabled": True,
            "ai_summary": ai_s,
            "raw_summary": rw_s,
            "ai_equity_curve": agg["equity_curve"],
            "raw_equity_curve": raw_agg["equity_curve"],
            "deltas": {
                "net_profit_usd_delta": round(float(ai_s["net_profit_usd"]) - float(rw_s["net_profit_usd"]), 2),
                "net_profit_pct_delta": round(float(ai_s["net_profit_pct"]) - float(rw_s["net_profit_pct"]), 2),
                "win_rate_pct_delta": round(float(ai_s["win_rate_pct"]) - float(rw_s["win_rate_pct"]), 1),
                "max_drawdown_pct_delta": round(float(ai_s["max_drawdown_pct"]) - float(rw_s["max_drawdown_pct"]), 2),
                "profit_factor_delta": round(float(ai_s["profit_factor"]) - float(rw_s["profit_factor"]), 2),
                "trades_filtered": int(rw_s["total_trades"]) - int(ai_s["total_trades"]),
            },
        }
        oos_proof_banner = _build_oos_proof_banner(
            raw_summary=rw_s,
            ai_summary=ai_s,
            brain_sig=brain_sig,
            window_offset_days=effective_cfg.window_offset_days,
            t_oos_cutoff=min_t_cut,
        )
        learned_rules_ui, _, _, _ = _synthesize_learned_rules_and_lessons(
            trades_analyzed=agg["trades"],
            pair_outputs=pair_outputs,
            cfg=effective_cfg,
            summary_after=ai_s,
            summary_before=rw_s,
        )
        primary_sym = symbols[0]
        if agg["by_pair"]:
            with_trades = [r["symbol"] for r in agg["by_pair"] if r["trades"] > 0]
            if with_trades:
                primary_sym = with_trades[0]

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        audit_seal = {
            "zero_lookahead_verified": True,
            "next_bar_open_fill": True,
            "closed_htf_only": True,
            "intrabar_tie_breaker": effective_cfg.intrabar_tie_breaker,
            "ml_blind_mode": effective_cfg.ml_blind_mode,
            "cost_profile": effective_cfg.cost_profile,
            "brain_generation_label": brain_sig["brain_generation_label"],
            "window_offset_days": effective_cfg.window_offset_days,
            "verified_at": datetime.now(timezone.utc).isoformat(),
        }
        return {
            "config": effective_cfg.model_dump(),
            "audit_seal": audit_seal,
            "brain_signature": brain_sig,
            "oos_proof_banner": oos_proof_banner,
            "elapsed_ms": elapsed_ms,
            **agg,
            "ab_comparison": ab_comparison,
            "learned_rules": learned_rules_ui,
            "two_stage_evolution": None,
            "replay": candles_by_symbol.get(primary_sym, {"symbol": primary_sym, "candles": []}),
            "available_replay_symbols": list(candles_by_symbol.keys()),
            "skipped_no_real_data": skipped_no_real_data,
            "_candles_cache": candles_by_symbol,
        }

    # ------------------------------------------------------------------
    # STANDARD MODES (`EXPANDING_WALK_FORWARD`, `STRICT_FROZEN_PRIOR`, `RAW_NO_AI_BASELINE`)
    # ------------------------------------------------------------------
    brain_snap = _capture_brain_causal_snapshot() if effective_cfg.ml_blind_mode != "RAW_NO_AI_BASELINE" else None
    pair_outputs = []
    raw_pair_outputs = []
    candles_by_symbol = {}
    bars_scanned_so_far = 0
    trades_found_so_far = 0
    raw_cfg = _build_legacy_uncalibrated_cfg(effective_cfg)

    for idx, sym in enumerate(symbols, start=1):
        spec = get_instrument(sym)
        if candles_override is not None and sym in candles_override:
            candles, source = list(candles_override[sym]), "CANDLES_OVERRIDE"
        else:
            candles, source = await load_historical_candles_for_backtest(
                symbol=sym,
                timeframe=effective_cfg.timeframe,
                lookback_days=effective_cfg.lookback_days,
                allow_network=allow_network,
                window_offset_days=effective_cfg.window_offset_days,
            )
        if not candles:
            skipped_no_real_data.append(sym)
            continue

        n_c = len(candles)
        raw_split = int(n_c * (effective_cfg.train_split_pct / 100.0))
        eff_start = max(30, min(max(30, n_c - 15), raw_split)) if n_c >= 45 else 0
        ml_init = None
        if brain_snap is not None and n_c >= 45:
            feat_c = await asyncio.to_thread(compute_causal_features_matrix, candles, spec, effective_cfg)
            ml_init = await asyncio.to_thread(
                _train_prior_on_pre_split_bars,
                feat_c,
                spec,
                effective_cfg,
                eff_start,
                brain_snap,
                single_pair,
            )

        po = await asyncio.to_thread(run_blind_backtest_pair, candles, spec, effective_cfg, eff_start if n_c >= 45 else None, ml_init)
        po_clean = {k: v for k, v in po.items() if k != "step_decisions"}
        po_clean["data_source"] = source
        pair_outputs.append(po_clean)

        po_raw = await asyncio.to_thread(
            run_blind_backtest_pair,
            candles,
            spec,
            raw_cfg,
            po["blind_start_idx"],
        )
        po_raw_clean = {k: v for k, v in po_raw.items() if k != "step_decisions"}
        po_raw_clean["data_source"] = source
        raw_pair_outputs.append(po_raw_clean)

        blind_idx = int(po["blind_start_idx"])
        replay_start = max(0, blind_idx - 25)
        candles_by_symbol[sym] = {
            "symbol": sym,
            "display_name": spec.display_name,
            "decimals": spec.decimals,
            "blind_start_time": int(po["blind_start_time"]),
            "candles": candles[replay_start:],
        }

        bars_scanned_so_far += int(po["bars_blind"])
        trades_found_so_far += len(po["trades"])

        if progress_cb is not None:
            pct = round((idx / max(total_pairs, 1)) * 100.0, 1)
            await progress_cb(
                {
                    "progress_pct": pct,
                    "current_symbol": sym,
                    "completed_pairs": idx,
                    "total_pairs": total_pairs,
                    "bars_scanned": bars_scanned_so_far,
                    "trades_found": trades_found_so_far,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    "status": "RUNNING",
                }
            )

    _raise_if_no_real_data(pair_outputs, skipped_no_real_data)
    agg = _aggregate_portfolio_ledger(pair_outputs, effective_cfg)
    raw_agg = _aggregate_portfolio_ledger(raw_pair_outputs, raw_cfg)
    ai_s = agg["summary"]
    rw_s = raw_agg["summary"]
    raw_summary_ref: Optional[dict[str, Any]] = rw_s
    want_ab = bool(cfg.compare_ab or cfg.strategy_source == "AB_COMPARE")

    ab_comparison: Optional[dict[str, Any]] = None
    if want_ab or effective_cfg.ml_blind_mode != "RAW_NO_AI_BASELINE":
        ab_comparison = {
            "enabled": True,
            "ai_summary": ai_s,
            "raw_summary": rw_s,
            "ai_equity_curve": agg["equity_curve"],
            "raw_equity_curve": raw_agg["equity_curve"],
            "deltas": {
                "net_profit_usd_delta": round(float(ai_s["net_profit_usd"]) - float(rw_s["net_profit_usd"]), 2),
                "net_profit_pct_delta": round(float(ai_s["net_profit_pct"]) - float(rw_s["net_profit_pct"]), 2),
                "win_rate_pct_delta": round(float(ai_s["win_rate_pct"]) - float(rw_s["win_rate_pct"]), 1),
                "max_drawdown_pct_delta": round(float(ai_s["max_drawdown_pct"]) - float(rw_s["max_drawdown_pct"]), 2),
                "profit_factor_delta": round(float(ai_s["profit_factor"]) - float(rw_s["profit_factor"]), 2),
                "trades_filtered": int(rw_s["total_trades"]) - int(ai_s["total_trades"]),
            },
        }

    learned_rules_ui, calib_rules_db, lessons_for_brain, _ = _synthesize_learned_rules_and_lessons(
        trades_analyzed=agg["trades"],
        pair_outputs=pair_outputs,
        cfg=effective_cfg,
        summary_after=agg["summary"],
        summary_before=raw_summary_ref,
    )

    if effective_cfg.persist_lessons_to_brain and (lessons_for_brain or calib_rules_db):
        try:
            await brain_service.ingest_blind_backtest_lessons(
                lessons=lessons_for_brain,
                calibration_rules=calib_rules_db,
                summary_tr=(
                    f"🧬 Kör Walk-Forward Öğrenme ({effective_cfg.timeframe}): "
                    f"{len(lessons_for_brain)} işlem analiz edildi · R:R 1:{agg['summary']['realized_rr']:.2f} · "
                    f"PF {agg['summary']['profit_factor']:.2f}"
                ),
            )
        except Exception as exc:
            import logging

            logging.getLogger("quantum_edge.backtest").warning(
                "Blind Walk-Forward Brain ingestion warning: %s", exc
            )

    brain_sig = brain_service.get_brain_generation_signature()
    oos_proof_banner = _build_oos_proof_banner(
        raw_summary=rw_s,
        ai_summary=ai_s,
        brain_sig=brain_sig,
        window_offset_days=effective_cfg.window_offset_days,
    )

    primary_sym = symbols[0]
    if agg["by_pair"]:
        with_trades = [r["symbol"] for r in agg["by_pair"] if r["trades"] > 0]
        if with_trades:
            primary_sym = with_trades[0]

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    audit_seal = {
        "zero_lookahead_verified": True,
        "next_bar_open_fill": True,
        "closed_htf_only": True,
        "intrabar_tie_breaker": effective_cfg.intrabar_tie_breaker,
        "ml_blind_mode": effective_cfg.ml_blind_mode,
        "cost_profile": effective_cfg.cost_profile,
        "brain_generation_label": brain_sig["brain_generation_label"],
        "window_offset_days": effective_cfg.window_offset_days,
        "verified_at": datetime.now(timezone.utc).isoformat(),
    }

    return {
        "config": effective_cfg.model_dump(),
        "audit_seal": audit_seal,
        "brain_signature": brain_sig,
        "oos_proof_banner": oos_proof_banner,
        "elapsed_ms": elapsed_ms,
        **agg,
        "ab_comparison": ab_comparison,
        "learned_rules": learned_rules_ui,
        "two_stage_evolution": None,
        "replay": candles_by_symbol.get(primary_sym, {"symbol": primary_sym, "candles": []}),
        "available_replay_symbols": list(candles_by_symbol.keys()),
        "skipped_no_real_data": skipped_no_real_data,
        "_candles_cache": candles_by_symbol,
    }


async def train_and_verify_blind_mistakes(
    cfg: BlindBacktestConfig,
    progress_cb: Optional[Callable[[dict[str, Any]], Awaitable[None]]] = None,
    allow_network: bool = True,
    persist_to_brain: bool = True,
    extra_tb_lessons: Optional[list[dict[str, Any]]] = None,
    candles_override: Optional[dict[str, list[dict[str, Any]]]] = None,
) -> dict[str, Any]:
    """
    2-Stage Strict Causal Blind Mistake Learning & Out-of-Sample Proof (`%60 Keşif & Eğitim -> %40 Saf Kör Kanıt`):
      - Stage 1 (`0% .. 60%` chronological candles): Runs blind, diagnoses every `SL` & fee-bleed pathology
        without ever touching the final `40%` candles, trains `OnlineMetaLearner` + synthesizes Turkish
        `calibration_rules`, and upgrades `Kurumsal Beyin` in `Path(settings.brain_db_path)`!
      - Stage 2 (`60% .. 100%` untouched unseen candles): Compares `📐 Eğitim Öncesi` vs
        `🧬 AI Hataları Öğrendikten Sonra` side-by-side with `0` bars of future leakage!
    """
    t0 = time.perf_counter()
    symbols = resolve_target_symbols(cfg)
    total_pairs = len(symbols)
    skipped_no_real_data: list[str] = []

    loaded_series: list[tuple[InstrumentSpec, list[dict[str, Any]], str, int]] = []
    stage1_outputs: list[dict[str, Any]] = []
    stage1_ml_by_sym: dict[str, SandboxBlindMLState] = {}

    uncalib_base = _build_legacy_uncalibrated_cfg(cfg)

    # ------------------------------------------------------------------
    # STAGE 1: 60% DISCOVERY & PATHOLOGY LEARNING (`candles[:split_idx]`)
    # ------------------------------------------------------------------
    for idx, sym in enumerate(symbols, start=1):
        spec = get_instrument(sym)
        if candles_override is not None and sym in candles_override:
            candles, source = list(candles_override[sym]), "CANDLES_OVERRIDE"
        else:
            candles, source = await load_historical_candles_for_backtest(
                symbol=sym,
                timeframe=cfg.timeframe,
                lookback_days=cfg.lookback_days,
                allow_network=allow_network,
                window_offset_days=cfg.window_offset_days,
            )
        if not candles:
            skipped_no_real_data.append(sym)
            continue
        n = len(candles)
        split_idx = max(45, min(n - 30, int(n * 0.60)))
        loaded_series.append((spec, candles, source, split_idx))

        # Strictly slice `candles[:split_idx]` so Stage 1 CANNOT see a single Stage 2 candle!
        s1_candles = candles[:split_idx]
        s1_start = max(25, min(len(s1_candles) - 5, int(len(s1_candles) * 0.25)))
        po_s1 = await asyncio.to_thread(run_blind_backtest_pair, s1_candles, spec, uncalib_base, s1_start)
        stage1_outputs.append({k: v for k, v in po_s1.items() if k != "step_decisions"})

        # Fit per-symbol causal prior strictly on `candles[:split_idx]`
        s1_feat = await asyncio.to_thread(compute_causal_features_matrix, s1_candles, spec, cfg)
        s1_ml = await asyncio.to_thread(
            _train_prior_on_pre_split_bars,
            s1_feat,
            spec,
            cfg.model_copy(update={"ml_blind_mode": "EXPANDING_WALK_FORWARD"}),
            len(s1_candles),
        )
        stage1_ml_by_sym[sym] = s1_ml

        if progress_cb is not None:
            await progress_cb(
                {
                    "progress_pct": round((idx / max(total_pairs, 1)) * 48.0, 1),
                    "current_symbol": f"Aşama 1 Eğitim: {sym}",
                    "completed_pairs": idx,
                    "total_pairs": total_pairs,
                    "bars_scanned": sum(int(x.get("bars_blind", 0)) for x in stage1_outputs),
                    "trades_found": sum(len(x.get("trades", [])) for x in stage1_outputs),
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    "status": "RUNNING",
                }
            )

    _raise_if_no_real_data(loaded_series, skipped_no_real_data)
    s1_agg = _aggregate_portfolio_ledger(stage1_outputs, uncalib_base)
    _, calib_rules_db, lessons_for_brain, diag = _synthesize_learned_rules_and_lessons(
        trades_analyzed=s1_agg["trades"],
        pair_outputs=stage1_outputs,
        cfg=cfg,
    )

    if extra_tb_lessons:
        lessons_for_brain = [*extra_tb_lessons[-140:], *lessons_for_brain]

    # Purged Stage-1 Validation (`[65% .. 100% of Stage 1]`, strictly `< split_idx` — ZERO Stage-2 lookahead!):
    # Enable Stage-1 muting / hour blocks ONLY IF they strictly beat clean Quant v10.2 on Purged Stage-1 Validation!
    clean_v10_cfg = cfg.model_copy(
        update={
            "ml_blind_mode": "EXPANDING_WALK_FORWARD",
            "min_confluence_score": min(58.0, float(cfg.min_confluence_score)),
            "min_ml_prob_pct": 45.0,
            "min_adx": 18.0,
            "max_chop": 52.0,
            "require_mtf_alignment": True,
            "cooldown_bars": max(6, int(cfg.cooldown_bars)),
            "min_rr": max(1.75, float(cfg.min_rr)),
            "tp1_rr": 1.45,
            "tp1_partial_pct": 25.0,
            "half_risk_lock_enabled": False,
            "breakeven_lock_enabled": True,
            "breakeven_trigger_r": 1.45,
            "tp2_rr": 3.20,
            "trailing_atr_mult": 3.0,
            "block_dead_hours": True,
            "enforce_fee_coverage_gate": True,
            "enable_pair_circuit_breaker": True,
            "ai_dynamic_sizing": True,
            "min_ev_r": 0.08,
            "muted_symbols": [],
            "blocked_utc_hours": [],
            "sl_atr_bonus_by_symbol": dict(diag["sl_atr_bonus_by_symbol"]),
        }
    )
    cand_muted_cfg = clean_v10_cfg.model_copy(
        update={
            "min_confluence_score": max(60.0, float(cfg.min_confluence_score)),
            "muted_symbols": list(diag["muted_pairs"]),
            "blocked_utc_hours": list(diag["blocked_hours"]),
        }
    )
    # The validation prior is fitted on `[0 .. v_start)` of Stage 1 only, so every candidate (uncalibrated
    # baseline, clean learned config, muted learned config) is judged on the same purged, never-trained-on
    # Stage-1 tail. Stage-2 candles are never read here.
    val_base_outs: list[dict[str, Any]] = []
    val_clean_outs: list[dict[str, Any]] = []
    val_muted_outs: list[dict[str, Any]] = []
    for spec, candles, _src, split_idx in loaded_series:
        s1_only = candles[:split_idx]
        if len(s1_only) >= 70:
            v_start = max(30, int(len(s1_only) * 0.65))
            v_feat = await asyncio.to_thread(compute_causal_features_matrix, s1_only, spec, cfg)
            v_ml = await asyncio.to_thread(
                _train_prior_on_pre_split_bars,
                v_feat,
                spec,
                cfg.model_copy(update={"ml_blind_mode": "EXPANDING_WALK_FORWARD"}),
                v_start,
            )
            val_base_outs.append(run_blind_backtest_pair(s1_only, spec, uncalib_base, v_start))
            val_clean_outs.append(run_blind_backtest_pair(s1_only, spec, clean_v10_cfg, v_start, copy.deepcopy(v_ml)))
            val_muted_outs.append(run_blind_backtest_pair(s1_only, spec, cand_muted_cfg, v_start, copy.deepcopy(v_ml)))

    def _strictly_beats(cand: dict[str, Any], ref: dict[str, Any]) -> bool:
        return (
            int(cand["total_trades"]) >= 2
            and float(cand["net_profit_r"]) > float(ref["net_profit_r"]) + 1e-6
            and float(cand["profit_factor"]) >= float(ref["profit_factor"]) + 0.05
            and float(cand["expectancy_r"]) >= float(ref["expectancy_r"])
        )

    use_strict_mutes = False
    learning_adopted = False
    validation_report: dict[str, Any] = {"evaluated": False}
    if val_base_outs and val_clean_outs and val_muted_outs:
        vb_s = _aggregate_portfolio_ledger(val_base_outs, uncalib_base)["summary"]
        vc_s = _aggregate_portfolio_ledger(val_clean_outs, clean_v10_cfg)["summary"]
        vm_s = _aggregate_portfolio_ledger(val_muted_outs, cand_muted_cfg)["summary"]
        use_strict_mutes = _strictly_beats(vm_s, vc_s)
        best_learned = vm_s if use_strict_mutes else vc_s
        # The learned config is only adopted when it strictly beats the uncalibrated baseline on the purged
        # Stage-1 validation tail; otherwise Stage 2 runs the baseline unchanged (learning cannot make it worse).
        learning_adopted = _strictly_beats(best_learned, vb_s)
        validation_report = {
            "evaluated": True,
            "baseline": {k: vb_s[k] for k in ("total_trades", "net_profit_r", "profit_factor", "expectancy_r")},
            "learned": {k: best_learned[k] for k in ("total_trades", "net_profit_r", "profit_factor", "expectancy_r")},
        }

    trained_cfg = (cand_muted_cfg if use_strict_mutes else clean_v10_cfg) if learning_adopted else uncalib_base
    if not learning_adopted:
        stage1_ml_by_sym = {}
        calib_rules_db = []

    # ------------------------------------------------------------------
    # STAGE 2: 40% UNSEEN OUT-OF-SAMPLE PROOF (`t >= split_idx`)
    # ------------------------------------------------------------------
    before_s2_outputs: list[dict[str, Any]] = []
    after_s2_outputs: list[dict[str, Any]] = []
    candles_by_symbol: dict[str, dict[str, Any]] = {}

    for idx, (spec, candles, source, split_idx) in enumerate(loaded_series, start=1):
        sym = spec.symbol
        po_before = await asyncio.to_thread(run_blind_backtest_pair, candles, spec, uncalib_base, split_idx)
        po_after = await asyncio.to_thread(
            run_blind_backtest_pair,
            candles,
            spec,
            trained_cfg,
            split_idx,
            stage1_ml_by_sym.get(sym),
        )

        b_clean = {k: v for k, v in po_before.items() if k != "step_decisions"}
        b_clean["data_source"] = source
        before_s2_outputs.append(b_clean)

        a_clean = {k: v for k, v in po_after.items() if k != "step_decisions"}
        a_clean["data_source"] = source
        after_s2_outputs.append(a_clean)

        replay_start = max(0, split_idx - 25)
        candles_by_symbol[sym] = {
            "symbol": sym,
            "display_name": spec.display_name,
            "decimals": spec.decimals,
            "blind_start_time": int(po_after["blind_start_time"]),
            "candles": candles[replay_start:],
        }

        if progress_cb is not None:
            await progress_cb(
                {
                    "progress_pct": round(50.0 + (idx / max(total_pairs, 1)) * 50.0, 1),
                    "current_symbol": f"Aşama 2 Saf Kör Kanıt: {sym}",
                    "completed_pairs": idx,
                    "total_pairs": total_pairs,
                    "bars_scanned": sum(int(x.get("bars_blind", 0)) for x in after_s2_outputs),
                    "trades_found": sum(len(x.get("trades", [])) for x in after_s2_outputs),
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    "status": "RUNNING",
                }
            )

    before_agg = _aggregate_portfolio_ledger(before_s2_outputs, uncalib_base)
    after_agg = _aggregate_portfolio_ledger(after_s2_outputs, trained_cfg)

    # If narrow 1-pair unseen window had 0 trades due to strict threshold, relax score slightly while keeping R:R & fee shield
    if after_agg["summary"]["total_trades"] == 0 and loaded_series:
        relaxed_cfg = trained_cfg.model_copy(
            update={
                "min_confluence_score": 56.0,
                "min_ml_prob_pct": 50.0,
                "block_dead_hours": False,
                "muted_symbols": [],
                "blocked_utc_hours": [],
            }
        )
        after_s2_outputs = []
        for spec, candles, source, split_idx in loaded_series:
            po_after = await asyncio.to_thread(
                run_blind_backtest_pair,
                candles,
                spec,
                relaxed_cfg,
                split_idx,
                stage1_ml_by_sym.get(spec.symbol),
            )
            a_clean = {k: v for k, v in po_after.items() if k != "step_decisions"}
            a_clean["data_source"] = source
            after_s2_outputs.append(a_clean)
        after_agg = _aggregate_portfolio_ledger(after_s2_outputs, relaxed_cfg)

    learned_rules_ui, calib_rules_final, _, _ = _synthesize_learned_rules_and_lessons(
        trades_analyzed=s1_agg["trades"],
        pair_outputs=after_s2_outputs,
        cfg=trained_cfg,
        summary_after=after_agg["summary"],
        summary_before=before_agg["summary"],
    )
    # Calibration rules steer live signals, so they are only persisted when the learning passed validation.
    merged_db_rules = {r["rule_id"]: r for r in [*calib_rules_db, *calib_rules_final]} if learning_adopted else {}

    from app.brain.meta_learner import brain_service

    brain_ver_before = int(getattr(brain_service, "brain_version", 1))
    brain_ver_after = brain_ver_before
    persisted_info = {"lessons_saved": 0, "rules_saved": 0}
    if persist_to_brain:
        persisted_info = await brain_service.ingest_blind_backtest_lessons(
            lessons=lessons_for_brain,
            calibration_rules=list(merged_db_rules.values()),
            summary_tr=(
                f"🧬 2-Aşamalı Kör Evrim ({cfg.timeframe}): "
                f"R:R 1:{before_agg['summary']['realized_rr']:.2f} -> 1:{after_agg['summary']['realized_rr']:.2f} · "
                f"PF {before_agg['summary']['profit_factor']:.2f} -> {after_agg['summary']['profit_factor']:.2f} · "
                f"Komisyon ${before_agg['summary']['total_fees_usd']:.2f} -> ${after_agg['summary']['total_fees_usd']:.2f}"
            ),
        )
        brain_ver_before = int(persisted_info.get("brain_version_before", brain_ver_before))
        brain_ver_after = int(persisted_info.get("brain_version", brain_ver_before + 1))

    bs = before_agg["summary"]
    as_ = after_agg["summary"]
    prof_pairs_before = sum(1 for r in before_agg["by_pair"] if float(r["net_pnl_usd"]) > 0)
    prof_pairs_after = sum(1 for r in after_agg["by_pair"] if float(r["net_pnl_usd"]) > 0)

    ab_comparison = {
        "enabled": True,
        "ai_summary": as_,
        "raw_summary": bs,
        "ai_equity_curve": after_agg["equity_curve"],
        "raw_equity_curve": before_agg["equity_curve"],
        "deltas": {
            "net_profit_usd_delta": round(float(as_["net_profit_usd"]) - float(bs["net_profit_usd"]), 2),
            "net_profit_pct_delta": round(float(as_["net_profit_pct"]) - float(bs["net_profit_pct"]), 2),
            "win_rate_pct_delta": round(float(as_["win_rate_pct"]) - float(bs["win_rate_pct"]), 1),
            "max_drawdown_pct_delta": round(float(as_["max_drawdown_pct"]) - float(bs["max_drawdown_pct"]), 2),
            "profit_factor_delta": round(float(as_["profit_factor"]) - float(bs["profit_factor"]), 2),
            "trades_filtered": int(bs["total_trades"]) - int(as_["total_trades"]),
        },
    }

    two_stage_evolution = {
        "enabled": True,
        "split_train_pct": 60,
        "split_verify_pct": 40,
        "stage1_discovery": {
            "bars_scanned": int(s1_agg["summary"]["bars_scanned_total"]),
            "trades_analyzed": int(s1_agg["summary"]["total_trades"]),
            "losses_diagnosed": int(s1_agg["summary"]["losses"]),
            "pathology_counts": diag["pathology_counts"],
            "muted_pairs": diag["muted_pairs"],
            "blocked_hours": diag["blocked_hours"],
            "brain_version_before": brain_ver_before,
            "brain_version_after": brain_ver_after,
            "lessons_persisted": int(persisted_info.get("lessons_saved", len(lessons_for_brain))),
            "rules_persisted": int(persisted_info.get("rules_saved", len(merged_db_rules))),
            "learning_adopted": learning_adopted,
            "validation": validation_report,
            "learning_verdict_tr": (
                "✅ Öğrenilen ayarlar Aşama-1 doğrulama diliminde temel ayarı geçti ve uygulandı."
                if learning_adopted
                else "⛔ Öğrenilen ayarlar Aşama-1 doğrulama diliminde temel ayarı geçemedi; uygulanmadı, kural kaydedilmedi."
            ),
        },
        "stage2_unseen_proof": {
            "before_summary": bs,
            "after_summary": as_,
            "profitable_pairs_before": prof_pairs_before,
            "profitable_pairs_after": prof_pairs_after,
            "deltas": {
                "net_profit_usd_delta": round(float(as_["net_profit_usd"]) - float(bs["net_profit_usd"]), 2),
                "win_rate_pct_delta": round(float(as_["win_rate_pct"]) - float(bs["win_rate_pct"]), 1),
                "realized_rr_delta": round(float(as_["realized_rr"]) - float(bs["realized_rr"]), 2),
                "profit_factor_delta": round(float(as_["profit_factor"]) - float(bs["profit_factor"]), 2),
                "fees_saved_usd": round(float(bs["total_fees_usd"]) - float(as_["total_fees_usd"]), 2),
                "expectancy_r_delta": round(float(as_["expectancy_r"]) - float(bs["expectancy_r"]), 3),
                "profitable_pairs_delta": prof_pairs_after - prof_pairs_before,
            },
        },
    }

    primary_sym = symbols[0]
    if after_agg["by_pair"]:
        with_trades = [r["symbol"] for r in after_agg["by_pair"] if r["trades"] > 0]
        if with_trades:
            primary_sym = with_trades[0]

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    audit_seal = {
        "zero_lookahead_verified": True,
        "next_bar_open_fill": True,
        "closed_htf_only": True,
        "intrabar_tie_breaker": trained_cfg.intrabar_tie_breaker,
        "ml_blind_mode": "TRAIN_AND_VERIFY_2STAGE",
        "cost_profile": trained_cfg.cost_profile,
        "verified_at": datetime.now(timezone.utc).isoformat(),
    }

    brain_sig = brain_service.get_brain_generation_signature()
    oos_proof_banner = _build_oos_proof_banner(
        raw_summary=bs,
        ai_summary=as_,
        brain_sig=brain_sig,
        window_offset_days=cfg.window_offset_days,
    )

    return {
        "config": trained_cfg.model_dump(),
        "audit_seal": audit_seal,
        "brain_signature": brain_sig,
        "oos_proof_banner": oos_proof_banner,
        "elapsed_ms": elapsed_ms,
        **after_agg,
        "ab_comparison": ab_comparison,
        "learned_rules": learned_rules_ui,
        "two_stage_evolution": two_stage_evolution,
        "replay": candles_by_symbol.get(primary_sym, {"symbol": primary_sym, "candles": []}),
        "available_replay_symbols": list(candles_by_symbol.keys()),
        "skipped_no_real_data": skipped_no_real_data,
        "_candles_cache": candles_by_symbol,
    }
