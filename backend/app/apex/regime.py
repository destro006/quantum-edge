"""
4-State Mathematical Market Regime Gate for APEX (`APEX_TRUTH_V2`).

Strictly causal on closed bars only (`bar_ts + tf_sec <= now_ts`).
Computes vectorized, zero-lookahead:
  - Kaufman Efficiency Ratio (`ER_20`) & Kaufman Adaptive Moving Average (`KAMA_20`)
  - Choppiness Index (`CHOP_14`)
  - Rolling 500-bar ATR/Close Volatility Percentile (`vol_pct`)
  - Wilder ATR(14), ADX(14), +DI/-DI & DI/ADX slopes
  - Bollinger / Keltner Compression Ratio, Trailing Prior-Bar Squeeze Arrays, Volume Z-Score,
    True Range Expansion (`tr_ratio`), Close Location Value (`clv`), and Body-to-Range Ratio (`body_ratio`)
  - Higher-Timeframe (4H + 1D) Swing Structure, EMA50/EMA200 slope, and causal `4H EMA50`
    extension in 4H ATR units (`htf_4h_ext_atr`) for `STRUCTURAL_REVERSAL_CHOCH`

Classifies every closed bar into:
  - `TREND_EXPANSION`   (established directional efficiency: `ER_20 >= er_min` and `CHOP_14 <= chop_max`)
  - `COMPRESSION_COIL`  (genuine prior volatility squeeze resolving without requiring backward `ER_20`)
  - `CHOP_NOISE`        (uncompressed mid-range sideways whipsaw — hard veto, except extreme 4H extension CHoCH)
  - `EXTREME_SHOCK`     (`vol_pct >= 0.92` or `TR >= 4.0 * ATR` liquidation/news whipsaw — hard veto)

Hard Anti-Hallucination Vetoes immediately block signals during `EXTREME_SHOCK`, synthetic/fallback feeds,
weekend market closure, or illiquid `XAUUSD` rollover hours (`22:00-04:00 UTC`).
"""

from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Any, Optional, Sequence

import numpy as np

TF_SECONDS: dict[str, int] = {
    "15m": 900,
    "30m": 1800,
    "1h": 3600,
    "2h": 7200,
    "4h": 14400,
    "1d": 86400,
}

REGIME_TREND_EXPANSION = "TREND_EXPANSION"
REGIME_COMPRESSION_COIL = "COMPRESSION_COIL"
REGIME_CHOP_NOISE = "CHOP_NOISE"
REGIME_EXTREME_SHOCK = "EXTREME_SHOCK"

REGIME_LABELS_TR: dict[str, str] = {
    REGIME_TREND_EXPANSION: "Trend Genişlemesi",
    REGIME_COMPRESSION_COIL: "Sıkışma / Yay Kurulumu",
    REGIME_CHOP_NOISE: "Yatay Testere / Gürültü",
    REGIME_EXTREME_SHOCK: "Aşırı Oynaklık Şoku",
}

# XAUUSD daily CME/FX rollover & illiquid dead window: 22:00-04:00 UTC (hours 22, 23, 00, 01, 02, 03)
GOLD_DEAD_HOURS_UTC: frozenset[int] = frozenset({22, 23, 0, 1, 2, 3})
GOLD_SYMBOLS: frozenset[str] = frozenset({"XAUUSD"})
TRADFI_WEEKEND_SYMBOLS: frozenset[str] = frozenset(
    {"XAUUSD", "XAGUSD", "EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "NAS100", "US30"}
)
APEX_WARMUP_BARS: int = 210


def timeframe_to_seconds(timeframe: str) -> int:
    tf = str(timeframe or "4h").strip().lower()
    if tf not in TF_SECONDS:
        raise ValueError(f"Unsupported APEX timeframe: {timeframe}")
    return TF_SECONDS[tf]


def filter_strictly_closed_bars(
    bars: Sequence[dict[str, Any]],
    timeframe: str,
    now_ts: Optional[float] = None,
) -> list[dict[str, Any]]:
    """
    Return strictly closed, non-synthetic, non-fallback OHLCV bars sorted ascending by `time`.
    Any unclosed forming candle (`bar_ts + tf_sec > now_ts`) is dropped immediately.
    """
    tf_sec = timeframe_to_seconds(timeframe)
    cutoff = float(now_ts) if now_ts is not None else float("inf")
    by_ts: dict[int, dict[str, Any]] = {}
    for b in bars:
        if not isinstance(b, dict):
            continue
        if b.get("synthetic") or b.get("is_fallback"):
            continue
        try:
            ts = int(b["time"])
            o = float(b["open"])
            h = float(b["high"])
            lo = float(b["low"])
            c = float(b["close"])
            v = float(b.get("volume", 0.0) or 0.0)
        except (KeyError, TypeError, ValueError):
            continue
        if ts + tf_sec > cutoff:
            continue
        if not (math.isfinite(o) and math.isfinite(h) and math.isfinite(lo) and math.isfinite(c)):
            continue
        if c <= 0.0 or h < lo or o <= 0.0:
            continue
        by_ts[ts] = {
            "time": ts,
            "open": o,
            "high": h,
            "low": lo,
            "close": c,
            "volume": max(0.0, v) if math.isfinite(v) else 0.0,
        }
    return [by_ts[k] for k in sorted(by_ts)]


def resample_closed_bars_utc(
    bars: Sequence[dict[str, Any]],
    source_tf: str,
    target_tf: str,
    now_ts: Optional[float] = None,
) -> list[dict[str, Any]]:
    """
    Causally aggregate closed `source_tf` bars into complete UTC-aligned `target_tf` bars.
    Incomplete buckets or buckets with `bucket_ts + target_sec > now_ts` are never emitted.
    """
    src_sec = timeframe_to_seconds(source_tf)
    tgt_sec = timeframe_to_seconds(target_tf)
    closed_src = filter_strictly_closed_bars(bars, source_tf, now_ts=now_ts)
    if tgt_sec == src_sec:
        return closed_src
    if tgt_sec < src_sec or tgt_sec % src_sec != 0:
        raise ValueError(f"Cannot resample {source_tf} -> {target_tf}")

    needed = tgt_sec // src_sec
    cutoff = float(now_ts) if now_ts is not None else float("inf")
    out: list[dict[str, Any]] = []
    cur: Optional[dict[str, Any]] = None
    cnt = 0

    for b in closed_src:
        t = int(b["time"])
        bucket = t - (t % tgt_sec)
        if cur is None or bucket != cur["time"]:
            if cur is not None and cnt == needed and cur["time"] + tgt_sec <= cutoff:
                out.append(cur)
            cur = {
                "time": bucket,
                "open": float(b["open"]),
                "high": float(b["high"]),
                "low": float(b["low"]),
                "close": float(b["close"]),
                "volume": float(b["volume"]),
            }
            cnt = 1
        else:
            cur["high"] = max(cur["high"], float(b["high"]))
            cur["low"] = min(cur["low"], float(b["low"]))
            cur["close"] = float(b["close"])
            cur["volume"] += float(b["volume"])
            cnt += 1

    if cur is not None and cnt == needed and cur["time"] + tgt_sec <= cutoff:
        out.append(cur)
    return out


# ---------------------------------------------------------------------------
# Strictly Causal Vectorized Primitives (Bar `i` uses `0..i` ONLY)
# ---------------------------------------------------------------------------
def causal_ema(arr: np.ndarray, period: int) -> np.ndarray:
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return out
    alpha = 2.0 / (max(1, int(period)) + 1.0)
    prev = np.nan
    for i in range(n):
        val = float(arr[i])
        if not math.isfinite(val):
            out[i] = prev
            continue
        if not math.isfinite(prev):
            prev = val
        else:
            prev = alpha * val + (1.0 - alpha) * prev
        out[i] = prev
    return out


def causal_wilder_rma(arr: np.ndarray, period: int) -> np.ndarray:
    n = len(arr)
    p = max(1, int(period))
    out = np.full(n, np.nan, dtype=np.float64)
    if n < p:
        return out
    init = float(np.nanmean(arr[:p]))
    out[p - 1] = init
    prev = init
    alpha = 1.0 / p
    for i in range(p, n):
        val = float(arr[i])
        if math.isfinite(val):
            prev = alpha * val + (1.0 - alpha) * prev
        out[i] = prev
    return out


def causal_rolling_sum(arr: np.ndarray, window: int) -> np.ndarray:
    n = len(arr)
    w = max(1, int(window))
    out = np.full(n, np.nan, dtype=np.float64)
    if n < w:
        return out
    clean = np.where(np.isfinite(arr), arr, 0.0)
    cs = np.empty(n + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(clean, out=cs[1:])
    out[w - 1 :] = cs[w:] - cs[:-w]
    return out


def causal_rolling_mean_std(arr: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(arr)
    w = max(1, int(window))
    mean = np.full(n, np.nan, dtype=np.float64)
    std = np.full(n, np.nan, dtype=np.float64)
    if n < w:
        return mean, std
    s1 = causal_rolling_sum(arr, w)
    s2 = causal_rolling_sum(arr * arr, w)
    mean[w - 1 :] = s1[w - 1 :] / w
    var = np.maximum(0.0, (s2[w - 1 :] / w) - (mean[w - 1 :] ** 2))
    std[w - 1 :] = np.sqrt(var)
    return mean, std


def causal_rolling_max(arr: np.ndarray, window: int) -> np.ndarray:
    n = len(arr)
    w = max(1, int(window))
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return out
    for i in range(w - 1, n):
        out[i] = float(np.max(arr[i - w + 1 : i + 1]))
    return out


def causal_rolling_min(arr: np.ndarray, window: int) -> np.ndarray:
    n = len(arr)
    w = max(1, int(window))
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return out
    for i in range(w - 1, n):
        out[i] = float(np.min(arr[i - w + 1 : i + 1]))
    return out


def causal_rsi(close: np.ndarray, period: int = 14) -> np.ndarray:
    n = len(close)
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= period:
        return out
    diff = np.zeros(n, dtype=np.float64)
    diff[1:] = close[1:] - close[:-1]
    gain = np.where(diff > 0.0, diff, 0.0)
    loss = np.where(diff < 0.0, -diff, 0.0)
    avg_g = causal_wilder_rma(gain, period)
    avg_l = causal_wilder_rma(loss, period)
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = np.where(avg_l > 1e-12, avg_g / avg_l, 100.0)
        out = np.where(np.isfinite(avg_g) & np.isfinite(avg_l), 100.0 - (100.0 / (1.0 + rs)), np.nan)
    return out


def causal_atr_adx_di(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    period: int = 14,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly causal True Range, Wilder ATR(14), ADX(14), +DI(14), and -DI(14)."""
    n = len(close)
    tr = np.zeros(n, dtype=np.float64)
    up_move = np.zeros(n, dtype=np.float64)
    dn_move = np.zeros(n, dtype=np.float64)
    if n == 0:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty, empty, empty, empty

    tr[0] = high[0] - low[0]
    for i in range(1, n):
        hl = high[i] - low[i]
        hc = abs(high[i] - close[i - 1])
        lc = abs(low[i] - close[i - 1])
        tr[i] = max(hl, hc, lc)
        up = high[i] - high[i - 1]
        dn = low[i - 1] - low[i]
        up_move[i] = up if (up > dn and up > 0.0) else 0.0
        dn_move[i] = dn if (dn > up and dn > 0.0) else 0.0

    atr = causal_wilder_rma(tr, period)
    sm_up = causal_wilder_rma(up_move, period)
    sm_dn = causal_wilder_rma(dn_move, period)

    with np.errstate(divide="ignore", invalid="ignore"):
        pdi = np.where(atr > 1e-12, 100.0 * sm_up / atr, 0.0)
        mdi = np.where(atr > 1e-12, 100.0 * sm_dn / atr, 0.0)
        denom = pdi + mdi
        dx = np.where(denom > 1e-12, 100.0 * np.abs(pdi - mdi) / denom, 0.0)

    adx = np.full(n, np.nan, dtype=np.float64)
    start = 2 * period - 1
    if n > start:
        valid_dx = np.where(np.isfinite(dx), dx, 0.0)
        init_adx = float(np.mean(valid_dx[period : start + 1]))
        adx[start] = init_adx
        prev = init_adx
        alpha = 1.0 / period
        for i in range(start + 1, n):
            prev = alpha * float(valid_dx[i]) + (1.0 - alpha) * prev
            adx[i] = prev
    return tr, atr, adx, pdi, mdi


def causal_kaufman_er(close: np.ndarray, period: int = 20) -> np.ndarray:
    """Kaufman Efficiency Ratio ER(period) in [0, 1]. Strictly causal."""
    n = len(close)
    p = max(1, int(period))
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= p:
        return out
    abs_diff = np.zeros(n, dtype=np.float64)
    abs_diff[1:] = np.abs(close[1:] - close[:-1])
    path = causal_rolling_sum(abs_diff, p)
    net = np.zeros(n, dtype=np.float64)
    net[p:] = np.abs(close[p:] - close[:-p])
    for i in range(p, n):
        denom = float(path[i])
        out[i] = min(1.0, max(0.0, float(net[i]) / denom)) if denom > 1e-12 else 0.0
    return out


def causal_kama(
    close: np.ndarray,
    er: np.ndarray,
    fast_period: int = 2,
    slow_period: int = 30,
) -> np.ndarray:
    """
    Kaufman Adaptive Moving Average (`KAMA`) driven by causal Efficiency Ratio `er`.
    At bar `i`, depends exclusively on `close[0..i]` and `er[0..i]`.
    """
    n = len(close)
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return out
    fast_sc = 2.0 / (max(1, int(fast_period)) + 1.0)
    slow_sc = 2.0 / (max(2, int(slow_period)) + 1.0)
    prev = np.nan
    for i in range(n):
        val = float(close[i])
        if not math.isfinite(val):
            out[i] = prev
            continue
        if not math.isfinite(prev):
            prev = val
            out[i] = prev
            continue
        er_val = float(er[i]) if (i < len(er) and math.isfinite(er[i])) else 0.0
        sc = (er_val * (fast_sc - slow_sc) + slow_sc) ** 2
        prev = prev + sc * (val - prev)
        out[i] = prev
    return out


def causal_choppiness_index(
    high: np.ndarray,
    low: np.ndarray,
    tr: np.ndarray,
    period: int = 14,
) -> np.ndarray:
    """Choppiness Index CHOP(period) in [0, 100]. High (>61.8) = chop, Low (<48) = directional."""
    n = len(high)
    p = max(2, int(period))
    out = np.full(n, np.nan, dtype=np.float64)
    if n < p:
        return out
    tr_sum = causal_rolling_sum(tr, p)
    hh = causal_rolling_max(high, p)
    ll = causal_rolling_min(low, p)
    log_p = math.log10(float(p))
    for i in range(p - 1, n):
        span = float(hh[i] - ll[i])
        ts = float(tr_sum[i])
        if span <= 1e-12 or not math.isfinite(ts) or ts <= 0.0:
            out[i] = 100.0
            continue
        ratio = max(1.0, ts / span)
        out[i] = min(100.0, max(0.0, 100.0 * math.log10(ratio) / log_p))
    return out


def causal_vol_percentile(atr: np.ndarray, close: np.ndarray, lookback: int = 500) -> np.ndarray:
    """
    Rolling 500-bar ATR/Close percentile at bar `i`, compared strictly against `max(0, i-lookback)..i-1`.
    Zero lookahead: bar `i` is ranked exclusively against historical bars `< i`.
    """
    n = len(close)
    out = np.full(n, 0.50, dtype=np.float64)
    if n == 0:
        return out
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(close > 1e-12, atr / close, np.nan)
    for i in range(45, n):
        cur = float(rel[i])
        if not math.isfinite(cur):
            continue
        lo_idx = max(14, i - lookback)
        past = rel[lo_idx:i]
        valid = past[np.isfinite(past)]
        if len(valid) >= 30:
            out[i] = float(np.mean(valid < cur))
    return out


def _compute_single_htf_structure(bars: Sequence[dict[str, Any]]) -> Optional[dict[str, np.ndarray]]:
    """Compute causal structure score in [-1, +1], EMA50, EMA200, and ATR14 on closed HTF (4H or 1D) bars."""
    if len(bars) < 55:
        return None
    t = np.array([int(b["time"]) for b in bars], dtype=np.int64)
    h = np.array([float(b["high"]) for b in bars], dtype=np.float64)
    lo = np.array([float(b["low"]) for b in bars], dtype=np.float64)
    c = np.array([float(b["close"]) for b in bars], dtype=np.float64)
    _, atr, _, _, _ = causal_atr_adx_di(h, lo, c, 14)
    ema50 = causal_ema(c, 50)
    ema200 = causal_ema(c, 200)

    n = len(c)
    score = np.zeros(n, dtype=np.float64)
    hh_10 = causal_rolling_max(h, 10)
    ll_10 = causal_rolling_min(lo, 10)

    for i in range(25, n):
        at = float(atr[i]) if math.isfinite(atr[i]) and atr[i] > 0 else max(c[i] * 0.005, 1e-9)
        e50 = float(ema50[i])
        e200 = float(ema200[i])
        slope50 = (e50 - float(ema50[i - 5])) / at
        slope200 = (e200 - float(ema200[max(0, i - 10)])) / at

        ema_s = 0.0
        if c[i] > e200 and e50 > e200:
            ema_s = 1.0
        elif c[i] < e200 and e50 < e200:
            ema_s = -1.0
        elif c[i] > e50 and slope50 > 0.08:
            ema_s = 0.55
        elif c[i] < e50 and slope50 < -0.08:
            ema_s = -0.55
        elif c[i] > e50:
            ema_s = 0.25
        elif c[i] < e50:
            ema_s = -0.25

        swing_s = 0.0
        if math.isfinite(hh_10[i]) and math.isfinite(hh_10[i - 10]):
            if hh_10[i] >= hh_10[i - 10] and ll_10[i] >= ll_10[i - 10]:
                swing_s = 1.0
            elif hh_10[i] <= hh_10[i - 10] and ll_10[i] <= ll_10[i - 10]:
                swing_s = -1.0

        slope_s = max(-1.0, min(1.0, 0.70 * math.tanh(slope50) + 0.30 * math.tanh(slope200)))
        score[i] = max(-1.0, min(1.0, 0.48 * ema_s + 0.30 * swing_s + 0.22 * slope_s))

    return {"t": t, "c": c, "ema50": ema50, "ema200": ema200, "atr": atr, "score": score}


def align_causal_htf_bias(
    base_times: np.ndarray,
    base_tf_sec: int,
    base_close: Optional[np.ndarray] = None,
    htf_4h_bars: Optional[Sequence[dict[str, Any]]] = None,
    htf_1d_bars: Optional[Sequence[dict[str, Any]]] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Map closed 4H and 1D structure AND causal `4H EMA50` / `4H ATR14` / `4H EMA50 extension (ATR)`
    onto each base bar `i` using ONLY HTF bars whose close timestamp is `<= base_times[i] + base_tf_sec`
    (zero intrabar HTF lookahead).
    """
    n = len(base_times)
    bias_4h = np.zeros(n, dtype=np.float64)
    bias_1d = np.zeros(n, dtype=np.float64)
    combined = np.zeros(n, dtype=np.float64)
    ema50_4h = np.full(n, np.nan, dtype=np.float64)
    atr_4h = np.full(n, np.nan, dtype=np.float64)
    ext_4h_atr = np.zeros(n, dtype=np.float64)
    if n == 0:
        return combined, bias_4h, bias_1d, ema50_4h, atr_4h, ext_4h_atr

    st4 = _compute_single_htf_structure(htf_4h_bars) if htf_4h_bars else None
    st1d = _compute_single_htf_structure(htf_1d_bars) if htf_1d_bars else None
    base_closes = base_times + int(base_tf_sec)

    has4 = st4 is not None
    has1d = st1d is not None
    if has4:
        closes4 = st4["t"] + 14400  # type: ignore[index]
        idx4 = np.searchsorted(closes4, base_closes, side="right") - 1
        valid4 = idx4 >= 25
        bias_4h[valid4] = st4["score"][idx4[valid4]]  # type: ignore[index]
        ema50_4h[valid4] = st4["ema50"][idx4[valid4]]  # type: ignore[index]
        atr_4h[valid4] = st4["atr"][idx4[valid4]]  # type: ignore[index]
        if base_close is not None and len(base_close) == n:
            with np.errstate(divide="ignore", invalid="ignore"):
                ok_ext = valid4 & np.isfinite(ema50_4h) & np.isfinite(atr_4h) & (atr_4h > 1e-12)
                ext_4h_atr[ok_ext] = (base_close[ok_ext] - ema50_4h[ok_ext]) / atr_4h[ok_ext]

    if has1d:
        closes1d = st1d["t"] + 86400  # type: ignore[index]
        idx1d = np.searchsorted(closes1d, base_closes, side="right") - 1
        valid1d = idx1d >= 25
        bias_1d[valid1d] = st1d["score"][idx1d[valid1d]]  # type: ignore[index]

    if has4 and has1d:
        combined = 0.65 * bias_4h + 0.35 * bias_1d
    elif has4:
        combined = bias_4h.copy()
    elif has1d:
        combined = bias_1d.copy()
    return combined, bias_4h, bias_1d, ema50_4h, atr_4h, ext_4h_atr


def compute_causal_feature_arrays(
    closed_bars: Sequence[dict[str, Any]],
    timeframe: str,
    htf_4h_bars: Optional[Sequence[dict[str, Any]]] = None,
    htf_1d_bars: Optional[Sequence[dict[str, Any]]] = None,
) -> dict[str, np.ndarray]:
    """
    Compute all causal technical, regime, KAMA, volatility compression, Spot Gold/FX price-action
    participation (`tr_ratio`, `body_ratio`, `clv`), and HTF (`4H EMA50` extension) arrays on closed bars.
    Every element at index `i` is strictly invariant to mutations at indices `> i`.
    """
    tf_sec = timeframe_to_seconds(timeframe)
    n = len(closed_bars)
    t = np.array([int(b["time"]) for b in closed_bars], dtype=np.int64)
    o = np.array([float(b["open"]) for b in closed_bars], dtype=np.float64)
    h = np.array([float(b["high"]) for b in closed_bars], dtype=np.float64)
    lo = np.array([float(b["low"]) for b in closed_bars], dtype=np.float64)
    c = np.array([float(b["close"]) for b in closed_bars], dtype=np.float64)
    v = np.array([float(b.get("volume", 0.0) or 0.0) for b in closed_bars], dtype=np.float64)

    if n == 0:
        empty = np.zeros(0, dtype=np.float64)
        return {
            "t": t,
            "o": empty,
            "h": empty,
            "lo": empty,
            "c": empty,
            "v": empty,
            "tr": empty,
            "tr_ratio": empty,
            "body_ratio": empty,
            "atr14": empty,
            "atr5": empty,
            "atr20": empty,
            "atr_ratio": empty,
            "adx14": empty,
            "pdi14": empty,
            "mdi14": empty,
            "adx_slope": empty,
            "di_spread": empty,
            "di_slope": empty,
            "ema20": empty,
            "kama20": empty,
            "ema50": empty,
            "ema200": empty,
            "ema50_slope": empty,
            "ema200_slope": empty,
            "rsi14": empty,
            "er20": empty,
            "chop14": empty,
            "vol_pct": empty,
            "bb_kc_ratio": empty,
            "prior_min_bb_kc": empty,
            "prior_min_vol_pct": empty,
            "prior_min_atr_ratio": empty,
            "coil_recent": empty,
            "vol_z": empty,
            "clv": empty,
            "htf_bias": empty,
            "htf_4h_bias": empty,
            "htf_1d_bias": empty,
            "htf_4h_ema50": empty,
            "htf_4h_atr14": empty,
            "htf_4h_ext_atr": empty,
        }

    tr, atr14, adx14, pdi14, mdi14 = causal_atr_adx_di(h, lo, c, 14)
    atr5 = causal_wilder_rma(tr, 5)
    atr20 = causal_wilder_rma(tr, 20)

    ema20 = causal_ema(c, 20)
    ema50 = causal_ema(c, 50)
    ema200 = causal_ema(c, 200)
    rsi14 = causal_rsi(c, 14)
    er20 = causal_kaufman_er(c, 20)
    kama20 = causal_kama(c, er20, fast_period=2, slow_period=30)
    chop14 = causal_choppiness_index(h, lo, tr, 14)
    vol_pct = causal_vol_percentile(atr14, c, 500)

    adx_slope = np.zeros(n, dtype=np.float64)
    di_spread = pdi14 - mdi14
    di_slope = np.zeros(n, dtype=np.float64)
    if n > 3:
        adx_slope[3:] = np.where(
            np.isfinite(adx14[3:]) & np.isfinite(adx14[:-3]),
            adx14[3:] - adx14[:-3],
            0.0,
        )
        di_slope[3:] = np.where(
            np.isfinite(di_spread[3:]) & np.isfinite(di_spread[:-3]),
            di_spread[3:] - di_spread[:-3],
            0.0,
        )

    ema50_slope = np.zeros(n, dtype=np.float64)
    ema200_slope = np.zeros(n, dtype=np.float64)
    if n > 5:
        with np.errstate(divide="ignore", invalid="ignore"):
            ema50_slope[5:] = np.where(atr14[5:] > 1e-12, (ema50[5:] - ema50[:-5]) / atr14[5:], 0.0)
    if n > 10:
        with np.errstate(divide="ignore", invalid="ignore"):
            ema200_slope[10:] = np.where(atr14[10:] > 1e-12, (ema200[10:] - ema200[:-10]) / atr14[10:], 0.0)

    # Bollinger(20, 2.0) vs Keltner(20, 1.5*ATR14) squeeze & volatility contraction coil
    _, std20 = causal_rolling_mean_std(c, 20)
    bb_width = 4.0 * std20
    kc_width = 3.0 * atr14
    with np.errstate(divide="ignore", invalid="ignore"):
        raw_bb_kc = np.where(kc_width > 1e-12, bb_width / kc_width, 1.5)
        bb_kc_ratio = np.where(np.isfinite(raw_bb_kc), raw_bb_kc, 1.5)
        raw_atr_r = np.where(atr20 > 1e-12, atr5 / atr20, 1.0)
        atr_ratio = np.where(np.isfinite(raw_atr_r), raw_atr_r, 1.0)
        raw_tr_r = np.where(atr14 > 1e-12, tr / atr14, 1.0)
        tr_ratio = np.where(np.isfinite(raw_tr_r), raw_tr_r, 1.0)

    # Causal trailing 6-bar prior squeeze metrics `[i-6 .. i-1]` (strictly BEFORE bar `i`!)
    prior_min_bb_kc = np.full(n, 1.5, dtype=np.float64)
    prior_min_vol_pct = np.full(n, 0.5, dtype=np.float64)
    prior_min_atr_ratio = np.full(n, 1.0, dtype=np.float64)
    for i in range(1, n):
        s_idx = max(0, i - 6)
        prior_min_bb_kc[i] = float(np.min(bb_kc_ratio[s_idx:i]))
        prior_min_vol_pct[i] = float(np.min(vol_pct[s_idx:i]))
        prior_min_atr_ratio[i] = float(np.min(atr_ratio[s_idx:i]))

    coil_bar = ((bb_kc_ratio <= 1.08) | ((atr_ratio <= 0.88) & (vol_pct <= 0.38))).astype(np.float64)
    coil_recent = np.zeros(n, dtype=np.float64)
    for i in range(1, n):
        coil_recent[i] = 1.0 if np.any(coil_bar[max(0, i - 6) : i] > 0.5) else 0.0

    # Causal 30-bar Volume Z-Score against strictly preceding 30 bars `[i-30 .. i-1]`
    vol_z = np.zeros(n, dtype=np.float64)
    for i in range(31, n):
        past_v = v[i - 30 : i]
        mv = float(np.mean(past_v))
        sv = float(np.std(past_v))
        if sv > 1e-12:
            vol_z[i] = (float(v[i]) - mv) / sv
        elif mv > 1e-12:
            vol_z[i] = (float(v[i]) / mv) - 1.0

    # Close Location Value CLV in [0, 1] and Body-to-Range ratio in [0, 1]
    span_hl = h - lo
    with np.errstate(divide="ignore", invalid="ignore"):
        clv = np.where(span_hl > 1e-12, (c - lo) / span_hl, 0.5)
        body_ratio = np.where(span_hl > 1e-12, np.abs(c - o) / span_hl, 0.0)

    eff_4h = htf_4h_bars
    if eff_4h is None and tf_sec <= 14400 and (14400 % tf_sec == 0):
        eff_4h = closed_bars if tf_sec == 14400 else resample_closed_bars_utc(closed_bars, timeframe, "4h")
    eff_1d = htf_1d_bars
    if eff_1d is None and tf_sec <= 86400 and (86400 % tf_sec == 0):
        eff_1d = closed_bars if tf_sec == 86400 else resample_closed_bars_utc(closed_bars, timeframe, "1d")

    htf_bias, htf_4h_bias, htf_1d_bias, htf_4h_ema50, htf_4h_atr14, htf_4h_ext_atr = align_causal_htf_bias(
        t,
        tf_sec,
        base_close=c,
        htf_4h_bars=eff_4h,
        htf_1d_bars=eff_1d,
    )

    return {
        "t": t,
        "o": o,
        "h": h,
        "lo": lo,
        "c": c,
        "v": v,
        "tr": tr,
        "tr_ratio": tr_ratio,
        "body_ratio": body_ratio,
        "atr14": atr14,
        "atr5": atr5,
        "atr20": atr20,
        "atr_ratio": atr_ratio,
        "adx14": adx14,
        "pdi14": pdi14,
        "mdi14": mdi14,
        "adx_slope": adx_slope,
        "di_spread": di_spread,
        "di_slope": di_slope,
        "ema20": ema20,
        "kama20": kama20,
        "ema50": ema50,
        "ema200": ema200,
        "ema50_slope": ema50_slope,
        "ema200_slope": ema200_slope,
        "rsi14": rsi14,
        "er20": er20,
        "chop14": chop14,
        "vol_pct": vol_pct,
        "bb_kc_ratio": bb_kc_ratio,
        "prior_min_bb_kc": prior_min_bb_kc,
        "prior_min_vol_pct": prior_min_vol_pct,
        "prior_min_atr_ratio": prior_min_atr_ratio,
        "coil_recent": coil_recent,
        "vol_z": vol_z,
        "clv": clv,
        "htf_bias": htf_bias,
        "htf_4h_bias": htf_4h_bias,
        "htf_1d_bias": htf_1d_bias,
        "htf_4h_ema50": htf_4h_ema50,
        "htf_4h_atr14": htf_4h_atr14,
        "htf_4h_ext_atr": htf_4h_ext_atr,
    }


def is_gold_dead_or_closed_utc(bar_close_ts: int) -> tuple[bool, str]:
    """
    Block illiquid XAUUSD rollover/Asian dead hours (`22:00-04:00 UTC`) and FX/Gold weekend closure.
    `bar_close_ts` is the exact UTC Unix timestamp when the evaluated bar closed.
    """
    dt = datetime.fromtimestamp(int(bar_close_ts), tz=timezone.utc)
    wd = dt.weekday()  # 0=Mon .. 4=Fri, 5=Sat, 6=Sun
    hr = dt.hour
    if wd == 5 or (wd == 4 and hr >= 22) or (wd == 6 and hr < 22):
        return True, "Veto: Altın (XAUUSD) hafta sonu piyasa kapalı"
    if hr in GOLD_DEAD_HOURS_UTC:
        return True, f"Veto: Altın (XAUUSD) düşük likiditeli takas/Asya saati ({hr:02d}:00 UTC, 22:00–04:00 UTC kapalı)"
    return False, ""


def is_tradfi_weekend_closed_utc(symbol: str, bar_close_ts: int) -> tuple[bool, str]:
    """Block weekend phantom bars on non-crypto FX, Metal, and Index instruments."""
    sym_u = str(symbol or "").strip().upper()
    if sym_u not in TRADFI_WEEKEND_SYMBOLS:
        return False, ""
    dt = datetime.fromtimestamp(int(bar_close_ts), tz=timezone.utc)
    wd = dt.weekday()
    hr = dt.hour
    if wd == 5 or (wd == 4 and hr >= 22) or (wd == 6 and hr < 22):
        return True, f"Veto: {sym_u} hafta sonu küresel piyasa kapalı"
    return False, ""


def evaluate_regime_at(
    idx: int,
    arrays: dict[str, np.ndarray],
    symbol: str,
    timeframe: str = "4h",
    strictness_mode: str = "INSTITUTIONAL",
    feed_status: str = "LIVE",
    is_fallback: bool = False,
    er_min_override: Optional[float] = None,
    chop_max_override: Optional[float] = None,
    shock_vol_pct: float = 0.92,
    coil_bb_kc_max: float = 1.12,
    coil_vol_pct_max: float = 0.38,
    choch_4h_ext_atr: float = 2.0,
) -> dict[str, Any]:
    """
    Classify market regime at closed bar `idx` into one of 4 deterministic states and expose
    eligibility flags for all 3 causal archetypes:
      - `is_trend_expansion`   -> `TREND_VALUE_SWEEP`
      - `has_prior_coil`       -> `COMPRESSION_BREAKOUT`
      - `is_reversal_extended` -> `STRUCTURAL_REVERSAL_CHOCH` (`>= 2.0 ATR` from `4H EMA50`)
    """
    tf_sec = timeframe_to_seconds(timeframe)
    sym_u = str(symbol or "").strip().upper()
    is_inst = str(strictness_mode or "INSTITUTIONAL").upper() != "BALANCED"

    er_min = float(er_min_override) if er_min_override is not None else (0.25 if is_inst else 0.21)
    chop_max = float(chop_max_override) if chop_max_override is not None else (61.8 if is_inst else 63.5)

    n = len(arrays["c"])
    if idx < APEX_WARMUP_BARS or idx >= n:
        return {
            "regime": REGIME_CHOP_NOISE,
            "regime_label_tr": REGIME_LABELS_TR[REGIME_CHOP_NOISE],
            "allowed": False,
            "has_prior_coil": False,
            "is_trend_expansion": False,
            "is_reversal_extended": False,
            "htf_4h_ext_atr": 0.0,
            "veto_code": "WARMUP",
            "veto_tr": f"Veto: İndikatör ısınma serisi tamamlanmadı ({max(0, idx)}/{APEX_WARMUP_BARS} kapalı mum)",
            "er20": 0.0,
            "chop14": 100.0,
            "vol_pct": 0.5,
            "adx14": 0.0,
            "adx_slope": 0.0,
            "di_spread": 0.0,
            "htf_bias": 0.0,
            "htf_4h_bias": 0.0,
            "htf_1d_bias": 0.0,
            "htf_label_tr": "Isınıyor",
        }

    if is_fallback or str(feed_status or "LIVE").upper() != "LIVE":
        return {
            "regime": REGIME_EXTREME_SHOCK,
            "regime_label_tr": REGIME_LABELS_TR[REGIME_EXTREME_SHOCK],
            "allowed": False,
            "has_prior_coil": False,
            "is_trend_expansion": False,
            "is_reversal_extended": False,
            "htf_4h_ext_atr": 0.0,
            "veto_code": "FALLBACK_FEED",
            "veto_tr": "Veto: Canlı veri akışı doğrulanamadı (sentetik veya yedek akışta sinyal üretilmez)",
            "er20": 0.0,
            "chop14": 100.0,
            "vol_pct": 1.0,
            "adx14": 0.0,
            "adx_slope": 0.0,
            "di_spread": 0.0,
            "htf_bias": 0.0,
            "htf_4h_bias": 0.0,
            "htf_1d_bias": 0.0,
            "htf_label_tr": "Veri Bekleniyor",
        }

    er = float(arrays["er20"][idx]) if math.isfinite(arrays["er20"][idx]) else 0.0
    chop = float(arrays["chop14"][idx]) if math.isfinite(arrays["chop14"][idx]) else 100.0
    vp = float(arrays["vol_pct"][idx]) if math.isfinite(arrays["vol_pct"][idx]) else 0.5
    adx = float(arrays["adx14"][idx]) if math.isfinite(arrays["adx14"][idx]) else 0.0
    adx_sl = float(arrays["adx_slope"][idx])
    di_sp = float(arrays["di_spread"][idx])
    htf = float(arrays["htf_bias"][idx])
    htf_4h = float(arrays["htf_4h_bias"][idx]) if "htf_4h_bias" in arrays else htf
    htf_1d = float(arrays["htf_1d_bias"][idx]) if "htf_1d_bias" in arrays else htf
    bb_kc = float(arrays["bb_kc_ratio"][idx])
    ext4_arr = arrays.get("htf_4h_ext_atr")
    ext4_now = float(ext4_arr[idx]) if (ext4_arr is not None and math.isfinite(ext4_arr[idx])) else 0.0
    if ext4_arr is not None:
        win4 = ext4_arr[max(0, idx - 4) : idx + 1]
        max_abs_ext4 = float(np.max(np.abs(win4))) if len(win4) > 0 else abs(ext4_now)
    else:
        max_abs_ext4 = abs(ext4_now)

    prev_atr = (
        float(arrays["atr14"][idx - 1])
        if idx > 0 and math.isfinite(arrays["atr14"][idx - 1])
        else float(arrays["atr14"][idx])
    )
    tr_mult = float(arrays["tr"][idx]) / max(prev_atr, 1e-12)
    bar_close_ts = int(arrays["t"][idx]) + tf_sec

    primary_htf = htf_4h if tf_sec <= 7200 else htf
    if primary_htf >= 0.15:
        htf_label_tr = "4S Yapı Yükseliş (Boğa)" if tf_sec <= 7200 else "4S/1G Yapı Yükseliş (Boğa)"
    elif primary_htf <= -0.15:
        htf_label_tr = "4S Yapı Düşüş (Ayı)" if tf_sec <= 7200 else "4S/1G Yapı Düşüş (Ayı)"
    else:
        htf_label_tr = "4S Yapı Nötr / Geçiş"

    # 1. Gold dead-hour (22:00-04:00 UTC) / TradFi weekend hard veto
    if sym_u in GOLD_SYMBOLS:
        dead, dead_reason = is_gold_dead_or_closed_utc(bar_close_ts)
        if dead:
            regime_now = REGIME_CHOP_NOISE if (er < er_min or chop > chop_max) else REGIME_COMPRESSION_COIL
            return {
                "regime": regime_now,
                "regime_label_tr": REGIME_LABELS_TR[regime_now],
                "allowed": False,
                "has_prior_coil": False,
                "is_trend_expansion": False,
                "is_reversal_extended": False,
                "htf_4h_ext_atr": round(ext4_now, 2),
                "veto_code": "GOLD_DEAD_HOURS",
                "veto_tr": dead_reason,
                "er20": round(er, 4),
                "chop14": round(chop, 2),
                "vol_pct": round(vp, 4),
                "adx14": round(adx, 2),
                "adx_slope": round(adx_sl, 2),
                "di_spread": round(di_sp, 2),
                "htf_bias": round(htf, 3),
                "htf_4h_bias": round(htf_4h, 3),
                "htf_1d_bias": round(htf_1d, 3),
                "htf_label_tr": htf_label_tr,
            }
    elif sym_u in TRADFI_WEEKEND_SYMBOLS:
        wk_closed, wk_reason = is_tradfi_weekend_closed_utc(sym_u, bar_close_ts)
        if wk_closed:
            return {
                "regime": REGIME_CHOP_NOISE,
                "regime_label_tr": REGIME_LABELS_TR[REGIME_CHOP_NOISE],
                "allowed": False,
                "has_prior_coil": False,
                "is_trend_expansion": False,
                "is_reversal_extended": False,
                "htf_4h_ext_atr": round(ext4_now, 2),
                "veto_code": "WEEKEND_CLOSED",
                "veto_tr": wk_reason,
                "er20": round(er, 4),
                "chop14": round(chop, 2),
                "vol_pct": round(vp, 4),
                "adx14": round(adx, 2),
                "adx_slope": round(adx_sl, 2),
                "di_spread": round(di_sp, 2),
                "htf_bias": round(htf, 3),
                "htf_4h_bias": round(htf_4h, 3),
                "htf_1d_bias": round(htf_1d, 3),
                "htf_label_tr": htf_label_tr,
            }

    # 2. Extreme shock hard veto (`vol_pct >= 0.92` or `TR >= 4.0 * ATR`)
    if vp >= shock_vol_pct or tr_mult >= 4.0:
        return {
            "regime": REGIME_EXTREME_SHOCK,
            "regime_label_tr": REGIME_LABELS_TR[REGIME_EXTREME_SHOCK],
            "allowed": False,
            "has_prior_coil": False,
            "is_trend_expansion": False,
            "is_reversal_extended": False,
            "htf_4h_ext_atr": round(ext4_now, 2),
            "veto_code": "EXTREME_SHOCK",
            "veto_tr": (
                f"Veto: Aşırı oynaklık şoku (Oynaklık yüzdeliği %{vp * 100:.0f} ≥ %{shock_vol_pct * 100:.0f}"
                f" · TR {tr_mult:.1f}x ATR — tasfiye/haber savrulması)"
            ),
            "er20": round(er, 4),
            "chop14": round(chop, 2),
            "vol_pct": round(vp, 4),
            "adx14": round(adx, 2),
            "adx_slope": round(adx_sl, 2),
            "di_spread": round(di_sp, 2),
            "htf_bias": round(htf, 3),
            "htf_4h_bias": round(htf_4h, 3),
            "htf_1d_bias": round(htf_1d, 3),
            "htf_label_tr": htf_label_tr,
        }

    # Causal trailing 6-bar prior-coil, directional trend, and 4H-extension reversal flags
    prior_bb_kc = (
        float(arrays["prior_min_bb_kc"][idx])
        if "prior_min_bb_kc" in arrays
        else (float(arrays["bb_kc_ratio"][idx - 1]) if idx >= 1 else bb_kc)
    )
    prior_vp = float(arrays["prior_min_vol_pct"][idx]) if "prior_min_vol_pct" in arrays else vp
    prior_atr_r = float(arrays["prior_min_atr_ratio"][idx]) if "prior_min_atr_ratio" in arrays else 1.0
    prev_vp = float(arrays["vol_pct"][idx - 1]) if idx >= 1 else vp

    eff_coil_max = float(coil_bb_kc_max) + (0.04 if not is_inst else 0.0)
    has_prior_coil = bool(
        (prior_bb_kc <= eff_coil_max or (prior_vp <= coil_vol_pct_max and prior_atr_r <= 0.90))
        and prev_vp <= 0.75
    )
    is_trend_expansion = bool(er >= er_min and chop <= chop_max)
    is_reversal_extended = bool(max_abs_ext4 >= float(choch_4h_ext_atr))

    # 3. Established directional regime (`TREND_EXPANSION`)
    if is_trend_expansion:
        return {
            "regime": REGIME_TREND_EXPANSION,
            "regime_label_tr": REGIME_LABELS_TR[REGIME_TREND_EXPANSION],
            "allowed": True,
            "has_prior_coil": has_prior_coil,
            "is_trend_expansion": True,
            "is_reversal_extended": is_reversal_extended,
            "htf_4h_ext_atr": round(ext4_now, 2),
            "veto_code": None,
            "veto_tr": None,
            "er20": round(er, 4),
            "chop14": round(chop, 2),
            "vol_pct": round(vp, 4),
            "adx14": round(adx, 2),
            "adx_slope": round(adx_sl, 2),
            "di_spread": round(di_sp, 2),
            "htf_bias": round(htf, 3),
            "htf_4h_bias": round(htf_4h, 3),
            "htf_1d_bias": round(htf_1d, 3),
            "htf_label_tr": htf_label_tr,
        }

    # 4. Prior Volatility Squeeze Regime (`COMPRESSION_COIL`) — allowed WITHOUT backward ER_20 floor
    if has_prior_coil:
        return {
            "regime": REGIME_COMPRESSION_COIL,
            "regime_label_tr": REGIME_LABELS_TR[REGIME_COMPRESSION_COIL],
            "allowed": True,
            "has_prior_coil": True,
            "is_trend_expansion": False,
            "is_reversal_extended": is_reversal_extended,
            "htf_4h_ext_atr": round(ext4_now, 2),
            "veto_code": None,
            "veto_tr": None,
            "er20": round(er, 4),
            "chop14": round(chop, 2),
            "vol_pct": round(vp, 4),
            "adx14": round(adx, 2),
            "adx_slope": round(adx_sl, 2),
            "di_spread": round(di_sp, 2),
            "htf_bias": round(htf, 3),
            "htf_4h_bias": round(htf_4h, 3),
            "htf_1d_bias": round(htf_1d, 3),
            "htf_label_tr": htf_label_tr,
        }

    # 5. Extreme 4H Extension Reversal Window (eligible strictly for `STRUCTURAL_REVERSAL_CHOCH`)
    if is_reversal_extended:
        return {
            "regime": REGIME_TREND_EXPANSION,
            "regime_label_tr": "4S Aşırı Uzama / Dönüş Bölgesi",
            "allowed": True,
            "has_prior_coil": False,
            "is_trend_expansion": False,
            "is_reversal_extended": True,
            "htf_4h_ext_atr": round(ext4_now, 2),
            "veto_code": None,
            "veto_tr": None,
            "er20": round(er, 4),
            "chop14": round(chop, 2),
            "vol_pct": round(vp, 4),
            "adx14": round(adx, 2),
            "adx_slope": round(adx_sl, 2),
            "di_spread": round(di_sp, 2),
            "htf_bias": round(htf, 3),
            "htf_4h_bias": round(htf_4h, 3),
            "htf_1d_bias": round(htf_1d, 3),
            "htf_label_tr": htf_label_tr,
        }

    # 6. Uncompressed mid-range Chop / Noise hard veto
    why_bits: list[str] = []
    if er < er_min:
        why_bits.append(f"ER {er:.2f} < {er_min:.2f}")
    if chop > chop_max:
        why_bits.append(f"CHOP {chop:.1f} > {chop_max:.1f}")
    return {
        "regime": REGIME_CHOP_NOISE,
        "regime_label_tr": REGIME_LABELS_TR[REGIME_CHOP_NOISE],
        "allowed": False,
        "has_prior_coil": False,
        "is_trend_expansion": False,
        "is_reversal_extended": False,
        "htf_4h_ext_atr": round(ext4_now, 2),
        "veto_code": "CHOP_NOISE",
        "veto_tr": f"Veto: Yatay testere rejimi ({', '.join(why_bits)} · sıkışma yayı yok)",
        "er20": round(er, 4),
        "chop14": round(chop, 2),
        "vol_pct": round(vp, 4),
        "adx14": round(adx, 2),
        "adx_slope": round(adx_sl, 2),
        "di_spread": round(di_sp, 2),
        "htf_bias": round(htf, 3),
        "htf_4h_bias": round(htf_4h, 3),
        "htf_1d_bias": round(htf_1d, 3),
        "htf_label_tr": htf_label_tr,
    }
