"""
4-State Mathematical Market Regime Gate for APEX (`APEX_TRUTH_V1`).

Strictly causal on closed bars only (`bar_ts + tf_sec <= now_ts`).
Computes vectorized, zero-lookahead:
  - Kaufman Efficiency Ratio (`ER_20`)
  - Choppiness Index (`CHOP_14`)
  - Rolling 500-bar ATR/Close Volatility Percentile (`vol_pct`)
  - Wilder ATR(14), ADX(14), +DI/-DI & DI/ADX slopes
  - Bollinger / Keltner Compression Ratio & Volume Z-Score
  - Higher-Timeframe (4H + 1D) Swing Structure & EMA50/EMA200 slope

Classifies every closed bar into:
  - `TREND_EXPANSION`
  - `COMPRESSION_COIL`
  - `CHOP_NOISE`
  - `EXTREME_SHOCK`

Hard Anti-Hallucination Vetoes immediately block signals during `CHOP_NOISE`, `EXTREME_SHOCK`,
synthetic/fallback feeds, or illiquid `XAUUSD` rollover/Asian dead hours (`22:00-05:00 UTC`).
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

GOLD_DEAD_HOURS_UTC: frozenset[int] = frozenset({22, 23, 0, 1, 2, 3, 4})
GOLD_SYMBOLS: frozenset[str] = frozenset({"XAUUSD"})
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
    """Compute causal structure score in [-1, +1] on closed HTF (4H or 1D) bars."""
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
        elif c[i] > e50 and slope50 > 0.10:
            ema_s = 0.45
        elif c[i] < e50 and slope50 < -0.10:
            ema_s = -0.45

        swing_s = 0.0
        if math.isfinite(hh_10[i]) and math.isfinite(hh_10[i - 10]):
            if hh_10[i] >= hh_10[i - 10] and ll_10[i] >= ll_10[i - 10]:
                swing_s = 1.0
            elif hh_10[i] <= hh_10[i - 10] and ll_10[i] <= ll_10[i - 10]:
                swing_s = -1.0

        slope_s = max(-1.0, min(1.0, 0.6 * math.tanh(slope50) + 0.4 * math.tanh(slope200)))
        score[i] = max(-1.0, min(1.0, 0.50 * ema_s + 0.30 * swing_s + 0.20 * slope_s))

    return {"t": t, "c": c, "ema50": ema50, "ema200": ema200, "atr": atr, "score": score}


def align_causal_htf_bias(
    base_times: np.ndarray,
    base_tf_sec: int,
    htf_4h_bars: Optional[Sequence[dict[str, Any]]] = None,
    htf_1d_bars: Optional[Sequence[dict[str, Any]]] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Map closed 4H and 1D structure onto each base bar `i` using ONLY HTF bars whose close
    timestamp is `<= base_times[i] + base_tf_sec` (zero intrabar HTF lookahead).
    """
    n = len(base_times)
    bias_4h = np.zeros(n, dtype=np.float64)
    bias_1d = np.zeros(n, dtype=np.float64)
    combined = np.zeros(n, dtype=np.float64)
    if n == 0:
        return combined, bias_4h, bias_1d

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

    if has1d:
        closes1d = st1d["t"] + 86400  # type: ignore[index]
        idx1d = np.searchsorted(closes1d, base_closes, side="right") - 1
        valid1d = idx1d >= 25
        bias_1d[valid1d] = st1d["score"][idx1d[valid1d]]  # type: ignore[index]

    if has4 and has1d:
        combined = 0.60 * bias_4h + 0.40 * bias_1d
    elif has4:
        combined = bias_4h.copy()
    elif has1d:
        combined = bias_1d.copy()
    return combined, bias_4h, bias_1d


def compute_causal_feature_arrays(
    closed_bars: Sequence[dict[str, Any]],
    timeframe: str,
    htf_4h_bars: Optional[Sequence[dict[str, Any]]] = None,
    htf_1d_bars: Optional[Sequence[dict[str, Any]]] = None,
) -> dict[str, np.ndarray]:
    """
    Compute all causal technical, regime, volatility compression, and HTF arrays on closed bars.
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
            "atr14": empty,
            "atr5": empty,
            "atr20": empty,
            "adx14": empty,
            "pdi14": empty,
            "mdi14": empty,
            "adx_slope": empty,
            "di_spread": empty,
            "di_slope": empty,
            "ema20": empty,
            "ema50": empty,
            "ema200": empty,
            "ema50_slope": empty,
            "ema200_slope": empty,
            "rsi14": empty,
            "er20": empty,
            "chop14": empty,
            "vol_pct": empty,
            "bb_kc_ratio": empty,
            "coil_recent": empty,
            "vol_z": empty,
            "clv": empty,
            "htf_bias": empty,
            "htf_4h_bias": empty,
            "htf_1d_bias": empty,
        }

    tr, atr14, adx14, pdi14, mdi14 = causal_atr_adx_di(h, lo, c, 14)
    atr5 = causal_wilder_rma(tr, 5)
    atr20 = causal_wilder_rma(tr, 20)

    ema20 = causal_ema(c, 20)
    ema50 = causal_ema(c, 50)
    ema200 = causal_ema(c, 200)
    rsi14 = causal_rsi(c, 14)
    er20 = causal_kaufman_er(c, 20)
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
        bb_kc_ratio = np.where(kc_width > 1e-12, bb_width / kc_width, 1.5)
        atr_ratio = np.where(atr20 > 1e-12, atr5 / atr20, 1.0)

    # `coil_recent[i]`: was volatility compressed in any of the prior 8 bars `[i-8 .. i-1]`?
    coil_bar = ((bb_kc_ratio <= 1.08) | (atr_ratio <= 0.90) | (vol_pct <= 0.42)).astype(np.float64)
    coil_recent = np.zeros(n, dtype=np.float64)
    for i in range(8, n):
        coil_recent[i] = 1.0 if np.any(coil_bar[max(0, i - 8) : i] > 0.5) else 0.0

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

    # Close Location Value CLV in [0, 1]
    span_hl = h - lo
    with np.errstate(divide="ignore", invalid="ignore"):
        clv = np.where(span_hl > 1e-12, (c - lo) / span_hl, 0.5)

    eff_4h = htf_4h_bars
    if eff_4h is None and tf_sec <= 14400 and (14400 % tf_sec == 0):
        eff_4h = closed_bars if tf_sec == 14400 else resample_closed_bars_utc(closed_bars, timeframe, "4h")
    eff_1d = htf_1d_bars
    if eff_1d is None and tf_sec <= 86400 and (86400 % tf_sec == 0):
        eff_1d = closed_bars if tf_sec == 86400 else resample_closed_bars_utc(closed_bars, timeframe, "1d")

    htf_bias, htf_4h_bias, htf_1d_bias = align_causal_htf_bias(
        t,
        tf_sec,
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
        "atr14": atr14,
        "atr5": atr5,
        "atr20": atr20,
        "adx14": adx14,
        "pdi14": pdi14,
        "mdi14": mdi14,
        "adx_slope": adx_slope,
        "di_spread": di_spread,
        "di_slope": di_slope,
        "ema20": ema20,
        "ema50": ema50,
        "ema200": ema200,
        "ema50_slope": ema50_slope,
        "ema200_slope": ema200_slope,
        "rsi14": rsi14,
        "er20": er20,
        "chop14": chop14,
        "vol_pct": vol_pct,
        "bb_kc_ratio": bb_kc_ratio,
        "coil_recent": coil_recent,
        "vol_z": vol_z,
        "clv": clv,
        "htf_bias": htf_bias,
        "htf_4h_bias": htf_4h_bias,
        "htf_1d_bias": htf_1d_bias,
    }


def is_gold_dead_or_closed_utc(bar_close_ts: int) -> tuple[bool, str]:
    """
    Block illiquid XAUUSD rollover/Asian dead hours (`22:00-05:00 UTC`) and FX/Gold weekend closure.
    `bar_close_ts` is the exact UTC Unix timestamp when the evaluated bar closed.
    """
    dt = datetime.fromtimestamp(int(bar_close_ts), tz=timezone.utc)
    wd = dt.weekday()  # 0=Mon .. 4=Fri, 5=Sat, 6=Sun
    hr = dt.hour
    if wd == 5 or (wd == 4 and hr >= 22) or (wd == 6 and hr < 22):
        return True, "Veto: Altın (XAUUSD) hafta sonu piyasa kapalı"
    if hr in GOLD_DEAD_HOURS_UTC:
        return True, f"Veto: Altın (XAUUSD) düşük likiditeli Asya/takas saati ({hr:02d}:00 UTC, 22:00–05:00 UTC kapalı)"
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
) -> dict[str, Any]:
    """
    Classify market regime at closed bar `idx` into one of 4 deterministic states and apply
    Hard Anti-Hallucination Vetoes.
    """
    tf_sec = timeframe_to_seconds(timeframe)
    sym_u = str(symbol or "").strip().upper()
    is_inst = str(strictness_mode or "INSTITUTIONAL").upper() != "BALANCED"

    er_min = float(er_min_override) if er_min_override is not None else (0.28 if is_inst else 0.24)
    chop_max = float(chop_max_override) if chop_max_override is not None else (61.8 if is_inst else 63.5)

    n = len(arrays["c"])
    if idx < APEX_WARMUP_BARS or idx >= n:
        return {
            "regime": REGIME_CHOP_NOISE,
            "regime_label_tr": REGIME_LABELS_TR[REGIME_CHOP_NOISE],
            "allowed": False,
            "veto_code": "WARMUP",
            "veto_tr": f"Veto: İndikatör ısınma serisi tamamlanmadı ({max(0, idx)}/{APEX_WARMUP_BARS} kapalı mum)",
            "er20": 0.0,
            "chop14": 100.0,
            "vol_pct": 0.5,
            "adx14": 0.0,
            "adx_slope": 0.0,
            "di_spread": 0.0,
            "htf_bias": 0.0,
            "htf_label_tr": "Isınıyor",
        }

    if is_fallback or str(feed_status or "LIVE").upper() != "LIVE":
        return {
            "regime": REGIME_EXTREME_SHOCK,
            "regime_label_tr": REGIME_LABELS_TR[REGIME_EXTREME_SHOCK],
            "allowed": False,
            "veto_code": "FALLBACK_FEED",
            "veto_tr": "Veto: Canlı veri akışı doğrulanamadı (sentetik veya yedek akışta sinyal üretilmez)",
            "er20": 0.0,
            "chop14": 100.0,
            "vol_pct": 1.0,
            "adx14": 0.0,
            "adx_slope": 0.0,
            "di_spread": 0.0,
            "htf_bias": 0.0,
            "htf_label_tr": "Veri Bekleniyor",
        }

    er = float(arrays["er20"][idx]) if math.isfinite(arrays["er20"][idx]) else 0.0
    chop = float(arrays["chop14"][idx]) if math.isfinite(arrays["chop14"][idx]) else 100.0
    vp = float(arrays["vol_pct"][idx]) if math.isfinite(arrays["vol_pct"][idx]) else 0.5
    adx = float(arrays["adx14"][idx]) if math.isfinite(arrays["adx14"][idx]) else 0.0
    adx_sl = float(arrays["adx_slope"][idx])
    di_sp = float(arrays["di_spread"][idx])
    htf = float(arrays["htf_bias"][idx])
    bb_kc = float(arrays["bb_kc_ratio"][idx])
    coil_rec = bool(arrays["coil_recent"][idx] > 0.5)
    prev_atr = float(arrays["atr14"][idx - 1]) if idx > 0 and math.isfinite(arrays["atr14"][idx - 1]) else float(arrays["atr14"][idx])
    tr_mult = float(arrays["tr"][idx]) / max(prev_atr, 1e-12)
    bar_close_ts = int(arrays["t"][idx]) + tf_sec

    if htf >= 0.22:
        htf_label_tr = "Üst Zaman Dilimi Yükseliş (4S/1G Boğa)"
    elif htf <= -0.22:
        htf_label_tr = "Üst Zaman Dilimi Düşüş (4S/1G Ayı)"
    else:
        htf_label_tr = "Üst Zaman Dilimi Nötr / Geçiş"

    # 1. Gold dead-hour / weekend hard veto
    if sym_u in GOLD_SYMBOLS:
        dead, dead_reason = is_gold_dead_or_closed_utc(bar_close_ts)
        if dead:
            regime_now = REGIME_CHOP_NOISE if (er < er_min or chop > chop_max) else REGIME_COMPRESSION_COIL
            return {
                "regime": regime_now,
                "regime_label_tr": REGIME_LABELS_TR[regime_now],
                "allowed": False,
                "veto_code": "GOLD_DEAD_HOURS",
                "veto_tr": dead_reason,
                "er20": round(er, 4),
                "chop14": round(chop, 2),
                "vol_pct": round(vp, 4),
                "adx14": round(adx, 2),
                "adx_slope": round(adx_sl, 2),
                "di_spread": round(di_sp, 2),
                "htf_bias": round(htf, 3),
                "htf_label_tr": htf_label_tr,
            }

    # 2. Extreme shock hard veto
    if vp >= shock_vol_pct or tr_mult >= 4.0:
        return {
            "regime": REGIME_EXTREME_SHOCK,
            "regime_label_tr": REGIME_LABELS_TR[REGIME_EXTREME_SHOCK],
            "allowed": False,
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
            "htf_label_tr": htf_label_tr,
        }

    # Check whether bar `idx` is a genuine low-volatility tight squeeze (`COMPRESSION_COIL`) resolving
    prev_bb_kc = float(arrays["bb_kc_ratio"][idx - 1]) if idx >= 1 else bb_kc
    atr5_now = float(arrays["atr5"][idx]) if math.isfinite(arrays["atr5"][idx]) else prev_atr
    atr20_now = float(arrays["atr20"][idx]) if math.isfinite(arrays["atr20"][idx]) else prev_atr
    atr_squeeze = (atr5_now / max(atr20_now, 1e-12)) <= 0.92
    er_prev = float(arrays["er20"][idx - 1]) if idx >= 1 and math.isfinite(arrays["er20"][idx - 1]) else 0.0
    is_tight_coil_release = (
        (prev_bb_kc <= 1.04 or (coil_rec and atr_squeeze))
        and vp <= 0.58
        and tr_mult >= 0.95
        and er >= max(0.16, er_prev)
        and abs(htf) >= (0.12 if is_inst else 0.05)
    )

    if is_tight_coil_release and (er < er_min or chop > chop_max):
        return {
            "regime": REGIME_COMPRESSION_COIL,
            "regime_label_tr": REGIME_LABELS_TR[REGIME_COMPRESSION_COIL],
            "allowed": True,
            "veto_code": None,
            "veto_tr": None,
            "er20": round(er, 4),
            "chop14": round(chop, 2),
            "vol_pct": round(vp, 4),
            "adx14": round(adx, 2),
            "adx_slope": round(adx_sl, 2),
            "di_spread": round(di_sp, 2),
            "htf_bias": round(htf, 3),
            "htf_label_tr": htf_label_tr,
        }

    # 3. Chop / Noise hard veto (uncompressed low-efficiency sideways whipsaw)
    if er < er_min or chop > chop_max:
        why_bits: list[str] = []
        if er < er_min:
            why_bits.append(f"ER {er:.2f} < {er_min:.2f}")
        if chop > chop_max:
            why_bits.append(f"CHOP {chop:.1f} > {chop_max:.1f}")
        return {
            "regime": REGIME_CHOP_NOISE,
            "regime_label_tr": REGIME_LABELS_TR[REGIME_CHOP_NOISE],
            "allowed": False,
            "veto_code": "CHOP_NOISE",
            "veto_tr": f"Veto: Yatay testere rejimi ({', '.join(why_bits)})",
            "er20": round(er, 4),
            "chop14": round(chop, 2),
            "vol_pct": round(vp, 4),
            "adx14": round(adx, 2),
            "adx_slope": round(adx_sl, 2),
            "di_spread": round(di_sp, 2),
            "htf_bias": round(htf, 3),
            "htf_label_tr": htf_label_tr,
        }

    # 4. Valid directional regimes: COMPRESSION_COIL vs TREND_EXPANSION
    is_coil = (bb_kc <= 1.06 or prev_bb_kc <= 1.06 or (coil_rec and adx < 23.0))
    regime_state = REGIME_COMPRESSION_COIL if is_coil else REGIME_TREND_EXPANSION
    return {
        "regime": regime_state,
        "regime_label_tr": REGIME_LABELS_TR[regime_state],
        "allowed": True,
        "veto_code": None,
        "veto_tr": None,
        "er20": round(er, 4),
        "chop14": round(chop, 2),
        "vol_pct": round(vp, 4),
        "adx14": round(adx, 2),
        "adx_slope": round(adx_sl, 2),
        "di_spread": round(di_sp, 2),
        "htf_bias": round(htf, 3),
        "htf_label_tr": htf_label_tr,
    }
