"""Vectorized quantitative technical indicators and Smart Money Concepts (SMC/ICT) detectors."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from app.indicators.pine import (
    pine_adx,
    pine_atr,
    pine_ema,
    pine_rsi,
    pine_session_vwap,
)
from app.models import ChartMarker, ChartPriceLine, ChartZoneOverlay, IndicatorPoint, IndicatorSeries


def candles_to_df(candles: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(candles)
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = df[col].astype(float)
    df["time"] = df["time"].astype(int)
    return df


def ema(series: pd.Series, period: int) -> pd.Series:
    return pine_ema(series, period)


def sma(series: pd.Series, period: int) -> pd.Series:
    arr = series.to_numpy(dtype=np.float64, copy=False)
    n = len(arr)
    if n == 0 or period <= 1:
        return series.astype(float)
    out = np.empty(n, dtype=np.float64)
    csum = np.cumsum(arr, dtype=np.float64)
    w = min(n, period)
    out[:w] = csum[:w] / np.arange(1, w + 1, dtype=np.float64)
    if n > period:
        out[period:] = (csum[period:] - csum[:-period]) / float(period)
    return pd.Series(out, index=series.index, dtype=float)


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    return pine_rsi(series, period)


def macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> tuple[pd.Series, pd.Series, pd.Series]:
    ema_fast = ema(series, fast)
    ema_slow = ema(series, slow)
    macd_line = ema_fast - ema_slow
    signal_line = ema(macd_line, signal)
    hist = macd_line - signal_line
    return macd_line, signal_line, hist


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    return pine_atr(df, period)


def adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    return pine_adx(df, period)


def bollinger_bands(series: pd.Series, period: int = 20, std_mult: float = 2.0) -> tuple[pd.Series, pd.Series, pd.Series]:
    arr = series.to_numpy(dtype=np.float64, copy=False)
    n = len(arr)
    if n == 0:
        empty = pd.Series([], index=series.index, dtype=float)
        return empty, empty, empty
    if n < period or period <= 1:
        mid_s = sma(series, period)
        std_s = series.rolling(window=period, min_periods=1).std().fillna(0.0)
        return mid_s + std_mult * std_s, mid_s, mid_s - std_mult * std_s

    from numpy.lib.stride_tricks import sliding_window_view

    mid_arr = np.empty(n, dtype=np.float64)
    std_arr = np.zeros(n, dtype=np.float64)
    csum = np.cumsum(arr, dtype=np.float64)
    mid_arr[:period] = csum[:period] / np.arange(1, period + 1, dtype=np.float64)
    if n > period:
        mid_arr[period:] = (csum[period:] - csum[:-period]) / float(period)
    for i in range(1, period):
        std_arr[i] = float(np.std(arr[: i + 1], ddof=1))
    wins = sliding_window_view(arr, period)
    std_arr[period - 1 :] = np.std(wins, axis=1, ddof=1)
    band = std_mult * std_arr
    return (
        pd.Series(mid_arr + band, index=series.index, dtype=float),
        pd.Series(mid_arr, index=series.index, dtype=float),
        pd.Series(mid_arr - band, index=series.index, dtype=float),
    )


def keltner_channels(df: pd.DataFrame, period: int = 20, atr_mult: float = 1.5) -> tuple[pd.Series, pd.Series, pd.Series]:
    mid = ema(df["close"], period)
    band = atr(df, period) * atr_mult
    return mid + band, mid, mid - band


def choppiness_index(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Choppiness Index (0-100): <38 strongly trending, >61.8 range-bound/choppy (pure NumPy sliding window)."""
    icache = df.__dict__.get("_qe_memo")
    if icache is not None:
        hit = icache.get(("chop", period))
        if hit is not None:
            return hit
    n = len(df)
    if n == 0:
        return pd.Series([], index=df.index, dtype=float)
    qcols = df.__dict__.get("_qe_cols")
    if qcols is not None:
        _, opens, high, low, close, _ = qcols
        open0 = float(opens[0])
    else:
        high = df["high"].to_numpy(dtype=np.float64, copy=False)
        low = df["low"].to_numpy(dtype=np.float64, copy=False)
        close = df["close"].to_numpy(dtype=np.float64, copy=False)
        open0 = float(df["open"].iat[0])
    prev_close = np.empty(n, dtype=np.float64)
    prev_close[0] = open0
    if n > 1:
        prev_close[1:] = close[:-1]
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev_close), np.abs(low - prev_close)))

    out = np.full(n, 50.0, dtype=np.float64)
    if n >= period and period > 1:
        from numpy.lib.stride_tricks import sliding_window_view

        csum = np.empty(n + 1, dtype=np.float64)
        csum[0] = 0.0
        np.cumsum(tr, out=csum[1:])
        tr_sum = csum[period:] - csum[:-period]
        h_max = sliding_window_view(high, period).max(axis=1)
        l_min = sliding_window_view(low, period).min(axis=1)
        rng = h_max - l_min
        valid = (rng > 0.0) & (tr_sum > 0.0)
        denom = np.log10(float(period))
        vals = np.where(valid, 100.0 * np.log10(np.where(valid, tr_sum / np.where(valid, rng, 1.0), 1.0)) / denom, 50.0)
        out[period - 1 :] = np.clip(vals, 0.0, 100.0)
    res = pd.Series(out, index=df.index, copy=False)
    res.__dict__["_qe_np"] = out
    if icache is not None:
        icache[("chop", period)] = res
    return res


def detect_volatility_squeeze(df: pd.DataFrame) -> dict[str, Any]:
    icache = df.__dict__.get("_qe_memo")
    if icache is not None:
        hit = icache.get(("sqz",))
        if hit is not None:
            return hit
    closes_s = df.__dict__.get("_qe_close_s")
    if closes_s is None:
        closes_s = df["close"]
    bb_upper, _, bb_lower = bollinger_bands(closes_s, 20, 2.0)
    kc_upper, _, kc_lower = keltner_channels(df, 20, 1.5)
    bu = bb_upper.to_numpy(dtype=np.float64, copy=False)
    bl = bb_lower.to_numpy(dtype=np.float64, copy=False)
    ku = kc_upper.to_numpy(dtype=np.float64, copy=False)
    kl = kc_lower.to_numpy(dtype=np.float64, copy=False)
    sq_arr = (bu < ku) & (bl > kl)
    is_squeezing_now = bool(sq_arr[-1])
    recent_squeeze = bool(sq_arr[-6:-1].any()) if len(sq_arr) >= 2 else False
    fired_release = bool(recent_squeeze and not is_squeezing_now)
    c_last = float(closes_s.__dict__["_qe_np"][-1] if "_qe_np" in closes_s.__dict__ else closes_s.iat[-1])
    bb_width = ((float(bu[-1]) - float(bl[-1])) / c_last) if c_last != 0.0 else 0.0
    res = {
        "squeeze_on": is_squeezing_now,
        "recent_squeeze": recent_squeeze,
        "squeeze_release": fired_release,
        "bb_width_pct": round(bb_width * 100, 3),
    }
    if icache is not None:
        icache[("sqz",)] = res
    return res


def anchored_vwap(df: pd.DataFrame, anchor_lookback: int = 48) -> pd.Series:
    """TradingView Session VWAP (hlc3, strict 00:00 UTC daily reset)."""
    return pine_session_vwap(df)


def volume_delta_zscore(df: pd.DataFrame, lookback: int = 30) -> dict[str, float]:
    icache = df.__dict__.get("_qe_memo")
    if icache is not None:
        hit = icache.get(("vdz", lookback))
        if hit is not None:
            return hit
    n = len(df)
    if n == 0:
        return {"volume_ratio": 1.0, "delta_zscore": 0.0, "latest_signed_delta": 0.0}
    w = min(n, lookback)
    qcols = df.__dict__.get("_qe_cols")
    if qcols is not None:
        _, _, high_all, low_all, close_all, vol_all = qcols
        high, low, close, vol = high_all[-w:], low_all[-w:], close_all[-w:], vol_all[-w:]
    else:
        high = df["high"].to_numpy(dtype=np.float64, copy=False)[-w:]
        low = df["low"].to_numpy(dtype=np.float64, copy=False)[-w:]
        close = df["close"].to_numpy(dtype=np.float64, copy=False)[-w:]
        vol = df["volume"].to_numpy(dtype=np.float64, copy=False)[-w:]
    rng = high - low
    buy_ratio = np.where(rng != 0.0, (close - low) / np.where(rng != 0.0, rng, 1.0), 0.5)
    signed_vol = vol * (2.0 * buy_ratio - 1.0)
    mean_v = float(np.mean(vol)) or 1.0
    vol_ratio = float(vol[-1] / mean_v)
    std_delta = float(np.std(signed_vol, ddof=1) if w > 1 else 1.0) or 1.0
    mean_delta = float(np.mean(signed_vol)) or 0.0
    z_delta = float((signed_vol[-1] - mean_delta) / std_delta)
    res = {
        "volume_ratio": round(vol_ratio, 2),
        "delta_zscore": round(z_delta, 2),
        "latest_signed_delta": round(float(signed_vol[-1]), 2),
    }
    if icache is not None:
        icache[("vdz", lookback)] = res
    return res


def detect_rsi_macd_divergence(df: pd.DataFrame, lookback: int = 36) -> dict[str, bool]:
    if len(df) < lookback:
        return {"hidden_bullish": False, "hidden_bearish": False}

    sub = df.iloc[-lookback:].reset_index(drop=True)
    rsi_s = rsi(sub["close"], 14)
    _, _, hist_s = macd(sub["close"])

    mid = len(sub) // 2
    low1_idx = int(sub["low"].iloc[:mid].idxmin())
    low2_idx = int(sub["low"].iloc[mid:].idxmin())
    high1_idx = int(sub["high"].iloc[:mid].idxmax())
    high2_idx = int(sub["high"].iloc[mid:].idxmax())

    # Hidden bullish: higher price low + lower RSI/MACD low (continuation in uptrend)
    hidden_bull = bool(
        sub["low"].iloc[low2_idx] > sub["low"].iloc[low1_idx]
        and (rsi_s.iloc[low2_idx] < rsi_s.iloc[low1_idx] or hist_s.iloc[low2_idx] < hist_s.iloc[low1_idx])
    )
    # Hidden bearish: lower price high + higher RSI/MACD high (continuation in downtrend)
    hidden_bear = bool(
        sub["high"].iloc[high2_idx] < sub["high"].iloc[high1_idx]
        and (rsi_s.iloc[high2_idx] > rsi_s.iloc[high1_idx] or hist_s.iloc[high2_idx] > hist_s.iloc[high1_idx])
    )
    return {"hidden_bullish": hidden_bull, "hidden_bearish": hidden_bear}


def detect_session_levels(df: pd.DataFrame) -> dict[str, Any]:
    """Identify Asia range High/Low and current UTC session killzone status."""
    now_utc = datetime.now(timezone.utc)
    hour = now_utc.hour
    icache = df.__dict__.get("_qe_memo")
    if icache is not None:
        hit = icache.get(("sess", hour))
        if hit is not None:
            return hit
    in_london_kz = 7 <= hour < 10
    in_ny_kz = 12 <= hour < 15
    in_overlap = 12 <= hour < 16

    n = len(df)
    qcols = df.__dict__.get("_qe_cols")
    if qcols is not None:
        t_all, _, h_all, l_all, _, _ = qcols
        s_slice = slice(n - 48, n - 16) if n >= 48 else slice(0, max(1, n // 2))
        h_sub = h_all[s_slice]
        l_sub = l_all[s_slice]
        t_sub = t_all[s_slice]
        hi_pos = int(np.argmax(h_sub))
        lo_pos = int(np.argmin(l_sub))
        asia_high = float(h_sub[hi_pos])
        asia_low = float(l_sub[lo_pos])
        asia_high_time = int(t_sub[hi_pos])
        asia_low_time = int(t_sub[lo_pos])
    else:
        asia_slice = df.iloc[-48:-16] if n >= 48 else df.iloc[: max(1, n // 2)]
        asia_high = float(asia_slice["high"].max())
        asia_low = float(asia_slice["low"].min())
        asia_high_time = int(asia_slice.loc[asia_slice["high"].idxmax(), "time"])
        asia_low_time = int(asia_slice.loc[asia_slice["low"].idxmin(), "time"])

    session_name = "OFF_SESSION"
    if in_london_kz:
        session_name = "LONDON_KILLZONE"
    elif in_ny_kz:
        session_name = "NY_KILLZONE"
    elif 0 <= hour < 6:
        session_name = "ASIA_RANGE"
    elif 15 <= hour < 20:
        session_name = "NY_PM"

    res = {
        "asia_high": asia_high,
        "asia_low": asia_low,
        "asia_high_time": asia_high_time,
        "asia_low_time": asia_low_time,
        "in_london_kz": in_london_kz,
        "in_ny_kz": in_ny_kz,
        "in_overlap": in_overlap,
        "session_name": session_name,
    }
    if icache is not None:
        icache[("sess", hour)] = res
    return res


def detect_liquidity_sweeps(df: pd.DataFrame, asia_high: float, asia_low: float, decimals: int) -> dict[str, Any]:
    """Detect recent stop-hunt liquidity sweeps above Asia/Swing High or below Asia/Swing Low (vectorized)."""
    icache = df.__dict__.get("_qe_memo")
    if icache is not None:
        hit = icache.get(("sweeps", asia_high, asia_low, decimals))
        if hit is not None:
            return hit
    n = len(df)
    bull_sweep = None
    bear_sweep = None

    qcols = df.__dict__.get("_qe_cols")
    if qcols is not None:
        t_all, _, h_all, l_all, c_all, _ = qcols
        swing_low = float(l_all[-40:-14].min()) if n > 40 else asia_low
        swing_high = float(h_all[-40:-14].max()) if n > 40 else asia_high
        lows = l_all[-14:]
        highs = h_all[-14:]
        closes = c_all[-14:]
        times = t_all[-14:]
    else:
        recent = df.iloc[-14:]
        swing_low = float(df["low"].iloc[-40:-14].min()) if n > 40 else asia_low
        swing_high = float(df["high"].iloc[-40:-14].max()) if n > 40 else asia_high
        lows = recent["low"].to_numpy(dtype=float)
        highs = recent["high"].to_numpy(dtype=float)
        closes = recent["close"].to_numpy(dtype=float)
        times = recent["time"].to_numpy(dtype=int)

    ref_low = min(asia_low, swing_low)
    ref_high = max(asia_high, swing_high)

    bull_hits = np.flatnonzero((lows < ref_low) & (closes > ref_low))
    if len(bull_hits) > 0:
        idx = int(bull_hits[-1])
        bull_sweep = {
            "time": int(times[idx]),
            "swept_level": round(ref_low, decimals),
            "wick_low": round(float(lows[idx]), decimals),
        }
    bear_hits = np.flatnonzero((highs > ref_high) & (closes < ref_high))
    if len(bear_hits) > 0:
        idx = int(bear_hits[-1])
        bear_sweep = {
            "time": int(times[idx]),
            "swept_level": round(ref_high, decimals),
            "wick_high": round(float(highs[idx]), decimals),
        }

    res = {
        "bull_sweep": bull_sweep,
        "bear_sweep": bear_sweep,
        "ref_high": round(ref_high, decimals),
        "ref_low": round(ref_low, decimals),
    }
    if icache is not None:
        icache[("sweeps", asia_high, asia_low, decimals)] = res
    return res


def detect_mss_choch(df: pd.DataFrame) -> dict[str, Any]:
    """Detect Market Structure Shift (MSS / CHoCH) on recent bars."""
    icache = df.__dict__.get("_qe_memo")
    if icache is not None:
        hit = icache.get(("mss",))
        if hit is not None:
            return hit
    if len(df) < 25:
        return {"bull_mss": False, "bear_mss": False, "mss_time": None}

    qcols = df.__dict__.get("_qe_cols")
    if qcols is not None:
        t_all, _, h_all, l_all, c_all, _ = qcols
        recent_close = float(c_all[-1])
        prev_swing_high = float(h_all[-20:-4].max())
        prev_swing_low = float(l_all[-20:-4].min())
        recent_high_break = bool((c_all[-4:] > prev_swing_high).any())
        recent_low_break = bool((c_all[-4:] < prev_swing_low).any())
        mss_time = int(t_all[-2])
    else:
        recent_close = float(df["close"].iloc[-1])
        prev_swing_high = float(df["high"].iloc[-20:-4].max())
        prev_swing_low = float(df["low"].iloc[-20:-4].min())
        recent_high_break = bool((df["close"].iloc[-4:] > prev_swing_high).any())
        recent_low_break = bool((df["close"].iloc[-4:] < prev_swing_low).any())
        mss_time = int(df["time"].iloc[-2])

    res = {
        "bull_mss": bool(recent_high_break and recent_close > prev_swing_high),
        "bear_mss": bool(recent_low_break and recent_close < prev_swing_low),
        "prev_swing_high": prev_swing_high,
        "prev_swing_low": prev_swing_low,
        "mss_time": mss_time,
    }
    if icache is not None:
        icache[("mss",)] = res
    return res


def detect_fair_value_gaps(df: pd.DataFrame, decimals: int, max_items: int = 4) -> list[ChartZoneOverlay]:
    """Detect unmitigated bullish and bearish Fair Value Gaps using vectorized suffix extrema."""
    icache = df.__dict__.get("_qe_memo")
    if icache is not None:
        hit = icache.get(("fvg", decimals, max_items))
        if hit is not None:
            return hit
    zones: list[ChartZoneOverlay] = []
    n = len(df)
    if n < 10:
        return zones

    qcols = df.__dict__.get("_qe_cols")
    if qcols is not None:
        times, _, highs, lows, _, _ = qcols
    else:
        highs = df["high"].to_numpy(dtype=float)
        lows = df["low"].to_numpy(dtype=float)
        times = df["time"].to_numpy(dtype=int)
    end_time = int(times[-1])
    start_idx = max(2, n - 55)
    atr_val = float(atr(df, 14).iloc[-1] or 1e-6)
    min_gap = atr_val * 0.18

    # Future suffix min low / max high strictly after bar i (last bar sentinel preserves unmitigated check)
    fut_min_low = np.empty(n, dtype=float)
    fut_min_low[:-1] = np.minimum.accumulate(lows[:0:-1])[::-1]
    fut_min_low[-1] = np.inf
    fut_max_high = np.empty(n, dtype=float)
    fut_max_high[:-1] = np.maximum.accumulate(highs[:0:-1])[::-1]
    fut_max_high[-1] = -np.inf

    s = slice(start_idx, n)
    c0_h = highs[start_idx - 2 : n - 2]
    c0_l = lows[start_idx - 2 : n - 2]
    c2_h = highs[s]
    c2_l = lows[s]

    bull_mask = ((c2_l - c0_h) > min_gap) & (np.where(np.arange(start_idx, n) + 1 < n, fut_min_low[s], c2_l) > c0_h)
    bear_mask = (~((c2_l - c0_h) > min_gap)) & ((c0_l - c2_h) > min_gap) & (
        np.where(np.arange(start_idx, n) + 1 < n, fut_max_high[s], c2_h) < c0_l
    )

    hits: list[tuple[int, ChartZoneOverlay]] = []
    for off in np.flatnonzero(bull_mask):
        idx = start_idx + int(off)
        hits.append((
            idx,
            ChartZoneOverlay(
                id=f"fvg-bull-{idx}",
                kind="FVG_BULL",
                label="Bull FVG",
                start_time=int(times[idx - 1]),
                end_time=end_time,
                high=round(float(lows[idx]), decimals),
                low=round(float(highs[idx - 2]), decimals),
                mitigated=False,
            ),
        ))
    for off in np.flatnonzero(bear_mask):
        idx = start_idx + int(off)
        hits.append((
            idx,
            ChartZoneOverlay(
                id=f"fvg-bear-{idx}",
                kind="FVG_BEAR",
                label="Bear FVG",
                start_time=int(times[idx - 1]),
                end_time=end_time,
                high=round(float(lows[idx - 2]), decimals),
                low=round(float(highs[idx]), decimals),
                mitigated=False,
            ),
        ))
    hits.sort(key=lambda item: item[0])
    zones = [z for _, z in hits[-max_items:]]
    if icache is not None:
        icache[("fvg", decimals, max_items)] = zones
    return zones


def detect_order_blocks(df: pd.DataFrame, decimals: int, max_items: int = 3) -> list[ChartZoneOverlay]:
    """Detect institutional Order Blocks using vectorized NumPy displacement & mitigation masks."""
    icache = df.__dict__.get("_qe_memo")
    if icache is not None:
        hit = icache.get(("ob", decimals, max_items))
        if hit is not None:
            return hit
    n = len(df)
    if n < 12:
        return []

    qcols = df.__dict__.get("_qe_cols")
    if qcols is not None:
        times, opens, highs, lows, closes, _ = qcols
    else:
        opens = df["open"].to_numpy(dtype=float)
        closes = df["close"].to_numpy(dtype=float)
        highs = df["high"].to_numpy(dtype=float)
        lows = df["low"].to_numpy(dtype=float)
        times = df["time"].to_numpy(dtype=int)
    atr_arr = np.maximum(atr(df, 14).to_numpy(dtype=float), 1e-6)
    end_time = int(times[-1])
    start_idx = max(1, n - 65)
    end_idx = n - 2
    if start_idx >= end_idx:
        return []

    # Suffix min/max starting from i+2 (idx+2 <= n-1 always holds for idx < n-2)
    suf_min_low = np.minimum.accumulate(lows[::-1])[::-1]
    suf_max_high = np.maximum.accumulate(highs[::-1])[::-1]

    s0 = slice(start_idx, end_idx)
    s1 = slice(start_idx + 1, end_idx + 1)
    s2 = slice(start_idx + 2, end_idx + 2)

    o0, c0, h0, l0 = opens[s0], closes[s0], highs[s0], lows[s0]
    o1, c1 = opens[s1], closes[s1]
    c2 = closes[s2]
    next_body = np.abs(c1 - o1)
    disp = next_body > (1.25 * atr_arr[s0])

    bull_mask = (c0 < o0) & (c1 > o1) & disp & (c2 > h0) & (suf_min_low[s2] > l0 * 0.998)
    bear_mask = (~((c0 < o0) & (c1 > o1) & disp & (c2 > h0))) & (c0 > o0) & (c1 < o1) & disp & (c2 < l0) & (
        suf_max_high[s2] < h0 * 1.002
    )

    hits: list[tuple[int, ChartZoneOverlay]] = []
    for off in np.flatnonzero(bull_mask):
        idx = start_idx + int(off)
        hits.append((
            idx,
            ChartZoneOverlay(
                id=f"ob-bull-{idx}",
                kind="OB_BULL",
                label="Bullish OB",
                start_time=int(times[idx]),
                end_time=end_time,
                high=round(float(max(opens[idx], closes[idx])), decimals),
                low=round(float(lows[idx]), decimals),
                mitigated=False,
            ),
        ))
    for off in np.flatnonzero(bear_mask):
        idx = start_idx + int(off)
        hits.append((
            idx,
            ChartZoneOverlay(
                id=f"ob-bear-{idx}",
                kind="OB_BEAR",
                label="Bearish OB",
                start_time=int(times[idx]),
                end_time=end_time,
                high=round(float(highs[idx]), decimals),
                low=round(float(min(opens[idx], closes[idx])), decimals),
                mitigated=False,
            ),
        ))
    hits.sort(key=lambda item: item[0])
    zones = [z for _, z in hits[-max_items:]]
    if icache is not None:
        icache[("ob", decimals, max_items)] = zones
    return zones


def detect_opening_range_breakout(df: pd.DataFrame, decimals: int) -> dict[str, Any]:
    """Compute Opening Range Breakout (ORB) range over session opening window."""
    if len(df) < 20:
        return {"orb_high": float(df["high"].max()), "orb_low": float(df["low"].min()), "breakout": "NONE"}
    orb_window = df.iloc[-24:-16]
    orb_high = float(orb_window["high"].max())
    orb_low = float(orb_window["low"].min())
    latest_close = float(df["close"].iloc[-1])
    breakout = "NONE"
    if latest_close > orb_high:
        breakout = "BULL_ORB"
    elif latest_close < orb_low:
        breakout = "BEAR_ORB"
    return {
        "orb_high": round(orb_high, decimals),
        "orb_low": round(orb_low, decimals),
        "breakout": breakout,
    }


def build_indicator_series(df: pd.DataFrame, decimals: int) -> IndicatorSeries:
    e20 = ema(df["close"], 20)
    e50 = ema(df["close"], 50)
    e200 = ema(df["close"], 200)
    vw = anchored_vwap(df)
    times = df["time"].tolist()

    return IndicatorSeries(
        ema20=[IndicatorPoint(time=int(t), value=round(float(v), decimals)) for t, v in zip(times, e20)],
        ema50=[IndicatorPoint(time=int(t), value=round(float(v), decimals)) for t, v in zip(times, e50)],
        ema200=[IndicatorPoint(time=int(t), value=round(float(v), decimals)) for t, v in zip(times, e200)],
        vwap=[IndicatorPoint(time=int(t), value=round(float(v), decimals)) for t, v in zip(times, vw)],
    )


def build_smc_markers_and_lines(
    sweeps: dict[str, Any],
    mss: dict[str, Any],
    decimals: int,
) -> tuple[list[ChartPriceLine], list[ChartMarker]]:
    lines: list[ChartPriceLine] = [
        ChartPriceLine(
            id="liq-high",
            label="BSL / Asia High",
            price=round(float(sweeps["ref_high"]), decimals),
            color="#F2495C",
            style="dotted",
            category="LIQUIDITY",
        ),
        ChartPriceLine(
            id="liq-low",
            label="SSL / Asia Low",
            price=round(float(sweeps["ref_low"]), decimals),
            color="#00C896",
            style="dotted",
            category="LIQUIDITY",
        ),
    ]
    markers: list[ChartMarker] = []
    if sweeps.get("bull_sweep"):
        markers.append(
            ChartMarker(
                time=sweeps["bull_sweep"]["time"],
                position="belowBar",
                color="#00C896",
                shape="arrowUp",
                text="SSL Sweep",
            )
        )
    if sweeps.get("bear_sweep"):
        markers.append(
            ChartMarker(
                time=sweeps["bear_sweep"]["time"],
                position="aboveBar",
                color="#F2495C",
                shape="arrowDown",
                text="BSL Sweep",
            )
        )
    if mss.get("bull_mss") and mss.get("mss_time"):
        markers.append(
            ChartMarker(
                time=mss["mss_time"],
                position="belowBar",
                color="#D4A84B",
                shape="circle",
                text="Bull MSS",
            )
        )
    elif mss.get("bear_mss") and mss.get("mss_time"):
        markers.append(
            ChartMarker(
                time=mss["mss_time"],
                position="aboveBar",
                color="#D4A84B",
                shape="circle",
                text="Bear MSS",
            )
        )
    markers.sort(key=lambda m: m.time)
    return lines, markers
