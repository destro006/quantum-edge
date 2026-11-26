"""
Exact TradingView Pine Script v5 Mathematical Parity Formulas:
  - ta.rma (Wilder's Moving Average seeded with exact SMA(length))
  - ta.ema (Exponential Moving Average seeded with exact SMA(length), alpha = 2/(length+1))
  - ta.rsi (Wilder ta.rma up/down moves)
  - ta.atr (Wilder ta.rma True Range)
  - ta.adx (Wilder ta.rma Directional Movement Index)
  - ta.vwap (Session VWAP on hlc3 with strict 00:00 UTC daily reset)
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def pine_rma(series: pd.Series, length: int) -> pd.Series:
    """
    Exact Pine Script `ta.rma(source, length)`:
      - First valid bar at index `length - 1` is `SMA(source, length)`
      - Subsequent bars: `rma[i] = (rma[i - 1] * (length - 1) + source[i]) / length`
      - Warmup bars `[0 .. length - 2]` use cumulative expanding mean cleanly (NaN-free).
    """
    arr = series.to_numpy(dtype=np.float64, copy=False)
    n = len(arr)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return pd.Series(out, index=series.index, dtype=float)
    if length <= 1:
        return pd.Series(arr.copy(), index=series.index, dtype=float)

    k = float(length)
    # Clean any leading NaNs safely
    clean = np.where(np.isnan(arr), 0.0, arr)
    warmup_end = min(n, length)
    run_sum = 0.0
    for i in range(warmup_end):
        run_sum += clean[i]
        out[i] = run_sum / float(i + 1)

    if n >= length:
        prev = run_sum / k
        out[length - 1] = prev
        for i in range(length, n):
            prev = (prev * (k - 1.0) + clean[i]) / k
            out[i] = prev

    return pd.Series(out, index=series.index, dtype=float)


def pine_ema(series: pd.Series, length: int) -> pd.Series:
    """
    Exact Pine Script `ta.ema(source, length)`:
      - Seeded at index `length - 1` with `SMA(source, length)`
      - Recursive update with `alpha = 2 / (length + 1)`.
    """
    arr = series.to_numpy(dtype=np.float64, copy=False)
    n = len(arr)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return pd.Series(out, index=series.index, dtype=float)
    if length <= 1:
        return pd.Series(arr.copy(), index=series.index, dtype=float)

    clean = np.where(np.isnan(arr), 0.0, arr)
    warmup_end = min(n, length)
    run_sum = 0.0
    for i in range(warmup_end):
        run_sum += clean[i]
        out[i] = run_sum / float(i + 1)

    if n >= length:
        alpha = 2.0 / float(length + 1)
        one_minus = 1.0 - alpha
        prev = run_sum / float(length)
        out[length - 1] = prev
        for i in range(length, n):
            prev = alpha * clean[i] + one_minus * prev
            out[i] = prev

    return pd.Series(out, index=series.index, dtype=float)


def pine_rsi(series: pd.Series, length: int = 14) -> pd.Series:
    """Exact Pine Script `ta.rsi(close, length)` using Wilder's `ta.rma`."""
    delta = series.diff().fillna(0.0)
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = pine_rma(gain, length)
    avg_loss = pine_rma(loss, length)

    g_arr = avg_gain.to_numpy(dtype=np.float64)
    l_arr = avg_loss.to_numpy(dtype=np.float64)
    out = np.full(len(g_arr), 50.0, dtype=np.float64)
    pos_both = l_arr > 1e-12
    out[pos_both] = 100.0 - (100.0 / (1.0 + g_arr[pos_both] / l_arr[pos_both]))
    only_gain = (l_arr <= 1e-12) & (g_arr > 1e-12)
    out[only_gain] = 100.0
    return pd.Series(out, index=series.index, dtype=float)


def pine_atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
    """Exact Pine Script `ta.atr(length)` using True Range + `ta.rma`."""
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    prev_close = df["close"].astype(float).shift(1).fillna(df["open"].astype(float))
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return pine_rma(tr, length)


def pine_adx(df: pd.DataFrame, length: int = 14) -> pd.Series:
    """Exact Pine Script DMI / `ta.dmi(length, length)` -> ADX using `ta.rma`."""
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    up_move = high.diff().fillna(0.0)
    down_move = (-low.diff()).fillna(0.0)

    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0.0), up_move, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0.0), down_move, 0.0), index=df.index)

    tr_rma = pine_atr(df, length).replace(0.0, np.nan)
    plus_di = 100.0 * pine_rma(plus_dm, length) / tr_rma
    minus_di = 100.0 * pine_rma(minus_dm, length) / tr_rma

    denom = (plus_di + minus_di).replace(0.0, np.nan)
    dx = (100.0 * (plus_di - minus_di).abs() / denom).fillna(0.0)
    return pine_rma(dx, length).fillna(20.0)


def pine_session_vwap(df: pd.DataFrame) -> pd.Series:
    """
    Exact TradingView Session VWAP (`ta.vwap(hlc3)`):
      - Typical Price = hlc3 = (high + low + close) / 3
      - Cumulative PV and Volume reset strictly at every `00:00 UTC` daily boundary.
    """
    n = len(df)
    if n == 0:
        return pd.Series([], index=df.index, dtype=float)

    highs = df["high"].to_numpy(dtype=np.float64, copy=False)
    lows = df["low"].to_numpy(dtype=np.float64, copy=False)
    closes = df["close"].to_numpy(dtype=np.float64, copy=False)
    vols = df["volume"].to_numpy(dtype=np.float64, copy=False)
    times = df["time"].to_numpy(dtype=np.int64, copy=False)

    hlc3 = (highs + lows + closes) / 3.0
    day_buckets = times // 86400

    out = np.empty(n, dtype=np.float64)
    cum_pv = 0.0
    cum_v = 0.0
    cur_day = day_buckets[0]

    for i in range(n):
        d = day_buckets[i]
        if d != cur_day:
            cur_day = d
            cum_pv = 0.0
            cum_v = 0.0
        v = vols[i] if vols[i] > 0.0 else 1.0
        cum_pv += hlc3[i] * v
        cum_v += v
        out[i] = cum_pv / max(cum_v, 1e-12)

    return pd.Series(out, index=df.index, dtype=float)
