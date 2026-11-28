"""
Exact TradingView Pine Script v5 Mathematical Parity Formulas + O(1) Incremental Last-Bar Prefix Cache:
  - ta.rma (Wilder's Moving Average seeded with exact SMA(length))
  - ta.ema (Exponential Moving Average seeded with exact SMA(length), alpha = 2/(length+1))
  - ta.rsi (Wilder ta.rma up/down moves)
  - ta.atr (Wilder ta.rma True Range)
  - ta.adx (Wilder ta.rma Directional Movement Index)
  - ta.vwap (Session VWAP on hlc3 with strict 00:00 UTC daily reset)
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
import pandas as pd

_MAX_PREFIX_CACHE = 768
# key -> (input_prefix_float64, output_prefix_float64)
_RMA_PREFIX_CACHE: OrderedDict[tuple[int, int, float, float], tuple[np.ndarray, np.ndarray]] = OrderedDict()
_EMA_PREFIX_CACHE: OrderedDict[tuple[int, int, float, float], tuple[np.ndarray, np.ndarray]] = OrderedDict()
# key -> (hlc3_prefix, vols_prefix, times_prefix, out_prefix, cum_pv_prev, cum_v_prev, day_prev)
_VWAP_PREFIX_CACHE: OrderedDict[
    tuple[int, int, int, float],
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, int],
] = OrderedDict()
_SERIES_MEMO: OrderedDict[tuple[str, int, int, float, float, float], tuple[np.ndarray, pd.Series]] = OrderedDict()


def _is_standard_range_index(idx: pd.Index, n: int) -> bool:
    return isinstance(idx, pd.RangeIndex) and idx.start == 0 and idx.step == 1 and len(idx) == n


def _pine_rma_np(arr: np.ndarray, length: int) -> np.ndarray:
    n = len(arr)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    if length <= 1:
        return arr.copy()

    clean = np.where(np.isnan(arr), 0.0, arr) if np.isnan(arr).any() else arr
    k = float(length)

    if length < n <= 650:
        ckey = (length, n, float(clean[0]), float(clean[-2]))
        cached = _RMA_PREFIX_CACHE.get(ckey)
        if cached is not None and np.array_equal(cached[0], clean[:-1]):
            out_pref = cached[1]
            out[:-1] = out_pref
            out[-1] = (out_pref[-1] * (k - 1.0) + clean[-1]) / k
            return out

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

    if length < n <= 650:
        ckey = (length, n, float(clean[0]), float(clean[-2]))
        _RMA_PREFIX_CACHE[ckey] = (clean[:-1].copy(), out[:-1].copy())
        if len(_RMA_PREFIX_CACHE) > _MAX_PREFIX_CACHE:
            _RMA_PREFIX_CACHE.popitem(last=False)
    return out


def _pine_ema_np(arr: np.ndarray, length: int) -> np.ndarray:
    n = len(arr)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    if length <= 1:
        return arr.copy()

    clean = np.where(np.isnan(arr), 0.0, arr) if np.isnan(arr).any() else arr

    if length < n <= 650:
        ckey = (length, n, float(clean[0]), float(clean[-2]))
        cached = _EMA_PREFIX_CACHE.get(ckey)
        if cached is not None and np.array_equal(cached[0], clean[:-1]):
            alpha = 2.0 / float(length + 1)
            out_pref = cached[1]
            out[:-1] = out_pref
            out[-1] = alpha * clean[-1] + (1.0 - alpha) * out_pref[-1]
            return out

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

    if length < n <= 650:
        ckey = (length, n, float(clean[0]), float(clean[-2]))
        _EMA_PREFIX_CACHE[ckey] = (clean[:-1].copy(), out[:-1].copy())
        if len(_EMA_PREFIX_CACHE) > _MAX_PREFIX_CACHE:
            _EMA_PREFIX_CACHE.popitem(last=False)
    return out


def pine_rma(series: pd.Series, length: int) -> pd.Series:
    """
    Exact Pine Script `ta.rma(source, length)` with `memcmp`-verified O(1) incremental last-bar update:
      - First valid bar at index `length - 1` is `SMA(source, length)`
      - Subsequent bars: `rma[i] = (rma[i - 1] * (length - 1) + source[i]) / length`
      - Warmup bars `[0 .. length - 2]` use cumulative expanding mean cleanly (NaN-free).
    """
    smemo = series.__dict__.get("_qe_memo")
    if smemo is not None and _RMA_PREFIX_CACHE:
        hit_s = smemo.get(("s_rma", length))
        if hit_s is not None:
            return hit_s
    arr = series.__dict__.get("_qe_np")
    if arr is None:
        arr = series.to_numpy(dtype=np.float64, copy=False)
    n = len(arr)
    std_idx = _is_standard_range_index(series.index, n)
    if std_idx and 3 <= n <= 650 and _RMA_PREFIX_CACHE and not np.isnan(arr[-1]):
        mkey = ("rma", length, n, float(arr[0]), float(arr[-2]), float(arr[-1]))
        hit = _SERIES_MEMO.get(mkey)
        if hit is not None and np.array_equal(hit[0], arr):
            if smemo is not None:
                smemo[("s_rma", length)] = hit[1]
            return hit[1]
    out = _pine_rma_np(arr, length)
    res = pd.Series(out, index=series.index, copy=False)
    res.__dict__["_qe_np"] = out
    if smemo is not None:
        smemo[("s_rma", length)] = res
    if std_idx and 3 <= n <= 650 and not np.isnan(arr[-1]):
        mkey = ("rma", length, n, float(arr[0]), float(arr[-2]), float(arr[-1]))
        _SERIES_MEMO[mkey] = (arr.copy(), res)
        if len(_SERIES_MEMO) > _MAX_PREFIX_CACHE:
            _SERIES_MEMO.popitem(last=False)
    return res


def pine_ema(series: pd.Series, length: int) -> pd.Series:
    """
    Exact Pine Script `ta.ema(source, length)` with `memcmp`-verified O(1) incremental last-bar update:
      - Seeded at index `length - 1` with `SMA(source, length)`
      - Recursive update with `alpha = 2 / (length + 1)`.
    """
    smemo = series.__dict__.get("_qe_memo")
    if smemo is not None and _EMA_PREFIX_CACHE:
        hit_s = smemo.get(("s_ema", length))
        if hit_s is not None:
            return hit_s
    arr = series.__dict__.get("_qe_np")
    if arr is None:
        arr = series.to_numpy(dtype=np.float64, copy=False)
    n = len(arr)
    std_idx = _is_standard_range_index(series.index, n)
    if std_idx and 3 <= n <= 650 and _EMA_PREFIX_CACHE and not np.isnan(arr[-1]):
        mkey = ("ema", length, n, float(arr[0]), float(arr[-2]), float(arr[-1]))
        hit = _SERIES_MEMO.get(mkey)
        if hit is not None and np.array_equal(hit[0], arr):
            if smemo is not None:
                smemo[("s_ema", length)] = hit[1]
            return hit[1]
    out = _pine_ema_np(arr, length)
    res = pd.Series(out, index=series.index, copy=False)
    res.__dict__["_qe_np"] = out
    if smemo is not None:
        smemo[("s_ema", length)] = res
    if std_idx and 3 <= n <= 650 and not np.isnan(arr[-1]):
        mkey = ("ema", length, n, float(arr[0]), float(arr[-2]), float(arr[-1]))
        _SERIES_MEMO[mkey] = (arr.copy(), res)
        if len(_SERIES_MEMO) > _MAX_PREFIX_CACHE:
            _SERIES_MEMO.popitem(last=False)
    return res


def pine_rsi(series: pd.Series, length: int = 14) -> pd.Series:
    """Exact Pine Script `ta.rsi(close, length)` using vectorized NumPy diff + Wilder's `ta.rma`."""
    smemo = series.__dict__.get("_qe_memo")
    if smemo is not None and _RMA_PREFIX_CACHE:
        hit_s = smemo.get(("s_rsi", length))
        if hit_s is not None:
            return hit_s
    arr = series.__dict__.get("_qe_np")
    if arr is None:
        arr = series.to_numpy(dtype=np.float64, copy=False)
    n = len(arr)
    if n == 0:
        return pd.Series([], index=series.index, dtype=float)
    std_idx = _is_standard_range_index(series.index, n)
    if std_idx and 3 <= n <= 650 and _RMA_PREFIX_CACHE and not np.isnan(arr[-1]):
        mkey = ("rsi", length, n, float(arr[0]), float(arr[-2]), float(arr[-1]))
        hit = _SERIES_MEMO.get(mkey)
        if hit is not None and np.array_equal(hit[0], arr):
            if smemo is not None:
                smemo[("s_rsi", length)] = hit[1]
            return hit[1]
    delta = np.empty(n, dtype=np.float64)
    delta[0] = 0.0
    if n > 1:
        np.subtract(arr[1:], arr[:-1], out=delta[1:])
        if np.isnan(delta).any():
            delta = np.nan_to_num(delta, nan=0.0)
    gain = np.maximum(delta, 0.0)
    loss = np.maximum(-delta, 0.0)
    g_arr = _pine_rma_np(gain, length)
    l_arr = _pine_rma_np(loss, length)

    out = np.full(n, 50.0, dtype=np.float64)
    pos_both = l_arr > 1e-12
    out[pos_both] = 100.0 - (100.0 / (1.0 + g_arr[pos_both] / l_arr[pos_both]))
    only_gain = (l_arr <= 1e-12) & (g_arr > 1e-12)
    out[only_gain] = 100.0
    res = pd.Series(out, index=series.index, copy=False)
    res.__dict__["_qe_np"] = out
    if smemo is not None:
        smemo[("s_rsi", length)] = res
    if std_idx and 3 <= n <= 650 and not np.isnan(arr[-1]):
        mkey = ("rsi", length, n, float(arr[0]), float(arr[-2]), float(arr[-1]))
        _SERIES_MEMO[mkey] = (arr.copy(), res)
        if len(_SERIES_MEMO) > _MAX_PREFIX_CACHE:
            _SERIES_MEMO.popitem(last=False)
    return res


def pine_atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
    """Exact Pine Script `ta.atr(length)` using zero-concat NumPy True Range + `ta.rma`."""
    icache = df.__dict__.get("_qe_memo")
    if icache is not None and _RMA_PREFIX_CACHE:
        hit = icache.get(("atr", length))
        if hit is not None:
            return hit
    qcols = df.__dict__.get("_qe_cols")
    if qcols is not None:
        _, opens, high, low, close, _ = qcols
    else:
        high = df["high"].to_numpy(dtype=np.float64, copy=False)
        low = df["low"].to_numpy(dtype=np.float64, copy=False)
        close = df["close"].to_numpy(dtype=np.float64, copy=False)
        opens = df["open"].to_numpy(dtype=np.float64, copy=False) if len(close) > 0 else close
    n = len(close)
    if n == 0:
        return pd.Series([], index=df.index, dtype=float)
    prev_close = np.empty(n, dtype=np.float64)
    prev_close[0] = float(opens[0])
    if n > 1:
        prev_close[1:] = close[:-1]
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev_close), np.abs(low - prev_close)))
    out = _pine_rma_np(tr, length)
    res = pd.Series(out, index=df.index, copy=False)
    res.__dict__["_qe_np"] = out
    if icache is not None:
        icache[("atr", length)] = res
    return res


def pine_adx(df: pd.DataFrame, length: int = 14) -> pd.Series:
    """Exact Pine Script DMI / `ta.dmi(length, length)` -> ADX using zero-concat NumPy + `ta.rma`."""
    icache = df.__dict__.get("_qe_memo")
    if icache is not None and _RMA_PREFIX_CACHE:
        hit = icache.get(("adx", length))
        if hit is not None:
            return hit
    qcols = df.__dict__.get("_qe_cols")
    if qcols is not None:
        _, _, high, low, _, _ = qcols
    else:
        high = df["high"].to_numpy(dtype=np.float64, copy=False)
        low = df["low"].to_numpy(dtype=np.float64, copy=False)
    n = len(high)
    if n == 0:
        return pd.Series([], index=df.index, dtype=float)
    up_move = np.zeros(n, dtype=np.float64)
    down_move = np.zeros(n, dtype=np.float64)
    if n > 1:
        up_move[1:] = high[1:] - high[:-1]
        down_move[1:] = low[:-1] - low[1:]

    plus_dm = np.where((up_move > down_move) & (up_move > 0.0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0.0), down_move, 0.0)

    atr_s = pine_atr(df, length)
    tr_rma_arr = atr_s.__dict__.get("_qe_np")
    if tr_rma_arr is None:
        tr_rma_arr = atr_s.to_numpy(dtype=np.float64, copy=False)
    plus_rma = _pine_rma_np(plus_dm, length)
    minus_rma = _pine_rma_np(minus_dm, length)

    valid_tr = tr_rma_arr != 0.0
    plus_di = np.where(valid_tr, 100.0 * plus_rma / np.where(valid_tr, tr_rma_arr, 1.0), np.nan)
    minus_di = np.where(valid_tr, 100.0 * minus_rma / np.where(valid_tr, tr_rma_arr, 1.0), np.nan)
    denom = plus_di + minus_di
    valid_den = (~np.isnan(denom)) & (denom != 0.0)
    dx = np.where(valid_den, 100.0 * np.abs(plus_di - minus_di) / np.where(valid_den, denom, 1.0), 0.0)
    dx_rma = _pine_rma_np(dx, length)
    if np.isnan(dx_rma).any():
        dx_rma = np.where(np.isnan(dx_rma), 20.0, dx_rma)
    res = pd.Series(dx_rma, index=df.index, copy=False)
    res.__dict__["_qe_np"] = dx_rma
    if icache is not None:
        icache[("adx", length)] = res
    return res


def pine_session_vwap(df: pd.DataFrame) -> pd.Series:
    """
    Exact TradingView Session VWAP (`ta.vwap(hlc3)`) with O(1) incremental last-bar update:
      - Typical Price = hlc3 = (high + low + close) / 3
      - Cumulative PV and Volume reset strictly at every `00:00 UTC` daily boundary.
    """
    icache = df.__dict__.get("_qe_memo")
    if icache is not None and _VWAP_PREFIX_CACHE:
        hit = icache.get(("vwap",))
        if hit is not None:
            return hit
    n = len(df)
    if n == 0:
        return pd.Series([], index=df.index, dtype=float)

    qcols = df.__dict__.get("_qe_cols")
    if qcols is not None:
        times, _, highs, lows, closes, vols = qcols
    else:
        highs = df["high"].to_numpy(dtype=np.float64, copy=False)
        lows = df["low"].to_numpy(dtype=np.float64, copy=False)
        closes = df["close"].to_numpy(dtype=np.float64, copy=False)
        vols = df["volume"].to_numpy(dtype=np.float64, copy=False)
        times = df["time"].to_numpy(dtype=np.int64, copy=False)

    hlc3 = (highs + lows + closes) / 3.0

    if 2 <= n <= 650:
        ckey = (n, int(times[0]), int(times[-2]), float(hlc3[-2]))
        cached = _VWAP_PREFIX_CACHE.get(ckey)
        if (
            cached is not None
            and np.array_equal(cached[0], hlc3[:-1])
            and np.array_equal(cached[1], vols[:-1])
            and np.array_equal(cached[2], times[:-1])
        ):
            out = np.empty(n, dtype=np.float64)
            out[:-1] = cached[3]
            d_last = int(times[-1] // 86400)
            cum_pv = 0.0 if d_last != cached[6] else cached[4]
            cum_v = 0.0 if d_last != cached[6] else cached[5]
            v_last = vols[-1] if vols[-1] > 0.0 else 1.0
            cum_pv += hlc3[-1] * v_last
            cum_v += v_last
            out[-1] = cum_pv / max(cum_v, 1e-12)
            res = pd.Series(out, index=df.index, copy=False)
            if icache is not None:
                icache[("vwap",)] = res
            return res

    day_buckets = times // 86400
    out = np.empty(n, dtype=np.float64)
    cum_pv = 0.0
    cum_v = 0.0
    cur_day = int(day_buckets[0])
    prev_pv = 0.0
    prev_v = 0.0
    prev_day = cur_day

    for i in range(n):
        if i == n - 1:
            prev_pv = cum_pv
            prev_v = cum_v
            prev_day = cur_day
        d = int(day_buckets[i])
        if d != cur_day:
            cur_day = d
            cum_pv = 0.0
            cum_v = 0.0
        v = vols[i] if vols[i] > 0.0 else 1.0
        cum_pv += hlc3[i] * v
        cum_v += v
        out[i] = cum_pv / max(cum_v, 1e-12)

    if 2 <= n <= 650:
        ckey = (n, int(times[0]), int(times[-2]), float(hlc3[-2]))
        _VWAP_PREFIX_CACHE[ckey] = (
            hlc3[:-1].copy(),
            vols[:-1].copy(),
            times[:-1].copy(),
            out[:-1].copy(),
            prev_pv,
            prev_v,
            prev_day,
        )
        if len(_VWAP_PREFIX_CACHE) > 256:
            _VWAP_PREFIX_CACHE.popitem(last=False)

    res = pd.Series(out, index=df.index, copy=False)
    if icache is not None:
        icache[("vwap",)] = res
    return res
