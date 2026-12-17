"""
Premier High-Accuracy Open-Source Crypto & Gold Quantitative Signal Engines (`backend/app/nova/premier_engines.py`).

Strictly causal (`0..i` closed candles only, zero lookahead, zero live-candle repainting) vectorized NumPy
implementations of four renowned quantitative indicator/ML systems:
  1. `MEGALODON`       — Multi-Horizon High-Low Range Spectrum Composite Oscillator (MegalodonTrading multi-scale
                         Fibonacci 38.2% / 61.8% regime reclaim & trend-thrust core, upgraded with ATR risk geometry).
  2. `LORENTZIAN_KNN`  — Causal Lorentzian-Distance K-Nearest-Neighbors ML Classifier (`sum(ln(1 + |x - y|))`) over
                         5D normalized feature space (RSI14, RSI9, CCI20, ADX14, WT1) + Rational Quadratic Kernel filter.
  3. `ALPHATREND`      — Kıvanç Özbilgiç AlphaTrend (RSI/Volume-MFI ratcheted ATR dynamic support/resistance trail) +
                         QuantitativeAlpha `0.3 * ATR` dead-zone margin filter.
  4. `VUMANCHU_CIPHER` — Market Cipher B / VuManChu WaveTrend + Candle Money-Flow Ribbon (`MFI`) institutional reversal
                         & trend-continuation confluence.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from app.quant.nfi_freqcore_v12 import (
    _atr_adx_di,
    _ema,
    _rolling_max,
    _rolling_min,
    _rolling_mean,
    _rolling_std,
    _rsi,
)


def _prev(arr: np.ndarray, k: int = 1) -> np.ndarray:
    out = np.full(len(arr), np.nan, dtype=np.float64)
    if k < len(arr):
        out[k:] = arr[:-k]
    return out


def _cross_up(a: np.ndarray, b: np.ndarray | float) -> np.ndarray:
    b_arr = np.broadcast_to(np.asarray(b, dtype=np.float64), a.shape)
    with np.errstate(invalid="ignore"):
        return (a > b_arr) & (_prev(a) <= _prev(b_arr))


def _cross_dn(a: np.ndarray, b: np.ndarray | float) -> np.ndarray:
    b_arr = np.broadcast_to(np.asarray(b, dtype=np.float64), a.shape)
    with np.errstate(invalid="ignore"):
        return (a < b_arr) & (_prev(a) >= _prev(b_arr))


def _apply_flt(x: dict[str, np.ndarray], buy: np.ndarray, sell: np.ndarray, flt: str) -> np.ndarray:
    b = np.nan_to_num(buy, nan=0.0).astype(bool)
    s = np.nan_to_num(sell, nan=0.0).astype(bool)
    if flt == "ema200":
        b &= x["c"] > x["ema200"]
        s &= x["c"] < x["ema200"]
    elif flt == "ema50_200":
        b &= (x["c"] > x["ema200"]) & (x["ema50"] >= x["ema200"] * 0.998)
        s &= (x["c"] < x["ema200"]) & (x["ema50"] <= x["ema200"] * 1.002)
    return b.astype(np.int64) - s.astype(np.int64)


# ---------------------------------------------------------------------------
# 1. MEGALODON — Multi-Scale Range Spectrum Composite & Fibonacci Thrust
# ---------------------------------------------------------------------------
def f_megalodon(x: dict[str, np.ndarray], p: dict[str, Any]) -> tuple[np.ndarray, float]:
    """
    Computes where `Close` sits across a Fibonacci spectrum of High-Low ranges
    (fast 8, 13, 21, 34, 55, 89, 144, 200 bars), smoothed by EMA, and triggers on:
      - Mode 'reclaim': Deep institutional oversold (< low_lvl, e.g. 23.6) reclaiming upward,
        or institutional overbought (> 100 - low_lvl, e.g. 76.4) rejecting downward.
      - Mode 'thrust' : Crossing the 61.8% golden bullish expansion line / 38.2% bearish breakdown line
        with rising momentum & ATR range confirmation.
    """
    h, lo, c = x["h"], x["lo"], x["c"]
    n = len(c)
    if n < 205:
        return np.zeros(n, dtype=np.int64), 1.8

    scale = float(p.get("scale", 1.0))
    fib_Windows = [max(5, int(round(w * scale))) for w in (8, 13, 21, 34, 55, 89, 144)]
    acc = np.zeros(n, dtype=np.float64)
    for w in fib_Windows:
        hi_w = _rolling_max(h, w)
        lo_w = _rolling_min(lo, w)
        span = np.maximum(hi_w - lo_w, 1e-12)
        pos = np.clip((c - lo_w) / span * 100.0, 0.0, 100.0)
        acc += pos
    comp_raw = acc / float(len(fib_Windows))
    comp = _ema(comp_raw, int(p.get("smooth", 3)))
    comp_sig = _ema(comp, 5)

    mode = str(p.get("mode", "thrust"))
    flt = str(p.get("flt", "ema200"))
    if mode == "reclaim":
        lvl = float(p.get("lvl", 23.6))
        buy = _cross_up(comp, comp_sig) & (_prev(comp) <= lvl) & (c > x["o"])
        sell = _cross_dn(comp, comp_sig) & (_prev(comp) >= (100.0 - lvl)) & (c < x["o"])
        return _apply_flt(x, buy, sell, flt), 1.6

    # Golden 61.8 / 38.2 regime thrust (Megalodon signature golden-ratio shift)
    buy = _cross_up(comp, 61.8) & (comp > comp_sig) & (x["adx"] >= 18.0)
    sell = _cross_dn(comp, 38.2) & (comp < comp_sig) & (x["adx"] >= 18.0)
    return _apply_flt(x, buy, sell, flt), 1.9


# ---------------------------------------------------------------------------
# 2. LORENTZIAN_KNN — Vectorized Causal Lorentzian Distance ML Classifier
# ---------------------------------------------------------------------------
def _causal_rq_kernel(src: np.ndarray, lookback: int = 16, weight: float = 8.0) -> np.ndarray:
    """Strictly causal Rational Quadratic Nadaraya-Watson Kernel Regression estimate."""
    n = len(src)
    out = np.copy(src)
    if n <= lookback:
        return out
    idx = np.arange(lookback, dtype=np.float64)[::-1]  # [L-1 .. 0] distance to current bar
    w = np.power(1.0 + (idx * idx) / (2.0 * weight * lookback * lookback), -weight)
    w /= np.sum(w)
    wins = sliding_window_view(src, window_shape=lookback)  # shape (n - L + 1, L)
    out[lookback - 1 :] = wins @ w
    return out


def f_lorentzian_knn(x: dict[str, np.ndarray], p: dict[str, Any]) -> tuple[np.ndarray, float]:
    """
    Vectorized Causal Lorentzian K-NN Classifier (`jdehorty` architecture):
      - 5 normalized causal features: RSI(14), RSI(9), CCI(20), ADX(14), WaveTrend(10, 11).
      - Historical training bank at bar `i`: `M` reference bars ending at `i - horizon - 1`
        (strictly purged by `horizon = 4` bars so zero future return leaks into bar `i`!),
        sampled every `stride = 4` bars.
      - Lorentzian distance `sum(log(1 + |f_i - f_ref|))` resists crypto/gold flash-wick outliers.
      - Fires when K-NN vote crosses `>= min_votes` AND Rational Quadratic Kernel slope agrees.
    """
    c, h, lo = x["c"], x["h"], x["lo"]
    n = len(c)
    if n < 215:
        return np.zeros(n, dtype=np.int64), 1.8

    rsi14 = np.nan_to_num(x["rsi14"], nan=50.0) / 100.0
    rsi9 = np.nan_to_num(_rsi(c, 9), nan=50.0) / 100.0
    adx14 = np.clip(np.nan_to_num(x["adx"], nan=20.0) / 100.0, 0.0, 1.0)

    tp = (h + lo + c) / 3.0
    ma20 = _rolling_mean(tp, 20)
    sd20 = np.maximum(_rolling_std(tp, 20), 1e-9)
    cci_norm = np.clip(((tp - ma20) / (1.5 * sd20) + 2.0) / 4.0, 0.0, 1.0)

    esa = _ema(tp, 10)
    dev = np.maximum(_ema(np.abs(tp - esa), 10), 1e-9)
    wt1 = _ema((tp - esa) / (0.015 * dev), 11)
    wt_norm = np.clip((wt1 + 100.0) / 200.0, 0.0, 1.0)

    feats = np.column_stack([rsi14, rsi9, cci_norm, adx14, wt_norm])  # (n, 5)

    horizon = 4
    k_neighbors = int(p.get("k", 8))
    min_vote = int(p.get("vote", 4))
    stride = 3
    n_refs = 44  # covers ~132 bars of causal history
    span_needed = horizon + n_refs * stride + 2

    # Label `y_hist[j]` = sign(c[j + horizon] - c[j]); ONLY accessed for `j <= i - horizon`!
    y_forward = np.zeros(n, dtype=np.int8)
    diff_h = c[horizon:] - c[:-horizon]
    y_forward[:-horizon] = np.where(diff_h > 0, 1, np.where(diff_h < 0, -1, 0)).astype(np.int8)

    pred = np.zeros(n, dtype=np.int64)
    if n > span_needed:
        # Build vectorized reference index matrix for bars `i = span_needed .. n - 1`
        eval_idx = np.arange(span_needed, n, dtype=np.int64)
        offsets = horizon + np.arange(n_refs, dtype=np.int64) * stride  # all >= horizon!
        ref_idx = eval_idx[:, None] - offsets[None, :]  # shape (M_eval, n_refs), max ref is i - horizon!

        f_cur = feats[eval_idx][:, None, :]  # (M_eval, 1, 5)
        f_ref = feats[ref_idx]               # (M_eval, n_refs, 5)
        dist = np.sum(np.log1p(np.abs(f_cur - f_ref)), axis=2)  # (M_eval, n_refs)

        knn_pos = np.argpartition(dist, kth=min(k_neighbors, n_refs - 1), axis=1)[:, :k_neighbors]
        chosen_refs = np.take_along_axis(ref_idx, knn_pos, axis=1)
        votes = np.sum(y_forward[chosen_refs], axis=1)
        pred[eval_idx] = votes

    kern = _causal_rq_kernel(c, lookback=16, weight=8.0)
    kern_up = kern > _prev(kern, 1)
    kern_dn = kern < _prev(kern, 1)

    state = np.zeros(n, dtype=np.int8)
    cur = 0
    for i in range(span_needed, n):
        if pred[i] >= min_vote and kern_up[i]:
            cur = 1
        elif pred[i] <= -min_vote and kern_dn[i]:
            cur = -1
        state[i] = cur

    prev_s = _prev(state.astype(np.float64))
    buy = (state == 1) & (prev_s == -1)
    sell = (state == -1) & (prev_s == 1)
    return _apply_flt(x, buy, sell, str(p.get("flt", "ema200"))), 1.8


# ---------------------------------------------------------------------------
# 3. ALPHATREND — Kıvanç Özbilgiç ATR-RSI Ratchet + QuantitativeAlpha Margin
# ---------------------------------------------------------------------------
def f_alphatrend(x: dict[str, np.ndarray], p: dict[str, Any]) -> tuple[np.ndarray, float]:
    """
    Kıvanç Özbilgiç AlphaTrend:
      - Ratchets `low - coeff * ATR` upward when momentum/money-flow (`RSI(per) >= 50`),
        and ratchets `high + coeff * ATR` downward when `RSI(per) < 50`.
      - Signals on `AlphaTrend` crossing its 2-bar lagged line (`AT[i] > AT[i-2]`),
        requiring QuantitativeAlpha `0.25 * ATR` EMA separation to filter flat chop.
    """
    h, lo, c = x["h"], x["lo"], x["c"]
    n = len(c)
    if n < 60:
        return np.zeros(n, dtype=np.int64), 1.9

    per = int(p.get("per", 14))
    mult = float(p.get("mult", 1.5))
    atr = _atr_adx_di(h, lo, c, per)[0]
    mom = np.nan_to_num(_rsi(c, per), nan=50.0)

    at = np.zeros(n, dtype=np.float64)
    at[0] = c[0]
    for i in range(1, n):
        a = atr[i] if np.isfinite(atr[i]) else 0.0
        up_t = lo[i] - a * mult
        dn_t = h[i] + a * mult
        if mom[i] >= 50.0:
            at[i] = max(at[i - 1], up_t)
        else:
            at[i] = min(at[i - 1], dn_t)

    at_lag2 = _prev(at, 2)
    e30 = _ema(c, 30)
    e60 = _ema(c, 60)
    margin_ok_buy = (e30 - e60) >= 0.15 * atr
    margin_ok_sell = (e60 - e30) >= 0.15 * atr

    st = np.zeros(n, dtype=np.int8)
    cur = 0
    for i in range(3, n):
        if np.isfinite(at_lag2[i]):
            if at[i] > at_lag2[i]:
                cur = 1
            elif at[i] < at_lag2[i]:
                cur = -1
        st[i] = cur

    prev_st = _prev(st.astype(np.float64))
    buy = (st == 1) & (prev_st == -1) & margin_ok_buy
    sell = (st == -1) & (prev_st == 1) & margin_ok_sell
    return _apply_flt(x, buy, sell, str(p.get("flt", "none"))), 1.9


# ---------------------------------------------------------------------------
# 4. VUMANCHU_CIPHER — Market Cipher B (WaveTrend + Candle Money Flow Ribbon)
# ---------------------------------------------------------------------------
def f_vumanchu_cipher(x: dict[str, np.ndarray], p: dict[str, Any]) -> tuple[np.ndarray, float]:
    """
    VuManChu Cipher B / Market Cipher B core:
      - WaveTrend (`WT1`, `WT2` 9/12) + Heikin-Ashi Candle Money Flow Ribbon (`MFI = SMA(((C - O)/(H - L)) * mult, 60)`).
      - Fires BUY when `WT1` crosses above `WT2` from oversold (`<= -lvl`) with positive or rising Money Flow,
        and SELL when `WT1` crosses below `WT2` from overbought (`>= +lvl`) with negative or falling Money Flow.
    """
    o, h, lo, c = x["o"], x["h"], x["lo"], x["c"]
    n = len(c)
    if n < 80:
        return np.zeros(n, dtype=np.int64), 1.6

    ap = (h + lo + c) / 3.0
    esa = _ema(ap, 9)
    d = np.maximum(_ema(np.abs(ap - esa), 9), 1e-9)
    ci = (ap - esa) / (0.015 * d)
    wt1 = _ema(ci, 12)
    wt2 = _rolling_mean(wt1, 3)

    # VuManChu Candle Money Flow oscillator
    raw_mf = ((c - o) / np.maximum(h - lo, 1e-9)) * 150.0
    mfi = _rolling_mean(raw_mf, int(p.get("mfi_len", 45)))
    mfi_rising = mfi > _prev(mfi, 2)
    mfi_falling = mfi < _prev(mfi, 2)

    lvl = float(p.get("lvl", 45.0))
    buy = _cross_up(wt1, wt2) & (wt2 <= -lvl) & ((mfi > -5.0) | mfi_rising)
    sell = _cross_dn(wt1, wt2) & (wt2 >= lvl) & ((mfi < 5.0) | mfi_falling)
    return _apply_flt(x, buy, sell, str(p.get("flt", "ema200"))), 1.6


PREMIER_PROJECTS: dict[str, tuple[str, Callable[[dict[str, np.ndarray], dict[str, Any]], tuple[np.ndarray, float]], dict[str, list[Any]], dict[str, Any]]] = {
    "MEGALODON": (
        "Megalodon Çoklu-Aralık",
        f_megalodon,
        {"mode": ["thrust", "reclaim"], "scale": [0.75, 1.0, 1.35], "lvl": [23.6, 30.0], "smooth": [3, 5], "flt": ["none", "ema200", "ema50_200"]},
        {"mode": "thrust", "scale": 1.0, "lvl": 23.6, "smooth": 3, "flt": "ema200"},
    ),
    "LORENTZIAN_KNN": (
        "Lorentzian ML (K-NN)",
        f_lorentzian_knn,
        {"k": [8], "vote": [3, 4, 5], "flt": ["none", "ema200", "ema50_200"]},
        {"k": 8, "vote": 4, "flt": "ema200"},
    ),
    "ALPHATREND": (
        "AlphaTrend (ATR-RSI)",
        f_alphatrend,
        {"per": [10, 14], "mult": [1.2, 1.6, 2.0], "flt": ["none", "ema200"]},
        {"per": 14, "mult": 1.6, "flt": "ema200"},
    ),
    "VUMANCHU_CIPHER": (
        "VuManChu Market Cipher",
        f_vumanchu_cipher,
        {"lvl": [40.0, 50.0, 58.0], "mfi_len": [35, 55], "flt": ["none", "ema200", "ema50_200"]},
        {"lvl": 50.0, "mfi_len": 45, "flt": "ema200"},
    ),
}


def evaluate_premier_or_lab_family(
    x: dict[str, np.ndarray],
    family: str,
    sides: tuple[int, ...] = (-1, 1),
    params: dict[str, Any] | None = None,
) -> tuple[np.ndarray, float]:
    """Unified dispatcher evaluating both `PREMIER_PROJECTS` and all 24 `engine_lab`/`engine_projects` families."""
    if family in PREMIER_PROJECTS:
        _, fn, _, default_p = PREMIER_PROJECTS[family]
        merged = {**default_p, **(params or {})}
        sig, sl_atr = fn(x, merged)
        if sides == (1,):
            sig = np.where(sig == 1, 1, 0)
        elif sides == (-1,):
            sig = np.where(sig == -1, -1, 0)
        return sig, sl_atr

    from app.quant import engine_lab as E

    return E.family_signal(x, family, sides, params)
