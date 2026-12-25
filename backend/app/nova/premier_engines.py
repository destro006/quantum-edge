"""
Premier & Institutional High-Accuracy Quantitative Signal Engines (`backend/app/nova/premier_engines.py`).

Strictly causal (`0..i` closed candles only, zero lookahead, zero live-candle repainting) vectorized NumPy
implementations of 16 premier quantitative, ML, kernel, liquidity-sweep, and microstructure indicator systems:
  1. `MEGALODON`                — Multi-Horizon High-Low Range Spectrum Composite Oscillator.
  2. `LORENTZIAN_KNN`           — Causal Lorentzian-Distance K-Nearest-Neighbors ML Classifier + RQ Kernel filter.
  3. `ALPHATREND`               — Kıvanç Özbilgiç AlphaTrend (RSI-ratcheted ATR dynamic support/resistance).
  4. `VUMANCHU_CIPHER`          — Market Cipher B / VuManChu WaveTrend + Candle Money-Flow Ribbon (`MFI`).
  5. `NADARAYA_ENV`             — Causal Rational Quadratic Nadaraya-Watson Kernel Envelope Reversion.
  6. `SMC_LIQ_SWEEP`            — Smart Money Liquidity Sweep (Stop-Hunt of N-bar Swing High/Low + CLV Reclaim).
  7. `ZLSMA_IMPULSE`            — Zero-Lag EMA/LSMA Projection Trend Flip + Momentum Body Confirmation.
  8. `FISHER_EXTREME`           — Ehlers Fisher Transform Extreme Gaussianized Turning-Point Reversal.
  9. `KAMA_BREAKOUT`            — Perry Kaufman Adaptive Moving Average (`KAMA`) Efficiency-Ratio Breakout.
 10. `MFI_PIVOT_REV`            — Money-Flow & Bollinger/RSI Multi-Factor Oversold/Overbought Reclaim.
 11. `WAVE_PULLBACK`            — Trend-Wave Dynamic EMA Pullback & Continuation Reclaim.
 12. `GOLD_STOP_HUNT_WICK`      — Liquidity Stop-Hunt Wick Rejection & Strong CLV Close Reclaim.
 13. `MICRO_VWAP_PULLBACK`      — Rolling Intraday VWAP Band Pullback & Continuation.
 14. `SESSION_MACRO_BREAKOUT`   — Structural N-Bar High/Low Liquidity Breakout Aligned with Macro Ribbon & CLV.
 15. `MACRO_RSI_PULLBACK`       — Multi-Horizon Macro Trend Discounted Fast-RSI Pullback Reclaim.
 16. `ORDERFLOW_DIVERGENCE_REV` — Bollinger Z-Score Exhaustion + Volume/Candle-Delta Absorption Reversal.
 17. `CRYPTO_SQUEEZE_EXPANSION` — Bollinger-inside-Keltner Squeeze Release / First EMA20 Retest with RVOL + CLV.
 18. `SESSION_ORB_VWAP_IMPULSE` — Tokyo / London / NYSE Opening-Range Breakout + Session-VWAP Pullback Impulse.
 22. `SFP_LIQUIDITY_RAID`       — V8: N-bar swing raid closed back inside with an absorption wick and volume.
 23. `COMPRESSION_RVOL_IMPULSE` — V8: BB-inside-KC coil released by a high relative-volume displacement bar.
 19. `NFI_DIP_ABSORPTION`       — NFI-style sharp dip below the 40-bar lower band, absorbed by a high-CLV volume bar.
 20. `MACD_BB_INFLECTION`       — MACD histogram trough/peak turning while price re-enters the Bollinger band.
 21. `SMT_RS_MOMENTUM`          — Relative-strength momentum: the asset holds above its prior swing while momentum
                                   re-accelerates (self-referenced SMT; the BTC-versus-alt SMT boost stays in the engine).
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

from app.nova.volume_proxy import volume_or_range_rvol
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


def _causal_rq_kernel(src: np.ndarray, lookback: int = 16, weight: float = 8.0) -> np.ndarray:
    """Strictly causal Rational Quadratic Nadaraya-Watson Kernel Regression estimate."""
    n = len(src)
    out = np.copy(src)
    if n <= lookback:
        return out
    idx = np.arange(lookback, dtype=np.float64)[::-1]
    w = np.power(1.0 + (idx * idx) / (2.0 * weight * lookback * lookback), -weight)
    w /= np.sum(w)
    wins = sliding_window_view(src, window_shape=lookback)
    out[lookback - 1 :] = wins @ w
    return out


# ---------------------------------------------------------------------------
# 1. MEGALODON — Multi-Scale Range Spectrum Composite & Fibonacci Thrust
# ---------------------------------------------------------------------------
def f_megalodon(x: dict[str, np.ndarray], p: dict[str, Any]) -> tuple[np.ndarray, float]:
    h, lo, c = x["h"], x["lo"], x["c"]
    n = len(c)
    if n < 205:
        return np.zeros(n, dtype=np.int64), 1.8

    scale = float(p.get("scale", 1.0))
    fib_windows = [max(5, int(round(w * scale))) for w in (8, 13, 21, 34, 55, 89, 144)]
    acc = np.zeros(n, dtype=np.float64)
    for w in fib_windows:
        hi_w = _rolling_max(h, w)
        lo_w = _rolling_min(lo, w)
        span = np.maximum(hi_w - lo_w, 1e-12)
        pos = np.clip((c - lo_w) / span * 100.0, 0.0, 100.0)
        acc += pos
    comp_raw = acc / float(len(fib_windows))
    comp = _ema(comp_raw, int(p.get("smooth", 3)))
    comp_sig = _ema(comp, 5)

    mode = str(p.get("mode", "thrust"))
    flt = str(p.get("flt", "ema200"))
    if mode == "reclaim":
        lvl = float(p.get("lvl", 23.6))
        buy = _cross_up(comp, comp_sig) & (_prev(comp) <= lvl) & (c > x["o"])
        sell = _cross_dn(comp, comp_sig) & (_prev(comp) >= (100.0 - lvl)) & (c < x["o"])
        return _apply_flt(x, buy, sell, flt), 1.6

    buy = _cross_up(comp, 61.8) & (comp > comp_sig) & (x["adx"] >= 18.0)
    sell = _cross_dn(comp, 38.2) & (comp < comp_sig) & (x["adx"] >= 18.0)
    return _apply_flt(x, buy, sell, flt), 1.9


# ---------------------------------------------------------------------------
# 2. LORENTZIAN_KNN — Vectorized Causal Lorentzian Distance ML Classifier
# ---------------------------------------------------------------------------
def f_lorentzian_knn(x: dict[str, np.ndarray], p: dict[str, Any]) -> tuple[np.ndarray, float]:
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

    feats = np.column_stack([rsi14, rsi9, cci_norm, adx14, wt_norm])

    horizon = 4
    k_neighbors = int(p.get("k", 8))
    min_vote = int(p.get("vote", 4))
    stride = 3
    n_refs = 44
    span_needed = horizon + n_refs * stride + 2

    y_forward = np.zeros(n, dtype=np.int8)
    diff_h = c[horizon:] - c[:-horizon]
    y_forward[:-horizon] = np.where(diff_h > 0, 1, np.where(diff_h < 0, -1, 0)).astype(np.int8)

    pred = np.zeros(n, dtype=np.int64)
    if n > span_needed:
        eval_idx = np.arange(span_needed, n, dtype=np.int64)
        offsets = horizon + np.arange(n_refs, dtype=np.int64) * stride
        ref_idx = eval_idx[:, None] - offsets[None, :]

        f_cur = feats[eval_idx][:, None, :]
        f_ref = feats[ref_idx]
        dist = np.sum(np.log1p(np.abs(f_cur - f_ref)), axis=2)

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

    raw_mf = ((c - o) / np.maximum(h - lo, 1e-9)) * 150.0
    mfi = _rolling_mean(raw_mf, int(p.get("mfi_len", 45)))
    mfi_rising = mfi > _prev(mfi, 2)
    mfi_falling = mfi < _prev(mfi, 2)

    lvl = float(p.get("lvl", 44.0))
    buy = _cross_up(wt1, wt2) & (wt2 <= -lvl) & ((mfi > -5.0) | mfi_rising)
    sell = _cross_dn(wt1, wt2) & (wt2 >= lvl) & ((mfi < 5.0) | mfi_falling)
    return _apply_flt(x, buy, sell, str(p.get("flt", "ema200"))), 1.6


# ---------------------------------------------------------------------------
# 5. NADARAYA_ENV — Causal Rational Quadratic Kernel Envelope Reversion
# ---------------------------------------------------------------------------
def f_nadaraya_envelope(x: dict[str, np.ndarray], p: dict[str, Any]) -> tuple[np.ndarray, float]:
    o, h, lo, c, atr = x["o"], x["h"], x["lo"], x["c"], x["atr"]
    n = len(c)
    if n < 80:
        return np.zeros(n, dtype=np.int64), 1.65
    kern = _causal_rq_kernel(c, lookback=24, weight=8.0)
    mae = _rolling_mean(np.abs(c - kern), 40)
    mult = float(p.get("mult", 1.80))
    atr_f = np.nan_to_num(atr, nan=0.0)
    upper = kern + mult * np.maximum(mae, 0.40 * atr_f)
    lower = kern - mult * np.maximum(mae, 0.40 * atr_f)
    rng = np.maximum(h - lo, 1e-9)
    clv = (c - lo) / rng
    with np.errstate(invalid="ignore"):
        pierce_lo = (lo <= lower) | (_prev(lo, 1) <= _prev(lower, 1))
        pierce_hi = (h >= upper) | (_prev(h, 1) >= _prev(upper, 1))
        buy = pierce_lo & (c > o) & (clv >= 0.52) & (c > _prev(c, 1)) & (_prev(c, 1) <= _prev(lower, 1) * 1.003)
        sell = pierce_hi & (c < o) & (clv <= 0.48) & (c < _prev(c, 1)) & (_prev(c, 1) >= _prev(upper, 1) * 0.997)
    return _apply_flt(x, buy, sell, str(p.get("flt", "none"))), 1.65


# ---------------------------------------------------------------------------
# 6. SMC_LIQ_SWEEP — Smart Money Stop-Hunt Liquidity Sweep + CLV Reclaim
# ---------------------------------------------------------------------------
def f_smc_liq_sweep(x: dict[str, np.ndarray], p: dict[str, Any]) -> tuple[np.ndarray, float]:
    o, h, lo, c = x["o"], x["h"], x["lo"], x["c"]
    atr_f = np.nan_to_num(x["atr"], nan=0.0)
    n = len(c)
    if n < 60:
        return np.zeros(n, dtype=np.int64), 1.60
    lb = int(p.get("lb", 14))
    prev_swing_lo = _prev(_rolling_min(lo, lb), 1)
    prev_swing_hi = _prev(_rolling_max(h, lb), 1)
    rng = np.maximum(h - lo, 1e-9)
    clv = (c - lo) / rng
    with np.errstate(invalid="ignore"):
        buy = (lo < prev_swing_lo) & (c > prev_swing_lo) & (c > o) & (clv >= 0.58) & (rng >= 0.75 * atr_f)
        sell = (h > prev_swing_hi) & (c < prev_swing_hi) & (c < o) & (clv <= 0.42) & (rng >= 0.75 * atr_f)
    return _apply_flt(x, buy, sell, str(p.get("flt", "none"))), 1.60


# ---------------------------------------------------------------------------
# 7. ZLSMA_IMPULSE — Zero-Lag Projection Trend Flip + Momentum Confirmation
# ---------------------------------------------------------------------------
def f_zlsma_impulse(x: dict[str, np.ndarray], p: dict[str, Any]) -> tuple[np.ndarray, float]:
    o, h, lo, c = x["o"], x["h"], x["lo"], x["c"]
    atr_f = np.nan_to_num(x["atr"], nan=0.0)
    n = len(c)
    if n < 80:
        return np.zeros(n, dtype=np.int64), 1.80
    e1 = _ema(c, 21)
    e2 = _ema(e1, 21)
    zlema = 2.0 * e1 - e2
    sig = _ema(zlema, 9)
    rng = np.maximum(h - lo, 1e-9)
    clv = (c - lo) / rng
    buy = _cross_up(zlema, sig) & (c > zlema) & (clv >= 0.55) & ((c - o) >= 0.20 * atr_f)
    sell = _cross_dn(zlema, sig) & (c < zlema) & (clv <= 0.45) & ((o - c) >= 0.20 * atr_f)
    return _apply_flt(x, buy, sell, str(p.get("flt", "none"))), 1.80


# ---------------------------------------------------------------------------
# 8. FISHER_EXTREME — Ehlers Fisher Transform Extreme Turning-Point Reversal
# ---------------------------------------------------------------------------
def f_fisher_extreme(x: dict[str, np.ndarray], p: dict[str, Any]) -> tuple[np.ndarray, float]:
    o, h, lo, c = x["o"], x["h"], x["lo"], x["c"]
    n = len(c)
    if n < 60:
        return np.zeros(n, dtype=np.int64), 1.65
    hl2 = 0.5 * (h + lo)
    mn = _rolling_min(hl2, 10)
    mx = _rolling_max(hl2, 10)
    raw = np.clip(2.0 * ((hl2 - mn) / np.maximum(mx - mn, 1e-9) - 0.5), -0.99, 0.99)
    val = np.clip(_ema(raw, 3), -0.99, 0.99)
    fish = _ema(0.5 * np.log((1.0 + val) / (1.0 - val)), 3)
    f_prev = _prev(fish, 1)
    with np.errstate(invalid="ignore"):
        buy = _cross_up(fish, f_prev) & (f_prev <= -1.45) & (c > o)
        sell = _cross_dn(fish, f_prev) & (f_prev >= 1.45) & (c < o)
    return _apply_flt(x, buy, sell, str(p.get("flt", "none"))), 1.65


# ---------------------------------------------------------------------------
# 9. KAMA_BREAKOUT — Kaufman Adaptive Moving Average Efficiency Breakout
# ---------------------------------------------------------------------------
def f_kama_breakout(x: dict[str, np.ndarray], p: dict[str, Any]) -> tuple[np.ndarray, float]:
    o, c = x["o"], x["c"]
    atr_f = np.nan_to_num(x["atr"], nan=0.0)
    n = len(c)
    if n < 60:
        return np.zeros(n, dtype=np.int64), 1.85
    er_len = 14
    change = np.abs(c - np.nan_to_num(_prev(c, er_len), nan=c[0]))
    vol = _rolling_mean(np.abs(c - np.nan_to_num(_prev(c, 1), nan=c[0])), er_len) * er_len
    er = np.clip(change / np.maximum(vol, 1e-9), 0.0, 1.0)
    fast_sc, slow_sc = 2.0 / 3.0, 2.0 / 31.0
    sc = np.square(er * (fast_sc - slow_sc) + slow_sc)
    kama = np.zeros(n, dtype=np.float64)
    kama[0] = c[0]
    for i in range(1, n):
        kama[i] = kama[i - 1] + sc[i] * (c[i] - kama[i - 1])
    buy = _cross_up(c, kama + 0.30 * atr_f) & (er >= 0.28) & (c > o)
    sell = _cross_dn(c, kama - 0.30 * atr_f) & (er >= 0.28) & (c < o)
    return _apply_flt(x, buy, sell, str(p.get("flt", "none"))), 1.85


# ---------------------------------------------------------------------------
# 10. MFI_PIVOT_REV — Money-Flow & Bollinger/RSI Multi-Factor Reclaim
# ---------------------------------------------------------------------------
def f_mfi_pivot_reclaim(x: dict[str, np.ndarray], p: dict[str, Any]) -> tuple[np.ndarray, float]:
    o, h, lo, c = x["o"], x["h"], x["lo"], x["c"]
    n = len(c)
    if n < 60:
        return np.zeros(n, dtype=np.int64), 1.60
    rsi7 = np.nan_to_num(_rsi(c, 7), nan=50.0)
    ma20 = _rolling_mean(c, 20)
    sd20 = np.maximum(_rolling_std(c, 20), 1e-9)
    z = (c - ma20) / sd20
    rng = np.maximum(h - lo, 1e-9)
    clv = (c - lo) / rng
    with np.errstate(invalid="ignore"):
        buy = (_prev(rsi7, 1) <= 28.0) & (_prev(z, 1) <= -1.65) & (c > o) & (clv >= 0.55) & (c > _prev(c, 1))
        sell = (_prev(rsi7, 1) >= 72.0) & (_prev(z, 1) >= 1.65) & (c < o) & (clv <= 0.45) & (c < _prev(c, 1))
    return _apply_flt(x, buy, sell, str(p.get("flt", "none"))), 1.60


# ---------------------------------------------------------------------------
# 11. WAVE_PULLBACK — Trend-Wave Dynamic EMA Pullback & Continuation Reclaim
# ---------------------------------------------------------------------------
def f_wave_pullback(x: dict[str, np.ndarray], p: dict[str, Any]) -> tuple[np.ndarray, float]:
    o, h, lo, c, e50 = x["o"], x["h"], x["lo"], x["c"], x["ema50"]
    atr_f = np.nan_to_num(x["atr"], nan=0.0)
    adx_f = np.nan_to_num(x["adx"], nan=18.0)
    n = len(c)
    if n < 65:
        return np.zeros(n, dtype=np.int64), 1.65

    fast_len = int(p.get("ema", 20))
    tol = float(p.get("tol", 0.35))
    min_adx = float(p.get("adx", 18.0))
    e_fast = _ema(c, fast_len)
    rng = np.maximum(h - lo, 1e-9)
    clv = (c - lo) / rng

    with np.errstate(invalid="ignore"):
        up_wave = (e_fast > e50) & (e_fast > _prev(e_fast, 2)) & (adx_f >= min_adx) & (c >= e50 - 0.15 * atr_f)
        dn_wave = (e_fast < e50) & (e_fast < _prev(e_fast, 2)) & (adx_f >= min_adx) & (c <= e50 + 0.15 * atr_f)

        dip_touch = (lo <= e_fast + tol * atr_f) | (_prev(lo, 1) <= _prev(e_fast, 1) + tol * atr_f)
        had_red = (_prev(c, 1) < _prev(o, 1)) | (_prev(c, 2) < _prev(o, 2))
        buy = up_wave & dip_touch & had_red & (c > o) & (c > e_fast) & (clv >= 0.58) & (c > _prev(c, 1))

        rally_touch = (h >= e_fast - tol * atr_f) | (_prev(h, 1) >= _prev(e_fast, 1) - tol * atr_f)
        had_green = (_prev(c, 1) > _prev(o, 1)) | (_prev(c, 2) > _prev(o, 2))
        sell = dn_wave & rally_touch & had_green & (c < o) & (c < e_fast) & (clv <= 0.42) & (c < _prev(c, 1))

    return _apply_flt(x, buy, sell, str(p.get("flt", "none"))), 1.65


# ---------------------------------------------------------------------------
# 12. GOLD_STOP_HUNT_WICK — Liquidity Stop-Hunt Wick Rejection & Reclaim
# ---------------------------------------------------------------------------
def f_gold_stop_hunt_wick(x: dict[str, np.ndarray], p: dict[str, Any]) -> tuple[np.ndarray, float]:
    o, h, lo, c = x["o"], x["h"], x["lo"], x["c"]
    atr_f = np.maximum(np.nan_to_num(x["atr"], nan=1e-6), 1e-9)
    n = len(c)
    if n < 50:
        return np.zeros(n, dtype=np.int64), 1.55

    lb = int(p.get("lb", 12))
    w_min = float(p.get("wick", 0.40))
    sw_lo = _prev(_rolling_min(lo, lb), 1)
    sw_hi = _prev(_rolling_max(h, lb), 1)
    rng = np.maximum(h - lo, 1e-9)
    clv = (c - lo) / rng
    lw_frac = (np.minimum(o, c) - lo) / rng
    uw_frac = (h - np.maximum(o, c)) / rng

    with np.errstate(invalid="ignore"):
        buy = (lo <= sw_lo + 0.06 * atr_f) & (c > sw_lo) & (lw_frac >= w_min) & (clv >= 0.58) & (rng >= 0.60 * atr_f)
        sell = (h >= sw_hi - 0.06 * atr_f) & (c < sw_hi) & (uw_frac >= w_min) & (clv <= 0.42) & (rng >= 0.60 * atr_f)
    return _apply_flt(x, buy, sell, str(p.get("flt", "none"))), 1.55


# ---------------------------------------------------------------------------
# 13. MICRO_VWAP_PULLBACK — Rolling Intraday VWAP Band Pullback & Continuation
# ---------------------------------------------------------------------------
def f_micro_vwap_pullback(x: dict[str, np.ndarray], p: dict[str, Any]) -> tuple[np.ndarray, float]:
    o, h, lo, c, v = x["o"], x["h"], x["lo"], x["c"], np.maximum(x["v"], 1.0)
    atr_f = np.maximum(np.nan_to_num(x["atr"], nan=1e-6), 1e-9)
    n = len(c)
    if n < 60:
        return np.zeros(n, dtype=np.int64), 1.60

    win = int(p.get("win", 28))
    tp = (h + lo + c) / 3.0
    pv_ma = _rolling_mean(tp * v, win)
    v_ma = np.maximum(_rolling_mean(v, win), 1e-9)
    rvwap = pv_ma / v_ma
    e_slow = _ema(c, win * 2)
    rng = np.maximum(h - lo, 1e-9)
    clv = (c - lo) / rng

    with np.errstate(invalid="ignore"):
        bull_trend = (rvwap > e_slow) & (rvwap > _prev(rvwap, 2))
        bear_trend = (rvwap < e_slow) & (rvwap < _prev(rvwap, 2))
        dip = (lo <= rvwap + 0.25 * atr_f) & (_prev(c, 1) <= _prev(rvwap, 1) + 0.35 * atr_f)
        rally = (h >= rvwap - 0.25 * atr_f) & (_prev(c, 1) >= _prev(rvwap, 1) - 0.35 * atr_f)
        buy = bull_trend & dip & (c > o) & (c > rvwap) & (clv >= 0.58)
        sell = bear_trend & rally & (c < o) & (c < rvwap) & (clv <= 0.42)
    return _apply_flt(x, buy, sell, str(p.get("flt", "none"))), 1.60


# ---------------------------------------------------------------------------
# 14. SESSION_MACRO_BREAKOUT — Structural Liquidity Breakout Aligned with Macro Ribbon
# ---------------------------------------------------------------------------
def f_session_macro_breakout(x: dict[str, np.ndarray], p: dict[str, Any]) -> tuple[np.ndarray, float]:
    o, h, lo, c = x["o"], x["h"], x["lo"], x["c"]
    n = len(c)
    if n < 130:
        return np.zeros(n, dtype=np.int64), 1.80

    lb = int(p.get("lb", 20))
    macro_slow = int(p.get("macro", 144))
    macro_fast = max(16, macro_slow // 3)
    ef = _ema(c, macro_fast)
    es = _ema(c, macro_slow)
    prev_hi = _prev(_rolling_max(h, lb), 1)
    prev_lo = _prev(_rolling_min(lo, lb), 1)
    rng = np.maximum(h - lo, 1e-9)
    clv = (c - lo) / rng

    with np.errstate(invalid="ignore"):
        buy = (c > es) & (ef > es) & (c > prev_hi) & (c > o) & (clv >= 0.58)
        sell = (c < es) & (ef < es) & (c < prev_lo) & (c < o) & (clv <= 0.42)
    return _apply_flt(x, buy, sell, str(p.get("flt", "none"))), 1.80


# ---------------------------------------------------------------------------
# 15. MACRO_RSI_PULLBACK — Multi-Horizon Macro Trend Discounted Fast-RSI Reclaim
# ---------------------------------------------------------------------------
def f_macro_rsi_pullback(x: dict[str, np.ndarray], p: dict[str, Any]) -> tuple[np.ndarray, float]:
    o, h, lo, c = x["o"], x["h"], x["lo"], x["c"]
    n = len(c)
    if n < 130:
        return np.zeros(n, dtype=np.int64), 1.75

    rsi_len = int(p.get("rlen", 5))
    lvl = float(p.get("lvl", 32.0))
    macro_slow = int(p.get("macro", 160))
    macro_fast = max(20, macro_slow // 3)
    ef = _ema(c, macro_fast)
    es = _ema(c, macro_slow)
    rf = np.nan_to_num(_rsi(c, rsi_len), nan=50.0)
    rng = np.maximum(h - lo, 1e-9)
    clv = (c - lo) / rng

    with np.errstate(invalid="ignore"):
        dip_os = (rf <= lvl) | (_prev(rf, 1) <= lvl)
        ral_ob = (rf >= (100.0 - lvl)) | (_prev(rf, 1) >= (100.0 - lvl))
        buy = (c > es) & (ef >= es * 0.999) & dip_os & (c > o) & (clv >= 0.52) & (c > _prev(c, 1))
        sell = (c < es) & (ef <= es * 1.001) & ral_ob & (c < o) & (clv <= 0.48) & (c < _prev(c, 1))
    return _apply_flt(x, buy, sell, str(p.get("flt", "none"))), 1.75


# ---------------------------------------------------------------------------
# 16. ORDERFLOW_DIVERGENCE_REV — Z-Score Exhaustion + Volume/Delta Absorption Reversal
# ---------------------------------------------------------------------------
def f_orderflow_divergence_rev(x: dict[str, np.ndarray], p: dict[str, Any]) -> tuple[np.ndarray, float]:
    o, h, lo, c, v = x["o"], x["h"], x["lo"], x["c"], np.maximum(x["v"], 1.0)
    n = len(c)
    if n < 80:
        return np.zeros(n, dtype=np.int64), 1.65

    z_thr = float(p.get("z", 1.65))
    ma20 = _rolling_mean(c, 20)
    sd20 = np.maximum(_rolling_std(c, 20), 1e-9)
    z20 = (c - ma20) / sd20
    rng = np.maximum(h - lo, 1e-9)
    clv = (c - lo) / rng
    v_ma = np.maximum(_rolling_mean(v, 24), 1e-9)
    rvol = volume_or_range_rvol(x, v / v_ma, 24)
    delta_proxy = (2.0 * clv - 1.0) * rvol
    d_sum3 = delta_proxy + np.nan_to_num(_prev(delta_proxy, 1), nan=0.0) + np.nan_to_num(_prev(delta_proxy, 2), nan=0.0)

    with np.errstate(invalid="ignore"):
        ext_lo = (z20 <= -z_thr) | (_prev(z20, 1) <= -z_thr)
        ext_hi = (z20 >= z_thr) | (_prev(z20, 1) >= z_thr)
        buy = ext_lo & (c > o) & (clv >= 0.56) & (d_sum3 >= -0.35) & (c > _prev(c, 1))
        sell = ext_hi & (c < o) & (clv <= 0.44) & (d_sum3 <= 0.35) & (c < _prev(c, 1))
    return _apply_flt(x, buy, sell, str(p.get("flt", "none"))), 1.65


# ---------------------------------------------------------------------------
# 17. CRYPTO_SQUEEZE_EXPANSION — BB(20,2) inside KC(20,1.5 ATR) Squeeze Release / First EMA20 Retest
# ---------------------------------------------------------------------------
def f_crypto_squeeze_expansion(x: dict[str, np.ndarray], p: dict[str, Any]) -> tuple[np.ndarray, float]:
    o, h, lo, c, v = x["o"], x["h"], x["lo"], x["c"], np.maximum(x["v"], 1e-9)
    n = len(c)
    if n < 80:
        return np.zeros(n, dtype=np.int64), 1.70
    atr_f = np.maximum(np.nan_to_num(x["atr"], nan=1e-9), 1e-12)
    e50 = x["ema50"]
    min_sq = int(p.get("min_sq", 4))
    rv_min = float(p.get("rvol", 1.22))
    retest_win = int(p.get("retest", 8))

    mid = _rolling_mean(c, 20)
    sd = _rolling_std(c, 20)
    e20 = _ema(c, 20)
    kc_w = 1.5 * _rolling_mean(atr_f, 20)
    with np.errstate(invalid="ignore"):
        squeeze_on = np.nan_to_num((mid + 2.0 * sd) < (e20 + kc_w), nan=0.0).astype(bool) & np.nan_to_num(
            (mid - 2.0 * sd) > (e20 - kc_w), nan=0.0
        ).astype(bool)

    run = np.zeros(n, dtype=np.int64)
    for i in range(1, n):
        run[i] = run[i - 1] + 1 if squeeze_on[i] else 0
    prev_run = np.zeros(n, dtype=np.int64)
    prev_run[1:] = run[:-1]
    release = (~squeeze_on) & (prev_run >= min_sq)

    # Bars since the latest qualified release (strictly causal running counter)
    since_rel = np.full(n, 10_000, dtype=np.int64)
    cnt = 10_000
    for i in range(n):
        cnt = 0 if release[i] else (cnt + 1 if cnt < 10_000 else cnt)
        since_rel[i] = cnt

    mom = c - _prev(c, 5)
    rvol = volume_or_range_rvol(x, v / np.maximum(_rolling_mean(v, 20), 1e-9), 20)
    rng = np.maximum(h - lo, 1e-12)
    clv = (c - lo) / rng
    with np.errstate(invalid="ignore"):
        retest_bull = (since_rel >= 1) & (since_rel <= retest_win) & (lo <= e20 + 0.20 * atr_f) & (c > e20)
        retest_bear = (since_rel >= 1) & (since_rel <= retest_win) & (h >= e20 - 0.20 * atr_f) & (c < e20)
        base_buy = (c > mid) & (mom > 0) & (clv >= 0.56) & (c > e50) & (c > o)
        base_sell = (c < mid) & (mom < 0) & (clv <= 0.44) & (c < e50) & (c < o)
        buy = base_buy & ((release & (rvol >= rv_min)) | (retest_bull & (rvol >= 0.85 * rv_min)))
        sell = base_sell & ((release & (rvol >= rv_min)) | (retest_bear & (rvol >= 0.85 * rv_min)))
    return _apply_flt(x, buy, sell, str(p.get("flt", "none"))), 1.70


# ---------------------------------------------------------------------------
# 18. SESSION_ORB_VWAP_IMPULSE — Opening-Range Breakout + Session VWAP Pullback (Tokyo / London / NYSE)
# ---------------------------------------------------------------------------
_SESSION_OPENS_UTC_MIN: tuple[int, ...] = (0, 7 * 60, 13 * 60 + 30)


def f_session_orb_vwap_impulse(x: dict[str, np.ndarray], p: dict[str, Any]) -> tuple[np.ndarray, float]:
    t, o, h, lo, c, v = x["t"], x["o"], x["h"], x["lo"], x["c"], np.maximum(x["v"], 1.0)
    n = len(c)
    if n < 60:
        return np.zeros(n, dtype=np.int64), 1.60
    atr_f = np.maximum(np.nan_to_num(x["atr"], nan=1e-9), 1e-12)
    or_min = int(p.get("or_min", 30))
    win_min = int(p.get("win_min", 240))
    e50 = x["ema50"]
    step = int(t[1] - t[0]) if n > 1 else 300
    if step <= 0 or step > 3600:
        return np.zeros(n, dtype=np.int64), 1.60

    buy = np.zeros(n, dtype=bool)
    sell = np.zeros(n, dtype=bool)
    cur_anchor = -1
    or_hi = or_lo = float("nan")
    cum_pv = cum_v = 0.0
    broke = 0
    for i in range(n):
        ts = int(t[i])
        day0 = (ts // 86400) * 86400
        mins = (ts - day0) // 60
        anchor = -1
        for so in _SESSION_OPENS_UTC_MIN:
            if so <= mins < so + win_min:
                anchor = day0 + so * 60
        if anchor != cur_anchor:
            cur_anchor = anchor
            or_hi = or_lo = float("nan")
            cum_pv = cum_v = 0.0
            broke = 0
        if anchor < 0:
            continue
        tp = (h[i] + lo[i] + c[i]) / 3.0
        cum_pv += tp * v[i]
        cum_v += v[i]
        vwap = cum_pv / max(cum_v, 1e-9)
        bar_close = ts + step
        if bar_close <= anchor + or_min * 60:
            or_hi = h[i] if not math.isfinite(or_hi) else max(or_hi, h[i])
            or_lo = lo[i] if not math.isfinite(or_lo) else min(or_lo, lo[i])
            continue
        if not (math.isfinite(or_hi) and math.isfinite(or_lo)):
            continue
        rng = max(h[i] - lo[i], 1e-12)
        clv = (c[i] - lo[i]) / rng
        if broke == 0:
            if c[i] > or_hi and c[i] > vwap and clv >= 0.58 and c[i] > o[i] and (c[i] - or_hi) <= 1.2 * atr_f[i]:
                buy[i] = True
                broke = 1
            elif c[i] < or_lo and c[i] < vwap and clv <= 0.42 and c[i] < o[i] and (or_lo - c[i]) <= 1.2 * atr_f[i]:
                sell[i] = True
                broke = -1
        elif broke == 1:
            if lo[i] <= vwap + 0.15 * atr_f[i] and c[i] > vwap and clv >= 0.60 and c[i] > o[i] and c[i] > e50[i]:
                buy[i] = True
                broke = 2
        elif broke == -1:
            if h[i] >= vwap - 0.15 * atr_f[i] and c[i] < vwap and clv <= 0.40 and c[i] < o[i] and c[i] < e50[i]:
                sell[i] = True
                broke = -2
    return _apply_flt(x, buy, sell, str(p.get("flt", "none"))), 1.60


# ---------------------------------------------------------------------------
# 19. NFI_DIP_ABSORPTION — sharp dip below the 40-bar lower band absorbed by a strong-close volume bar
# ---------------------------------------------------------------------------
def f_nfi_dip_absorption(x: dict[str, np.ndarray], p: dict[str, Any]) -> tuple[np.ndarray, float]:
    o, h, lo, c, v = x["o"], x["h"], x["lo"], x["c"], np.maximum(x["v"], 1e-9)
    n = len(c)
    if n < 80:
        return np.zeros(n, dtype=np.int64), 1.55
    atr_f = np.maximum(np.nan_to_num(x["atr"], nan=1e-9), 1e-12)
    drop = float(p.get("drop", 1.8))
    rvol_min = float(p.get("rvol", 1.15))
    rng = np.maximum(h - lo, 1e-12)
    clv = (c - lo) / rng
    rvol = volume_or_range_rvol(x, v / np.maximum(_rolling_mean(v, 30), 1e-9), 30)
    dip = (_prev(_rolling_max(h, 6), 1) - lo) / atr_f
    pop = (h - _prev(_rolling_min(lo, 6), 1)) / atr_f
    rsi = np.nan_to_num(x["rsi14"], nan=50.0)
    with np.errstate(invalid="ignore"):
        buy = (lo < x["bb40_lo"]) & (dip >= drop) & (clv >= 0.60) & (c > o) & (rvol >= rvol_min) & (rsi <= 38.0)
        sell = (h > x["bb40_up"]) & (pop >= drop) & (clv <= 0.40) & (c < o) & (rvol >= rvol_min) & (rsi >= 62.0)
    return _apply_flt(x, buy, sell, str(p.get("flt", "none"))), 1.55


# ---------------------------------------------------------------------------
# 20. MACD_BB_INFLECTION — MACD histogram inflection while price re-enters the 20-bar Bollinger band
# ---------------------------------------------------------------------------
def f_macd_bb_inflection(x: dict[str, np.ndarray], p: dict[str, Any]) -> tuple[np.ndarray, float]:
    c = x["c"]
    n = len(c)
    if n < 60:
        return np.zeros(n, dtype=np.int64), 1.60
    win = int(p.get("win", 3))
    hist = np.nan_to_num(x["macd"] - x["macd_sig"], nan=0.0)
    h1, h2 = _prev(hist, 1), _prev(hist, 2)
    below = np.zeros(n, dtype=bool)
    above = np.zeros(n, dtype=bool)
    with np.errstate(invalid="ignore"):
        lo_out = np.nan_to_num(x["lo"] < x["bb_lo"], nan=0.0).astype(bool)
        hi_out = np.nan_to_num(x["h"] > x["bb_up"], nan=0.0).astype(bool)
    for k in range(1, win + 1):
        below |= np.nan_to_num(_prev(lo_out.astype(np.float64), k), nan=0.0).astype(bool)
        above |= np.nan_to_num(_prev(hi_out.astype(np.float64), k), nan=0.0).astype(bool)
    with np.errstate(invalid="ignore"):
        trough = (hist < 0) & (h1 < 0) & (hist > h1) & (h1 <= h2)
        peak = (hist > 0) & (h1 > 0) & (hist < h1) & (h1 >= h2)
        buy = trough & (below | lo_out) & (c > x["bb_lo"]) & (c > x["o"])
        sell = peak & (above | hi_out) & (c < x["bb_up"]) & (c < x["o"])
    return _apply_flt(x, buy, sell, str(p.get("flt", "none"))), 1.60


# ---------------------------------------------------------------------------
# 21. SMT_RS_MOMENTUM — higher low held + momentum re-acceleration above the 50 EMA (mirrored for sells)
# ---------------------------------------------------------------------------
def f_smt_rs_momentum(x: dict[str, np.ndarray], p: dict[str, Any]) -> tuple[np.ndarray, float]:
    h, lo, c = x["h"], x["lo"], x["c"]
    n = len(c)
    if n < 80:
        return np.zeros(n, dtype=np.int64), 1.70
    lb = int(p.get("lb", 12))
    atr_f = np.maximum(np.nan_to_num(x["atr"], nan=1e-9), 1e-12)
    swing_lo_now = _rolling_min(lo, lb)
    swing_lo_prev = _prev(_rolling_min(lo, lb), lb)
    swing_hi_now = _rolling_max(h, lb)
    swing_hi_prev = _prev(_rolling_max(h, lb), lb)
    roc = (c - _prev(c, lb)) / atr_f
    roc_prev = _prev(roc, 3)
    adx = np.nan_to_num(x["adx"], nan=0.0)
    with np.errstate(invalid="ignore"):
        buy = (swing_lo_now > swing_lo_prev) & (roc > 0.8) & (roc > roc_prev) & (c > x["ema50"]) & (c > _prev(swing_hi_now, 1)) & (adx >= 18.0)
        sell = (swing_hi_now < swing_hi_prev) & (roc < -0.8) & (roc < roc_prev) & (c < x["ema50"]) & (c < _prev(swing_lo_now, 1)) & (adx >= 18.0)
    return _apply_flt(x, buy, sell, str(p.get("flt", "none"))), 1.70


# ---------------------------------------------------------------------------
# 22. SFP_LIQUIDITY_RAID — N-bar swing high/low swept, bar closes back inside with an absorption wick (V8)
# ---------------------------------------------------------------------------
from app.nova import horizon_engines as _hz  # noqa: E402  (V9 horizon engines registered below)


def f_sfp_liquidity_raid(x: dict[str, np.ndarray], p: dict[str, Any]) -> tuple[np.ndarray, float]:
    """Swing failure: the bar trades through the prior N-bar extreme (stops taken) and closes back inside the range
    with a wick of at least `wick` ATR on the raid side, a close in the opposite half of the bar and above-average
    volume (the raid was absorbed). Uses bars 0..i only."""
    o, h, lo, c, v = x["o"], x["h"], x["lo"], x["c"], np.maximum(x["v"], 1e-9)
    n = len(c)
    if n < 80:
        return np.zeros(n, dtype=np.int64), 1.35
    look = int(p.get("look", 20))
    wick_min = float(p.get("wick", 0.45))
    rvol_min = float(p.get("rvol", 1.20))
    atr_f = np.maximum(np.nan_to_num(x["atr"], nan=1e-9), 1e-12)
    prev_hi = _prev(_rolling_max(h, look), 1)
    prev_lo = _prev(_rolling_min(lo, look), 1)
    rng = np.maximum(h - lo, 1e-12)
    clv = (c - lo) / rng
    rvol = volume_or_range_rvol(x, v / np.maximum(_rolling_mean(v, 30), 1e-9), 30)
    low_wick = (np.minimum(o, c) - lo) / atr_f
    up_wick = (h - np.maximum(o, c)) / atr_f
    with np.errstate(invalid="ignore"):
        buy = (lo < prev_lo) & (c > prev_lo) & (low_wick >= wick_min) & (clv >= 0.55) & (rvol >= rvol_min)
        sell = (h > prev_hi) & (c < prev_hi) & (up_wick >= wick_min) & (clv <= 0.45) & (rvol >= rvol_min)
    return _apply_flt(x, np.nan_to_num(buy).astype(bool), np.nan_to_num(sell).astype(bool), str(p.get("flt", "none"))), 1.35


# ---------------------------------------------------------------------------
# 23. COMPRESSION_RVOL_IMPULSE — BB inside KC coil released by a high relative-volume displacement bar (V8)
# ---------------------------------------------------------------------------
def f_compression_rvol_impulse(x: dict[str, np.ndarray], p: dict[str, Any]) -> tuple[np.ndarray, float]:
    """Volatility compression (Bollinger band inside the Keltner channel on >= `min_sq` of the previous 10 bars)
    released by a bar closing outside the Bollinger band with relative volume >= `rvol` and a body of at least
    `body` ATR in the breakout direction. Uses bars 0..i only."""
    o, c, v = x["o"], x["c"], np.maximum(x["v"], 1e-9)
    n = len(c)
    if n < 80:
        return np.zeros(n, dtype=np.int64), 1.50
    min_sq = int(p.get("min_sq", 6))
    rvol_min = float(p.get("rvol", 1.45))
    body_min = float(p.get("body", 0.60))
    atr_f = np.maximum(np.nan_to_num(x["atr"], nan=1e-9), 1e-12)
    with np.errstate(invalid="ignore"):
        sq = np.nan_to_num((x["bb_up"] < x["kc_up"]) & (x["bb_lo"] > x["kc_lo"]), nan=0.0).astype(np.float64)
    sq_cnt = _prev(_rolling_mean(sq, 10) * 10.0, 1)
    rvol = volume_or_range_rvol(x, v / np.maximum(_rolling_mean(v, 30), 1e-9), 30)
    body = (c - o) / atr_f
    with np.errstate(invalid="ignore"):
        coiled = np.nan_to_num(sq_cnt, nan=0.0) >= min_sq
        buy = coiled & (c > x["bb_up"]) & (rvol >= rvol_min) & (body >= body_min)
        sell = coiled & (c < x["bb_lo"]) & (rvol >= rvol_min) & (body <= -body_min)
    return _apply_flt(x, np.nan_to_num(buy).astype(bool), np.nan_to_num(sell).astype(bool), str(p.get("flt", "none"))), 1.50


PREMIER_PROJECTS: dict[
    str,
    tuple[str, Callable[[dict[str, np.ndarray], dict[str, Any]], tuple[np.ndarray, float]], dict[str, list[Any]], dict[str, Any]],
] = {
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
        {"per": [10, 14], "mult": [1.2, 1.5, 1.9], "flt": ["none", "ema200"]},
        {"per": 14, "mult": 1.5, "flt": "ema200"},
    ),
    "VUMANCHU_CIPHER": (
        "VuManChu Market Cipher",
        f_vumanchu_cipher,
        {"lvl": [40.0, 44.0, 52.0], "mfi_len": [35, 45], "flt": ["none", "ema200", "ema50_200"]},
        {"lvl": 44.0, "mfi_len": 45, "flt": "ema200"},
    ),
    "NADARAYA_ENV": (
        "Nadaraya-Watson Çekirdek Zarfı",
        f_nadaraya_envelope,
        {"mult": [1.70, 1.80, 2.05], "flt": ["none", "ema200"]},
        {"mult": 1.80, "flt": "none"},
    ),
    "SMC_LIQ_SWEEP": (
        "SMC Likidite Süpürmesi",
        f_smc_liq_sweep,
        {"lb": [10, 14, 20], "flt": ["none", "ema200"]},
        {"lb": 14, "flt": "none"},
    ),
    "ZLSMA_IMPULSE": (
        "Zero-Lag LSMA İvme",
        f_zlsma_impulse,
        {"flt": ["none", "ema200"]},
        {"flt": "none"},
    ),
    "FISHER_EXTREME": (
        "Ehlers Fisher Dönüşü",
        f_fisher_extreme,
        {"flt": ["none", "ema200"]},
        {"flt": "none"},
    ),
    "KAMA_BREAKOUT": (
        "Kaufman KAMA Kırılımı",
        f_kama_breakout,
        {"flt": ["none", "ema200"]},
        {"flt": "none"},
    ),
    "MFI_PIVOT_REV": (
        "Para Akışı & Bollinger Dönüşü",
        f_mfi_pivot_reclaim,
        {"flt": ["none", "ema200"]},
        {"flt": "none"},
    ),
    "WAVE_PULLBACK": (
        "Dalga İçi Geri Çekilme (EMA)",
        f_wave_pullback,
        {"ema": [14, 20], "tol": [0.30, 0.40], "adx": [17.0, 20.0], "flt": ["none", "ema200"]},
        {"ema": 20, "tol": 0.35, "adx": 18.0, "flt": "none"},
    ),
    "GOLD_STOP_HUNT_WICK": (
        "Likidite İğnesi & Stop-Avı Dönüşü",
        f_gold_stop_hunt_wick,
        {"lb": [10, 14, 20], "wick": [0.38, 0.44], "flt": ["none", "ema200"]},
        {"lb": 12, "wick": 0.40, "flt": "none"},
    ),
    "MICRO_VWAP_PULLBACK": (
        "Mikro VWAP Dalga Geri Çekilmesi",
        f_micro_vwap_pullback,
        {"win": [20, 28, 40], "flt": ["none", "ema200"]},
        {"win": 28, "flt": "none"},
    ),
    "SESSION_MACRO_BREAKOUT": (
        "Kurumsal Seans Yapısal Kırılımı",
        f_session_macro_breakout,
        {"lb": [16, 20, 28], "macro": [96, 160, 288], "flt": ["none"]},
        {"lb": 20, "macro": 144, "flt": "none"},
    ),
    "MACRO_RSI_PULLBACK": (
        "Makro Dalga İçi İndirimli Dönüş",
        f_macro_rsi_pullback,
        {"rlen": [4, 6], "lvl": [28.0, 34.0], "macro": [96, 160, 288], "flt": ["none"]},
        {"rlen": 5, "lvl": 32.0, "macro": 160, "flt": "none"},
    ),
    "ORDERFLOW_DIVERGENCE_REV": (
        "Hacim/CVD Emilim Dönüşü",
        f_orderflow_divergence_rev,
        {"z": [1.55, 1.75], "flt": ["none", "ema200"]},
        {"z": 1.65, "flt": "none"},
    ),
    "CRYPTO_SQUEEZE_EXPANSION": (
        "Kripto Sıkışma-Patlama (BB/KC)",
        f_crypto_squeeze_expansion,
        {"min_sq": [4, 6], "rvol": [1.15, 1.22, 1.35], "flt": ["none", "ema200"]},
        {"min_sq": 4, "rvol": 1.22, "retest": 8, "flt": "none"},
    ),
    "SESSION_ORB_VWAP_IMPULSE": (
        "Seans Açılış Aralığı + VWAP İvmesi",
        f_session_orb_vwap_impulse,
        {"or_min": [30, 60], "win_min": [180, 240], "flt": ["none"]},
        {"or_min": 30, "win_min": 240, "flt": "none"},
    ),
    "NFI_DIP_ABSORPTION": (
        "NFI Dip Emilimi (Hacimli Dönüş)",
        f_nfi_dip_absorption,
        {"drop": [1.5, 1.8, 2.2], "rvol": [1.0, 1.15, 1.35], "flt": ["none", "ema200"]},
        {"drop": 1.8, "rvol": 1.15, "flt": "none"},
    ),
    "MACD_BB_INFLECTION": (
        "MACD + Bollinger Dönüş Noktası",
        f_macd_bb_inflection,
        {"win": [2, 3, 5], "flt": ["none", "ema200"]},
        {"win": 3, "flt": "none"},
    ),
    "SMT_RS_MOMENTUM": (
        "SMT Göreli Güç İvmesi",
        f_smt_rs_momentum,
        {"lb": [8, 12, 20], "flt": ["none", "ema200"]},
        {"lb": 12, "flt": "none"},
    ),
    "SFP_LIQUIDITY_RAID": (
        "Likidite Baskını (Salınım Tepe/Dip Süpürme + Emilim)",
        f_sfp_liquidity_raid,
        {"look": [12, 20, 40], "wick": [0.35, 0.45, 0.6], "rvol": [1.1, 1.2, 1.4], "flt": ["none", "ema200"]},
        {"look": 20, "wick": 0.45, "rvol": 1.20, "flt": "none"},
    ),
    "COMPRESSION_RVOL_IMPULSE": (
        "Sıkışma → Hacimli Patlama (BB/KC + RVOL)",
        f_compression_rvol_impulse,
        {"min_sq": [4, 6, 8], "rvol": [1.3, 1.45, 1.7], "body": [0.5, 0.6, 0.8], "flt": ["none", "ema200"]},
        {"min_sq": 6, "rvol": 1.45, "body": 0.60, "flt": "none"},
    ),
    # V9 timeframe-horizon engines (app/nova/horizon_engines.py)
    "HZ1_ANCHORED_LIQUIDITY_SCALP": (
        "Çapalı Likidite Skalp Motoru (VWAP±2σ / PDH-PDL / 4s Havuz Baskını + Sıkışma)",
        _hz.hz1_anchored_liquidity_scalp,
        {"band": [2.0, 2.5], "rvol_raid": [1.2, 1.35, 1.6], "rvol_coil": [1.4, 1.55]},
        {"band": 2.0, "rvol_raid": 1.35, "rvol_coil": 1.55, "sl": 1.35},
    ),
    "HZ2_SESSION_DISPLACEMENT_COIL": (
        "Seans Yer Değiştirme & Sıkışma Motoru (Değer Bölgesi Geri Çekilme / 24s Sınır Süpürme)",
        _hz.hz2_session_displacement_coil,
        {"disp": [0.35, 0.45, 0.6]},
        {"disp": 0.45, "sl": 1.45},
    ),
    "HZ3_STRUCTURAL_BOS_SWING": (
        "Yapısal Kırılım (BOS) Salınım Motoru (EMA21/55 İndirim + PDH/PDL Süpürme)",
        _hz.hz3_structural_bos_swing,
        {"look": [12, 20, 30]},
        {"look": 20, "sl": 1.6},
    ),
    "HZ4_MACRO_REGIME_POSITION": (
        "Makro Rejim Pozisyon Motoru (Donchian/Keltner Genişleme + BB-RSI Tükeniş)",
        _hz.hz4_macro_regime_position,
        {"adx": [20.0, 22.0, 25.0]},
        {"adx": 22.0, "sl": 1.8},
    ),
}

# V10 lookahead-free SMC & session formation pool (app/nova/smc_formations.py)
from app.nova.smc_formations import SMC_FORMATIONS as _SMC_FORMATIONS  # noqa: E402

PREMIER_PROJECTS.update(_SMC_FORMATIONS)


def evaluate_premier_or_lab_family(
    x: dict[str, np.ndarray],
    family: str,
    sides: tuple[int, ...] = (-1, 1),
    params: dict[str, Any] | None = None,
) -> tuple[np.ndarray, float]:
    """Unified dispatcher evaluating all 18 `PREMIER_PROJECTS` and all `engine_lab`/`engine_projects` families."""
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
