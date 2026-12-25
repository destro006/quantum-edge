# Frozen verbatim from commit 1d31f59 (Anti-Gravity V6); only import paths rewritten. DO NOT EDIT.
"""
Popular open-source signal projects, re-implemented from their published logic so they run in the app and in
the research tool (tools/project_search.py) with identical results. Each comes with a small parameter grid:
the project's default plus nearby settings, so the search can find the best setting AND check that its
neighbours work too (a lone good setting surrounded by bad ones is treated as luck).

  TradingView : UT Bot Alerts (QuantNomad), Range Filter (guikroth), SSL Channel (ErwinBeckers), QQE (Glaz),
                WaveTrend (LazyBear), Chandelier Exit (everget), Hull Suite (InSilico), HalfTrend (everget),
                Parabolic SAR, Vortex, Aroon, CCI pullback, Williams Alligator
  Freqtrade   : ElliotV5 / SMAOffset family (EWO + EMA offset dip/rip)
  Tuned grids for the six engines already live: Donchian, Turtle, Ichimoku, Keltner, Squeeze, RSI2.

All are causal (bar i uses bars 0..i). A family returns (direction per bar {-1, 0, 1}, stop distance in ATR).
`flt` = "ema200" keeps only BUYs above / SELLs below the 200-EMA; "none" is the project as published.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from app.nova.gold_v6.nfi_freqcore_v12 import _atr_adx_di, _ema, _rma, _rolling_max, _rolling_mean, _rolling_min, _rolling_std, _rsi


# ----------------------------------------------------------------------------- helpers
def _prev(x: np.ndarray, k: int = 1) -> np.ndarray:
    out = np.full(len(x), np.nan, dtype=np.float64)
    out[k:] = np.asarray(x, dtype=np.float64)[:-k]
    return out


def _flips(state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = _prev(state)
    with np.errstate(invalid="ignore"):
        return (state == 1) & (p == -1), (state == -1) & (p == 1)


def _cross_up(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return (a > b) & (_prev(a) <= _prev(b))


def _cross_dn(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return (a < b) & (_prev(a) >= _prev(b))


def _out(x: dict[str, np.ndarray], buy: np.ndarray, sell: np.ndarray, flt: str) -> np.ndarray:
    buy = np.nan_to_num(buy, nan=0).astype(bool)
    sell = np.nan_to_num(sell, nan=0).astype(bool)
    if flt == "ema200":
        buy &= x["c"] > x["ema200"]
        sell &= x["c"] < x["ema200"]
    return buy.astype(np.int64) - sell.astype(np.int64)


def _wma(a: np.ndarray, n: int) -> np.ndarray:
    n = max(1, int(n))
    out = np.full(len(a), np.nan)
    if len(a) < n:
        return out
    w = np.arange(1, n + 1, dtype=np.float64)
    out[n - 1 :] = np.convolve(a, w[::-1], mode="valid") / w.sum()
    return out


def _atr(x: dict[str, np.ndarray], n: int) -> np.ndarray:
    return _atr_adx_di(x["h"], x["lo"], x["c"], int(n))[0]


def _state_from(cond_up: np.ndarray, cond_dn: np.ndarray) -> np.ndarray:
    st = np.zeros(len(cond_up))
    cur = 0.0
    for i in range(len(st)):
        if cond_up[i]:
            cur = 1.0
        elif cond_dn[i]:
            cur = -1.0
        st[i] = cur
    return st


# ----------------------------------------------------------------------------- TradingView projects
def f_ut_bot(x, p):  # noqa: ANN001, ANN201
    c = x["c"]
    loss = p["key"] * _atr(x, p["atr"])
    ts = np.full(len(c), np.nan)
    for i in range(1, len(c)):
        if not np.isfinite(loss[i]):
            continue
        prev = ts[i - 1] if np.isfinite(ts[i - 1]) else c[i] - loss[i]
        if c[i] > prev and c[i - 1] > prev:
            ts[i] = max(prev, c[i] - loss[i])
        elif c[i] < prev and c[i - 1] < prev:
            ts[i] = min(prev, c[i] + loss[i])
        elif c[i] > prev:
            ts[i] = c[i] - loss[i]
        else:
            ts[i] = c[i] + loss[i]
    return _out(x, _cross_up(c, ts), _cross_dn(c, ts), p["flt"]), 2.0


def f_range_filter(x, p):  # noqa: ANN001, ANN201
    c = x["c"]
    per = int(p["per"])
    rng = _ema(_ema(np.nan_to_num(np.abs(c - _prev(c))), per), per * 2 - 1) * p["mult"]
    rng[: per * 2] = np.nan  # EMA warm-up
    filt = np.full(len(c), np.nan)
    for i in range(1, len(c)):
        r = rng[i]
        if not np.isfinite(r):
            filt[i] = c[i]
            continue
        f0 = filt[i - 1] if np.isfinite(filt[i - 1]) else c[i]
        filt[i] = max(f0, c[i] - r) if c[i] > f0 else min(f0, c[i] + r)
    pf = _prev(filt)
    with np.errstate(invalid="ignore"):
        up, dn = filt > pf, filt < pf
        st = _state_from((c > filt) & up, (c < filt) & dn)
    b, s = _flips(st)
    return _out(x, b, s, p["flt"]), 2.0


def f_ssl(x, p):  # noqa: ANN001, ANN201
    n = int(p["len"])
    hi, lo, c = _rolling_mean(x["h"], n), _rolling_mean(x["lo"], n), x["c"]
    with np.errstate(invalid="ignore"):
        st = _state_from(c > hi, c < lo)
    b, s = _flips(st)
    return _out(x, b, s, p["flt"]), 2.0


def f_qqe(x, p):  # noqa: ANN001, ANN201
    n, sf, qf = int(p["rsi"]), int(p["sf"]), float(p["factor"])
    rsima = _ema(np.nan_to_num(_rsi(x["c"], n), nan=50.0), sf)
    wil = n * 2 - 1
    dar = _ema(_ema(np.nan_to_num(np.abs(rsima - _prev(rsima))), wil), wil) * qf
    dar[: wil * 2] = np.nan  # EMA warm-up
    lb = np.full(len(rsima), np.nan)
    sb = np.full(len(rsima), np.nan)
    trend = np.zeros(len(rsima))
    for i in range(1, len(rsima)):
        if not (np.isfinite(rsima[i]) and np.isfinite(dar[i])):
            continue
        nl, ns = rsima[i] - dar[i], rsima[i] + dar[i]
        plb = lb[i - 1] if np.isfinite(lb[i - 1]) else nl
        psb = sb[i - 1] if np.isfinite(sb[i - 1]) else ns
        lb[i] = max(plb, nl) if (rsima[i - 1] > plb and rsima[i] > plb) else nl
        sb[i] = min(psb, ns) if (rsima[i - 1] < psb and rsima[i] < psb) else ns
        if rsima[i] > psb and rsima[i - 1] <= psb:
            trend[i] = 1
        elif rsima[i] < plb and rsima[i - 1] >= plb:
            trend[i] = -1
        else:
            trend[i] = trend[i - 1] if trend[i - 1] != 0 else 1
    b, s = _flips(trend)
    return _out(x, b, s, p["flt"]), 2.0


def f_wavetrend(x, p):  # noqa: ANN001, ANN201
    ap = (x["h"] + x["lo"] + x["c"]) / 3.0
    n1, lvl = int(p["n1"]), float(p["lvl"])
    esa = _ema(ap, n1)
    d = _ema(np.abs(ap - esa), n1)
    with np.errstate(invalid="ignore", divide="ignore"):
        ci = (ap - esa) / (0.015 * d)
    wt1 = _ema(np.nan_to_num(ci), int(p["n2"]))
    wt2 = _rolling_mean(wt1, 4)
    return _out(x, _cross_up(wt1, wt2) & (wt1 < -lvl), _cross_dn(wt1, wt2) & (wt1 > lvl), p["flt"]), 1.5


def f_chandelier(x, p):  # noqa: ANN001, ANN201
    n, m, c = int(p["len"]), float(p["mult"]), x["c"]
    atr = m * _atr(x, n)
    ls_raw = _rolling_max(c, n) - atr
    ss_raw = _rolling_min(c, n) + atr
    ls, ss = ls_raw.copy(), ss_raw.copy()
    d = np.ones(len(c))
    for i in range(1, len(c)):
        if np.isfinite(ls[i - 1]) and np.isfinite(ls[i]) and c[i - 1] > ls[i - 1]:
            ls[i] = max(ls[i], ls[i - 1])
        if np.isfinite(ss[i - 1]) and np.isfinite(ss[i]) and c[i - 1] < ss[i - 1]:
            ss[i] = min(ss[i], ss[i - 1])
        if np.isfinite(ss[i - 1]) and c[i] > ss[i - 1]:
            d[i] = 1
        elif np.isfinite(ls[i - 1]) and c[i] < ls[i - 1]:
            d[i] = -1
        else:
            d[i] = d[i - 1]
    b, s = _flips(d)
    return _out(x, b, s, p["flt"]), 2.0


def f_hull(x, p):  # noqa: ANN001, ANN201
    n, c = int(p["len"]), x["c"]
    hma = _wma(2 * _wma(c, n // 2) - _wma(c, n), int(round(np.sqrt(n))))
    with np.errstate(invalid="ignore"):
        st = _state_from(hma > _prev(hma, 2), hma < _prev(hma, 2))
    b, s = _flips(st)
    return _out(x, b, s, p["flt"]), 2.0


def f_halftrend(x, p):  # noqa: ANN001, ANN201
    amp = int(p["amp"])
    h, lo, c = x["h"], x["lo"], x["c"]
    hp, lp = _rolling_max(h, amp), _rolling_min(lo, amp)
    hma, lma = _rolling_mean(h, amp), _rolling_mean(lo, amp)
    trend = np.zeros(len(c))
    tr, nxt = 0, 0
    max_low, min_high = lo[0], h[0]
    for i in range(1, len(c)):
        if not (np.isfinite(hp[i]) and np.isfinite(lp[i])):
            trend[i] = tr
            continue
        if nxt == 1:
            max_low = max(lp[i], max_low)
            if hma[i] < max_low and c[i] < lo[i - 1]:
                tr, nxt, min_high = 1, 0, hp[i]
        else:
            min_high = min(hp[i], min_high)
            if lma[i] > min_high and c[i] > h[i - 1]:
                tr, nxt, max_low = 0, 1, lp[i]
        trend[i] = tr
    st = np.where(trend == 0, 1.0, -1.0)
    st[:amp] = 0
    b, s = _flips(st)
    return _out(x, b, s, p["flt"]), 2.0


def f_psar(x, p):  # noqa: ANN001, ANN201
    h, lo = x["h"], x["lo"]
    step, mx = float(p["step"]), float(p["max"])
    n = len(h)
    d = np.zeros(n)
    if n < 3:
        return np.zeros(n, dtype=np.int64), 2.0
    up = h[1] > h[0]
    sar = lo[0] if up else h[0]
    ep = h[1] if up else lo[1]
    af = step
    for i in range(2, n):
        sar = sar + af * (ep - sar)
        if up:
            sar = min(sar, lo[i - 1], lo[i - 2])
            if lo[i] < sar:
                up, sar, ep, af = False, ep, lo[i], step
            elif h[i] > ep:
                ep, af = h[i], min(af + step, mx)
        else:
            sar = max(sar, h[i - 1], h[i - 2])
            if h[i] > sar:
                up, sar, ep, af = True, ep, h[i], step
            elif lo[i] < ep:
                ep, af = lo[i], min(af + step, mx)
        d[i] = 1 if up else -1
    b, s = _flips(d)
    return _out(x, b, s, p["flt"]), 2.0


def f_vortex(x, p):  # noqa: ANN001, ANN201
    n = int(p["len"])
    h, lo, c = x["h"], x["lo"], x["c"]
    vmp, vmm = np.abs(h - _prev(lo)), np.abs(lo - _prev(h))
    tr = np.fmax(h - lo, np.fmax(np.abs(h - _prev(c)), np.abs(lo - _prev(c))))
    s_tr = _rolling_mean(np.nan_to_num(tr), n) * n
    with np.errstate(invalid="ignore", divide="ignore"):
        vip, vim = _rolling_mean(np.nan_to_num(vmp), n) * n / s_tr, _rolling_mean(np.nan_to_num(vmm), n) * n / s_tr
    return _out(x, _cross_up(vip, vim), _cross_dn(vip, vim), p["flt"]), 2.0


def f_aroon(x, p):  # noqa: ANN001, ANN201
    n = int(p["len"])
    h, lo = x["h"], x["lo"]
    m = len(h)
    up, dn = np.full(m, np.nan), np.full(m, np.nan)
    for i in range(n, m):
        wh, wl = h[i - n : i + 1], lo[i - n : i + 1]
        # bars since the highest high / lowest low of the last n+1 bars (newest first)
        up[i] = 100.0 * (n - int(np.argmax(wh[::-1]))) / n
        dn[i] = 100.0 * (n - int(np.argmin(wl[::-1]))) / n
    return _out(x, _cross_up(up, dn) & (up > 70), _cross_dn(up, dn) & (dn > 70), p["flt"]), 2.0


def f_cci(x, p):  # noqa: ANN001, ANN201
    n, lvl = int(p["len"]), float(p["lvl"])
    tp = (x["h"] + x["lo"] + x["c"]) / 3.0
    ma = _rolling_mean(tp, n)
    md = np.full(len(tp), np.nan)
    for i in range(n - 1, len(tp)):
        md[i] = np.mean(np.abs(tp[i - n + 1 : i + 1] - ma[i]))
    with np.errstate(invalid="ignore", divide="ignore"):
        cci = (tp - ma) / (0.015 * md)
    return _out(x, _cross_up(cci, np.full(len(cci), -lvl)), _cross_dn(cci, np.full(len(cci), lvl)), "ema200"), 1.5


def f_alligator(x, p):  # noqa: ANN001, ANN201
    med = (x["h"] + x["lo"]) / 2.0
    s = float(p["scale"])
    jaw = _prev(_rma(med, int(13 * s)), int(8 * s))
    teeth = _prev(_rma(med, int(8 * s)), int(5 * s))
    lips = _prev(_rma(med, int(5 * s)), int(3 * s))
    with np.errstate(invalid="ignore"):
        st = _state_from((lips > teeth) & (teeth > jaw), (lips < teeth) & (teeth < jaw))
    b, sl = _flips(st)
    return _out(x, b, sl, p["flt"]), 2.0


# ----------------------------------------------------------------------------- Freqtrade projects
def f_elliot(x, p):  # noqa: ANN001, ANN201
    """ElliotV5 / SMAOffset family: buy a dip below the base EMA by an offset when the Elliott Wave Oscillator
    (EMA5 - EMA35) agrees; mirrored for shorts."""
    c = x["c"]
    with np.errstate(invalid="ignore", divide="ignore"):
        ewo = (_ema(c, 5) - _ema(c, 35)) / c * 100.0
    base = _ema(c, int(p["base"]))
    off, eh = float(p["offset"]), float(p["ewo"])
    rsi = x["rsi14"]
    with np.errstate(invalid="ignore"):
        buy = (c < base * off) & (((ewo > eh) & (rsi < 50)) | (ewo < -eh * 4))
        sell = (c > base * (2 - off)) & (((ewo < -eh) & (rsi > 50)) | (ewo > eh * 4))
    return _out(x, buy & ~np.nan_to_num(_prev(buy.astype(float)), nan=0).astype(bool),
                sell & ~np.nan_to_num(_prev(sell.astype(float)), nan=0).astype(bool), "none"), 1.5


# ----------------------------------------------------------------------------- other model families (round 4)
def f_tsmom(x, p):  # noqa: ANN001, ANN201
    """Time-series momentum (Moskowitz-Ooi-Pedersen): the sign of the return over the last `len` bars; a signal
    when that sign flips."""
    c = x["c"]
    n = int(p["len"])
    ret = c / _prev(c, n) - 1.0
    with np.errstate(invalid="ignore"):
        st = _state_from(ret > 0, ret < 0)
    st[: n + 1] = 0
    b, s = _flips(st)
    return _out(x, b, s, p["flt"]), 2.0


def f_vol_breakout(x, p):  # noqa: ANN001, ANN201
    """Larry Williams volatility breakout: the close clears this bar's open by k x the previous bar's range."""
    o, h, lo, c = x["o"], x["h"], x["lo"], x["c"]
    rng = _prev(h - lo)
    k = float(p["k"])
    with np.errstate(invalid="ignore"):
        up = c > o + k * rng
        dn = c < o - k * rng
    return _out(x, up & ~np.nan_to_num(_prev(up.astype(float)), nan=0).astype(bool),
                dn & ~np.nan_to_num(_prev(dn.astype(float)), nan=0).astype(bool), p["flt"]), 2.0


def f_zscore(x, p):  # noqa: ANN001, ANN201
    """Z-score mean reversion: the close's distance from its n-bar mean in standard deviations crosses back
    inside -k / +k."""
    c, n, k = x["c"], int(p["n"]), float(p["k"])
    with np.errstate(invalid="ignore", divide="ignore"):
        z = (c - _rolling_mean(c, n)) / _rolling_std(c, n)
    return _out(x, _cross_up(z, np.full(len(c), -k)), _cross_dn(z, np.full(len(c), k)), p["flt"]), 1.5


# ----------------------------------------------------------------------------- tuned grids of the live engines
def f_donchian_n(x, p):  # noqa: ANN001, ANN201
    n, c = int(p["n"]), x["c"]
    hi, lo = _prev(_rolling_max(x["h"], n)), _prev(_rolling_min(x["lo"], n))
    return _out(x, _cross_up(c, hi), _cross_dn(c, lo), "ema200"), 2.0


def f_ichimoku_p(x, p):  # noqa: ANN001, ANN201
    t, k, s = int(p["t"]), int(p["k"]), int(p["s"])
    h, lo, c = x["h"], x["lo"], x["c"]
    mid = lambda m: (_rolling_max(h, m) + _rolling_min(lo, m)) / 2.0  # noqa: E731
    ten, kij = mid(t), mid(k)
    sa, sb = _prev((ten + kij) / 2.0, k), _prev(mid(s), k)
    top, bot = np.fmax(sa, sb), np.fmin(sa, sb)
    with np.errstate(invalid="ignore"):
        return _out(x, _cross_up(ten, kij) & (c > top), _cross_dn(ten, kij) & (c < bot), "none"), 2.0


def f_keltner_p(x, p):  # noqa: ANN001, ANN201
    c, m = x["c"], float(p["mult"])
    up = x["ema20"] + m * x["atr10"]
    dn = x["ema20"] - m * x["atr10"]
    trend = x["adx"] > float(p["adx"])
    return _out(x, _cross_up(c, up) & trend, _cross_dn(c, dn) & trend, "ema200"), 2.0


def f_squeeze_p(x, p):  # noqa: ANN001, ANN201
    c = x["c"]
    m20, s20 = _rolling_mean(c, 20), _rolling_std(c, 20)
    bb_up, bb_lo = m20 + float(p["bb"]) * s20, m20 - float(p["bb"]) * s20
    kc_up, kc_lo = x["ema20"] + float(p["kc"]) * x["atr10"], x["ema20"] - float(p["kc"]) * x["atr10"]
    with np.errstate(invalid="ignore"):
        sq = ((bb_up < kc_up) & (bb_lo > kc_lo)).astype(np.float64)
    rel = (_prev(sq) == 1) & (sq == 0)
    return _out(x, rel & (c > m20) & (c > x["ema50"]), rel & (c < m20) & (c < x["ema50"]), "none"), 2.0


def f_rsi2_p(x, p):  # noqa: ANN001, ANN201
    c, r2, lv = x["c"], x["rsi2"], float(p["lvl"])
    up = (c > x["ema200"]) & (x["ema50"] > x["ema200"])
    dn = (c < x["ema200"]) & (x["ema50"] < x["ema200"])
    return _out(x, up & _cross_up(r2, np.full(len(c), lv)), dn & _cross_dn(r2, np.full(len(c), 100 - lv)), "none"), 1.5


def f_st_live(x, p):  # noqa: ANN001, ANN201
    """The live Supertrend 4h engine (app/quant/supertrend_4h.py) as a family, so blends treat it like the others."""
    from app.nova.gold_v6 import supertrend_4h as st4h

    st = st4h.supertrend_direction(x["h"], x["lo"], x["c"], x["atr10"], float(p["mult"])).astype(np.float64)
    b, s = _flips(st)
    return _out(x, b, s, "ema200"), st4h.SL_ATR


FLT = ["none", "ema200"]
Fn = Callable[[dict[str, np.ndarray], dict[str, Any]], tuple[np.ndarray, float]]
# id: (Turkish name, function, grid {param: [values in order]}, published default)
PROJECTS: dict[str, tuple[str, Fn, dict[str, list[Any]], dict[str, Any]]] = {
    "UTBOT": ("UT Bot Alerts", f_ut_bot, {"key": [1.0, 2.0, 3.0], "atr": [10, 14], "flt": FLT}, {"key": 1.0, "atr": 10, "flt": "none"}),
    "RANGEF": ("Range Filter", f_range_filter, {"per": [50, 100, 150], "mult": [2.0, 3.0, 4.0], "flt": FLT}, {"per": 100, "mult": 3.0, "flt": "none"}),
    "SSL": ("SSL Channel", f_ssl, {"len": [10, 20, 30, 50], "flt": FLT}, {"len": 10, "flt": "none"}),
    "QQE": ("QQE", f_qqe, {"rsi": [6, 14], "sf": [5], "factor": [3.0, 4.238, 5.5], "flt": FLT}, {"rsi": 14, "sf": 5, "factor": 4.238, "flt": "none"}),
    "WAVETREND": ("WaveTrend", f_wavetrend, {"n1": [9, 10, 12], "n2": [21], "lvl": [45, 53, 60], "flt": FLT}, {"n1": 10, "n2": 21, "lvl": 53, "flt": "none"}),
    "CHANDELIER": ("Chandelier Exit", f_chandelier, {"len": [14, 22, 30], "mult": [2.0, 3.0, 4.0], "flt": FLT}, {"len": 22, "mult": 3.0, "flt": "none"}),
    "HULL": ("Hull Suite", f_hull, {"len": [34, 55, 80, 120], "flt": FLT}, {"len": 55, "flt": "none"}),
    "HALFTREND": ("HalfTrend", f_halftrend, {"amp": [2, 3, 5, 8], "flt": FLT}, {"amp": 2, "flt": "none"}),
    "PSAR": ("Parabolic SAR", f_psar, {"step": [0.01, 0.02, 0.03], "max": [0.2], "flt": FLT}, {"step": 0.02, "max": 0.2, "flt": "none"}),
    "VORTEX": ("Vortex", f_vortex, {"len": [14, 21, 28], "flt": FLT}, {"len": 14, "flt": "none"}),
    "AROON": ("Aroon", f_aroon, {"len": [14, 25, 50], "flt": FLT}, {"len": 25, "flt": "none"}),
    "CCI": ("CCI geri dönüş", f_cci, {"len": [14, 20, 30], "lvl": [100, 150, 200]}, {"len": 20, "lvl": 100}),
    "ALLIGATOR": ("Williams Alligator", f_alligator, {"scale": [1.0, 1.5, 2.0], "flt": FLT}, {"scale": 1.0, "flt": "none"}),
    "ELLIOT": ("ElliotV5 (Freqtrade)", f_elliot, {"base": [14, 20, 30], "offset": [0.96, 0.975, 0.985], "ewo": [1.0, 2.0, 4.0]}, {"base": 20, "offset": 0.975, "ewo": 2.0}),
    "TSMOM": ("Zaman serisi momentumu", f_tsmom, {"len": [20, 50, 100, 200], "flt": FLT}, {"len": 50, "flt": "none"}),
    "VOLBREAK": ("Volatilite kırılımı (L. Williams)", f_vol_breakout, {"k": [0.5, 0.7, 1.0, 1.3], "flt": FLT}, {"k": 0.7, "flt": "none"}),
    "ZSCORE": ("Z-skoru ortalamaya dönüş", f_zscore, {"n": [20, 50, 100], "k": [2.0, 2.5, 3.0], "flt": FLT}, {"n": 20, "k": 2.0, "flt": "none"}),
    "DONCHIAN_N": ("Donchian kırılım (ayarlı)", f_donchian_n, {"n": [20, 30, 40, 55, 80]}, {"n": 20}),
    "ICHIMOKU_P": ("Ichimoku (ayarlı)", f_ichimoku_p, {"t": [9, 10, 20], "k": [26, 30, 60], "s": [52, 60, 120]}, {"t": 9, "k": 26, "s": 52}),
    "KELTNER_P": ("Keltner (ayarlı)", f_keltner_p, {"mult": [1.5, 2.0, 2.5, 3.0], "adx": [15, 20, 25]}, {"mult": 2.0, "adx": 20}),
    "SQUEEZE_P": ("Sıkışma (ayarlı)", f_squeeze_p, {"bb": [2.0], "kc": [1.0, 1.25, 1.5, 2.0]}, {"bb": 2.0, "kc": 1.5}),
    "RSI2_P": ("RSI2 (ayarlı)", f_rsi2_p, {"lvl": [5, 10, 15, 20, 25]}, {"lvl": 15}),
}
# Not searched (already chosen by tools/supertrend_calibration.py); used by blends
EXTRA: dict[str, tuple[str, Fn, dict[str, list[Any]], dict[str, Any]]] = {
    "ST_LIVE": ("Supertrend 4s", f_st_live, {"mult": [2.5]}, {"mult": 2.5}),
}
