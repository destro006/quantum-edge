"""
NOVA V10 — lookahead-free Smart-Money-Concepts & session formation pool (`backend/app/nova/smc_formations.py`).

Every formation is a pure function `f(x, p) -> (signal[n] in {-1, 0, +1}, sl_atr)` over the closed-bar indicator frame
`x` (bars 0..i decide signal[i]; the trade fills at bar i+1's open in the simulator).

Swing points are fractals with `k` bars on each side and are only usable AFTER confirmation: a pivot at bar j becomes
visible at bar j + k (when the k right-hand bars have closed). Previous-day / session levels come from completed
days / sessions only. A unit test mutates bars > t and checks that signal[0..t] never changes.

Formations (ideas from public SMC / session-breakout research, re-implemented here from scratch):
  LIQUIDITY_SWEEP_RECLAIM   wick through a confirmed swing / PDH-PDL / previous-session extreme, close back inside with
                            a rejection close-location value (CLV)
  BOS_RETEST                full-body close through the last confirmed swing, entry on the first pullback that holds
                            the broken level (mitigation) within `win` bars
  CHOCH_FVG_MITIGATION      change of character (break against the prior structure) followed by a 3-candle fair value
                            gap in the new direction; entry when price rebalances into the gap and holds it
  OB_MITIGATION             last opposite candle before a high-volume displacement that broke structure; entry on the
                            return into that order block, longs only in discount / shorts only in premium
  NY_13UTC_ORB_BREAKOUT     13:00 UTC opening range, first close beyond it inside the window (one per side per day)
  LONDON_07UTC_ORB_BREAKOUT 07:00 UTC opening range, same mechanics, parameterised separately
  SR_SWING_BOUNCE           rejection at a confirmed pivot support / resistance within an ATR touch tolerance
  SQUEEZE_RVOL_IMPULSE      Bollinger-inside-Keltner compression released by a relative-volume expansion close
  VWAP_BAND_REVERSION       session VWAP +-k sigma exhaustion: pierce of the band, close back inside with rejection
"""

from __future__ import annotations

from typing import Any

import numpy as np

from app.nova import horizon_engines as _hz


def _z(n: int) -> np.ndarray:
    return np.zeros(n, dtype=np.int64)


def _atr(x: dict[str, np.ndarray]) -> np.ndarray:
    return np.maximum(np.nan_to_num(x["atr"], nan=1e-9), 1e-12)


def _ffill(vals: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Forward-fill vals where mask is True (NaN before the first True)."""
    n = len(vals)
    idx = np.where(mask, np.arange(n), -1)
    idx = np.maximum.accumulate(idx)
    out = np.full(n, np.nan)
    ok = idx >= 0
    out[ok] = vals[idx[ok]]
    return out


def confirmed_swings(h: np.ndarray, lo: np.ndarray, k: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Last CONFIRMED fractal swing high / low known at each bar, plus their pivot indices.
    A pivot at j needs h[j] > h[j-k..j-1] and h[j] >= h[j+1..j+k]; it is published at bar j + k.
    """
    n = len(h)
    ph = np.zeros(n, dtype=bool)
    pl = np.zeros(n, dtype=bool)
    if n > 2 * k:
        core = slice(k, n - k)
        hi_ok = np.ones(n - 2 * k, dtype=bool)
        lo_ok = np.ones(n - 2 * k, dtype=bool)
        for s in range(1, k + 1):
            hi_ok &= (h[k : n - k] > h[k - s : n - k - s]) & (h[k : n - k] >= h[k + s : n - k + s])
            lo_ok &= (lo[k : n - k] < lo[k - s : n - k - s]) & (lo[k : n - k] <= lo[k + s : n - k + s])
        ph[core] = hi_ok
        pl[core] = lo_ok
    pub_h = np.zeros(n, dtype=bool)
    pub_l = np.zeros(n, dtype=bool)
    pub_h[k:] = ph[: n - k]
    pub_l[k:] = pl[: n - k]
    src_h = np.full(n, np.nan)
    src_l = np.full(n, np.nan)
    src_h[k:] = h[: n - k]
    src_l[k:] = lo[: n - k]
    piv_idx = np.arange(n, dtype=float) - k
    sh = _ffill(src_h, pub_h)
    sl = _ffill(src_l, pub_l)
    sh_i = _ffill(piv_idx, pub_h)
    sl_i = _ffill(piv_idx, pub_l)
    return sh, sl, sh_i, sl_i


def _clv(x: dict[str, np.ndarray]) -> np.ndarray:
    return (x["c"] - x["lo"]) / np.maximum(x["h"] - x["lo"], 1e-12)


def _session_prev_extremes(t: np.ndarray, h: np.ndarray, lo: np.ndarray, start_h: int, end_h: int) -> tuple[np.ndarray, np.ndarray]:
    """High / low of the most recent COMPLETED [start_h, end_h) UTC session, known from the first bar after it."""
    n = len(t)
    hour = (t // 3600) % 24
    day = t // 86400
    in_s = (hour >= start_h) & (hour < end_h)
    out_h = np.full(n, np.nan)
    out_l = np.full(n, np.nan)
    cur_day, cur_h, cur_l = -1, -np.inf, np.inf
    last_h, last_l = np.nan, np.nan
    for i in range(n):
        if in_s[i]:
            if day[i] != cur_day:
                cur_day, cur_h, cur_l = int(day[i]), -np.inf, np.inf
            cur_h = max(cur_h, float(h[i]))
            cur_l = min(cur_l, float(lo[i]))
        elif cur_day >= 0 and np.isfinite(cur_h):
            last_h, last_l = cur_h, cur_l
            cur_day, cur_h, cur_l = -1, -np.inf, np.inf
        out_h[i], out_l[i] = last_h, last_l
    return out_h, out_l


def f_liquidity_sweep_reclaim(x: dict[str, np.ndarray], p: dict[str, Any]) -> tuple[np.ndarray, float]:
    c, h, lo, t = x["c"], x["h"], x["lo"], x["t"].astype(np.int64)
    n = len(c)
    if n < 120:
        return _z(n), 1.5
    k = int(p.get("k", 2))
    sh, sl, _, _ = confirmed_swings(h, lo, k)
    ctx = _hz.structural_context(x)
    ah, al = _session_prev_extremes(t, h, lo, 0, 7)  # Asia session
    clv = _clv(x)
    atr = _atr(x)
    rej = float(p.get("clv", 0.6))
    min_wick = float(p.get("wick_atr", 0.15))
    lows = np.vstack([sl, ctx["pdl"], al])
    highs = np.vstack([sh, ctx["pdh"], ah])
    with np.errstate(invalid="ignore"):
        buy_lv = (lo[None, :] < lows - min_wick * atr[None, :]) & (c[None, :] > lows)
        sell_lv = (h[None, :] > highs + min_wick * atr[None, :]) & (c[None, :] < highs)
        buy = np.any(np.nan_to_num(buy_lv).astype(bool), axis=0) & (clv >= rej)
        sell = np.any(np.nan_to_num(sell_lv).astype(bool), axis=0) & (clv <= 1.0 - rej)
    if float(p.get("rvol", 0.0)) > 0:
        buy &= ctx["rvol"] >= float(p["rvol"])
        sell &= ctx["rvol"] >= float(p["rvol"])
    return _hz._sig(buy, sell), float(p.get("sl", 1.5))


def f_bos_retest(x: dict[str, np.ndarray], p: dict[str, Any]) -> tuple[np.ndarray, float]:
    o, c, h, lo = x["o"], x["c"], x["h"], x["lo"]
    n = len(c)
    if n < 120:
        return _z(n), 1.6
    k = int(p.get("k", 2))
    win = int(p.get("win", 12))
    tol = float(p.get("tol", 0.25))
    sh, sl, _, _ = confirmed_swings(h, lo, k)
    atr = _atr(x)
    out = _z(n)
    bull_lvl, bull_at, bear_lvl, bear_at = np.nan, -1, np.nan, -1
    for i in range(1, n):
        # break of structure: full body CLOSE through the last confirmed swing (decided at bar i's close);
        # each confirmed swing level can arm one retest only
        if np.isfinite(sh[i - 1]) and c[i] > sh[i - 1] and o[i] < sh[i - 1] + 2 * atr[i] and c[i] > o[i] and sh[i - 1] != bull_lvl:
            bull_lvl, bull_at = float(sh[i - 1]), i
            continue
        if np.isfinite(sl[i - 1]) and c[i] < sl[i - 1] and o[i] > sl[i - 1] - 2 * atr[i] and c[i] < o[i] and sl[i - 1] != bear_lvl:
            bear_lvl, bear_at = float(sl[i - 1]), i
            continue
        if bull_at >= 0 and i - bull_at <= win:
            if lo[i] <= bull_lvl + tol * atr[i] and c[i] > bull_lvl and c[i] >= o[i]:
                out[i] = 1
                bull_at = -1
        elif bull_at >= 0:
            bull_at = -1
        if bear_at >= 0 and i - bear_at <= win:
            if h[i] >= bear_lvl - tol * atr[i] and c[i] < bear_lvl and c[i] <= o[i]:
                out[i] = -1 if out[i] == 0 else 0
                bear_at = -1
        elif bear_at >= 0:
            bear_at = -1
    return out, float(p.get("sl", 1.6))


def f_choch_fvg_mitigation(x: dict[str, np.ndarray], p: dict[str, Any]) -> tuple[np.ndarray, float]:
    o, c, h, lo = x["o"], x["c"], x["h"], x["lo"]
    n = len(c)
    if n < 120:
        return _z(n), 1.5
    k = int(p.get("k", 2))
    win = int(p.get("win", 20))
    sh, sl, _, _ = confirmed_swings(h, lo, k)
    atr = _atr(x)
    min_gap = float(p.get("gap_atr", 0.15))
    out = _z(n)
    trend = 0  # +1 after a bullish break, -1 after a bearish break
    choch_dir, choch_at = 0, -1
    fvg_top, fvg_bot = np.nan, np.nan
    for i in range(2, n):
        broke_up = np.isfinite(sh[i - 1]) and c[i] > sh[i - 1]
        broke_dn = np.isfinite(sl[i - 1]) and c[i] < sl[i - 1]
        if broke_up:
            if trend == -1:
                choch_dir, choch_at, fvg_top, fvg_bot = 1, i, np.nan, np.nan
            trend = 1
        elif broke_dn:
            if trend == 1:
                choch_dir, choch_at, fvg_top, fvg_bot = -1, i, np.nan, np.nan
            trend = -1
        if choch_dir != 0 and i - choch_at > win:
            choch_dir = 0
        if choch_dir == 1:
            if lo[i] > h[i - 2] + min_gap * atr[i] and i - choch_at <= 3:  # FVG created by the CHoCH impulse
                fvg_top, fvg_bot = float(lo[i]), float(h[i - 2])
            elif np.isfinite(fvg_top) and lo[i] <= fvg_top and c[i] > fvg_bot and c[i] >= o[i] and i > choch_at:
                out[i] = 1
                choch_dir = 0
        elif choch_dir == -1:
            if h[i] < lo[i - 2] - min_gap * atr[i] and i - choch_at <= 3:
                fvg_bot, fvg_top = float(h[i]), float(lo[i - 2])
            elif np.isfinite(fvg_bot) and h[i] >= fvg_bot and c[i] < fvg_top and c[i] <= o[i] and i > choch_at:
                out[i] = -1
                choch_dir = 0
    return out, float(p.get("sl", 1.5))


def f_ob_mitigation(x: dict[str, np.ndarray], p: dict[str, Any]) -> tuple[np.ndarray, float]:
    o, c, h, lo = x["o"], x["c"], x["h"], x["lo"]
    n = len(c)
    if n < 120:
        return _z(n), 1.5
    k = int(p.get("k", 2))
    win = int(p.get("win", 30))
    disp = float(p.get("disp", 1.1))
    rv_min = float(p.get("rvol", 1.2))
    sh, sl, _, _ = confirmed_swings(h, lo, k)
    ctx = _hz.structural_context(x)
    rvol = ctx["rvol"]
    atr = _atr(x)
    out = _z(n)
    bull = None  # (top, bottom, created_at)
    bear = None
    for i in range(2, n):
        body = c[i] - o[i]
        if np.isfinite(sh[i - 1]) and body >= disp * atr[i] and c[i] > sh[i - 1] and rvol[i] >= rv_min:
            j = i - 1
            while j > max(0, i - 6) and c[j] >= o[j]:
                j -= 1
            if c[j] < o[j]:
                bull = (float(h[j]), float(lo[j]), i)
        if np.isfinite(sl[i - 1]) and -body >= disp * atr[i] and c[i] < sl[i - 1] and rvol[i] >= rv_min:
            j = i - 1
            while j > max(0, i - 6) and c[j] <= o[j]:
                j -= 1
            if c[j] > o[j]:
                bear = (float(h[j]), float(lo[j]), i)
        eq = (sh[i] + sl[i]) / 2.0 if (np.isfinite(sh[i]) and np.isfinite(sl[i])) else np.nan
        if bull is not None:
            top, bot, at = bull
            if i - at > win or c[i] < bot:
                bull = None
            elif i > at and lo[i] <= top and c[i] > bot and c[i] >= o[i] and (not np.isfinite(eq) or c[i] <= eq + 0.25 * atr[i]):
                out[i] = 1
                bull = None
        if bear is not None:
            top, bot, at = bear
            if i - at > win or c[i] > top:
                bear = None
            elif i > at and h[i] >= bot and c[i] < top and c[i] <= o[i] and (not np.isfinite(eq) or c[i] >= eq - 0.25 * atr[i]):
                out[i] = -1 if out[i] == 0 else 0
                bear = None
    return out, float(p.get("sl", 1.5))


def _orb(x: dict[str, np.ndarray], p: dict[str, Any], start_h: int) -> tuple[np.ndarray, float]:
    c, h, lo, t = x["c"], x["h"], x["lo"], x["t"].astype(np.int64)
    n = len(c)
    sl_atr = float(p.get("sl", 1.4))
    if n < 60:
        return _z(n), sl_atr
    tf_sec = int(np.median(np.diff(t[-50:]))) if n > 50 else 300
    or_sec = int(p.get("or_min", 30)) * 60
    win_sec = int(p.get("win_min", 240)) * 60
    buf = float(p.get("buf_atr", 0.05))
    if tf_sec > or_sec:
        return _z(n), sl_atr  # the opening range is shorter than one bar: not measurable on this timeframe
    atr = _atr(x)
    out = _z(n)
    day = t // 86400
    sod = t - day * 86400
    s0 = start_h * 3600
    cur_day, r_hi, r_lo, done_b, done_s = -1, -np.inf, np.inf, False, False
    for i in range(n):
        if day[i] != cur_day:
            cur_day, r_hi, r_lo, done_b, done_s = int(day[i]), -np.inf, np.inf, False, False
        bar_end = sod[i] + tf_sec
        if sod[i] >= s0 and bar_end <= s0 + or_sec:
            r_hi, r_lo = max(r_hi, float(h[i])), min(r_lo, float(lo[i]))
            continue
        if not np.isfinite(r_hi) or sod[i] < s0 + or_sec or sod[i] >= s0 + or_sec + win_sec:
            continue
        if not done_b and c[i] > r_hi + buf * atr[i]:
            out[i], done_b = 1, True
        elif not done_s and c[i] < r_lo - buf * atr[i]:
            out[i], done_s = -1, True
    return out, sl_atr


def f_ny_13utc_orb(x: dict[str, np.ndarray], p: dict[str, Any]) -> tuple[np.ndarray, float]:
    return _orb(x, p, int(p.get("hour", 13)))


def f_london_07utc_orb(x: dict[str, np.ndarray], p: dict[str, Any]) -> tuple[np.ndarray, float]:
    return _orb(x, p, int(p.get("hour", 7)))


def f_sr_swing_bounce(x: dict[str, np.ndarray], p: dict[str, Any]) -> tuple[np.ndarray, float]:
    o, c, h, lo = x["o"], x["c"], x["h"], x["lo"]
    n = len(c)
    if n < 120:
        return _z(n), 1.4
    k = int(p.get("k", 3))
    tol = float(p.get("tol", 0.3))
    sh, sl, _, _ = confirmed_swings(h, lo, k)
    atr = _atr(x)
    clv = _clv(x)
    with np.errstate(invalid="ignore"):
        buy = (np.abs(lo - sl) <= tol * atr) & (c > sl) & (c > o) & (clv >= 0.6) & (lo > sl - tol * atr)
        sell = (np.abs(h - sh) <= tol * atr) & (c < sh) & (c < o) & (clv <= 0.4) & (h < sh + tol * atr)
    return _hz._sig(np.nan_to_num(buy).astype(bool), np.nan_to_num(sell).astype(bool)), float(p.get("sl", 1.4))


def f_squeeze_rvol_impulse(x: dict[str, np.ndarray], p: dict[str, Any]) -> tuple[np.ndarray, float]:
    o, c = x["o"], x["c"]
    n = len(c)
    if n < 120:
        return _z(n), 1.5
    ctx = _hz.structural_context(x)
    atr = _atr(x)
    min_sq = float(p.get("min_sq", 5))
    rv = float(p.get("rvol", 1.3))
    body = (c - o) / atr
    bmin = float(p.get("body", 0.5))
    with np.errstate(invalid="ignore"):
        coil = ctx["sq_cnt"] >= min_sq
        buy = coil & (c > x["bb_up"]) & (body >= bmin) & (ctx["rvol"] >= rv)
        sell = coil & (c < x["bb_lo"]) & (body <= -bmin) & (ctx["rvol"] >= rv)
    return _hz._sig(buy, sell), float(p.get("sl", 1.5))


def f_vwap_band_reversion(x: dict[str, np.ndarray], p: dict[str, Any]) -> tuple[np.ndarray, float]:
    c, h, lo, t = x["c"], x["h"], x["lo"], x["t"].astype(np.int64)
    n = len(c)
    if n < 120:
        return _z(n), 1.3
    ctx = _hz.structural_context(x)
    band = float(p.get("band", 2.0))
    v_lo = ctx["vwap"] - band * ctx["vsd"]
    v_hi = ctx["vwap"] + band * ctx["vsd"]
    clv = _clv(x)
    tf_sec = int(ctx["tf_sec"][0])
    bars_into_day = ((t % 86400) // max(tf_sec, 1)).astype(np.int64)
    ready = (ctx["vsd"] > 0) & (bars_into_day >= int(p.get("min_bars", 6)))
    with np.errstate(invalid="ignore"):
        buy = ready & (lo < v_lo) & (c > v_lo) & (clv >= 0.55)
        sell = ready & (h > v_hi) & (c < v_hi) & (clv <= 0.45)
    return _hz._sig(buy, sell), float(p.get("sl", 1.3))


SMC_FORMATIONS: dict[str, tuple[str, Any, dict[str, list[Any]], dict[str, Any]]] = {
    "LIQUIDITY_SWEEP_RECLAIM": (
        "Likidite Süpürme & Geri Alım (Onaylı Salınım / PDH-PDL / Asya Seansı)",
        f_liquidity_sweep_reclaim,
        {"clv": [0.55, 0.62], "wick_atr": [0.1, 0.2], "rvol": [0.0, 1.2]},
        {"k": 2, "clv": 0.6, "wick_atr": 0.15, "rvol": 0.0, "sl": 1.5},
    ),
    "BOS_RETEST": (
        "Yapı Kırılımı (BOS) & Yeniden Test",
        f_bos_retest,
        {"win": [8, 12, 20], "tol": [0.2, 0.35]},
        {"k": 2, "win": 12, "tol": 0.25, "sl": 1.6},
    ),
    "CHOCH_FVG_MITIGATION": (
        "Karakter Değişimi (CHoCH) + Adil Değer Boşluğu Dengelenmesi",
        f_choch_fvg_mitigation,
        {"win": [12, 20, 30], "gap_atr": [0.1, 0.2]},
        {"k": 2, "win": 20, "gap_atr": 0.15, "sl": 1.5},
    ),
    "OB_MITIGATION": (
        "Emir Bloğu (Order Block) Dönüş Testi",
        f_ob_mitigation,
        {"disp": [1.0, 1.3], "rvol": [1.1, 1.3], "win": [20, 40]},
        {"k": 2, "win": 30, "disp": 1.1, "rvol": 1.2, "sl": 1.5},
    ),
    "NY_13UTC_ORB_BREAKOUT": (
        "New York 13:00 UTC Açılış Aralığı Kırılımı",
        f_ny_13utc_orb,
        {"or_min": [30, 60], "win_min": [180, 240]},
        {"hour": 13, "or_min": 30, "win_min": 240, "buf_atr": 0.05, "sl": 1.4},
    ),
    "LONDON_07UTC_ORB_BREAKOUT": (
        "Londra 07:00 UTC Açılış Aralığı Kırılımı",
        f_london_07utc_orb,
        {"or_min": [30, 60], "win_min": [180, 240]},
        {"hour": 7, "or_min": 30, "win_min": 240, "buf_atr": 0.05, "sl": 1.4},
    ),
    "SR_SWING_BOUNCE": (
        "Onaylı Pivot Destek/Direnç Tepkisi",
        f_sr_swing_bounce,
        {"tol": [0.2, 0.35], "k": [2, 3]},
        {"k": 3, "tol": 0.3, "sl": 1.4},
    ),
    "SQUEEZE_RVOL_IMPULSE": (
        "Bollinger/Keltner Sıkışma + Hacim Genişlemesi İtkisi",
        f_squeeze_rvol_impulse,
        {"min_sq": [4, 6], "rvol": [1.2, 1.3, 1.5]},
        {"min_sq": 5, "rvol": 1.3, "body": 0.5, "sl": 1.5},
    ),
    "VWAP_BAND_REVERSION": (
        "Seans VWAP ±2σ Tükeniş Dönüşü",
        f_vwap_band_reversion,
        {"band": [2.0, 2.5]},
        {"band": 2.0, "min_bars": 6, "sl": 1.3},
    ),
}

REVERSAL_FORMATIONS = frozenset({"LIQUIDITY_SWEEP_RECLAIM", "SR_SWING_BOUNCE", "VWAP_BAND_REVERSION"})
