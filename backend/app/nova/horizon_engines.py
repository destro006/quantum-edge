"""
NOVA_UNIFIED_HORIZON_BRAIN_V9 — four timeframe-horizon strategy engines.

Each engine is a different trading logic (not a re-parameterisation of one loop), built on one causal structural
context (bars 0..i only, parent-timeframe values only from COMPLETED parent bars):

  HZ1  1m / 5m    AnchoredLiquidityScalpEngine     — anchored levels only (session VWAP +-2 sigma, previous-day
                                                    high/low, 2h/4h swing pools): stop-hunt wick raid closed back
                                                    inside with volume, or a BB-inside-KC coil released with volume in
                                                    the direction of the 1h/4h macro wave. Never local MA crossovers.
  HZ2  10m / 15m  SessionDisplacementAndCoilEngine — trend state (|macro_impulse| >= 1): value-zone pullback (VWAP /
                                                    EMA21-50) reclaimed by a displacement close WITH the higher-timeframe
                                                    trend; balanced state: 24h-range boundary sweeps and squeeze
                                                    breakouts, dead mid-range (0.38-0.62) blocked.
  HZ3  30m / 1h   StructuralBosSwingEngine         — trend: break of structure after a discount pullback into
                                                    EMA21/55, with the 4h/1d trend; balanced: previous-day high/low
                                                    swing-failure sweeps with a wick-proof stop.
  HZ4  4h / 1d    MacroRegimePositionEngine        — ADX >= 22 and rising: Donchian-20 / Keltner expansion and EMA21
                                                    pullbacks with the trend; macro range: Bollinger-RSI exhaustion
                                                    reclaims.

`macro_impulse` in {-2..+2} summarises the completed parent-timeframe structure (EMA21/55 stack and slope, ADX,
higher-highs / higher-lows, no opposite change of character). The engine-level gate blocks counter-trend entries
against a strong (+-2) parent trend — the fix for shorting into gold bull rallies.
"""

from __future__ import annotations

from collections import OrderedDict
import math
from typing import Any

import numpy as np
import pandas as pd

from app.nova.volume_proxy import has_real_volume, range_rvol

HORIZON_OF_TF: dict[str, str] = {
    "1m": "HZ1", "5m": "HZ1", "10m": "HZ2", "15m": "HZ2", "30m": "HZ3", "1h": "HZ3", "4h": "HZ4", "1d": "HZ4",
}
HORIZON_FAMILIES: dict[str, str] = {
    "HZ1": "HZ1_ANCHORED_LIQUIDITY_SCALP",
    "HZ2": "HZ2_SESSION_DISPLACEMENT_COIL",
    "HZ3": "HZ3_STRUCTURAL_BOS_SWING",
    "HZ4": "HZ4_MACRO_REGIME_POSITION",
}
HORIZON_TITLES_TR: dict[str, str] = {
    "HZ1": "Çapalı Likidite Skalp Motoru",
    "HZ2": "Seans Yer Değiştirme & Sıkışma Motoru",
    "HZ3": "Yapısal Kırılım (BOS) Salınım Motoru",
    "HZ4": "Makro Rejim Pozisyon Motoru",
}
# parent timeframes (seconds) whose COMPLETED bars define macro_impulse for each horizon
PARENT_TF_SEC: dict[str, tuple[int, int]] = {
    "HZ1": (3600, 14400), "HZ2": (3600, 14400), "HZ3": (14400, 86400), "HZ4": (86400, 3 * 86400),
}
MACRO_ADX_STRONG = 23.0


def _tf_sec_of(t: np.ndarray) -> int:
    if len(t) < 3:
        return 900
    d = np.diff(t[-200:].astype(np.int64))
    d = d[d > 0]
    return int(np.median(d)) if len(d) else 900


def _horizon_of_sec(tf_sec: int) -> str:
    if tf_sec <= 300:
        return "HZ1"
    if tf_sec <= 900:
        return "HZ2"
    if tf_sec <= 3600:
        return "HZ3"
    return "HZ4"


def _ema(a: np.ndarray, span: int) -> np.ndarray:
    return pd.Series(a).ewm(span=span, adjust=False).mean().to_numpy()


def _adx(h: np.ndarray, lo: np.ndarray, c: np.ndarray, n: int = 14) -> np.ndarray:
    if len(c) < 3:
        return np.zeros(len(c))
    up = np.diff(h, prepend=h[0])
    dn = -np.diff(lo, prepend=lo[0])
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    pc = np.concatenate([[c[0]], c[:-1]])
    tr = np.maximum(h - lo, np.maximum(np.abs(h - pc), np.abs(lo - pc)))
    a = 1.0 / n
    atr = pd.Series(tr).ewm(alpha=a, adjust=False).mean().to_numpy()
    pdi = 100 * pd.Series(pdm).ewm(alpha=a, adjust=False).mean().to_numpy() / np.maximum(atr, 1e-12)
    mdi = 100 * pd.Series(mdm).ewm(alpha=a, adjust=False).mean().to_numpy() / np.maximum(atr, 1e-12)
    dx = 100 * np.abs(pdi - mdi) / np.maximum(pdi + mdi, 1e-12)
    return pd.Series(dx).ewm(alpha=a, adjust=False).mean().to_numpy()


def _parent_score(t: np.ndarray, h: np.ndarray, lo: np.ndarray, c: np.ndarray, p_sec: int) -> np.ndarray:
    """
    Per child bar i: the structure score (-2..+2) of the parent timeframe using ONLY parent bars that were complete
    when child bar i closed (bucket index strictly lower than the bucket containing i's close).
    """
    n = len(c)
    out = np.zeros(n, dtype=np.int64)
    if n < 10:
        return out
    tf_sec = _tf_sec_of(t)
    close_ts = t.astype(np.int64) + tf_sec  # a child bar is known at its close
    bucket = (t.astype(np.int64) // p_sec)
    df = pd.DataFrame({"b": bucket, "h": h, "l": lo, "c": c})
    g = df.groupby("b", sort=True).agg(h=("h", "max"), l=("l", "min"), c=("c", "last"))
    if len(g) < 30:
        return out
    ph, pl, pcl = g["h"].to_numpy(), g["l"].to_numpy(), g["c"].to_numpy()
    e21, e55 = _ema(pcl, 21), _ema(pcl, 55)
    adx = _adx(ph, pl, pcl)
    k = 5
    hh = pd.Series(ph).rolling(k).max().to_numpy()
    hh_prev = pd.Series(ph).shift(k).rolling(k).max().to_numpy()
    ll = pd.Series(pl).rolling(k).min().to_numpy()
    ll_prev = pd.Series(pl).shift(k).rolling(k).min().to_numpy()
    swing_lo10 = pd.Series(pl).shift(1).rolling(10).min().to_numpy()
    swing_hi10 = pd.Series(ph).shift(1).rolling(10).max().to_numpy()
    slope = np.concatenate([[0.0] * 3, e21[3:] - e21[:-3]])
    score = np.zeros(len(g), dtype=np.int64)
    with np.errstate(invalid="ignore"):
        bull1 = (pcl > e21) & (e21 > e55) & (slope > 0)
        bear1 = (pcl < e21) & (e21 < e55) & (slope < 0)
        bull2 = bull1 & (adx >= MACRO_ADX_STRONG) & (hh > hh_prev) & (ll > ll_prev) & ~(pcl < swing_lo10)
        bear2 = bear1 & (adx >= MACRO_ADX_STRONG) & (hh < hh_prev) & (ll < ll_prev) & ~(pcl > swing_hi10)
    score[np.nan_to_num(bull1).astype(bool)] = 1
    score[np.nan_to_num(bear1).astype(bool)] = -1
    score[np.nan_to_num(bull2).astype(bool)] = 2
    score[np.nan_to_num(bear2).astype(bool)] = -2
    score[:55] = 0  # parent EMA55 warm-up
    buckets = g.index.to_numpy()
    # last parent bucket fully completed at the child close: bucket of (close_ts) - 1
    done_b = (close_ts // p_sec) - 1
    pos = np.searchsorted(buckets, done_b, side="right") - 1
    valid = pos >= 0
    out[valid] = score[pos[valid]]
    return out


def macro_impulse(t: np.ndarray, h: np.ndarray, lo: np.ndarray, c: np.ndarray, horizon: str | None = None) -> np.ndarray:
    hz = horizon or _horizon_of_sec(_tf_sec_of(t))
    p1, p2 = PARENT_TF_SEC.get(hz, (3600, 14400))
    s1 = _parent_score(t, h, lo, c, p1)
    s2 = _parent_score(t, h, lo, c, p2)
    # strong only if the slower parent does not oppose; the slower parent alone can lift a neutral reading to +-1
    out = s1.copy()
    oppose = (np.sign(s1) * np.sign(s2)) < 0
    out[oppose] = np.sign(s1[oppose])
    lift = (s1 == 0) & (np.abs(s2) == 2)
    out[lift] = np.sign(s2[lift])
    return out.astype(np.int64)


_CTX_CACHE: "OrderedDict[tuple[Any, ...], dict[str, np.ndarray]]" = OrderedDict()


def structural_context(x: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Causal shared context for the four engines (cached per series)."""
    t, o, h, lo, c = x["t"], x["o"], x["h"], x["lo"], x["c"]
    v = np.maximum(np.nan_to_num(x["v"], nan=0.0), 0.0)
    n = len(c)
    key = (id(c), n, float(c[-1]) if n else 0.0, int(t[-1]) if n else 0, int(t[0]) if n else 0)
    hit = _CTX_CACHE.get(key)
    if hit is not None:
        return hit
    tf_sec = _tf_sec_of(t)
    hz = _horizon_of_sec(tf_sec)
    day = (t.astype(np.int64) // 86400)
    tp = (h + lo + c) / 3.0
    vv = np.where(v > 0, v, 1.0)
    df = pd.DataFrame({"d": day, "pv": tp * vv, "v": vv, "pv2": tp * tp * vv, "h": h, "l": lo})
    cpv = df.groupby("d")["pv"].cumsum().to_numpy()
    cv = df.groupby("d")["v"].cumsum().to_numpy()
    cpv2 = df.groupby("d")["pv2"].cumsum().to_numpy()
    vwap = cpv / np.maximum(cv, 1e-12)
    vsd = np.sqrt(np.maximum(cpv2 / np.maximum(cv, 1e-12) - vwap * vwap, 0.0))
    dmax = df.groupby("d")["h"].max()
    dmin = df.groupby("d")["l"].min()
    pdh = pd.Series(day).map(dmax.shift(1)).to_numpy(dtype=float)  # previous UTC day: complete by construction
    pdl = pd.Series(day).map(dmin.shift(1)).to_numpy(dtype=float)
    b2h = max(2, int(round(7200 / tf_sec)))
    b4h = max(2, int(round(14400 / tf_sec)))
    b24 = max(4, int(round(86400 / tf_sec)))
    sh = pd.Series(h)
    sl = pd.Series(lo)
    pool_hi4 = sh.shift(1).rolling(b4h, min_periods=2).max().to_numpy()
    pool_lo4 = sl.shift(1).rolling(b4h, min_periods=2).min().to_numpy()
    pool_hi2 = sh.shift(1).rolling(b2h, min_periods=2).max().to_numpy()
    pool_lo2 = sl.shift(1).rolling(b2h, min_periods=2).min().to_numpy()
    r24_hi = sh.rolling(b24, min_periods=4).max().to_numpy()
    r24_lo = sl.rolling(b24, min_periods=4).min().to_numpy()
    rng = np.maximum(h - lo, 1e-12)
    clv = (c - lo) / rng
    vm = pd.Series(v).shift(1).rolling(30, min_periods=10).mean().to_numpy()
    rvol = np.where(vm > 0, v / np.maximum(vm, 1e-12), 1.0)
    has_vol = has_real_volume(v) if n else False
    rng_rvol = range_rvol(h, lo) if n else np.ones(0)
    if not has_vol:
        # V11.2: no volume feed (spot FX / metals CFD / constant filler): volume gates read the causal candle-range
        # expansion proxy; the old neutral 1.0 made every `rvol >= 1.2+` gate permanently false (zero trades)
        rvol = rng_rvol
    sq = (x["bb_up"] < x["kc_up"]) & (x["bb_lo"] > x["kc_lo"])
    sq_cnt = pd.Series(np.nan_to_num(sq).astype(float)).shift(1).rolling(10, min_periods=3).sum().to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        range_pct = (c - r24_lo) / np.maximum(r24_hi - r24_lo, 1e-12)
    week = ((t.astype(np.int64) - 4 * 86400) // (7 * 86400))  # weeks starting Monday 00:00 UTC
    week_open = pd.Series(o).groupby(week).transform("first").to_numpy()
    ctx = {
        "tf_sec": np.array([tf_sec]),
        "mi": macro_impulse(t, h, lo, c, hz),
        "vwap": vwap, "vsd": vsd, "pdh": pdh, "pdl": pdl,
        "pool_hi4": pool_hi4, "pool_lo4": pool_lo4, "pool_hi2": pool_hi2, "pool_lo2": pool_lo2,
        "clv": clv, "rvol": np.nan_to_num(rvol, nan=1.0), "range_rvol": rng_rvol,
        "has_vol": np.array([bool(has_vol)]), "sq_cnt": np.nan_to_num(sq_cnt, nan=0.0),
        "range_pct": np.nan_to_num(range_pct, nan=0.5), "week_open": week_open,
    }
    _CTX_CACHE[key] = ctx
    while len(_CTX_CACHE) > 12:
        _CTX_CACHE.popitem(last=False)
    return ctx


# sub-setups that lost on BOTH sides on the development span (first 85 %) of BTC / ETH / SOL: off by default
DEFAULT_OFF: dict[str, tuple[str, ...]] = {"HZ2": ("sfp",), "HZ3": ("reclaim",)}


def _compose(p: dict[str, Any], comps: dict[str, tuple[np.ndarray, np.ndarray]], hz: str = "") -> np.ndarray:
    """OR of the enabled sub-setups (`p["only"]` restricts to one, `p["off"]` disables a list) -> signal array."""
    only = p.get("only")
    off = set(p["off"]) if "off" in p else set(DEFAULT_OFF.get(hz, ()))
    buy = None
    sell = None
    for name, (b, s_) in comps.items():
        if (only and name != only) or name in off:
            continue
        b = np.nan_to_num(b).astype(bool)
        s_ = np.nan_to_num(s_).astype(bool)
        buy = b if buy is None else (buy | b)
        sell = s_ if sell is None else (sell | s_)
    if buy is None:
        n = len(next(iter(comps.values()))[0])
        return np.zeros(n, dtype=np.int64)
    return _sig(buy, sell)


def _sig(buy: np.ndarray, sell: np.ndarray) -> np.ndarray:
    b = np.nan_to_num(buy).astype(bool)
    s = np.nan_to_num(sell).astype(bool)
    out = np.zeros(len(b), dtype=np.int64)
    out[b & ~s] = 1
    out[s & ~b] = -1
    return out


def _atr(x: dict[str, np.ndarray]) -> np.ndarray:
    return np.maximum(np.nan_to_num(x["atr"], nan=1e-9), 1e-12)


def hz1_anchored_liquidity_scalp(x: dict[str, np.ndarray], p: dict[str, Any]) -> tuple[np.ndarray, float]:
    c, o, h, lo = x["c"], x["o"], x["h"], x["lo"]
    n = len(c)
    if n < 120:
        return np.zeros(n, dtype=np.int64), 1.35
    k = structural_context(x)
    mi, clv, rvol = k["mi"], k["clv"], k["rvol"]
    band = float(p.get("band", 2.0))
    rv_raid, rv_coil = float(p.get("rvol_raid", 1.35)), float(p.get("rvol_coil", 1.55))
    v_lo = k["vwap"] - band * k["vsd"]
    v_hi = k["vwap"] + band * k["vsd"]
    with np.errstate(invalid="ignore"):
        lvl_lo = np.fmin(np.fmin(k["pdl"], k["pool_lo4"]), np.where(k["vsd"] > 0, v_lo, np.nan))
        lvl_hi = np.fmax(np.fmax(k["pdh"], k["pool_hi4"]), np.where(k["vsd"] > 0, v_hi, np.nan))
        # raid of ANY anchored pool, closed back above it (inside close), with volume and buyer absorption (CLV)
        raid_buy = (
            ((lo < k["pdl"]) & (c > k["pdl"])) | ((lo < k["pool_lo4"]) & (c > k["pool_lo4"])) | ((lo < v_lo) & (c > v_lo))
        ) & (clv >= 0.58) & (rvol >= rv_raid) & (mi >= 0)
        raid_sell = (
            ((h > k["pdh"]) & (c < k["pdh"])) | ((h > k["pool_hi4"]) & (c < k["pool_hi4"])) | ((h > v_hi) & (c < v_hi))
        ) & (clv <= 0.42) & (rvol >= rv_raid) & (mi <= 0)
        coil = k["sq_cnt"] >= 5
        coil_buy = coil & (c > x["bb_up"]) & (c > o) & (rvol >= rv_coil) & (mi >= 1)
        coil_sell = coil & (c < x["bb_lo"]) & (c < o) & (rvol >= rv_coil) & (mi <= -1)
    _ = (lvl_lo, lvl_hi)
    p_eff = p if ("off" in p or int(k["tf_sec"][0]) > 60) else {**p, "off": ("raid",)}  # 1m raids are noise (dev span)
    return _compose(p_eff, {"raid": (raid_buy, raid_sell), "coil": (coil_buy, coil_sell)}), float(p.get("sl", 1.35))


def hz2_session_displacement_coil(x: dict[str, np.ndarray], p: dict[str, Any]) -> tuple[np.ndarray, float]:
    c, o, h, lo = x["c"], x["o"], x["h"], x["lo"]
    n = len(c)
    if n < 120:
        return np.zeros(n, dtype=np.int64), 1.45
    k = structural_context(x)
    mi, clv, rvol, rp = k["mi"], k["clv"], k["rvol"], k["range_pct"]
    atr = _atr(x)
    e21, e50 = x["ema21"], x["ema50"]
    body = np.abs(c - o) / atr
    disp = float(p.get("disp", 0.45))
    with np.errstate(invalid="ignore"):
        zone_lo = np.fmin(np.fmin(e21, e50), k["vwap"])
        zone_hi = np.fmax(np.fmax(e21, e50), k["vwap"])
        touched_lo = pd.Series(lo <= zone_hi).rolling(3, min_periods=1).max().to_numpy().astype(bool)
        touched_hi = pd.Series(h >= zone_lo).rolling(3, min_periods=1).max().to_numpy().astype(bool)
        pb_buy = (mi >= 1) & touched_lo & (c > e21) & (c > o) & (body >= disp) & (clv >= 0.6)
        pb_sell = (mi <= -1) & touched_hi & (c < e21) & (c < o) & (body >= disp) & (clv <= 0.4)
        bal = mi == 0
        prev_lo24 = pd.Series(lo).shift(1).rolling(max(4, int(86400 / int(k["tf_sec"][0]))), min_periods=4).min().to_numpy()
        prev_hi24 = pd.Series(h).shift(1).rolling(max(4, int(86400 / int(k["tf_sec"][0]))), min_periods=4).max().to_numpy()
        sfp_buy = bal & (lo < prev_lo24) & (c > prev_lo24) & (clv >= 0.6) & (rp <= 0.22)
        sfp_sell = bal & (h > prev_hi24) & (c < prev_hi24) & (clv <= 0.4) & (rp >= 0.78)
        sq_buy = bal & (k["sq_cnt"] >= 5) & (c > x["bb_up"]) & (rvol >= 1.45) & (c > o)
        sq_sell = bal & (k["sq_cnt"] >= 5) & (c < x["bb_lo"]) & (rvol >= 1.45) & (c < o)
        mid = bal & (rp > 0.38) & (rp < 0.62) & ~(k["sq_cnt"] >= 5)
    nm = ~mid
    return _compose(p, {"pullback": (pb_buy & nm, pb_sell & nm), "sfp": (sfp_buy & nm, sfp_sell & nm),
                        "squeeze": (sq_buy & nm, sq_sell & nm)}, "HZ2"), float(p.get("sl", 1.45))


def hz3_structural_bos_swing(x: dict[str, np.ndarray], p: dict[str, Any]) -> tuple[np.ndarray, float]:
    c, o, h, lo = x["c"], x["o"], x["h"], x["lo"]
    n = len(c)
    if n < 120:
        return np.zeros(n, dtype=np.int64), 1.6
    k = structural_context(x)
    mi, clv = k["mi"], k["clv"]
    e21 = x["ema21"]
    e55 = _ema(c, 55)
    look = int(p.get("look", 20))
    sw_hi = pd.Series(h).shift(1).rolling(look, min_periods=5).max().to_numpy()
    sw_lo = pd.Series(lo).shift(1).rolling(look, min_periods=5).min().to_numpy()
    with np.errstate(invalid="ignore"):
        disc_buy = pd.Series(lo <= np.fmax(e21, e55)).shift(1).rolling(8, min_periods=1).max().to_numpy().astype(bool)
        disc_sell = pd.Series(h >= np.fmin(e21, e55)).shift(1).rolling(8, min_periods=1).max().to_numpy().astype(bool)
        bos_buy = (mi >= 1) & disc_buy & (c > sw_hi) & (c > o)
        bos_sell = (mi <= -1) & disc_sell & (c < sw_lo) & (c < o)
        rec_buy = (mi >= 1) & (lo <= e21) & (c > e21) & (c > o) & (clv >= 0.65) & (e21 > e55)
        rec_sell = (mi <= -1) & (h >= e21) & (c < e21) & (c < o) & (clv <= 0.35) & (e21 < e55)
        bal = mi == 0
        lv_lo = np.fmin(k["pdl"], k["week_open"])
        lv_hi = np.fmax(k["pdh"], k["week_open"])
        sfp_buy = bal & (lo < k["pdl"]) & (c > k["pdl"]) & (clv >= 0.6)
        sfp_sell = bal & (h > k["pdh"]) & (c < k["pdh"]) & (clv <= 0.4)
    _ = (lv_lo, lv_hi)
    sig = _compose(p, {"bos": (bos_buy, bos_sell), "reclaim": (rec_buy, rec_sell), "sfp": (sfp_buy, sfp_sell)}, "HZ3")
    return sig, float(p.get("sl", 1.6))


def hz4_macro_regime_position(x: dict[str, np.ndarray], p: dict[str, Any]) -> tuple[np.ndarray, float]:
    c, o, h, lo = x["c"], x["o"], x["h"], x["lo"]
    n = len(c)
    if n < 95:
        return np.zeros(n, dtype=np.int64), 1.8
    k = structural_context(x)
    mi = k["mi"]
    adx = np.nan_to_num(x["adx"], nan=0.0)
    adx_up = adx > np.concatenate([[0.0] * 3, adx[:-3]])
    trend = (adx >= float(p.get("adx", 22.0))) & adx_up
    dc_hi = pd.Series(h).shift(1).rolling(20, min_periods=10).max().to_numpy()
    dc_lo = pd.Series(lo).shift(1).rolling(20, min_periods=10).min().to_numpy()
    e21 = x["ema21"]
    rsi = np.nan_to_num(x["rsi14"], nan=50.0)
    with np.errstate(invalid="ignore"):
        brk_buy = trend & (mi >= 0) & ((c > dc_hi) | (c > x["kc_up"])) & (c > o)
        brk_sell = trend & (mi <= 0) & ((c < dc_lo) | (c < x["kc_lo"])) & (c < o)
        pb_buy = trend & (x["pdi"] > x["mdi"]) & (lo <= e21) & (c > e21) & (c > o)
        pb_sell = trend & (x["mdi"] > x["pdi"]) & (h >= e21) & (c < e21) & (c < o)
        rng = ~trend
        prev_out_lo = np.concatenate([[False], (c[:-1] < x["bb_lo"][:-1]) & (rsi[:-1] < 32)])
        prev_out_hi = np.concatenate([[False], (c[:-1] > x["bb_up"][:-1]) & (rsi[:-1] > 68)])
        ex_buy = rng & prev_out_lo & (c > x["bb_lo"]) & (c > o) & (mi >= -1)
        ex_sell = rng & prev_out_hi & (c < x["bb_up"]) & (c < o) & (mi <= 1)
    return _compose(p, {"breakout": (brk_buy, brk_sell), "pullback": (pb_buy, pb_sell), "exhaustion": (ex_buy, ex_sell)}), float(p.get("sl", 1.8))


ENGINES = {
    "HZ1_ANCHORED_LIQUIDITY_SCALP": hz1_anchored_liquidity_scalp,
    "HZ2_SESSION_DISPLACEMENT_COIL": hz2_session_displacement_coil,
    "HZ3_STRUCTURAL_BOS_SWING": hz3_structural_bos_swing,
    "HZ4_MACRO_REGIME_POSITION": hz4_macro_regime_position,
}

MACRO_VETO_LABELS_TR = {
    "V9_MACRO_BULL_NO_SHORT": "V9 makro kapı: üst periyotta güçlü yükseliş trendi (+2) — tepe satışı engellendi, yalnız geri çekilme alımı",
    "V9_MACRO_BEAR_NO_LONG": "V9 makro kapı: üst periyotta güçlü düşüş trendi (−2) — dip alımı engellendi, yalnız tepki satışı",
}


def macro_gate_code(mi_val: int, direction: int) -> str:
    if mi_val >= 2 and direction == -1:
        return "V9_MACRO_BULL_NO_SHORT"
    if mi_val <= -2 and direction == 1:
        return "V9_MACRO_BEAR_NO_LONG"
    return ""


def is_finite_series(a: np.ndarray) -> bool:
    return bool(len(a)) and all(math.isfinite(float(z)) for z in a[-5:])
