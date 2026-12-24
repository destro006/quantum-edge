"""
Signal-engine library shared by the app and the research tool (tools/engine_search.py), so a backtest and the
chart always compute the same signals and the same results.

Every family is causal (bar i uses bars 0..i only) and returns (direction per bar {-1, 0, 1}, stop in ATR).
Textbook parameters only; nothing here is fitted. The fill model matches the other tools: signal on a closed bar,
entry at the next bar's open, stop checked first inside a bar, a gap through the stop fills at the open, the
round-trip cost is charged once per trade in R, one open position per pair.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

from collections import OrderedDict
import hashlib
import threading

import numpy as np

from app.quant.nfi_freqcore_v12 import _atr_adx_di, _ema, _rolling_max, _rolling_mean, _rolling_min, _rolling_std, _rsi
from app.quant.supertrend_4h import supertrend_direction

WARMUP = 210
MAX_HOLD = {"15m": 96, "30m": 96, "1h": 96, "2h": 60, "4h": 30, "1d": 20}
TF_SEC = {"15m": 900, "30m": 1800, "1h": 3600, "2h": 7200, "4h": 14400, "1d": 86400}


# ----------------------------------------------------------------------------- helpers
def _prev(x: np.ndarray, k: int = 1) -> np.ndarray:
    out = np.full_like(x, np.nan, dtype=np.float64)
    out[k:] = x[:-k]
    return out


def _xup(a: np.ndarray, b: Any) -> np.ndarray:
    b = np.broadcast_to(np.asarray(b, dtype=np.float64), a.shape)
    with np.errstate(invalid="ignore"):
        return (a > b) & (_prev(a) <= _prev(b))


def _xdn(a: np.ndarray, b: Any) -> np.ndarray:
    b = np.broadcast_to(np.asarray(b, dtype=np.float64), a.shape)
    with np.errstate(invalid="ignore"):
        return (a < b) & (_prev(a) >= _prev(b))


def _sig(buy: np.ndarray, sell: np.ndarray) -> np.ndarray:
    return np.nan_to_num(buy, nan=0).astype(np.int64) - np.nan_to_num(sell, nan=0).astype(np.int64)


def _mid(h: np.ndarray, lo: np.ndarray, n: int) -> np.ndarray:
    return (_rolling_max(h, n) + _rolling_min(lo, n)) / 2.0


_FRAME_CACHE: "OrderedDict[tuple[Any, ...], dict[str, np.ndarray]]" = OrderedDict()
_FRAME_CACHE_MAX = 64
_FRAME_CACHE_MIN_BARS = 400
_frame_lock = threading.Lock()


def _frame_key(bars: Sequence[dict[str, Any]]) -> tuple[Any, ...]:
    """Exact content key of a bar series: BLAKE2b over every bar's time + OHLCV (any revised bar => new frame)."""
    arr = np.array([(float(b["time"]), float(b["open"]), float(b["high"]), float(b["low"]), float(b["close"]),
                     float(b.get("volume", 1.0) or 1.0)) for b in bars], dtype=np.float64)
    return (len(bars), hashlib.blake2b(arr.tobytes(), digest_size=16).hexdigest())


def indicators(bars: Sequence[dict[str, Any]]) -> dict[str, np.ndarray]:
    """Indicator frame, memoised per closed-bar series (same symbol/TF/last closed bar => same frame, read-only)."""
    if len(bars) < _FRAME_CACHE_MIN_BARS:
        return _indicators_uncached(bars)
    try:
        key = _frame_key(bars)
    except Exception:
        return _indicators_uncached(bars)
    with _frame_lock:
        hit = _FRAME_CACHE.get(key)
        if hit is not None:
            _FRAME_CACHE.move_to_end(key)
            return dict(hit)
    x = _indicators_uncached(bars)
    for arr in x.values():
        if isinstance(arr, np.ndarray):
            arr.setflags(write=False)
    with _frame_lock:
        _FRAME_CACHE[key] = x
        while len(_FRAME_CACHE) > _FRAME_CACHE_MAX:
            _FRAME_CACHE.popitem(last=False)
    return dict(x)


def _indicators_uncached(bars: Sequence[dict[str, Any]]) -> dict[str, np.ndarray]:
    o = np.array([float(b["open"]) for b in bars], dtype=np.float64)
    h = np.array([float(b["high"]) for b in bars], dtype=np.float64)
    lo = np.array([float(b["low"]) for b in bars], dtype=np.float64)
    c = np.array([float(b["close"]) for b in bars], dtype=np.float64)
    v = np.array([float(b.get("volume", 1.0) or 1.0) for b in bars], dtype=np.float64)
    atr, adx, pdi, mdi = _atr_adx_di(h, lo, c, 14)[:4]
    atr10 = _atr_adx_di(h, lo, c, 10)[0]
    m20, s20 = _rolling_mean(c, 20), _rolling_std(c, 20)
    m40, s40 = _rolling_mean(c, 40), _rolling_std(c, 40)
    ema12, ema26 = _ema(c, 12), _ema(c, 26)
    macd = ema12 - ema26
    rsi14 = _rsi(c, 14)
    lo14, hi14 = _rolling_min(rsi14, 14), _rolling_max(rsi14, 14)
    with np.errstate(invalid="ignore", divide="ignore"):
        stoch = np.where(hi14 - lo14 > 0, (rsi14 - lo14) / (hi14 - lo14) * 100.0, 50.0)
        hh14, ll14 = _rolling_max(h, 14), _rolling_min(lo, 14)
        willr = np.where(hh14 - ll14 > 0, (hh14 - c) / (hh14 - ll14) * -100.0, -50.0)
    ha_c = (o + h + lo + c) / 4.0
    ha_o = np.empty_like(c)
    ha_o[0] = (o[0] + c[0]) / 2.0
    for i in range(1, len(c)):
        ha_o[i] = (ha_o[i - 1] + ha_c[i - 1]) / 2.0
    tenkan, kijun = _mid(h, lo, 9), _mid(h, lo, 26)
    span_a, span_b = _prev((tenkan + kijun) / 2.0, 26), _prev(_mid(h, lo, 52), 26)
    ema20 = _ema(c, 20)
    return {
        "t": np.array([int(b["time"]) for b in bars], dtype=np.int64), "o": o, "h": h, "lo": lo, "c": c, "v": v,
        "atr": atr, "adx": adx, "pdi": pdi, "mdi": mdi, "atr10": atr10,
        "ema9": _ema(c, 9), "ema20": ema20, "ema21": _ema(c, 21), "ema50": _ema(c, 50), "ema100": _ema(c, 100),
        "ema200": _ema(c, 200), "sma5": _rolling_mean(c, 5), "sma200": _rolling_mean(c, 200),
        "rsi2": _rsi(c, 2), "rsi14": rsi14,
        "dc_hi": _prev(_rolling_max(h, 20)), "dc_lo": _prev(_rolling_min(lo, 20)),
        "dc55_hi": _prev(_rolling_max(h, 55)), "dc55_lo": _prev(_rolling_min(lo, 55)),
        "bb_mid": m20, "bb_up": m20 + 2 * s20, "bb_lo": m20 - 2 * s20,
        "bb40_mid": m40, "bb40_lo": m40 - 2 * s40, "bb40_up": m40 + 2 * s40,
        "kc_up": ema20 + 1.5 * atr10, "kc_lo": ema20 - 1.5 * atr10,
        "kc2_up": ema20 + 2.0 * atr10, "kc2_lo": ema20 - 2.0 * atr10,
        "vol_mean30": _rolling_mean(v, 30), "st": supertrend_direction(h, lo, c, atr10, 3.0).astype(np.float64),
        "macd": macd, "macd_sig": _ema(macd, 9), "stoch_k": _rolling_mean(stoch, 3), "willr": willr,
        "ha_green": (ha_c > ha_o).astype(np.float64), "tenkan": tenkan, "kijun": kijun,
        "cloud_top": np.fmax(span_a, span_b), "cloud_bot": np.fmin(span_a, span_b),
    }


# ----------------------------------------------------------------------------- entry families
def _up(x: dict[str, np.ndarray]) -> np.ndarray:
    return (x["c"] > x["ema200"]) & (x["ema50"] > x["ema200"])


def _dn(x: dict[str, np.ndarray]) -> np.ndarray:
    return (x["c"] < x["ema200"]) & (x["ema50"] < x["ema200"])


def f_rsi2_pullback(x):  # noqa: ANN001, ANN201
    return _sig(_up(x) & _xup(x["rsi2"], 15.0), _dn(x) & _xdn(x["rsi2"], 85.0)), 1.5


def f_connors_rsi2(x):  # noqa: ANN001, ANN201
    c = x["c"]
    return _sig((c > x["sma200"]) & (x["rsi2"] < 10.0), (c < x["sma200"]) & (x["rsi2"] > 90.0)), 2.0


def f_donchian(x):  # noqa: ANN001, ANN201
    c = x["c"]
    return _sig(_xup(c, x["dc_hi"]) & (c > x["ema200"]), _xdn(c, x["dc_lo"]) & (c < x["ema200"])), 2.0


def f_turtle55(x):  # noqa: ANN001, ANN201
    c = x["c"]
    return _sig(_xup(c, x["dc55_hi"]) & (c > x["ema200"]), _xdn(c, x["dc55_lo"]) & (c < x["ema200"])), 2.0


def f_supertrend(x):  # noqa: ANN001, ANN201
    st, c = x["st"], x["c"]
    return _sig(_xup(st, 0.0) & (c > x["ema200"]), _xdn(st, 0.0) & (c < x["ema200"])), 2.0


def f_bb_range(x):  # noqa: ANN001, ANN201
    c, rng = x["c"], x["adx"] < 20.0
    return _sig(rng & _xup(c, x["bb_lo"]), rng & _xdn(c, x["bb_up"])), 1.5


def f_binhv45(x):  # noqa: ANN001, ANN201
    c, lo, h = x["c"], x["lo"], x["h"]
    bbdelta = np.abs(x["bb40_mid"] - x["bb40_lo"])
    closedelta = np.abs(c - _prev(c))
    with np.errstate(invalid="ignore"):
        buy = ((_prev(x["bb40_lo"]) > 0) & (bbdelta > c * 0.008) & (closedelta > c * 0.0175)
               & (np.abs(c - lo) < bbdelta * 0.25) & (c < _prev(x["bb40_lo"])) & (c <= _prev(c)))
        sell = ((bbdelta > c * 0.008) & (closedelta > c * 0.0175)
                & (np.abs(h - c) < bbdelta * 0.25) & (c > _prev(x["bb40_up"])) & (c >= _prev(c)))
    return _sig(buy, sell), 1.5


def f_clucmay(x):  # noqa: ANN001, ANN201
    c, v = x["c"], x["v"]
    with np.errstate(invalid="ignore"):
        quiet = v < _prev(x["vol_mean30"]) * 20
    return _sig((c < x["ema100"]) & (c < 0.985 * x["bb_lo"]) & quiet, (c > x["ema100"]) & (c > 1.015 * x["bb_up"]) & quiet), 1.5


def f_regime_router(x):  # noqa: ANN001, ANN201
    pb, cr = f_rsi2_pullback(x)[0], f_connors_rsi2(x)[0]
    return np.where(x["adx"] > 25.0, pb, np.where(x["adx"] < 20.0, cr, 0)), 1.75


def f_ema_cross(x):  # noqa: ANN001, ANN201
    c = x["c"]
    return _sig(_xup(x["ema9"], x["ema21"]) & (c > x["ema200"]), _xdn(x["ema9"], x["ema21"]) & (c < x["ema200"])), 2.0


def f_macd_trend(x):  # noqa: ANN001, ANN201
    c, m = x["c"], x["macd"]
    return _sig(_xup(m, x["macd_sig"]) & (m < 0) & (c > x["ema200"]), _xdn(m, x["macd_sig"]) & (m > 0) & (c < x["ema200"])), 2.0


def f_stochrsi_pullback(x):  # noqa: ANN001, ANN201
    k = x["stoch_k"]
    return _sig(_up(x) & _xup(k, 20.0), _dn(x) & _xdn(k, 80.0)), 1.5


def f_keltner_breakout(x):  # noqa: ANN001, ANN201
    c, trend = x["c"], x["adx"] > 20.0
    return _sig(_xup(c, x["kc2_up"]) & trend & (c > x["ema200"]), _xdn(c, x["kc2_lo"]) & trend & (c < x["ema200"])), 2.0


def f_squeeze_release(x):  # noqa: ANN001, ANN201
    sq = ((x["bb_up"] < x["kc_up"]) & (x["bb_lo"] > x["kc_lo"])).astype(np.float64)
    rel = (_prev(sq) == 1) & (sq == 0)
    c = x["c"]
    return _sig(rel & (c > x["bb_mid"]) & (c > x["ema50"]), rel & (c < x["bb_mid"]) & (c < x["ema50"])), 2.0


def f_ichimoku_tk(x):  # noqa: ANN001, ANN201
    c = x["c"]
    with np.errstate(invalid="ignore"):
        return _sig(_xup(x["tenkan"], x["kijun"]) & (c > x["cloud_top"]), _xdn(x["tenkan"], x["kijun"]) & (c < x["cloud_bot"])), 2.0


def f_willr_pullback(x):  # noqa: ANN001, ANN201
    w = x["willr"]
    return _sig(_up(x) & _xup(w, -80.0), _dn(x) & _xdn(w, -20.0)), 1.5


def f_heikin_ashi(x):  # noqa: ANN001, ANN201
    g, c, trend = x["ha_green"], x["c"], x["adx"] > 20.0
    return _sig(_xup(g, 0.5) & trend & (c > x["ema200"]), _xdn(g, 0.5) & trend & (c < x["ema200"])), 2.0


def f_dmi_cross(x):  # noqa: ANN001, ANN201
    strong = x["adx"] > 25.0
    return _sig(_xup(x["pdi"], x["mdi"]) & strong, _xdn(x["pdi"], x["mdi"]) & strong), 2.0


def f_three_bar(x):  # noqa: ANN001, ANN201
    """Connors: three lower lows above the 200-SMA -> buy the close (mirror for shorts)."""
    lo, h, c = x["lo"], x["h"], x["c"]
    with np.errstate(invalid="ignore"):
        ll = (lo < _prev(lo)) & (_prev(lo) < _prev(lo, 2)) & (_prev(lo, 2) < _prev(lo, 3))
        hh = (h > _prev(h)) & (_prev(h) > _prev(h, 2)) & (_prev(h, 2) > _prev(h, 3))
    return _sig(ll & (c > x["sma200"]), hh & (c < x["sma200"])), 1.5


Fam = Callable[[dict[str, np.ndarray]], tuple[np.ndarray, float]]
FAMILIES: dict[str, tuple[str, Fam]] = {
    # id: (Turkish name, function)
    "RSI2_PB": ("RSI2 geri çekilme", f_rsi2_pullback),
    "CONNORS": ("Connors RSI2", f_connors_rsi2),
    "DONCHIAN": ("Donchian 20 kırılım", f_donchian),
    "TURTLE55": ("Turtle 55 kırılım", f_turtle55),
    "SUPERTREND": ("Supertrend 10/3", f_supertrend),
    "BB_RANGE": ("Bollinger yatay", f_bb_range),
    "BINHV45": ("BinHV45", f_binhv45),
    "CLUCMAY": ("ClucMay72018", f_clucmay),
    "ROUTER": ("Rejim yönlendirici", f_regime_router),
    "EMA_CROSS": ("EMA 9/21 kesişim", f_ema_cross),
    "MACD": ("MACD trend dönüşü", f_macd_trend),
    "STOCHRSI": ("StochRSI geri çekilme", f_stochrsi_pullback),
    "KELTNER": ("Keltner kırılım", f_keltner_breakout),
    "SQUEEZE": ("Sıkışma çıkışı", f_squeeze_release),
    "ICHIMOKU": ("Ichimoku TK kesişim", f_ichimoku_tk),
    "WILLR": ("Williams %R geri çekilme", f_willr_pullback),
    "HEIKIN": ("Heikin-Ashi trend", f_heikin_ashi),
    "DMI": ("ADX/DMI kesişim", f_dmi_cross),
    "THREE_BAR": ("Connors 3 mum", f_three_bar),
}


# ----------------------------------------------------------------------------- exits
@dataclass(frozen=True)
class Exit:
    name: str
    tp_r: Optional[float] = None  # full exit at this R
    ma_exit: bool = False  # exit at the next open once the close is back across the 5-SMA
    tp1_r: Optional[float] = None  # partial
    part: float = 0.0
    lock_r: float = 0.0
    trail_atr: Optional[float] = None
    trail_from_r: float = 1.0
    cap_r: Optional[float] = None

    def describe_tr(self) -> str:
        if self.tp_r is not None and not self.ma_exit:
            return f"hedef +{self.tp_r:.1f}R, stop sabit"
        if self.ma_exit:
            return "5 SMA'ya dönüşte çıkış" + (f" veya +{self.tp_r:.1f}R" if self.tp_r else "")
        if self.tp1_r is not None:
            return f"+{self.tp1_r:.1f}R'de %{self.part * 100:.0f} kâr, stop {'girişe' if self.lock_r == 0 else f'+{self.lock_r:.1f}R'}, kalan iz süren stop"
        return f"{self.trail_atr:.0f} ATR iz süren stop, en çok +{self.cap_r:.0f}R"


EXITS: dict[str, Exit] = {e.name: e for e in (
    Exit("TP0.5", tp_r=0.5),
    Exit("TP0.8", tp_r=0.8),
    Exit("TP1.0", tp_r=1.0),
    Exit("MA5", ma_exit=True),
    Exit("HALF_BE", tp1_r=0.5, part=0.5, lock_r=0.0, trail_atr=3.0, trail_from_r=0.5, cap_r=8.0),
    Exit("NFI_PART", tp1_r=1.0, part=0.4, lock_r=0.2, trail_atr=2.2, cap_r=2.4),
    Exit("TREND", trail_atr=3.0, trail_from_r=1.0, cap_r=8.0),
)}


def simulate(
    x: dict[str, np.ndarray], sig: np.ndarray, sl_atr: float, ex: Exit, cost: float, max_hold: int,
    from_index: int = WARMUP,
) -> list[dict[str, Any]]:
    """Trades for `sig` (one position at a time). A trade the data has not finished yet is returned with
    resolved=False and its mark-to-market R."""
    o, h, lo, c, atr, t_arr, sma5 = x["o"], x["h"], x["lo"], x["c"], x["atr"], x["t"], x["sma5"]
    n = len(c)
    trades: list[dict[str, Any]] = []
    busy = -1
    for t in np.nonzero(sig)[0]:
        t = int(t)
        if t <= busy or t + 1 >= n or t < from_index or not np.isfinite(atr[t]) or atr[t] <= 0:
            continue
        d = int(sig[t])
        risk = sl_atr * float(atr[t])
        entry = float(o[t + 1])
        sl = entry - d * risk
        banked, rem, part_done = 0.0, 1.0, False
        best = entry
        mfe = 0.0
        exit_r: Optional[float] = None
        k_limit = t + 1 + max_hold
        k_end = min(n - 1, k_limit)
        k = t + 1
        for k in range(t + 1, k_end + 1):
            hk, lk, ok, ck = float(h[k]), float(lo[k]), float(o[k]), float(c[k])
            if (d == 1 and lk <= sl) or (d == -1 and hk >= sl):
                fill = (min(ok, sl) if d == 1 else max(ok, sl)) if k > t + 1 else sl
                exit_r = (fill - entry) * d / risk
                break
            fav = hk if d == 1 else lk
            mfe = max(mfe, (fav - entry) * d / risk)
            if ex.tp_r is not None and mfe >= ex.tp_r:
                exit_r = ex.tp_r
                break
            if ex.tp1_r is not None and not part_done and mfe >= ex.tp1_r:
                part_done = True
                banked, rem = ex.part * ex.tp1_r, 1.0 - ex.part
                lock = entry + d * ex.lock_r * risk
                sl = max(sl, lock) if d == 1 else min(sl, lock)
            if ex.cap_r is not None and mfe >= ex.cap_r and (ex.tp1_r is None or part_done):
                exit_r = ex.cap_r
                break
            if ex.trail_atr is not None and (part_done or mfe >= ex.trail_from_r):
                best = max(best, fav) if d == 1 else min(best, fav)
                tr = best - d * ex.trail_atr * float(atr[k])
                sl = max(sl, tr) if d == 1 else min(sl, tr)
            if ex.ma_exit and k + 1 < n and ((d == 1 and ck > sma5[k]) or (d == -1 and ck < sma5[k])):
                exit_r = (float(o[k + 1]) - entry) * d / risk
                k += 1
                break
        resolved = True
        if exit_r is None:
            resolved = k_limit <= n - 1
            exit_r = (float(c[k_end]) - entry) * d / risk
            k = k_end
        gross = banked + rem * exit_r
        trades.append({
            "i": t, "t": int(t_arr[t]), "t_exit": int(t_arr[min(k, n - 1)]), "dir": d, "entry": entry, "risk": risk,
            "net_r": gross - cost * entry / risk, "resolved": resolved,
        })
        busy = k
    return trades


def family_name(family: str) -> str:
    if family in FAMILIES:
        return FAMILIES[family][0]
    from app.quant.engine_projects import EXTRA, PROJECTS

    return {**PROJECTS, **EXTRA}[family][0]


def family_signal(
    x: dict[str, np.ndarray], family: str, sides: tuple[int, ...], params: Optional[dict[str, Any]] = None
) -> tuple[np.ndarray, float]:
    """Signals of a textbook family (FAMILIES) or of a parameterised project (engine_projects.PROJECTS)."""
    if family in FAMILIES:
        sig, sl_atr = FAMILIES[family][1](x)
    else:
        from app.quant.engine_projects import EXTRA, PROJECTS

        _, fn, _, default = {**PROJECTS, **EXTRA}[family]
        sig, sl_atr = fn(x, {**default, **(params or {})})
    sig = np.where(np.isin(sig, sides), sig, 0)
    sig[:WARMUP] = 0
    return sig, sl_atr
