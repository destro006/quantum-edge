"""
Supertrend 10/3 on closed 4h candles — the autonomous /test trader's default entry engine.

Chosen by `tools/strategy_lab.py` on Binance spot candles, 9 crypto pairs, after costs:

                 win     PF     net
    2024        64.1%   1.40   +33.6R   (bull year)
    2025        67.1%   1.66   +51.7R
    2026        59.5%   1.09    +8.9R   (bear year; weakest — keep watching it live)

Entry   : the Supertrend (ATR 10, x3) flips on a closed 4h bar, in the direction of the 200-EMA
          (flip up above it -> BUY, flip down below it -> SELL); entry at the next bar's open.
Stop    : 2.0 x ATR(14) of the signal bar.
Exit    : at +0.7R close half and move the stop to entry; the other half is trailed 3.0 x ATR(14) from its
          best price; +8R hard target; time stop after 30 bars (5 days).

Everything here is causal: values at bar i depend only on bars 0..i.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np

from app.quant.nfi_freqcore_v12 import _atr_adx_di, _ema

ENGINE_ID = "SUPERTREND_4H"
EXIT_PROFILE = "ST_HALF_BE"
TIMEFRAME = "4h"
BAR_SEC = 14400
ST_ATR_LEN = 10
ST_MULT = 3.0
SL_ATR = 2.0
TP1_R = 0.7
TP1_PART = 0.5
TRAIL_ATR = 3.0
TP2_R = 8.0
MAX_HOLD_BARS = 30
MIN_BARS = 210  # 200-EMA warm-up
# A signal is only taken while the next bar is young, so the fill stays close to the bar-open entry the
# backtest assumes (a restart hours later must not chase an old flip).
MAX_ENTRY_DELAY_SEC = 3600


def supertrend_direction(h: np.ndarray, lo: np.ndarray, c: np.ndarray, atr: np.ndarray, mult: float = ST_MULT) -> np.ndarray:
    n = len(c)
    hl2 = (h + lo) / 2.0
    up = hl2 - mult * atr
    dn = hl2 + mult * atr
    fu, fd = up.copy(), dn.copy()
    trend = np.ones(n, dtype=np.int64)
    for i in range(1, n):
        fu[i] = max(up[i], fu[i - 1]) if c[i - 1] > fu[i - 1] else up[i]
        fd[i] = min(dn[i], fd[i - 1]) if c[i - 1] < fd[i - 1] else dn[i]
        if c[i] > fd[i - 1]:
            trend[i] = 1
        elif c[i] < fu[i - 1]:
            trend[i] = -1
        else:
            trend[i] = trend[i - 1]
    return trend


def compute_arrays(bars: Sequence[dict[str, Any]]) -> dict[str, np.ndarray]:
    h = np.array([float(b["high"]) for b in bars], dtype=np.float64)
    lo = np.array([float(b["low"]) for b in bars], dtype=np.float64)
    c = np.array([float(b["close"]) for b in bars], dtype=np.float64)
    atr14 = _atr_adx_di(h, lo, c, 14)[0]
    atr10 = _atr_adx_di(h, lo, c, ST_ATR_LEN)[0]
    ema200 = _ema(c, 200)
    st = supertrend_direction(h, lo, c, atr10)
    sig = np.zeros(len(c), dtype=np.int64)
    if len(c) > 1:
        flip_up = (st[1:] > 0) & (st[:-1] <= 0)
        flip_dn = (st[1:] < 0) & (st[:-1] >= 0)
        sig[1:] = np.where(flip_up & (c[1:] > ema200[1:]), 1, np.where(flip_dn & (c[1:] < ema200[1:]), -1, 0))
    sig[:MIN_BARS] = 0
    return {"close": c, "atr14": atr14, "ema200": ema200, "st": st, "signal": sig}


def closed_bars(bars: Sequence[dict[str, Any]], now_ts: float) -> list[dict[str, Any]]:
    """Drop synthetic bars and the still-forming bar."""
    return [b for b in bars if not b.get("synthetic") and int(b["time"]) + BAR_SEC <= now_ts]


def evaluate_latest(bars: Sequence[dict[str, Any]], now_ts: float) -> Optional[dict[str, Any]]:
    """The signal of the most recently closed 4h bar, or None. Returns the plan in price-distance terms."""
    rows = closed_bars(bars, now_ts)
    if len(rows) < MIN_BARS + 1:
        return None
    a = compute_arrays(rows)
    i = len(rows) - 1
    d = int(a["signal"][i])
    if d == 0:
        return None
    bar_ts = int(rows[i]["time"])
    age = now_ts - (bar_ts + BAR_SEC)
    atr = float(a["atr14"][i])
    if age > MAX_ENTRY_DELAY_SEC or not (atr > 0):
        return None
    direction = "BUY" if d == 1 else "SELL"
    close = float(a["close"][i])
    ema = float(a["ema200"][i])
    return {
        "engine": ENGINE_ID,
        "direction": direction,
        "bar_ts": bar_ts,
        "atr": atr,
        "sl_dist": SL_ATR * atr,
        "reason_tr": signal_reason_tr(d, close, ema),
    }


def signal_reason_tr(d: int, close: float, ema: float) -> str:
    """Why the engine fired, in the words of its own two rules (flip + 200-EMA side)."""
    return (
        f"Supertrend 4s {'yukarı' if d == 1 else 'aşağı'} döndü · fiyat 200 EMA'nın "
        f"{'üstünde' if close > ema else 'altında'} ({close:.6g} / {ema:.6g})"
    )


def plan_levels(entry: float, direction: str, sl_dist: float) -> dict[str, float]:
    d = 1.0 if direction == "BUY" else -1.0
    return {
        "stop_loss": entry - d * sl_dist,
        "tp1": entry + d * TP1_R * sl_dist,
        "tp2": entry + d * TP2_R * sl_dist,
    }


ROUNDTRIP_COST_FRAC = 0.0010  # crypto taker fees + spread, same as the research


def simulate_outcome(
    a: dict[str, np.ndarray], opens: np.ndarray, highs: np.ndarray, lows: np.ndarray, t: int
) -> Optional[dict[str, Any]]:
    """Replay one signal with the live exit plan on later closed 4h bars (stop-first, gap fills at the open).
    Returns None while the trade would still be open."""
    n = len(opens)
    if t + 1 >= n:
        return None
    d = int(a["signal"][t])
    risk = SL_ATR * float(a["atr14"][t])
    entry = float(opens[t + 1])
    sl = entry - d * risk
    banked, rem, half_done = 0.0, 1.0, False
    best = entry
    mfe = 0.0
    k_end = t + 1 + MAX_HOLD_BARS
    if k_end >= n:
        k_end_eff = n - 1
    else:
        k_end_eff = k_end
    exit_r: Optional[float] = None
    k = t + 1
    for k in range(t + 1, k_end_eff + 1):
        hk, lk, ok = float(highs[k]), float(lows[k]), float(opens[k])
        if (d == 1 and lk <= sl) or (d == -1 and hk >= sl):
            fill = (min(ok, sl) if d == 1 else max(ok, sl)) if k > t + 1 else sl
            exit_r = (fill - entry) * d / risk
            break
        fav = hk if d == 1 else lk
        mfe = max(mfe, (fav - entry) * d / risk)
        if not half_done and mfe >= TP1_R:
            half_done = True
            banked, rem = TP1_PART * TP1_R, 1.0 - TP1_PART
            sl = max(sl, entry) if d == 1 else min(sl, entry)
        if half_done and mfe >= TP2_R:
            exit_r = TP2_R
            break
        if half_done or mfe >= TP1_R:
            best = max(best, fav) if d == 1 else min(best, fav)
            trail = best - d * TRAIL_ATR * float(a["atr14"][k])
            sl = max(sl, trail) if d == 1 else min(sl, trail)
    if exit_r is None:
        if k_end >= n:
            return None  # still running on the newest bars
        exit_r = (float(a["close"][k_end]) - entry) * d / risk
    net_r = banked + rem * exit_r - ROUNDTRIP_COST_FRAC * entry / risk
    return {"net_r": round(net_r, 3), "half_taken": half_done}


def historical_signals(bars: Sequence[dict[str, Any]], now_ts: float) -> list[dict[str, Any]]:
    """Every Supertrend 4h signal in `bars` with its plan and, once finished, its result (in R, after costs)."""
    rows = closed_bars(bars, now_ts)
    if len(rows) < MIN_BARS + 2:
        return []
    a = compute_arrays(rows)
    o = np.array([float(b["open"]) for b in rows], dtype=np.float64)
    h = np.array([float(b["high"]) for b in rows], dtype=np.float64)
    lo = np.array([float(b["low"]) for b in rows], dtype=np.float64)
    out: list[dict[str, Any]] = []
    for t in np.nonzero(a["signal"])[0]:
        t = int(t)
        d = int(a["signal"][t])
        entry_ts = int(rows[t]["time"]) + BAR_SEC
        entry = float(o[t + 1]) if t + 1 < len(rows) else float(a["close"][t])
        lv = plan_levels(entry, "BUY" if d == 1 else "SELL", SL_ATR * float(a["atr14"][t]))
        res = simulate_outcome(a, o, h, lo, t)
        out.append(
            {
                "engine": ENGINE_ID,
                "direction": "BUY" if d == 1 else "SELL",
                "signal_bar_ts": int(rows[t]["time"]),
                "entry_ts": entry_ts,
                "entry_price": round(entry, 8),
                "stop_loss": round(lv["stop_loss"], 8),
                "tp1": round(lv["tp1"], 8),
                "outcome": "OPEN" if res is None else ("WIN" if res["net_r"] > 0 else "LOSS"),
                "net_r": None if res is None else res["net_r"],
                "reason_tr": signal_reason_tr(d, float(a["close"][t]), float(a["ema200"][t])),
            }
        )
    return out


def filter_against_trend(
    signals: Sequence[dict[str, Any]], bars_4h: Sequence[dict[str, Any]], signal_tf_sec: int, now_ts: float
) -> tuple[list[dict[str, Any]], int]:
    """Drop chart signals that go against the Supertrend 4h trend at the moment they were given.

    The trend is that of the last 4h bar already closed when the signal bar closed (no lookahead). On Binance
    spot, 9 crypto pairs, 2025 and 2026, NFI signals against this trend did worse than those with it in 5 of 6
    timeframe-year cells. Signals the filter cannot judge (no 4h history yet, Supertrend still warming up) are
    kept. Returns (kept signals, number hidden)."""
    rows = closed_bars(bars_4h, now_ts)
    if len(rows) < MIN_BARS + 1:
        return list(signals), 0
    st = compute_arrays(rows)["st"]
    closes_at = np.array([int(b["time"]) + BAR_SEC for b in rows], dtype=np.int64)
    kept: list[dict[str, Any]] = []
    hidden = 0
    for s in signals:
        signal_close = int(s["bar_ts"]) + int(signal_tf_sec)
        j = int(np.searchsorted(closes_at, signal_close, side="right")) - 1
        if j < MIN_BARS:
            kept.append(s)
            continue
        want = 1 if str(s.get("direction", "")).upper() == "BUY" else -1
        if int(st[j]) == want:
            kept.append(s)
        else:
            hidden += 1
    return kept, hidden
