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
        "reason_tr": (
            f"Supertrend 4s {'yukarı' if d == 1 else 'aşağı'} döndü · fiyat 200 EMA'nın "
            f"{'üstünde' if close > ema else 'altında'} ({close:.6g} / {ema:.6g})"
        ),
    }


def plan_levels(entry: float, direction: str, sl_dist: float) -> dict[str, float]:
    d = 1.0 if direction == "BUY" else -1.0
    return {
        "stop_loss": entry - d * sl_dist,
        "tp1": entry + d * TP1_R * sl_dist,
        "tp2": entry + d * TP2_R * sl_dist,
    }
