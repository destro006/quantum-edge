"""Pivot candidates on the forming candle follow the closed-candle trend: no counter-trend "ADAY SAT" on a clear
uptrend (or "ADAY AL" on a downtrend), while trend-aligned pivot reclaims still show. The NFI pump / dump guards
are untouched."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from app.quant import nfi_freqcore_v12 as nfi
from app.quant.crypto_orderflow import build_forming_bar_candidate_preview, closed_trend_bias

SPEC = SimpleNamespace(pip_size=0.01, decimals=2)


def _trend(step: float, n: int = 120, start: float = 100.0) -> list[dict[str, Any]]:
    out, px = [], start
    for i in range(n):
        o = px
        px = px + step + (0.15 if i % 2 else -0.15)  # a steady trend with small wiggles
        out.append({"time": 1_700_000_000 + i * 900, "open": o, "high": max(o, px) + 0.2, "low": min(o, px) - 0.2, "close": px})
    return out


def _forming(closed: list[dict[str, Any]], high: float, low: float, close: float) -> dict[str, Any]:
    return {"time": closed[-1]["time"] + 900, "open": closed[-1]["close"], "high": high, "low": low, "close": close}


def test_trend_bias_from_closed_candles() -> None:
    assert closed_trend_bias(_trend(+0.5)) == "BUY"
    assert closed_trend_bias(_trend(-0.5)) == "SELL"
    assert closed_trend_bias(_trend(+0.5)[:30]) == "NEUTRAL"  # too little history to call a trend


def test_uptrend_blocks_the_counter_trend_sell_candidate_but_keeps_the_buy_reclaim() -> None:
    up = _trend(+0.5)
    hi12 = max(b["high"] for b in up[-12:])
    lo12 = min(b["low"] for b in up[-12:])
    # wick above the 12-bar high and back below it: an SFP "SELL" candidate -> not shown on an uptrend
    sweep_top = _forming(up, hi12 + 1.0, up[-1]["close"] - 0.3, hi12 - 0.2)
    assert build_forming_bar_candidate_preview(sweep_top, up, SPEC, "15m", 300) is None
    # pullback below the 12-bar low and reclaimed (pivot / demand retest) -> BUY candidate with levels
    reclaim = _forming(up, up[-1]["close"], lo12 - 1.0, lo12 + 0.3)
    cand = build_forming_bar_candidate_preview(reclaim, up, SPEC, "15m", 300)
    assert cand is not None and cand["direction"] == "BUY" and cand["bias"] == "BUY"
    assert cand["sl_price"] < cand["entry_price"] < cand["tp1_price"] < cand["tp2_price"]
    assert "kapanış" in cand["stage_tr"]


def test_downtrend_is_the_mirror_image() -> None:
    dn = _trend(-0.5, start=200.0)
    hi12 = max(b["high"] for b in dn[-12:])
    lo12 = min(b["low"] for b in dn[-12:])
    sweep_bottom = _forming(dn, dn[-1]["close"] + 0.3, lo12 - 1.0, lo12 + 0.2)
    assert build_forming_bar_candidate_preview(sweep_bottom, dn, SPEC, "15m", 300) is None
    reject_top = _forming(dn, hi12 + 1.0, dn[-1]["close"], hi12 - 0.3)
    cand = build_forming_bar_candidate_preview(reject_top, dn, SPEC, "15m", 300)
    assert cand is not None and cand["direction"] == "SELL"


def test_pump_and_dump_guards_are_still_in_the_core() -> None:
    """The NFI vetoes this change must not touch: still defined and still distinct bits."""
    assert nfi.VETO_PUMP and nfi.VETO_DUMP and nfi.VETO_PUMP != nfi.VETO_DUMP
