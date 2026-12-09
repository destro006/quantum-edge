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


# ----------------------------------------------------------------------------- NFI weighted-confluence challenger
def test_confluence_score_keeps_hard_guards_absolute() -> None:
    from app.quant import nfi_confluence as nc

    assert nc.score([]) == 100 and nc.takes([])
    assert nc.score(["PUMP"]) is None and not nc.takes(["PUMP"]) and not nc.takes(["DUMP", "CHOP"])
    assert not nc.takes(["RETIRED"])
    assert nc.takes(["CHOP"]) and nc.takes(["COOLDOWN"]) and nc.takes(["FEE"])  # one soft guard: 75 / 80 / 70
    assert nc.takes(["CHOP", "COOLDOWN"])  # 55: the bar
    assert not nc.takes(["FEE", "CHOP"]) and not nc.takes(["FEE", "COOLDOWN"])  # 45 / 50
    assert nc.verdict(20, 1.5, 1.4, 1.2) == "MEASURING"
    assert nc.verdict(150, 1.1, 1.3, 1.2) == "PROMOTE"
    assert nc.verdict(150, 0.9, 1.3, 1.2) == "REJECT" and nc.verdict(150, 1.1, 1.1, 1.2) == "REJECT"
    assert nc.verdict(150, 1.1, 1.3, 1.2, days=10) == "MEASURING"  # not enough forward time yet


def test_shadow_report_measures_the_challenger(tmp_path: Any) -> None:
    from app.market import meta_shadow as ms

    db = tmp_path / "s.db"
    conn = ms._connect(db)
    rows = [  # (guards, current_take, net_r)
        ("", 1, 1.0), ("", 1, -1.0), ("CHOP", 0, 0.5), ("COOLDOWN", 0, -1.0), ("PUMP", 0, 2.0), ("FEE,CHOP", 0, 3.0),
    ]
    from app.quant import nfi_confluence as nc

    t0 = nc.REGISTERED_TS
    for i, (g, cur, r) in enumerate(rows):
        conn.execute("INSERT INTO meta_shadow VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                     ("BTC/USDT", "1h", t0 + 3600 * i, "SELL", "S1", g, 0.5, 0, cur, "WIN" if r > 0 else "LOSS", r, "v1", "2026-12-07", "2026-12-07"))
    # not evidence: a back-filled candidate from before the rule was fixed, and gold (its soft guards protect)
    conn.execute("INSERT INTO meta_shadow VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                 ("BTC/USDT", "1h", t0 - 3600, "SELL", "S1", "CHOP", 0.5, 0, 0, "WIN", 5.0, "v1", "2026-12-02", "2026-12-02"))
    conn.execute("INSERT INTO meta_shadow VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                 ("XAUUSD", "1h", t0 + 60, "SELL", "S1", "CHOP", 0.5, 0, 0, "WIN", 5.0, "v1", "2026-12-07", "2026-12-07"))
    conn.commit()
    conn.close()
    ch = ms.report_sync(path=db)["nfi_confluence_challenger"]
    assert ch["challenger"]["count"] == 4  # the 2 current + CHOP + COOLDOWN; PUMP and FEE+CHOP stay out
    assert ch["extra_only"]["count"] == 2 and ch["extra_only"]["net_r"] == -0.5
    assert ch["current"]["count"] == 2 and ch["verdict"] == "MEASURING"
    assert ch["current_breakdown"]["by_timeframe_direction"]["1h SELL"]["count"] == 2


def test_confluence_rule_never_applies_to_gold() -> None:
    """Even while the rule is switched on, gold keeps every NFI guard (its soft guards protect)."""
    import inspect

    from app.quant import alpha_v9

    src = inspect.getsource(alpha_v9.compute_causal_quant_v9_arrays)
    assert 'confluence=None if str(asset_class).upper() == "CRYPTO" else False' in src
