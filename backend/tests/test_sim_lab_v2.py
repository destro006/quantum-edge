"""Focused regression tests for Simulation & 72H Autonomous Lab v2."""

from __future__ import annotations

import json
import time
import pytest

from app.brain.meta_learner import brain_service
from app.brain.signal_learner import SignalSelfLearningEngine
from app.database import get_db, init_db
from app.i18n import localize_sim_state
from app.market.feed import market_feed
from app.market.instruments import INSTRUMENTS, get_instrument
from app.models import TickSnapshot
from app.simulation.engine import MarketContext
from app.simulation.service import SimulationService


@pytest.mark.asyncio
async def test_sim_lab_v2_full_17_pair_universe_and_turkish_state():
    svc = SimulationService()
    state = localize_sim_state(svc.build_state(full=True), "tr")

    assert len(INSTRUMENTS) == 17
    elite = state["elite_pairs"]
    standby = state["standby_pairs"]
    assert len(elite) + len(standby) == 17

    counts = state["universe_counts"]
    assert counts["total_pairs"] == 17
    assert (
        counts["locked_count"]
        + counts["candidate_count"]
        + counts["open_waiting_count"]
        + counts["closed_count"]
        == 17
    )

    # Zero $100,000 copy or English placeholder strings
    serialized = json.dumps(state, ensure_ascii=False)
    assert "100,000" not in serialized
    assert "No positions or elite pairs yet" not in serialized
    assert state["books"]["TRIAL"]["starting_equity"] == 100.0
    assert state["books"]["MANUAL"]["starting_equity"] == 100.0
    assert len(state["equity_curves"]["TRIAL"]) >= 2
    assert len(state["equity_curves"]["MANUAL"]) >= 2
    assert isinstance(state["news_meter"]["catalysts"], list)


@pytest.mark.asyncio
async def test_signal_simulator_unified_with_brain_v8_lessons_and_17_pairs():
    eng = SignalSelfLearningEngine()
    orig_cache = list(brain_service.lessons_cache)
    orig_total = brain_service.total_lessons
    try:
        seeded_lessons = []
        for i in range(36):
            sym = "BTC/USDT" if i % 2 == 0 else "XAUUSD"
            st = ("SCALP", "INTRADAY", "SWING")[i % 3]
            is_loss_hour = sym == "BTC/USDT" and (i % 4 != 0)
            pnl_r = -1.0 if is_loss_hour else 2.2
            seeded_lessons.append(
                {
                    "id": f"v8-lsn-{i}",
                    "symbol": sym,
                    "style": st,
                    "regime": "HIGH_VOL_TREND",
                    "direction": "BUY",
                    "pnl_r": pnl_r,
                    "mfe_r": 0.92 if pnl_r < 0 else 2.4,
                    "mae_r": 1.0 if pnl_r < 0 else 0.25,
                    "adx": 24.0,
                    "chop": 41.0,
                    "utc_hour": 3 if sym == "BTC/USDT" else 14,
                    "created_at": f"2026-11-28T06:{i:02d}:00+00:00",
                }
            )
        brain_service.lessons_cache = seeded_lessons
        brain_service.total_lessons = 716

        rep = eng.build_report()
        assert len(rep["by_pair"]) == 17
        assert len(rep["by_style"]) == 3
        assert rep["total_lessons_count"] >= 716
        assert len(rep["ai_lessons"]) == 30
        assert len(rep["active_calibrations"]) > 0
        assert len(rep["equity_curve"]) >= 2
        assert rep["equity_curve"][0]["equity"] == 100.0
    finally:
        brain_service.lessons_cache = orig_cache
        brain_service.total_lessons = orig_total


@pytest.mark.asyncio
async def test_quick_enter_25_usd_opens_manual_sim_only_with_strict_workspace_isolation(monkeypatch):
    svc = SimulationService()
    spec = get_instrument("BTC/USDT")
    now_ms = int(time.time() * 1000)
    fake_tick = TickSnapshot(
        symbol="BTC/USDT",
        price=95000.0,
        bid=94999.0,
        ask=95001.0,
        spread_pips=2.0,
        change_24h_pct=1.2,
        volume_24h=100000.0,
        timestamp=now_ms,
        status="LIVE",
        market_open=True,
    )
    monkeypatch.setattr(market_feed, "data_source", lambda _s: "BINANCE_WS")
    svc.sim.contexts["BTC/USDT"] = MarketContext(
        atr=450.0,
        ema20=94800.0,
        swing_low=94200.0,
        swing_high=95800.0,
        rsi=56.0,
        delta_z=0.5,
        updated_ts=time.time(),
        atr_median=420.0,
    )

    async def _noop_save():
        return None

    async def _noop_broadcast():
        return None

    async def _fake_latest_tick(_sym: str):
        return fake_tick

    monkeypatch.setattr(svc, "save", _noop_save)
    monkeypatch.setattr(svc, "broadcast_live", _noop_broadcast)
    monkeypatch.setattr(market_feed, "is_tradeable", lambda _s, allow_delayed=True: (True, "LIVE"))
    monkeypatch.setattr(market_feed, "get_latest_tick", _fake_latest_tick)

    await init_db()
    conn = await get_db()
    try:
        cur = await conn.execute("SELECT COUNT(*) AS cnt FROM trades WHERE status = 'OPEN'")
        row = await cur.fetchone()
        pro_before = int(row["cnt"]) if row else 0
    finally:
        await conn.close()

    # Editable starting capital ($1 min, $250 test)
    await svc.set_starting_capital(250.0, book="ALL")
    assert svc.sim.books["MANUAL"].starting_equity == 250.0
    assert svc.sim.books["TRIAL"].starting_equity == 250.0

    pos = await svc.quick_enter("BTC/USDT", leverage=3, budget_usd=25.0, direction="BUY")
    assert pos.book == "MANUAL"
    assert pos.symbol == "BTC/USDT"
    assert pos.status == "OPEN"
    assert abs(pos.margin_used - 25.0) <= 5.0
    assert len(svc.sim.books["MANUAL"].positions) == 1
    assert len(svc.sim.books["TRIAL"].positions) == 0

    # Strict 3-workspace isolation: Pro / Personal real trades table stays untouched
    conn2 = await get_db()
    try:
        cur2 = await conn2.execute("SELECT COUNT(*) AS cnt FROM trades WHERE status = 'OPEN'")
        row2 = await cur2.fetchone()
        pro_after = int(row2["cnt"]) if row2 else 0
    finally:
        await conn2.close()
    assert pro_after == pro_before
