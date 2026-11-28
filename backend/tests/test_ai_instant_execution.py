"""Automated tests for 1-Tap Instant AI-Level Execution (`⚡ AI Seviyeleriyle Hemen AL / SAT`) & Quantum Uzman."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

from httpx import ASGITransport, AsyncClient
import pytest

from app import config
from app.assistant.executor import compute_directional_ai_levels
from app.brain.meta_learner import brain_service
from app.brain.storage import BrainStorage
from app.database import init_db
from app.execution.paper_broker import paper_broker
from app.main import app
from app.market.feed import market_feed
from app.market.providers.base import Quote
from app.models import TickSnapshot
from app.personal.service import personal_service
from app.simulation.test_workspace import test_workspace_service


def _make_bars(count: int = 120, base: float = 3655.0) -> list[dict[str, Any]]:
    t0 = int(time.time()) - count * 300
    bars: list[dict[str, Any]] = []
    for i in range(count):
        c = round(base + (i - count) * 0.06 + ((i % 4) - 1.5) * 0.5, 2)
        o = round(c - 0.35, 2)
        bars.append(
            {
                "time": t0 + i * 300,
                "open": o,
                "high": round(max(o, c) + 1.4, 2),
                "low": round(min(o, c) - 1.3, 2),
                "close": c,
                "volume": 1200.0 + i,
            }
        )
    return bars


def test_directional_ai_level_mirroring_guarantees_strict_geometry() -> None:
    # 1. AI preview levels are Long-oriented (3645 < 3655 < 3665.95 < 3682.50), user taps SELL at Bid=3654.80
    sell_lv = compute_directional_ai_levels(
        direction="SELL",
        live_entry=3654.80,
        ai_sl=3645.94,
        ai_tp1=3665.95,
        ai_tp2=3682.50,
        decimals=2,
        ai_ref_entry=3655.00,
    )
    assert sell_lv["tp2"] < sell_lv["tp1"] < sell_lv["entry"] < sell_lv["sl"], sell_lv
    assert sell_lv["sl"] == round(3654.80 + (3655.00 - 3645.94), 2)
    assert sell_lv["tp1"] == round(3654.80 - (3665.95 - 3655.00), 2)

    # 2. Same Long-oriented AI preview levels, user taps BUY at Ask=3655.00 -> exact AI levels!
    buy_lv = compute_directional_ai_levels(
        direction="BUY",
        live_entry=3655.00,
        ai_sl=3645.94,
        ai_tp1=3665.95,
        ai_tp2=3682.50,
        decimals=2,
        ai_ref_entry=3655.00,
    )
    assert buy_lv["sl"] < buy_lv["entry"] < buy_lv["tp1"] < buy_lv["tp2"], buy_lv
    assert buy_lv["sl"] == 3645.94
    assert buy_lv["tp1"] == 3665.95
    assert buy_lv["tp2"] == 3682.50

    # 3. Short-oriented FX AI preview levels (1.08700 > 1.08500 > 1.08200 > 1.07900), user taps BUY at Ask=1.08510
    fx_buy = compute_directional_ai_levels(
        direction="BUY",
        live_entry=1.08510,
        ai_sl=1.08700,
        ai_tp1=1.08200,
        ai_tp2=1.07900,
        decimals=5,
        ai_ref_entry=1.08500,
    )
    assert fx_buy["sl"] < fx_buy["entry"] < fx_buy["tp1"] < fx_buy["tp2"], fx_buy


@pytest.mark.asyncio
async def test_quantum_uzman_executes_ai_level_voice_and_text_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config.settings, "database_path", str(tmp_path / "ai_exec_pro.db"))
    monkeypatch.setattr(config.settings, "data_dir", str(tmp_path))
    monkeypatch.setattr(config.settings, "database_url", "")
    monkeypatch.setattr(config.settings, "groq_api_key", "")
    monkeypatch.setattr(config.settings, "gemini_api_key", "")
    monkeypatch.setattr(config.settings, "allow_live_broker_orders", False)

    await init_db()
    paper_broker._invalidate_caches()

    st = BrainStorage(db_path=str(tmp_path / "ai_exec_brain.db"), database_url="")
    await st.init()
    old_storage = brain_service.storage
    orig_quar = set(brain_service.pruner.quarantined_set)
    brain_service.storage = st
    brain_service.pruner.quarantined_set.discard("XAUUSD")
    personal_service._config_cache = None
    test_workspace_service._config_cache = None

    now = time.time()
    bars = _make_bars(120, base=3655.0)
    market_feed.owner["XAUUSD"] = "spot"
    market_feed.providers()["spot"].health.mark_ok()
    market_feed.quotes["XAUUSD"] = Quote(
        symbol="XAUUSD",
        price=3655.0,
        bid=3654.85,
        ask=3655.15,
        change_pct=0.5,
        volume_24h=22000.0,
        quote_ts=now,
        received_ts=now,
        provider="spot",
        provider_label="SWISSQUOTE SPOT",
        provider_symbol="XAUUSD",
        is_fallback=False,
        is_spot=True,
    )

    async def _fake_candles(sym: str, tf: str = "5m") -> list[dict[str, Any]]:
        return bars

    async def _fake_tick(sym: str) -> TickSnapshot:
        return TickSnapshot(
            symbol=sym,
            price=3655.0,
            bid=3654.85,
            ask=3655.15,
            spread_pips=0.3,
            change_24h_pct=0.5,
            volume_24h=22000.0,
            timestamp=int(time.time()),
            source="SWISSQUOTE SPOT",
            status="LIVE",
        )

    monkeypatch.setattr(market_feed, "ensure_candles", _fake_candles)
    monkeypatch.setattr(market_feed, "get_latest_tick", _fake_tick)
    monkeypatch.setattr(market_feed, "latest_ticks", lambda: [])

    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            # 1. "AI seviyeleriyle hemen 0.02 lot al" -> opens 0.02 Lot BUY with exact AI SL/TP1/TP2
            r_buy = await client.post(
                "/api/assistant/command",
                json={
                    "prompt": "AI seviyeleriyle hemen 0.02 lot al",
                    "ui_context": {
                        "route": "/test",
                        "workspace": "TEST",
                        "symbol": "XAUUSD",
                        "timeframe": "5m",
                    },
                },
            )
            assert r_buy.status_code == 200, r_buy.text
            b_buy = r_buy.json()
            assert b_buy["mode"] == "EXECUTED"
            assert any("AI Seviyeleriyle" in a["label_tr"] for a in b_buy["actions"])

            # 2. "AI değerleriyle sell aç" -> mirrors AI distances cleanly so TP2 < TP1 < Entry < SL
            r_sell = await client.post(
                "/api/assistant/command",
                json={
                    "prompt": "AI değerleriyle 0.03 lot sell aç",
                    "ui_context": {
                        "route": "/test",
                        "workspace": "TEST",
                        "symbol": "XAUUSD",
                        "timeframe": "5m",
                    },
                },
            )
            assert r_sell.status_code == 200, r_sell.text
            b_sell = r_sell.json()
            assert b_sell["mode"] == "EXECUTED"

            st_resp = await client.get("/api/test-workspace/state")
            open_trades = st_resp.json()["open_trades"]
            assert len(open_trades) == 2

            buy_tr = next(t for t in open_trades if t["direction"] == "BUY")
            sell_tr = next(t for t in open_trades if t["direction"] == "SELL")
            assert buy_tr["lot_size"] == 0.02
            assert buy_tr["stop_loss"] < buy_tr["entry_price"] < buy_tr["tp1"] < buy_tr["tp2"]

            assert sell_tr["lot_size"] == 0.03
            assert sell_tr["tp2"] < sell_tr["tp1"] < sell_tr["entry_price"] < sell_tr["stop_loss"]
    finally:
        brain_service.storage = old_storage
        brain_service.pruner.quarantined_set = orig_quar
        personal_service._config_cache = None
        test_workspace_service._config_cache = None
        await st.close()
