"""Isolation and persistence tests for the /ozel Personal Client Workspace."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from app import config
from app.brain.meta_learner import brain_service
from app.brain.storage import BrainStorage
from app.database import init_db
from app.execution.paper_broker import paper_broker
from app.market.feed import market_feed
from app.models import TickSnapshot
from app.personal.service import DEFAULT_PERSONAL_PAIRS, PersonalWorkspaceService


def _make_bars(n: int = 120, base: float = 2700.0) -> list[dict[str, Any]]:
    rng = np.random.default_rng(7)
    start = int(datetime(2026, 9, 1, 8, 0, tzinfo=timezone.utc).timestamp())
    px = base
    bars: list[dict[str, Any]] = []
    for i in range(n):
        c = px * (1.0 + 0.0005 + float(rng.normal(0.0, 0.0018)))
        h = max(px, c) + base * 0.0009
        l = min(px, c) - base * 0.0008
        bars.append(
            {
                "time": start + i * 300,
                "open": round(px, 2),
                "high": round(h, 2),
                "low": round(l, 2),
                "close": round(c, 2),
                "volume": 950.0,
            }
        )
        px = c
    return bars


def _make_tick(symbol: str, price: float, change_24h_pct: float = 0.45) -> TickSnapshot:
    return TickSnapshot(
        symbol=symbol,
        price=price,
        bid=round(price - 0.15, 2),
        ask=round(price + 0.15, 2),
        spread_pips=3.0,
        change_24h_pct=change_24h_pct,
        volume_24h=100000.0,
        timestamp=int(datetime(2026, 9, 1, 12, 0, tzinfo=timezone.utc).timestamp()),
        status="LIVE",
        source="TEST_SPOT",
    )


@pytest.mark.asyncio
async def test_personal_config_persistence_and_pro_engine_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config.settings, "database_path", str(tmp_path / "pro_paper.db"))
    await init_db()
    paper_broker._invalidate_caches()

    storage = BrainStorage(db_path=str(tmp_path / "personal_iso.db"), database_url="")
    await storage.init()
    try:
        svc = PersonalWorkspaceService(storage=storage)
        cfg = await svc.get_config()
        assert cfg["enabled_pairs"] == DEFAULT_PERSONAL_PAIRS
        assert cfg["default_symbol"] == "XAUUSD"
        assert cfg["default_timeframe"] == "5m"
        assert cfg["autonomous_mode"] is False
        assert cfg["max_leverage"] <= 5

        pro_open_before = len(await paper_broker.list_positions("OPEN"))
        pro_brain_ver_before = brain_service.brain_version

        # Leverage > 5 must be clamped to safe 5x cap; updates persist independently
        updated = await svc.update_config(
            {
                "enabled_pairs": ["XAUUSD", "ETH/USDT"],
                "autonomous_mode": True,
                "max_leverage": 20,
                "risk_pct": 1.25,
                "execution_mode": "PAPER",
            }
        )
        assert updated["enabled_pairs"] == ["XAUUSD", "ETH/USDT"]
        assert updated["autonomous_mode"] is True
        assert updated["max_leverage"] == 5
        assert updated["risk_pct"] == 1.25

        # Fresh service instance loads persisted config without reset
        svc_reloaded = PersonalWorkspaceService(storage=storage)
        reloaded_cfg = await svc_reloaded.get_config()
        assert reloaded_cfg["autonomous_mode"] is True
        assert reloaded_cfg["enabled_pairs"] == ["XAUUSD", "ETH/USDT"]
        assert reloaded_cfg["max_leverage"] == 5

        # Pro engine untouched
        assert len(await paper_broker.list_positions("OPEN")) == pro_open_before
        assert brain_service.brain_version == pro_brain_ver_before
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_personal_chart_signals_permanent_and_non_deleting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage = BrainStorage(db_path=str(tmp_path / "personal_sigs.db"), database_url="")
    await storage.init()
    try:
        bars = _make_bars(120, base=2700.0)
        last_close = float(bars[-1]["close"])

        async def _fake_ensure_candles(symbol: str, tf: str = "5m") -> list[dict[str, Any]]:
            return bars

        async def _fake_latest_tick(symbol: str) -> TickSnapshot:
            return _make_tick(symbol, last_close, 0.45)

        monkeypatch.setattr(market_feed, "ensure_candles", _fake_ensure_candles)
        monkeypatch.setattr(market_feed, "get_latest_tick", _fake_latest_tick)

        svc = PersonalWorkspaceService(storage=storage)
        first = await svc.get_chart_signals("XAUUSD", "5m")
        first_markers = first["markers"]
        assert len(first_markers) >= 1

        # Insert an explicit LIVE active signal and verify resolving never deletes any markers
        active_sig = {
            "id": "psig-test-active",
            "symbol": "XAUUSD",
            "timeframe": "5m",
            "direction": "BUY",
            "trigger_time": int(bars[-2]["time"]),
            "entry_price": last_close,
            "sl_price": round(last_close - 10.0, 2),
            "tp1_price": round(last_close + 16.5, 2),
            "tp2_price": round(last_close + 27.5, 2),
            "status": "ACTIVE",
            "outcome_r": 0.0,
            "source": "LIVE",
            "created_at": "2026-09-01T12:00:00Z",
        }
        await storage.upsert_personal_chart_signals([active_sig])

        async def _fake_tp2_tick(symbol: str) -> TickSnapshot:
            return _make_tick(symbol, round(last_close + 30.0, 2), 1.2)

        monkeypatch.setattr(market_feed, "get_latest_tick", _fake_tp2_tick)
        second = await svc.get_chart_signals("XAUUSD", "5m")
        resolved_sig = next((m for m in second["markers"] if m["id"] == "psig-test-active"), None)
        assert resolved_sig is not None
        assert resolved_sig["status"] == "TP2_HIT"
        assert float(resolved_sig["outcome_r"]) >= 2.5
        assert len(second["markers"]) >= len(first_markers) + 1
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_personal_manual_order_and_scoped_walk_forward(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config.settings, "database_path", str(tmp_path / "pro_paper_2.db"))
    await init_db()
    paper_broker._invalidate_caches()

    storage = BrainStorage(db_path=str(tmp_path / "personal_trades.db"), database_url="")
    await storage.init()
    try:
        bars = _make_bars(150, base=2750.0)
        last_close = float(bars[-1]["close"])
        tick_obj = _make_tick("XAUUSD", last_close, 0.25)

        async def _fake_ensure_candles(symbol: str, tf: str = "5m") -> list[dict[str, Any]]:
            return bars

        async def _fake_latest_tick(symbol: str) -> TickSnapshot:
            return tick_obj.model_copy(update={"symbol": symbol})

        monkeypatch.setattr(market_feed, "ensure_candles", _fake_ensure_candles)
        monkeypatch.setattr(market_feed, "get_latest_tick", _fake_latest_tick)
        monkeypatch.setattr(market_feed, "latest_ticks", lambda: [tick_obj])

        svc = PersonalWorkspaceService(storage=storage)
        await svc.update_config({"enabled_pairs": ["XAUUSD"], "max_leverage": 3})

        pro_positions_before = {p.id for p in await paper_broker.list_positions("ALL")}
        trade = await svc.place_order("XAUUSD", "BUY", timeframe="5m", is_auto=False)
        assert trade["symbol"] == "XAUUSD"
        assert trade["leverage"] <= 5.0
        assert trade["status"] == "OPEN"
        assert {p.id for p in await paper_broker.list_positions("ALL")} == pro_positions_before

        # Auto order on non-enabled pair is rejected
        with pytest.raises(ValueError):
            await svc.place_order("EURUSD", "BUY", timeframe="5m", is_auto=True)

        closed = await svc.close_order(trade["id"])
        assert closed is not None
        assert closed["status"] == "CLOSED"

        # Scoped test evaluates strictly enabled_pairs (only XAUUSD here)
        from app.brain.candle_vault import candle_vault

        monkeypatch.setattr(candle_vault, "get_bars_columnar_sync", lambda *_a, **_kw: None)
        test_res = await svc.run_scoped_test("15m")
        assert test_res["symbols"] == ["XAUUSD"]
        assert len(test_res["pairs"]) == 1
        assert test_res["pairs"][0]["symbol"] == "XAUUSD"

        latest_loaded = await storage.load_latest_personal_test_run()
        assert latest_loaded is not None
        assert latest_loaded["id"] == test_res["id"]
    finally:
        await storage.close()
