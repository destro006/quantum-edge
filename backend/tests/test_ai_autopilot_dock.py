"""
Targeted Integration Tests for Master `🤖 AI Otopilot` & Right-Side `🤖 AI İşlem` Controller:
1. Strict 3-Workspace Isolation (`PRO` & `PERSONAL` return `NEEDS_BROKER` when no live broker
   is connected; `TEST` activates immediately and executes against `/test` `$100` virtual portfolio).
2. Persistence in `quantum_brain.db` across `AIAutopilotController` reloads & preset/custom rule updates.
3. 1-Second Trained-Brain v8 execution cycle + Panic Close (`POST /api/autopilot/panic-close`).
"""

from __future__ import annotations

import asyncio
import time
from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from app.autopilot.router import router as autopilot_router
from app.autopilot.service import AIAutopilotController
from app.market.feed import market_feed
from app.models import TickSnapshot


def test_ai_autopilot_workspace_isolation_persistence_and_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    app = FastAPI()
    app.include_router(autopilot_router)
    client = TestClient(app)

    # 1. PRO and PERSONAL scopes must enforce Real-Broker Safety (`NEEDS_BROKER` when unlinked)
    r_pro_toggle = client.post("/api/autopilot/toggle", json={"scope": "PRO", "enabled": True})
    assert r_pro_toggle.status_code == 200
    pro_body = r_pro_toggle.json()
    assert pro_body["status"] == "NEEDS_BROKER"
    assert pro_body["config"]["enabled"] is False
    assert "prompt_tr" in pro_body

    r_pers_toggle = client.post("/api/autopilot/toggle", json={"scope": "PERSONAL", "enabled": True})
    assert r_pers_toggle.status_code == 200
    pers_body = r_pers_toggle.json()
    assert pers_body["status"] == "NEEDS_BROKER"
    assert pers_body["config"]["enabled"] is False

    # 2. Configure Right-Side `🤖 AI İşlem` rules on `TEST` scope & verify SQLite persistence
    r_cfg = client.put(
        "/api/autopilot/config",
        json={
            "scope": "TEST",
            "intelligence_preset": "ACTIVE",
            "sizing_unit": "USD",
            "stake_usd": 25.0,
            "max_stake_usd": 45.0,
            "leverage": 3,
            "ai_dynamic_sizing": True,
            "ai_auto_leverage": True,
            "universe_mode": "CRYPTO_ONLY",
            "allowed_styles": ["SCALP", "INTRADAY"],
            "direction_mode": "BOTH",
            "daily_max_loss_usd": 18.0,
        },
    )
    assert r_cfg.status_code == 200
    cfg_data = r_cfg.json()["config"]
    assert cfg_data["intelligence_preset"] == "ACTIVE"
    from app.autopilot.service import PRESET_THRESHOLDS

    assert cfg_data["min_confluence_score"] == PRESET_THRESHOLDS["ACTIVE"]["min_confluence_score"]
    assert cfg_data["stake_usd"] == 25.0
    assert cfg_data["daily_max_loss_usd"] == 18.0

    # Reload fresh controller instance from `quantum_brain.db` to prove disk persistence
    fresh_ctrl = AIAutopilotController()
    loaded_from_disk = asyncio.run(fresh_ctrl.get_config("TEST"))
    assert loaded_from_disk.stake_usd == 25.0
    r_reload = client.get("/api/autopilot/config?scope=TEST")
    assert r_reload.status_code == 200
    assert r_reload.json()["config"]["stake_usd"] == 25.0

    # 3. Seed a live 24/7 BTC/USDT tick + 30 rising candles so Trained Brain v8 opens a `/test` trade
    from app.database import ring_store

    now_sec = int(time.time())
    base_ts = now_sec - 30 * 300
    bars = []
    px = 92000.0
    for i in range(30):
        o = px
        c = px + 65.0
        bars.append({"time": base_ts + i * 300, "open": o, "high": c + 20.0, "low": o - 15.0, "close": c, "volume": 120.0})
        px = c
    ring_store.set_candles("BTC/USDT", "5m", bars)
    btc_tick = TickSnapshot(
        symbol="BTC/USDT",
        price=px,
        bid=px - 0.5,
        ask=px + 0.5,
        spread_pips=1.0,
        volume_24h=25000.0,
        change_24h_pct=2.1,
        timestamp=now_sec,
        source="BINANCE_WS",
        status="LIVE",
        market_open=True,
    )

    async def _fake_get_latest_tick(sym: str) -> TickSnapshot | None:
        return btc_tick if sym == "BTC/USDT" else None

    monkeypatch.setattr(market_feed, "latest_ticks", lambda: [btc_tick])
    monkeypatch.setattr(market_feed, "get_latest_tick", _fake_get_latest_tick)

    # Lower min_ml_win_prob via CUSTOM so cold-start Brain v8 executes deterministically
    client.put(
        "/api/autopilot/config",
        json={
            "scope": "TEST",
            "intelligence_preset": "CUSTOM",
            "min_confluence_score": 48.0,
            "min_ml_win_prob": 45.0,
            "min_net_rr": 1.3,
        },
    )

    r_test_on = client.post("/api/autopilot/toggle", json={"scope": "TEST", "enabled": True})
    assert r_test_on.status_code == 200
    test_body = r_test_on.json()
    assert test_body["status"] == "ACTIVE"
    assert test_body["config"]["enabled"] is True
    assert len(test_body["decision_feed"]) >= 1

    # 4. Panic Close immediately closes open `/test` positions and disables autopilot
    r_panic = client.post("/api/autopilot/panic-close", json={"scope": "TEST", "disable_autopilot": True})
    assert r_panic.status_code == 200
    panic_body = r_panic.json()
    assert panic_body["config"]["enabled"] is False
    assert panic_body["runtime"]["open_ai_count"] == 0
