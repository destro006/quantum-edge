"""On the test account one setting decides which engines may open trades: with the test trader on Supertrend 4h
only, the NFI-based autopilot opens nothing new there (it still manages its open positions)."""

from __future__ import annotations

from typing import Any

import pytest

from app.autopilot.service import AIAutopilotConfig, autopilot_service
from app.simulation.test_workspace import test_workspace_service


async def _cycle(monkeypatch: pytest.MonkeyPatch, engine: str) -> tuple[dict[str, Any], list[str]]:
    calls: list[str] = []
    cfg = AIAutopilotConfig(scope="TEST", enabled=True)

    async def get_cfg(scope: Any) -> AIAutopilotConfig:
        return cfg

    async def ready(scope: Any) -> dict[str, Any]:
        return {"ready": True}

    async def manage(c: Any, now_ts: float) -> None:
        calls.append("manage")

    async def telemetry(scope: Any, c: Any) -> dict[str, Any]:
        calls.append("telemetry")
        return {"daily_pnl_usd": 0.0, "daily_realized_pnl_usd": 0.0, "consecutive_losses": 0, "open_positions": [{"symbol": f"X{i}"} for i in range(5)]}

    async def test_cfg() -> dict[str, Any]:
        return {"autonomous_engine": engine}

    monkeypatch.setattr(autopilot_service, "get_config", get_cfg)
    monkeypatch.setattr(autopilot_service, "check_broker_readiness", ready)
    monkeypatch.setattr(autopilot_service, "_manage_open_test_positions", manage)
    monkeypatch.setattr(autopilot_service, "_compute_scope_portfolio_telemetry", telemetry)
    monkeypatch.setattr(test_workspace_service, "get_config", test_cfg)
    autopilot_service._cooldown_until_ts.pop("TEST", None)
    res = await autopilot_service.run_cycle_for_scope("TEST")
    return res, calls


@pytest.mark.asyncio
async def test_no_new_nfi_entries_when_test_trader_is_supertrend_only(monkeypatch: pytest.MonkeyPatch) -> None:
    res, calls = await _cycle(monkeypatch, "SUPERTREND_4H")
    assert res["status"] == "NFI_ENGINE_OFF"
    assert "manage" in calls  # open positions are still looked after


@pytest.mark.asyncio
async def test_autopilot_continues_when_nfi_engine_is_on(monkeypatch: pytest.MonkeyPatch) -> None:
    res, _ = await _cycle(monkeypatch, "BOTH")
    assert res["status"] != "NFI_ENGINE_OFF"  # goes on to its own checks (here: positions full)
