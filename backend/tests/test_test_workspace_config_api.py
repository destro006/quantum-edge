"""The config endpoint accepts every setting the test screen sends (a rejected PUT silently left HARMAN off)."""

from __future__ import annotations

from typing import Any

import httpx
import pytest


@pytest.mark.asyncio
async def test_config_put_accepts_harman_fable_and_risk_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    import app.api.test_workspace as api
    from app.main import app

    seen: list[dict[str, Any]] = []

    async def fake_update(patch: dict[str, Any]) -> dict[str, Any]:
        seen.append(patch)
        return patch

    async def fake_state() -> dict[str, Any]:
        return {}

    monkeypatch.setattr(api.test_workspace_service, "update_config", fake_update)
    monkeypatch.setattr(api.test_workspace_service, "get_state", fake_state)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        for body in (
            {"autonomous_engine": "HARMAN", "autonomous_enabled": True},
            {"autonomous_engine": "HARMAN+SUPERTREND_4H"},
            {"autonomous_engine": "BOTH"},
            {"fable_mode": "SHADOW"},
            {"risk_suspended": True, "risk_max_daily_loss_pct": 3, "risk_peak_reset_at": "2026-12-05T00:00:00+00:00"},
        ):
            r = await c.put("/api/test-workspace/config", json=body)
            assert r.status_code == 200, (body, r.text)
        bad = await c.put("/api/test-workspace/config", json={"autonomous_engine": "HARMAN+EVIL"})
        assert bad.status_code == 422
    assert seen[0] == {"autonomous_engine": "HARMAN", "autonomous_enabled": True}
    assert seen[3] == {"fable_mode": "SHADOW"} and seen[4]["risk_suspended"] is True
