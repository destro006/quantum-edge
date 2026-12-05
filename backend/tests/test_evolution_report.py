"""AI Strategy Evolution Center API: evidence kinds stay apart; numbers come from the audit file and the trade DB."""

from __future__ import annotations

from typing import Any

import httpx
import pytest


@pytest.mark.asyncio
async def test_report_keeps_evidence_kinds_apart(monkeypatch: pytest.MonkeyPatch) -> None:
    import app.research.router as R
    from app.main import app
    from app.simulation.test_workspace import test_workspace_service as svc

    closed = [
        {"realized_pnl": 2.0, "initial_risk_usd": 1.0, "strategy_source": "AI_TRADER", "closed_at": "2026-12-01T00:00:00+00:00", "entry_context": {"engine": "HARMAN"}},
        {"realized_pnl": -1.0, "initial_risk_usd": 1.0, "strategy_source": "AI_TRADER", "closed_at": "2026-12-02T00:00:00+00:00", "entry_context": {"engine": "HARMAN"}},
        {"realized_pnl": 5.0, "initial_risk_usd": 1.0, "strategy_source": "MANUAL", "closed_at": "2026-12-02T00:00:00+00:00", "entry_context": {}},
    ]

    class FakeStore:
        async def load_test_workspace_trades(self, status: str | None = None, limit: int = 80) -> list[dict[str, Any]]:
            return closed if status == "CLOSED" else []

        async def load_test_workspace_config(self) -> dict[str, Any]:
            return {}

    monkeypatch.setattr(svc, "_storage", lambda: FakeStore())
    monkeypatch.setattr(R, "_audit", lambda: {"decision": {"verdict": "PARTIAL_PASS"}, "core": {}})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        r = (await c.get("/api/evolution/report")).json()
    assert r["historical_and_holdout"]["decision"]["verdict"] == "PARTIAL_PASS"
    assert r["paper"]["harman"] == {"count": 2, "win_rate_pct": 50.0, "net_usd": 1.0, "pf": 2.0, "net_r": 1.0}  # manual trade not counted
    assert r["live_money"]["enabled"] is False  # default: real-money orders off
    assert r["risk"]["suspended"] is False and r["champion"]["name"] == "HARMAN"


def test_shipped_audit_file_is_consistent_with_the_registry() -> None:
    """The champion in the registry is the one the audit decided on (14 engines, volatility breakout retired)."""
    import json
    from pathlib import Path

    from app.quant import signal_engines as se

    se.registry.cache_clear()
    audit = json.loads((Path(__file__).resolve().parents[1] / "app" / "research" / "evolution_audit.json").read_text(encoding="utf-8"))
    assert audit["decisions"]["D2_promote"]["C1_HARMAN14"] is True
    assert audit["decision"]["verdict"] == "PARTIAL_PASS"
    ids = {e["id"] for e in se.engines()}
    assert "VOLBREAK_4H" not in ids and len(ids) == 14
