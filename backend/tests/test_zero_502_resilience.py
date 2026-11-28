"""Regression tests for Zero-502 startup resilience, None-quote guard, worker pool & healthcheck."""

from __future__ import annotations

from types import SimpleNamespace
import pytest
from fastapi.testclient import TestClient

from app.brain.worker_pool import _noop_ping, quant_pool
from app.main import app
from app.market.feed import market_feed
from app.market.providers.base import Quote
from app.simulation.autonomous_trial import AutonomousTrialEngine
from app.simulation.engine import SimulationEngine


def test_autonomous_trial_fallback_pair_handles_weekend_none_bid_ask_quote(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exact regression test for production HTTP 502 startup crash when weekend Quote has bid=None, ask=None."""
    sim = SimulationEngine()
    trial = AutonomousTrialEngine(sim)

    weekend_quote = Quote(
        symbol="XAUUSD",
        price=2654.30,
        bid=None,
        ask=None,
        change_pct=None,
        volume_24h=None,
        quote_ts=1700000000.0,
        received_ts=1700000005.0,
        provider="spot",
        provider_label="CUMA KAPANIŞ",
        provider_symbol="OANDA:XAUUSD",
        spread_estimated=True,
        is_fallback=False,
        is_spot=True,
    )
    monkeypatch.setitem(market_feed.quotes, "XAUUSD", weekend_quote)

    entry = trial._fallback_pair_entry("XAUUSD", rank=1)
    assert entry.symbol == "XAUUSD"
    assert entry.price == 2654.30
    assert entry.spread_pips == 0.0

    # Also verify completely malformed/partial quote objects never raise TypeError
    broken_quote = SimpleNamespace(price=None, bid=None, ask=None, spread_pips=None, quote_ts=None, received_ts=None)
    monkeypatch.setitem(market_feed.quotes, "XAUUSD", broken_quote)
    entry2 = trial._fallback_pair_entry("XAUUSD", rank=2)
    assert entry2.price == 0.0
    assert entry2.spread_pips == 0.0


@pytest.mark.asyncio
async def test_bounded_thread_worker_pool_executes_without_subprocess_spawn() -> None:
    await quant_pool.start()
    out = await quant_pool.run_cpu(_noop_ping)
    assert out == 1
    st = quant_pool.status()
    assert st["mode"] == "BOUNDED_THREAD_POOL"
    assert st["active"] is True


def test_healthcheck_and_source_zip_info_endpoints() -> None:
    with TestClient(app) as client:
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        body = r_health.json()
        assert body["ok"] is True
        assert body["status"] == "ok"
        assert "db_ok" in body
        assert "warmup_ready" in body

        r_zip = client.get("/api/system/source-zip-info")
        assert r_zip.status_code == 200
        zbody = r_zip.json()
        assert zbody["ok"] is True
        assert "github.com/destro006/quantum-edge/archive/refs/heads/main.zip" in zbody["github_zip_url"]
