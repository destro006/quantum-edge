"""Observation mode: signals stay visible with a warning, but nothing is auto-notified."""

from __future__ import annotations

import asyncio

import pytest

from app.config import settings


@pytest.fixture
def observation_on(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "signals_observation_mode", True)


def test_default_sends_phone_notifications():
    from app.config import Settings

    # owner asked for BUY/SELL phone notifications (2026-12-01); observation mode is opt-in via env
    assert Settings.model_fields["signals_observation_mode"].default is False
    assert Settings.model_fields["allow_live_broker_orders"].default is False


def test_auto_whatsapp_blocked_manual_still_allowed(observation_on, monkeypatch: pytest.MonkeyPatch):
    from app.alerts import dispatcher

    monkeypatch.setattr(dispatcher, "is_actionable_for_auto_whatsapp", lambda s: True)
    called: list[bool] = []

    async def _recipients():
        called.append(True)
        return []

    monkeypatch.setattr(dispatcher, "list_recipients", _recipients)
    sig = object()
    assert asyncio.run(dispatcher.dispatch_signal_to_recipients(sig)) == []
    assert called == []  # auto path never even looked up recipients
    assert asyncio.run(dispatcher.dispatch_signal_to_recipients(sig, force_all=True, manual_trigger=True)) == []
    assert called == [True]  # manual send still goes through


def test_lifecycle_push_suppressed(observation_on, monkeypatch: pytest.MonkeyPatch):
    from app.execution import paper_broker as pb

    monkeypatch.setattr(settings, "whatsapp_lifecycle_alerts", True, raising=False)
    sent: list[str] = []

    async def _dispatch(symbol, message, event_id=None):
        sent.append(symbol)
        return []

    import app.alerts.dispatcher as d

    monkeypatch.setattr(d, "dispatch_lifecycle_message_to_recipients", _dispatch)
    pb.schedule_lifecycle_whatsapp("BTC/USDT", "x")
    assert sent == []


def test_health_exposes_warning(observation_on):
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as client:
        body = client.get("/api/health").json()
    assert body["signals_observation_mode"] is True
    assert "GÖZLEM MODU" in body["signals_edge_warning_tr"]


def test_health_reports_corrupt_brain_database(monkeypatch: pytest.MonkeyPatch):
    from fastapi.testclient import TestClient

    import app.main as main

    with TestClient(main.app) as client:
        monkeypatch.setattr(main, "_BRAIN_DB_INTEGRITY", {"status": "CORRUPT", "ok": False})
        response = client.get("/api/health")

    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is False
    assert body["status"] == "degraded"
    assert body["brain_db_ok"] is False
