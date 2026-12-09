"""The research kline relay only serves the fixed research pairs / intervals."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app


def test_relay_rejects_other_symbols_and_intervals():
    with TestClient(app) as client:
        assert client.get("/api/evolution/klines", params={"symbol": "SHIBUSDT", "interval": "4h", "startTime": 0, "endTime": 1}).status_code == 400
        assert client.get("/api/evolution/klines", params={"symbol": "BTCUSDT", "interval": "1m", "startTime": 0, "endTime": 1}).status_code == 400
