"""Focused regression tests for `1m, 5m, 10m, 15m, 30m, 1h, 4h, 1d` candle timeframes & `2×5m -> 10m` resampling."""

from __future__ import annotations

import time
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.database import ring_store
from app.main import app
from app.market.providers.base import (
    ALL_TIMEFRAME_SECONDS,
    CANONICAL_TIMEFRAMES,
    normalize_timeframe,
    resample_5m_to_10m,
)


def _make_real_5m_bars(count: int = 180, base_price: float = 2650.0) -> list[dict[str, Any]]:
    now_aligned = (int(time.time()) // 600) * 600
    start_ts = now_aligned - (count - 1) * 300
    bars: list[dict[str, Any]] = []
    px = base_price
    for idx in range(count):
        ts = start_ts + idx * 300
        delta = (1.25 if idx % 3 != 0 else -0.95) * (1.0 + (idx % 5) * 0.1)
        op = round(px, 2)
        cl = round(px + delta, 2)
        hi = round(max(op, cl) + 0.85, 2)
        lo = round(min(op, cl) - 0.70, 2)
        vol = round(120.0 + idx * 1.5, 2)
        bars.append({"time": ts, "open": op, "high": hi, "low": lo, "close": cl, "volume": vol})
        px = cl
    return bars


def test_canonical_timeframes_and_turkish_aliases() -> None:
    assert CANONICAL_TIMEFRAMES == ("1m", "5m", "10m", "15m", "30m", "1h", "4h", "1d")
    assert ALL_TIMEFRAME_SECONDS["10m"] == 600
    assert ALL_TIMEFRAME_SECONDS["30m"] == 1800

    assert normalize_timeframe("1dk") == "1m"
    assert normalize_timeframe("5dk") == "5m"
    assert normalize_timeframe("10dk") == "10m"
    assert normalize_timeframe("15dk") == "15m"
    assert normalize_timeframe("30dk") == "30m"
    assert normalize_timeframe("1sa") == "1h"
    assert normalize_timeframe("4sa") == "4h"
    assert normalize_timeframe("1gün") == "1d"
    assert normalize_timeframe("1gun") == "1d"


def test_resample_5m_to_10m_exact_600s_utc_boundaries_and_real_flag() -> None:
    bars_5m = [
        {"time": 1_700_000_400, "open": 100.0, "high": 104.5, "low": 99.2, "close": 102.0, "volume": 50.0},
        {"time": 1_700_000_700, "open": 102.0, "high": 106.0, "low": 101.0, "close": 105.25, "volume": 75.5},
        {"time": 1_700_001_000, "open": 105.25, "high": 107.0, "low": 103.5, "close": 104.0, "volume": 40.0},
        {"time": 1_700_001_300, "open": 104.0, "high": 104.8, "low": 100.1, "close": 101.5, "volume": 60.0},
    ]
    assert 1_700_000_400 % 600 == 0
    assert 1_700_001_000 % 600 == 0

    bars_10m = resample_5m_to_10m(bars_5m)
    assert len(bars_10m) == 2

    b0, b1 = bars_10m[0], bars_10m[1]
    assert b0["time"] == 1_700_000_400
    assert b0["time"] % 600 == 0
    assert b0["open"] == 100.0
    assert b0["high"] == 106.0
    assert b0["low"] == 99.2
    assert b0["close"] == 105.25
    assert b0["volume"] == pytest.approx(125.5)
    assert not b0.get("synthetic")

    assert b1["time"] == 1_700_001_000
    assert b1["time"] % 600 == 0
    assert b1["open"] == 105.25
    assert b1["high"] == 107.0
    assert b1["low"] == 100.1
    assert b1["close"] == 101.5
    assert b1["volume"] == pytest.approx(100.0)
    assert not b1.get("synthetic")


def test_market_and_signals_history_accept_all_intraday_timeframes(monkeypatch: pytest.MonkeyPatch) -> None:
    # Seed real 5m and 15m bars into ring_store so test runs deterministically without external network dependence
    bars_5m_btc = _make_real_5m_bars(count=340, base_price=92500.0)
    bars_15m_btc = [
        {
            "time": (bars_5m_btc[i]["time"] // 900) * 900,
            "open": bars_5m_btc[i]["open"],
            "high": max(b["high"] for b in bars_5m_btc[i : i + 3]),
            "low": min(b["low"] for b in bars_5m_btc[i : i + 3]),
            "close": bars_5m_btc[min(i + 2, len(bars_5m_btc) - 1)]["close"],
            "volume": sum(b["volume"] for b in bars_5m_btc[i : i + 3]),
        }
        for i in range(0, len(bars_5m_btc) - 2, 3)
    ]
    bars_1m_btc = [
        {
            "time": int(time.time() // 60) * 60 - (120 - k) * 60,
            "open": 92500.0 + k,
            "high": 92502.0 + k,
            "low": 92498.0 + k,
            "close": 92501.0 + k,
            "volume": 15.0,
        }
        for k in range(120)
    ]
    ring_store.set_candles("BTC/USDT", "1m", bars_1m_btc)
    ring_store.set_candles("BTC/USDT", "5m", bars_5m_btc)
    ring_store.set_candles("BTC/USDT", "15m", bars_15m_btc)

    from app.market import history as history_mod

    async def _no_net_binance(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        return []

    monkeypatch.setattr(history_mod, "_fetch_binance_paginated", _no_net_binance)

    with TestClient(app, raise_server_exceptions=True) as client:
        for tf_req, expected_eff in [
            ("1m", "1m"),
            ("5m", "5m"),
            ("10m", "10m"),
            ("10dk", "10m"),
            ("15m", "15m"),
            ("30m", "30m"),
            ("30dk", "30m"),
        ]:
            h_res = client.get("/api/market/history", params={"symbol": "BTC/USDT", "timeframe": tf_req, "range": "1G"})
            assert h_res.status_code == 200, f"history failed for {tf_req}: {h_res.text}"
            h_json = h_res.json()
            assert h_json["effective_timeframe"] == expected_eff
            assert len(h_json["candles"]) > 0
            if expected_eff == "10m":
                real_10m = [c for c in h_json["candles"] if not c.get("synthetic")]
                assert len(real_10m) >= 20
                assert all(int(c["time"]) % 600 == 0 for c in real_10m)

            s_res = client.get(
                "/api/signals/history",
                params={"symbol": "BTC/USDT", "timeframe": tf_req, "range": "1G", "mode": "PRO"},
            )
            assert s_res.status_code == 200, f"signals/history failed for {tf_req}: {s_res.text}"
            s_json = s_res.json()
            assert s_json["effective_timeframe"] == expected_eff
            assert "scorecard" in s_json
