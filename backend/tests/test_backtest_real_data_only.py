"""Backtest/learning loaders must never silently substitute generated candles when the network is allowed."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

import app.backtest.blind_engine as be


def _bars(n: int, start: int = 1_700_000_000, step: int = 3600) -> list[dict[str, Any]]:
    return [
        {"time": start + i * step, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 10.0}
        for i in range(n)
    ]


@pytest.fixture
def no_local_data(monkeypatch: pytest.MonkeyPatch):
    calls: list[tuple[str, str, int]] = []
    store: dict[tuple[str, str], list[dict[str, Any]]] = {}

    monkeypatch.setattr(be.candle_vault, "get_bars_sync", lambda s, tf, limit=0: list(store.get((s, tf), [])))

    async def _sync(symbol: str, tf: str, days: int) -> int:
        calls.append((symbol, tf, days))
        return 0

    monkeypatch.setattr(be.candle_vault, "sync_symbol_range", _sync)
    monkeypatch.setattr(be.ring_store, "get_candles", lambda s, tf: [])

    async def _no_feed(symbol: str, tf: str):
        return []

    monkeypatch.setattr(be.market_feed, "ensure_candles", _no_feed)
    return calls, store


def test_network_mode_returns_no_real_data_instead_of_generated_bars(no_local_data):
    calls, _ = no_local_data
    bars, src = asyncio.run(be.load_historical_candles_for_backtest("BTC/USDT", "1h", 30, allow_network=True))
    assert bars == [] and src == be.NO_REAL_DATA_SOURCE
    # it really tried to fetch the real range (this used to call a non-existent vault method)
    assert calls and calls[0][:2] == ("BTC/USDT", "1h") and calls[0][2] >= 30


def test_shifted_window_fetches_real_range_into_vault(no_local_data):
    calls, store = no_local_data

    async def _sync(symbol: str, tf: str, days: int) -> int:
        calls.append((symbol, tf, days))
        store[(symbol, tf)] = _bars(24 * 120)
        return 24 * 120

    be.candle_vault.sync_symbol_range = _sync  # monkeypatched attribute, restored by the fixture
    bars, src = asyncio.run(
        be.load_historical_candles_for_backtest("ETH/USDT", "1h", 14, allow_network=True, window_offset_days=60)
    )
    assert src == "CANDLE_VAULT" and len(bars) >= 85
    assert calls[0][2] >= 60 + 14


def test_offline_mode_keeps_deterministic_seed(no_local_data):
    bars, src = asyncio.run(be.load_historical_candles_for_backtest("BTC/USDT", "1h", 30, allow_network=False))
    assert src == "OFFLINE_CACHE_SEED" and len(bars) > 85


def test_portfolio_run_refuses_when_no_symbol_has_real_data(no_local_data):
    cfg = be.BlindBacktestConfig(scope_preset="CUSTOM", symbols=["BTC/USDT"], timeframe="1h", lookback_days=14)
    with pytest.raises(be.NoRealDataError):
        asyncio.run(be.run_blind_portfolio_backtest(cfg, allow_network=True))
