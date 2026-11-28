"""Tests for Pure-USD (`$ USD` default) order sizing across Crypto, Metals, Forex & Indices."""

from __future__ import annotations

import asyncio
from pathlib import Path
from fastapi.testclient import TestClient
import pytest

from app.config import settings
from app.database import init_db
from app.execution.paper_broker import PaperBroker
from app.main import app
from app.market.feed import Quote, market_feed
from app.market.lots import usd_budget_to_lots_and_units
from app.models import ManualOrderRequest


_SEED_QUOTES = {
    "BTC/USDT": (75000.0, "binance", "BINANCE WS"),
    "XAUUSD": (2400.0, "spot", "SWISSQUOTE SPOT"),
    "EURUSD": (1.1000, "spot", "SWISSQUOTE SPOT"),
}


@pytest.fixture(autouse=True)
def _hermetic_live_quotes():
    """Seed real-shaped live quotes so the suite never depends on outbound exchange network."""
    import time as _t

    saved = {s: (market_feed.quotes.get(s), market_feed.owner.get(s)) for s in _SEED_QUOTES}
    now = _t.time()
    for sym, (px, prov, lbl) in _SEED_QUOTES.items():
        market_feed.owner[sym] = prov
        market_feed.providers()[prov].health.mark_ok()
        half = px * 0.00002
        market_feed.quotes[sym] = Quote(
            symbol=sym,
            price=px,
            bid=px - half,
            ask=px + half,
            change_pct=0.2,
            volume_24h=25000.0,
            quote_ts=now,
            received_ts=now,
            provider=prov,
            provider_label=lbl,
            provider_symbol=sym,
            is_fallback=False,
            is_spot=True,
        )
    from app.database import ring_store

    saved_bars = {}
    for sym, (px, _prov, _lbl) in _SEED_QUOTES.items():
        for tf, step in (("1m", 60), ("5m", 300), ("15m", 900), ("1h", 3600), ("4h", 14400)):
            saved_bars[(sym, tf)] = ring_store.get_candles(sym, tf)
            t0 = int(now) - 300 * step
            bars = []
            for i in range(300):
                c = px * (1.0 + 0.0004 * (((i % 7) - 3) / 3.0))
                o = c * 0.99985
                bars.append({
                    "time": t0 + i * step, "open": o, "high": max(o, c) * 1.0004,
                    "low": min(o, c) * 0.9996, "close": c, "volume": 1000.0 + i,
                })
            ring_store.set_candles(sym, tf, bars)
    yield
    for (sym, tf), bars in saved_bars.items():
        ring_store.set_candles(sym, tf, bars or [])
    for sym, (q, own) in saved.items():
        if q is None:
            market_feed.quotes.pop(sym, None)
        else:
            market_feed.quotes[sym] = q
        if own is None:
            market_feed.owner.pop(sym, None)
        else:
            market_feed.owner[sym] = own


@pytest.mark.parametrize(
    ("symbol", "price", "budget", "lev"),
    [
        ("BTC/USDT", 75000.0, 10.0, 3.0),
        ("XAUUSD", 2400.0, 25.0, 3.0),
        ("XAGUSD", 30.0, 10.0, 3.0),
        ("EURUSD", 1.1000, 10.0, 3.0),
        ("USDJPY", 150.0, 25.0, 3.0),
        ("NAS100", 19500.0, 5.0, 3.0),
    ],
)
def test_usd_budget_to_lots_and_units_math(symbol: str, price: float, budget: float, lev: float) -> None:
    res = usd_budget_to_lots_and_units(symbol, budget, price, leverage=lev, for_live_mt5=False)
    assert res["margin_usd"] == pytest.approx(budget, rel=1e-4)
    assert res["notional_usd"] == pytest.approx(budget * lev, rel=1e-4)
    assert res["lot_size"] > 0
    assert res["base_units"] > 0

    live_mt5 = usd_budget_to_lots_and_units(symbol, budget, price, leverage=lev, for_live_mt5=True)
    if symbol in ("XAUUSD", "XAGUSD", "EURUSD", "USDJPY", "NAS100"):
        assert live_mt5["lot_size"] >= 0.01


def test_paper_broker_pure_usd_sizing_without_lot_minimum_block(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_file = str(tmp_path / "pure_usd_paper.db")
    monkeypatch.setattr(settings, "database_path", db_file)

    async def _run() -> None:
        await init_db()
        broker = PaperBroker()
        await broker.reset_paper_account(100.0)
        req = ManualOrderRequest(
            symbol="XAUUSD",
            direction="BUY",
            broker="PAPER",
            budget_usd=10.0,
            leverage=3,
        )
        pos = await broker.open_order(req, live_price=2400.0)
        assert pos.margin_used == pytest.approx(10.0, abs=0.02)
        assert pos.notional_size == pytest.approx(30.0, abs=0.25)
        assert pos.lot_size > 0
        assert pos.stop_loss < pos.entry_price < pos.tp1 < pos.tp2

    asyncio.run(_run())


@pytest.mark.parametrize(
    ("symbol", "budget"),
    [
        ("BTC/USDT", 10.0),
        ("XAUUSD", 25.0),
        ("EURUSD", 10.0),
    ],
)
def test_test_workspace_pure_usd_orders_across_asset_classes(symbol: str, budget: float) -> None:
    with TestClient(app) as client:
        client.post("/api/test-workspace/reset", json={"new_balance_usd": 100.0})
        resp = client.post(
            "/api/test-workspace/orders",
            json={
                "symbol": symbol,
                "direction": "BUY",
                "timeframe": "5m",
                "budget_usd": budget,
                "leverage": 3,
            },
        )
        assert resp.status_code == 200, resp.text
        tr = resp.json()
        assert tr["symbol"] == symbol
        assert tr["margin_used"] == pytest.approx(budget, abs=0.05)
        assert tr["notional_size"] == pytest.approx(budget * 3.0, abs=0.5)
        assert tr["lot_size"] > 0
        client.post("/api/test-workspace/reset", json={"new_balance_usd": 100.0})


def test_pro_and_personal_409_drafts_preserve_pure_usd_budget() -> None:
    with TestClient(app) as client:
        r_pro = client.post(
            "/api/execution/order",
            json={
                "symbol": "BTC/USDT",
                "direction": "BUY",
                "budget_usd": 25.0,
                "leverage": 3,
            },
        )
        assert r_pro.status_code == 409, r_pro.text
        draft_pro = r_pro.json()["order_draft"]
        assert draft_pro["budget_usd"] == 25.0
        assert draft_pro["lot_size"] is None

        r_ozel = client.post(
            "/api/personal/orders",
            json={
                "symbol": "EURUSD",
                "direction": "SELL",
                "timeframe": "15m",
                "budget_usd": 10.0,
                "leverage": 3,
            },
        )
        assert r_ozel.status_code == 409, r_ozel.text
        draft_ozel = r_ozel.json()["order_draft"]
        assert draft_ozel["budget_usd"] == 10.0
        assert draft_ozel["lot_size"] is None
