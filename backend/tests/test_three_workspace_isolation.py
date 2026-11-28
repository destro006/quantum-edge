"""Automated tests for the 3-Workspace Architecture (`PRO`, `PERSONAL`, `TEST`).

Verifies:
1. `GET /api/execution/state?scope=PRO` and `GET /api/personal/state` return 0 `PAPER`/`TEST`
   trades even after opening and closing test trades in `/api/test-workspace/orders` and after
   running `strict_test_isolation_v1` migration on legacy PAPER rows.
2. Submitting an order in `PRO` (`/api/execution/order`) or `PERSONAL` (`/api/personal/orders`)
   without a real connected broker returns `"REAL_BROKER_REQUIRED"` (never creating a hidden paper trade).
3. Opening, marking-to-market (`TP1 %35` partial + breakeven + `TP2`), and closing live test trades
   by `lot_size` (`0.01+`) or `$1+` micro-budget in `/api/test-workspace/orders` (`$100` default balance)
   works accurately on live pairs.
"""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

from httpx import ASGITransport, AsyncClient
import pytest

from app import config
from app.brain.meta_learner import brain_service
from app.brain.storage import BrainStorage
from app.database import get_db, init_db
from app.execution.paper_broker import paper_broker
from app.main import app
from app.market.feed import market_feed
from app.market.providers.base import Quote
from app.models import TickSnapshot
from app.personal.service import personal_service
from app.simulation.test_workspace import test_workspace_service


def _make_bars(count: int = 120, base: float = 3650.0) -> list[dict[str, Any]]:
    t0 = int(time.time()) - count * 300
    bars: list[dict[str, Any]] = []
    for i in range(count):
        c = round(base + (i - count) * 0.05 + ((i % 4) - 1.5) * 0.6, 2)
        o = round(c - 0.4, 2)
        bars.append(
            {
                "time": t0 + i * 300,
                "open": o,
                "high": round(max(o, c) + 1.5, 2),
                "low": round(min(o, c) - 1.4, 2),
                "close": c,
                "volume": 1000.0 + i,
            }
        )
    return bars


@pytest.mark.asyncio
async def test_three_workspace_strict_isolation_real_broker_guard_and_live_test_cockpit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pro_db = tmp_path / "pro_3ws.db"
    brain_db = tmp_path / "brain_3ws.db"
    monkeypatch.setattr(config.settings, "database_path", str(pro_db))
    monkeypatch.setattr(config.settings, "data_dir", str(tmp_path))
    monkeypatch.setattr(config.settings, "database_url", "")
    monkeypatch.setattr(config.settings, "allow_live_broker_orders", False)
    monkeypatch.setattr(config.settings, "ccxt_api_key", "")
    monkeypatch.setattr(config.settings, "mt5_login", "")

    await init_db()
    paper_broker._invalidate_caches()

    st = BrainStorage(db_path=str(brain_db), database_url="")
    await st.init()
    old_storage = brain_service.storage
    brain_service.storage = st
    personal_service._config_cache = None
    test_workspace_service._config_cache = None

    now = time.time()
    px_state = {"XAUUSD": 3650.0, "SOL/USDT": 180.0}
    bars_xau = _make_bars(120, base=3650.0)
    bars_sol = _make_bars(120, base=180.0)

    for sym, prov, lbl in (("XAUUSD", "spot", "SWISSQUOTE SPOT"), ("SOL/USDT", "binance", "BINANCE WS")):
        market_feed.owner[sym] = prov
        market_feed.providers()[prov].health.mark_ok()
        market_feed.quotes[sym] = Quote(
            symbol=sym,
            price=px_state[sym],
            bid=round(px_state[sym] - 0.1, 2),
            ask=round(px_state[sym] + 0.1, 2),
            change_pct=0.6,
            volume_24h=25000.0,
            quote_ts=now,
            received_ts=now,
            provider=prov,
            provider_label=lbl,
            provider_symbol=sym,
            is_fallback=False,
            is_spot=True,
        )

    async def _fake_candles(symbol: str, tf: str = "5m") -> list[dict[str, Any]]:
        return bars_sol if "SOL" in symbol else bars_xau

    async def _fake_tick(symbol: str) -> TickSnapshot:
        p = px_state.get(symbol, 3650.0)
        return TickSnapshot(
            symbol=symbol,
            price=p,
            bid=round(p - 0.1, 2),
            ask=round(p + 0.1, 2),
            spread_pips=0.25,
            change_24h_pct=0.6,
            volume_24h=25000.0,
            timestamp=int(time.time()),
            source="LIVE_SPOT",
            status="LIVE",
        )

    monkeypatch.setattr(market_feed, "ensure_candles", _fake_candles)
    monkeypatch.setattr(market_feed, "get_latest_tick", _fake_tick)
    monkeypatch.setattr(
        market_feed,
        "latest_ticks",
        lambda: [
            TickSnapshot(
                symbol=s,
                price=p,
                bid=round(p - 0.1, 2),
                ask=round(p + 0.1, 2),
                spread_pips=0.25,
                change_24h_pct=0.6,
                volume_24h=25000.0,
                timestamp=int(time.time()),
                source="LIVE_SPOT",
                status="LIVE",
            )
            for s, p in px_state.items()
        ],
    )

    try:
        # Seed legacy PAPER row + real CCXT row to verify `strict_test_isolation_v1` & PRO/PERSONAL filtering
        conn = await get_db()
        try:
            await conn.execute(
                """INSERT INTO trades (id, symbol, direction, broker, quantity, entry_price, current_price,
                   stop_loss, tp1, tp2, tp3, unrealized_pnl, realized_pnl, status, opened_at)
                   VALUES ('legacy-pro-paper', 'XAUUSD', 'BUY', 'PAPER', 0.02, 3640, 3650, 3630, 3665, 3680, 3695, 20, 0, 'OPEN', '2026-10-01T00:00:00Z')"""
            )
            await conn.execute(
                """INSERT INTO trades (id, symbol, direction, broker, quantity, entry_price, current_price,
                   stop_loss, tp1, tp2, tp3, unrealized_pnl, realized_pnl, status, opened_at)
                   VALUES ('real-pro-ccxt', 'SOL/USDT', 'BUY', 'CCXT', 1.0, 175, 180, 170, 185, 192, 200, 5, 0, 'OPEN', '2026-10-01T00:00:00Z')"""
            )
            await conn.execute("DELETE FROM runtime_settings WHERE key = 'strict_test_isolation_v1'")
            await conn.commit()
        finally:
            await conn.close()
        await init_db()
        paper_broker._invalidate_caches()

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Submitting orders in PRO or PERSONAL without real connected broker MUST return REAL_BROKER_REQUIRED
            r_pro_block = await client.post(
                "/api/execution/order",
                json={
                    "symbol": "XAUUSD",
                    "direction": "BUY",
                    "stop_loss": 3640.0,
                    "tp1": 3666.0,
                    "tp2": 3680.0,
                    "lot_size": 0.02,
                },
            )
            assert r_pro_block.status_code == 409
            b_pro = r_pro_block.json()
            assert b_pro["code"] == "REAL_BROKER_REQUIRED"
            assert b_pro["order_draft"]["symbol"] == "XAUUSD"
            assert b_pro["order_draft"]["lot_size"] == 0.02

            r_pers_block = await client.post(
                "/api/personal/orders",
                json={
                    "symbol": "XAUUSD",
                    "direction": "SELL",
                    "timeframe": "5m",
                    "lot_size": 0.03,
                },
            )
            assert r_pers_block.status_code == 409
            b_pers = r_pers_block.json()
            assert b_pers["code"] == "REAL_BROKER_REQUIRED"
            assert b_pers["order_draft"]["symbol"] == "XAUUSD"

            # Account list in PRO and PERSONAL excludes PAPER
            r_accts_pro = await client.get("/api/accounts?scope=PRO")
            assert "PAPER" not in r_accts_pro.json()["exchanges"]
            r_accts_pers = await client.get("/api/accounts?scope=PERSONAL")
            assert "PAPER" not in r_accts_pers.json()["exchanges"]

            # 2. Default `/api/test-workspace/state` starts cleanly at $100.00
            r_tst_init = await client.get("/api/test-workspace/state")
            assert r_tst_init.status_code == 200
            assert r_tst_init.json()["summary"]["starting_balance_usd"] == 100.0

            # 3. Open live test trade by MT5 lot_size (0.02 Lot XAUUSD) AND by $5 micro-budget (SOL/USDT)
            r_open_lot = await client.post(
                "/api/test-workspace/orders",
                json={
                    "symbol": "XAUUSD",
                    "direction": "BUY",
                    "timeframe": "5m",
                    "entry_price": 3650.0,
                    "stop_loss": 3640.0,
                    "tp1": 3665.0,
                    "tp2": 3680.0,
                    "lot_size": 0.02,
                    "mt5_margin_leverage": 200,
                },
            )
            assert r_open_lot.status_code == 200
            tr_xau = r_open_lot.json()
            assert tr_xau["lot_size"] == 0.02
            assert tr_xau["broker_leverage_ratio"] == "1:200"

            r_open_micro = await client.post(
                "/api/test-workspace/orders",
                json={
                    "symbol": "SOL/USDT",
                    "direction": "BUY",
                    "timeframe": "5m",
                    "budget_usd": 5.0,
                    "risk_pct": 2.0,
                    "leverage": 3,
                },
            )
            assert r_open_micro.status_code == 200
            tr_sol = r_open_micro.json()
            assert float(tr_sol["lot_size"]) >= 0.001

            # Mark-to-market XAUUSD through TP1 (3666 -> 35% partial + breakeven) and close SOL manually
            px_state["XAUUSD"] = 3666.0
            await test_workspace_service.mark_to_market({"XAUUSD": 3666.0, "SOL/USDT": 182.0})
            r_be_state = await client.get("/api/test-workspace/state")
            xau_open = next(t for t in r_be_state.json()["open_trades"] if t["id"] == tr_xau["id"])
            assert xau_open["tp1_hit"] is True
            assert xau_open["breakeven_armed"] is True
            assert float(xau_open["stop_loss"]) > 3650.0

            r_close_sol = await client.post(f"/api/test-workspace/positions/{tr_sol['id']}/close")
            assert r_close_sol.status_code == 200
            assert r_close_sol.json()["status"] == "CLOSED"

            # Close XAUUSD at TP2 (3682)
            px_state["XAUUSD"] = 3682.0
            await test_workspace_service.mark_to_market({"XAUUSD": 3682.0, "SOL/USDT": 182.0})
            r_tst_after = await client.get("/api/test-workspace/state")
            tst_json = r_tst_after.json()
            assert tst_json["summary"]["open_count"] == 0
            assert tst_json["summary"]["closed_count"] == 2
            assert tst_json["summary"]["realized_pnl_usd"] > 0

            # 4. Verify STRICT ZERO PAPER/TEST POLLUTION in PRO & PERSONAL!
            r_pro_state = await client.get("/api/execution/state?scope=PRO")
            assert r_pro_state.status_code == 200
            pro_json = r_pro_state.json()
            pro_all = pro_json["open_positions"] + pro_json["history"]
            assert all(not str(p["broker"]).upper().startswith(("PAPER", "TEST", "SIM")) for p in pro_all)
            assert any(p["id"] == "real-pro-ccxt" for p in pro_json["open_positions"])
            assert all(p["id"] != "legacy-pro-paper" for p in pro_all)

            r_pers_state = await client.get("/api/personal/state")
            assert r_pers_state.status_code == 200
            pers_json = r_pers_state.json()
            assert len(pers_json["open_trades"]) == 0
            assert len(pers_json["closed_trades"]) == 0
    finally:
        brain_service.storage = old_storage
        personal_service._config_cache = None
        test_workspace_service._config_cache = None
        await st.close()
