"""Full-System Integrity Audit & Cross-Module Reconciliation Test Suite."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import pytest

from app.alerts.dispatcher import (
    dispatch_signal_to_recipients,
    is_actionable_for_auto_whatsapp,
    reset_whatsapp_dedup_state,
)
from app.alerts.formatter import format_whatsapp_signal, format_whatsapp_tp1_partial
from app.alerts.triggers import trigger_alert_service
from app.config import settings
from app.execution import ccxt_adapter
from app.execution.ccxt_adapter import evaluate_partial_tp1_guard
from app.execution.paper_broker import paper_broker
from app.main import app
from app.market.feed import market_feed
from app.models import PillarBreakdown, SignalRecord


def _make_signal(symbol: str = "BTC/USDT", direction: str = "BUY") -> SignalRecord:
    return SignalRecord(
        id=f"sig-test-{symbol}-{direction}",
        symbol=symbol,
        display_name=symbol,
        asset_class="CRYPTO" if "/" in symbol else "COMMODITIES",
        engine_key="crypto_squeeze" if "/" in symbol else "smc_ict",
        style="INTRADAY",
        timeframe="15m",
        direction=direction,  # type: ignore[arg-type]
        status="QUALIFIED",
        can_execute=True,
        confidence=86,
        entry_low=65000.0,
        entry_high=65050.0,
        stop_loss=64600.0,
        tp1=65700.0,
        tp2=66200.0,
        tp3=66800.0,
        sl_pct=0.65,
        rr_ratio=2.6,
        spread_pips=0.5,
        recommended_leverage=3,
        projected_roe_pct=4.5,
        projected_roe_tp2_pct=7.8,
        liquidation_price=44000.0,
        pattern_name="Squeeze Breakout",
        htf_bias="BULLISH",
        ai_news_check="Pozitif akış",
        ai_provider="LOCAL_QUANT",
        ai_news_has_data=True,
        news_guard_active=False,
        block_reason=None,
        pair_tier="FOCUS",
        reasoning="Kurumsal kırılım onayı",
        pillars=PillarBreakdown(
            technical_score=88,
            momentum_score=85,
            rr_spread_score=84,
            ai_sentiment_score=78,
            weighted_total=86,
        ),
        created_at="2026-11-28T08:00:00+00:00",
    )


def test_turkish_decimal_helper_contract_exists() -> None:
    num_ts = Path(__file__).resolve().parents[2] / "frontend" / "src" / "lib" / "num.ts"
    assert num_ts.exists()
    src = num_ts.read_text(encoding="utf-8")
    assert "export function parseLocaleNumber" in src
    assert "export function normalizeDecimalDraft" in src
    assert "replace(/,/g, \".\")" in src


def test_system_integrity_and_honest_workspace_isolation() -> None:
    import asyncio
    from types import SimpleNamespace
    from app.database import init_db
    from app.simulation.service import sim_service

    asyncio.run(init_db())
    # Regression guard: ensure Quote (without .spread_pips) in market_feed.quotes never crashes seed_initial_universe
    prev_q = market_feed.quotes.get("BTC/USDT")
    try:
        market_feed.quotes["BTC/USDT"] = SimpleNamespace(  # type: ignore[assignment]
            price=65000.0,
            bid=64999.5,
            ask=65000.5,
            volume_24h=1000.0,
            source="BINANCE WS",
            provider="binance",
            is_fallback=False,
            quote_ts=time.time(),
            received_ts=time.time(),
        )
        sim_service.trial.state.elite_pairs = []
        sim_service.trial.state.standby_pairs = []
        sim_service.trial.seed_initial_universe(time.time())
        assert len(sim_service.trial.state.elite_pairs) + len(sim_service.trial.state.standby_pairs) == 17
    finally:
        if prev_q is None:
            market_feed.quotes.pop("BTC/USDT", None)
        else:
            market_feed.quotes["BTC/USDT"] = prev_q

    # Drop event-loop lag samples left by earlier CPU-heavy tests (process-global monitor)
    from app.services.perf_monitor import event_loop_monitor

    event_loop_monitor.reset_window()
    event_loop_monitor.last_lag_ms = 0.0
    client = TestClient(app)
    r = client.get("/api/system/integrity")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "HEALTHY"
    assert body["checks"]["canonical_pairs_17"]["passed"] is True
    assert body["checks"]["canonical_pairs_17"]["instruments_count"] == 17
    assert body["checks"]["workspace_isolation_clean"]["passed"] is True
    assert body["checks"]["usd_defaults_intact"]["default_sim_balance_usd"] == 100.0

    # Pro execution state must NEVER leak $100 paper balance as live balance when unlinked
    pro_st = client.get("/api/execution/state?scope=PRO").json()
    assert pro_st["scope"] == "PRO"
    if not pro_st["live_broker_connected"]:
        assert pro_st["balance"]["equity"] == 0.0

    # Personal state exposes honest live_broker_connected + kill_switch_active flags
    pers_st = client.get("/api/personal/state").json()
    assert "live_broker_connected" in pers_st
    assert "live_balance_usd" in pers_st
    assert "kill_switch_active" in pers_st


def test_txt_and_json_attachment_exports_and_ws_ping_pong() -> None:
    client = TestClient(app)
    for path, expected_fname in [
        ("/api/evolution/export/performance-txt", "QUANTUM_EDGE_PERFORMANS_VE_KAR_RAPORU.txt"),
        ("/api/evolution/export/audit-txt", "QUANTUM_EDGE_TEST_VE_DUZELTME_RAPORU.txt"),
        ("/api/evolution/export/brain-json", "quantum_brain_backup.json"),
    ]:
        resp = client.get(path)
        assert resp.status_code == 200
        cd = resp.headers.get("content-disposition", "")
        assert "attachment" in cd
        assert expected_fname in cd
        assert len(resp.content) > 40

    with client.websocket_connect("/ws/stream") as ws:
        first = json.loads(ws.receive_text())
        assert first["type"] in ("signal_hydration", "kill_switch_update")
        ws.send_text(json.dumps({"type": "ping", "client_ts_ms": 12345}))
        seen_pong = False
        for _ in range(5):
            frame = json.loads(ws.receive_text())
            if frame.get("type") == "pong":
                seen_pong = True
                assert frame.get("client_ts_ms") == 12345
                break
        assert seen_pong is True


def test_upgraded_backtest_100_usd_and_apply_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    # Seed fast synthetic bars in ring_store so replay runs in <150ms without external network wait
    now_s = int(time.time())
    synth_bars = [
        {
            "time": now_s - (120 - i) * 900,
            "open": 65000.0 + i * 12.0,
            "high": 65040.0 + i * 12.0,
            "low": 64960.0 + i * 12.0,
            "close": 65015.0 + i * 12.0,
            "volume": 120.0 + (i % 7) * 15.0,
        }
        for i in range(120)
    ]

    async def _fast_bars(symbol: str, tf: str) -> list[dict[str, Any]]:
        return synth_bars

    monkeypatch.setattr(market_feed, "ensure_candles", _fast_bars)
    client = TestClient(app)
    bt = client.post(
        "/api/test-workspace/backtest",
        json={
            "mode": "PERSONAL",
            "timeframe": "15m",
            "starting_capital_usd": 100.0,
            "risk_pct": 1.0,
            "symbol": "BTC/USDT",
            "ai_mode": True,
            "include_fees": True,
        },
    )
    assert bt.status_code == 200
    payload = bt.json()
    assert payload["mode"] == "PERSONAL"
    summary = payload["summary"]
    assert summary["starting_capital_usd"] == 100.0
    assert "ending_equity_usd" in summary
    assert "net_profit_usd" in summary
    assert "realized_rr" in summary
    assert isinstance(summary["equity_curve"], list)
    assert summary["equity_curve"][0]["equity"] == 100.0
    assert isinstance(summary["trades_list"], list)

    # $1.00 micro test capital is also unlocked
    bt_micro = client.post(
        "/api/test-workspace/backtest",
        json={
            "mode": "PERSONAL",
            "timeframe": "5m",
            "starting_capital_usd": 1.0,
            "symbol": "BTC/USDT",
        },
    )
    assert bt_micro.status_code == 200
    assert bt_micro.json()["summary"]["starting_capital_usd"] == 1.0

    ap = client.post(
        "/api/test-workspace/backtest/apply",
        json={
            "target": "TEST_AUTONOMOUS",
            "mode": "PERSONAL",
            "symbol": "BTC/USDT",
            "timeframe": "15m",
            "starting_capital_usd": 100.0,
            "risk_pct": 1.0,
            "ai_mode": True,
        },
    )
    assert ap.status_code == 200
    assert ap.json()["ok"] is True


@pytest.mark.asyncio
async def test_kill_switch_whatsapp_dedup_and_trigger_alerts(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. WhatsApp BUY / SELL Turkish formatter
    sig_buy = _make_signal("BTC/USDT", "BUY")
    sig_sell = _make_signal("XAUUSD", "SELL")
    txt_buy = format_whatsapp_signal(sig_buy)
    txt_sell = format_whatsapp_signal(sig_sell)
    assert "BUY (AL)" in txt_buy
    assert "SELL (SAT)" in txt_sell
    assert "100,000" not in txt_buy and "100000" not in txt_buy

    # Micro TP1 skipped partial message
    tp1_micro_msg = format_whatsapp_tp1_partial("BTC/USDT", "BUY", 65500.0, 65080.0, 0.0, partial_pct=0.0)
    assert "Başabaş+Komisyon" in tp1_micro_msg
    assert "%100" in tp1_micro_msg

    # 2. Weekend market-closed suppression & 45-minute deduplication
    reset_whatsapp_dedup_state()
    monkeypatch.setattr(market_feed, "is_market_open", lambda sym: False if sym == "XAUUSD" else True)
    assert is_actionable_for_auto_whatsapp(sig_sell) is False
    assert is_actionable_for_auto_whatsapp(sig_buy) is True

    import httpx
    from app.database import init_db

    await init_db()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        await client.post(
            "/api/recipients",
            json={
                "name": "Integrity Test",
                "phone": "+905551112233",
                "assigned_pairs": ["ALL"],
                "min_confidence": 70,
                "enabled": True,
            },
        )
        t0 = 1_700_000_000.0
        d1 = await dispatch_signal_to_recipients(sig_buy, now_override_ts=t0)
        d2 = await dispatch_signal_to_recipients(sig_buy, now_override_ts=t0 + 600.0)  # within 45m lock
        d3 = await dispatch_signal_to_recipients(sig_buy, now_override_ts=t0 + 2800.0)  # after 45m lock
        assert len(d1) >= 1
        assert len(d2) == 0
        assert len(d3) >= 1

        # 3. Persistent Trigger Alerts fire on price crossing & appear in /api/mobile/digest
        created = await client.post(
            "/api/alerts/triggers",
            json={
                "symbol": "BTC/USDT",
                "direction": "BUY",
                "trigger_price": 66000.0,
                "notify_whatsapp": False,
            },
        )
        assert created.status_code == 200
        trg_id = created.json()["id"]

        not_fired = await trigger_alert_service.evaluate_tick({"BTC/USDT": 65800.0})
        assert len(not_fired) == 0
        fired = await trigger_alert_service.evaluate_tick({"BTC/USDT": 66050.0})
        assert any(f["id"] == trg_id and f["status"] == "TRIGGERED" for f in fired)

        digest = (await client.get("/api/mobile/digest")).json()
        assert any(c.get("kind") == "TRIGGER" and c.get("symbol") == "BTC/USDT" for c in digest["push_cards"])

        # 4. Global Kill Switch blocks autonomous loops and restores cleanly
        g_cur = await paper_broker.get_guardrails()
        try:
            r_kill = await client.put(
                "/api/execution/guardrails",
                json={**g_cur.model_dump(), "kill_switch_active": True},
            )
            assert r_kill.status_code == 200
            assert r_kill.json()["kill_switch_active"] is True
            integ_killed = (await client.get("/api/system/integrity")).json()
            assert integ_killed["kill_switch_active"] is True
        finally:
            await client.put(
                "/api/execution/guardrails",
                json={**g_cur.model_dump(), "kill_switch_active": False},
            )


@pytest.mark.asyncio
async def test_ccxt_and_mt5_micro_partial_tp1_guard_and_precision(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "allow_live_broker_orders", True)

    # 1. $8 crypto position at BTC=$80,000 (qty=0.0001 -> $8 notional): 35%=$2.80 < $5, 50%=$4.00 < $5
    # Must skip partial close without exchange rejection, lock BE+fee, and keep 100% open!
    g_micro = evaluate_partial_tp1_guard("BTC/USDT", 0.0001, 0.35, 80000.0, "CCXT")
    assert g_micro["execute_partial"] is False
    assert g_micro["skipped_min_notional"] is True
    assert g_micro["remaining_qty"] == 0.0001
    assert g_micro["lock_breakeven_plus_fee"] is True

    # 2. $12 crypto position at BTC=$60,000 (qty=0.0002 -> $12 notional): 35%=$4.20 < $5, but 50%=$6.00 >= $5!
    g_twelve = evaluate_partial_tp1_guard("BTC/USDT", 0.0002, 0.35, 60000.0, "CCXT")
    assert g_twelve["execute_partial"] is True
    assert g_twelve["adjusted_to_half"] is True
    assert g_twelve["close_qty"] == 0.0001
    assert g_twelve["remaining_qty"] == 0.0001

    # 3. MT5 0.01 Lot micro position -> skips 0.00 Lot error; 0.02 Lot -> 0.01 + 0.01
    g_mt5_001 = evaluate_partial_tp1_guard("XAUUSD", 0.01, 0.35, 2650.0, "XM_MT5")
    assert g_mt5_001["execute_partial"] is False
    assert g_mt5_001["skipped_min_notional"] is True
    assert g_mt5_001["remaining_qty"] == 0.01

    g_mt5_002 = evaluate_partial_tp1_guard("XAUUSD", 0.02, 0.35, 2650.0, "XM_MT5")
    assert g_mt5_002["execute_partial"] is True
    assert g_mt5_002["close_qty"] == 0.01
    assert g_mt5_002["remaining_qty"] == 0.01

    # 4. CCXT precision normalization (`amount_to_precision` & `price_to_precision`) + reduceOnly SL/TP
    recorded_orders: list[tuple[Any, ...]] = []

    class MockPrecisionExchange:
        def __init__(self, opts: dict[str, Any]) -> None:
            self.opts = opts

        def set_sandbox_mode(self, enabled: bool) -> None:
            pass

        async def load_markets(self) -> dict[str, Any]:
            return {"BTC/USDT": {"id": "BTCUSDT"}}

        def amount_to_precision(self, symbol: str, qty: float) -> str:
            return f"{qty:.3f}"

        def price_to_precision(self, symbol: str, px: float) -> str:
            return f"{px:.1f}"

        async def set_leverage(self, lev: int, symbol: str) -> None:
            pass

        async def create_order(self, symbol: str, otype: str, side: str, qty: float, price: Any = None, params: Any = None) -> dict[str, Any]:
            recorded_orders.append((symbol, otype, side, qty, params))
            return {"id": f"ord-{len(recorded_orders)}"}

        async def close(self) -> None:
            pass

    class MockCcxtModule:
        binance = MockPrecisionExchange

    monkeypatch.setattr(ccxt_adapter, "_load_ccxt_async", lambda: MockCcxtModule)
    res = await ccxt_adapter.place_ccxt_order(
        symbol="BTC/USDT",
        direction="BUY",
        quantity=0.01289,
        stop_loss=64500.789,
        take_profit=67200.456,
        leverage=5,
        credentials={"api_key": "k", "api_secret": "s", "exchange": "binance_futures"},
    )
    assert res["ok"] is True
    assert res["normalized_qty"] == 0.013
    assert recorded_orders[0][3] == 0.013
    assert recorded_orders[1][4] == {"stopPrice": 64500.8, "reduceOnly": True}
    assert recorded_orders[2][4] == {"stopPrice": 67200.5, "reduceOnly": True}
