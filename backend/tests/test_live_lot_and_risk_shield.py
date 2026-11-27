"""Tests for $100 Sim Capital, Canonical MT5 Lot Math, Intraday ATR Clamp & Breakeven Shield."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import aiosqlite
import pytest

from app import config
from app.brain.storage import BrainStorage
from app.database import _reclaim_volume_headroom_sync, init_db
from app.execution.account_autonomy import AccountAutonomyService
from app.execution.paper_broker import PaperBroker
from app.market.feed import market_feed
from app.market.lots import (
    compute_lot_pnl_usd,
    get_lot_meta,
    lot_to_notional_usd,
    margin_required_usd,
    normalize_lot,
)
from app.models import ManualOrderRequest, TickSnapshot
from app.personal.service import PersonalWorkspaceService
from app.simulation.models import SimBook


def _make_tick(symbol: str, price: float, spread_pips: float = 0.25) -> TickSnapshot:
    half = 0.12 if symbol == "XAUUSD" else price * 0.0001
    return TickSnapshot(
        symbol=symbol,
        price=price,
        bid=round(price - half, 5),
        ask=round(price + half, 5),
        spread_pips=spread_pips,
        change_24h_pct=0.45,
        volume_24h=120_000.0,
        timestamp=1_760_000_000,
        source="TEST_FEED",
        status="LIVE",
    )


def _make_gapped_intraday_bars(count: int = 160, base: float = 3646.0) -> list[dict[str, Any]]:
    """5m XAUUSD bars with an early $260 gap/wick anomaly to verify intraday ATR clamping."""
    bars: list[dict[str, Any]] = []
    t0 = 1_760_000_000 - count * 300
    for i in range(count):
        if count - 18 <= i <= count - 14:
            # Simulate an unscaled/gapped $260 spike that previously blew up Wilder ATR
            o, h, lo, c = base - 240.0, base + 20.0, base - 255.0, base - 2.0
        else:
            drift = (i - count) * 0.08
            c = round(base + drift + ((i % 5) - 2) * 0.65, 2)
            o = round(c - 0.55, 2)
            h = round(max(o, c) + 1.45, 2)
            lo = round(min(o, c) - 1.35, 2)
        bars.append(
            {
                "time": t0 + i * 300,
                "open": o,
                "high": h,
                "low": lo,
                "close": c,
                "volume": 1200.0 + i,
            }
        )
    return bars


@pytest.mark.asyncio
async def test_default_100_usd_capital_and_idempotent_migration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert config.settings.default_sim_balance_usd == 100.0
    assert SimBook(name="MANUAL").starting_equity == 100.0

    pro_db = tmp_path / "pro_100.db"
    monkeypatch.setattr(config.settings, "database_path", str(pro_db))
    await init_db()

    broker = PaperBroker()
    bal = await broker.get_balance()
    assert bal["starting_equity"] == 100.0
    assert bal["equity"] == 100.0

    # Seed legacy $100k PAPER row + real CCXT row before re-running migration check
    async with aiosqlite.connect(str(pro_db)) as db:
        await db.execute("DELETE FROM runtime_settings WHERE key = 'sim_balance_100_migrated_v1'")
        await db.execute(
            "INSERT OR REPLACE INTO runtime_settings (key, value_json) VALUES ('paper_balance', '{\"equity\": 100000.0, \"starting_equity\": 100000.0, \"daily_pnl\": 0.0}')"
        )
        await db.execute(
            """INSERT INTO trades (id, symbol, direction, broker, quantity, entry_price, current_price,
               stop_loss, tp1, tp2, tp3, unrealized_pnl, realized_pnl, status, opened_at)
               VALUES ('legacy-paper-1', 'XAUUSD', 'BUY', 'PAPER', 1.0, 2700, 2710, 2690, 2720, 2730, 2740, 0, 1414.0, 'CLOSED', '2026-01-01T00:00:00Z')"""
        )
        await db.execute(
            """INSERT INTO trades (id, symbol, direction, broker, quantity, entry_price, current_price,
               stop_loss, tp1, tp2, tp3, unrealized_pnl, realized_pnl, status, opened_at)
               VALUES ('real-ccxt-1', 'BTC/USDT', 'BUY', 'CCXT', 0.01, 90000, 90500, 89000, 91000, 92000, 93000, 5.0, 0.0, 'OPEN', '2026-01-01T00:00:00Z')"""
        )
        await db.commit()

    await init_db()
    _reclaim_volume_headroom_sync(pro_db, force_compact=True)
    broker._invalidate_caches()
    bal_after = await broker.get_balance()
    assert bal_after["starting_equity"] == 100.0
    all_rows = await broker.list_positions("ALL")
    ids = {r.id for r in all_rows}
    assert "legacy-paper-1" not in ids
    assert "real-ccxt-1" in ids

    # BrainStorage personal_trades & autonomy defaults
    storage = BrainStorage(db_path=str(tmp_path / "brain_100.db"), database_url="")
    await storage.init()
    try:
        svc = PersonalWorkspaceService(storage=storage)
        cfg = await svc.get_config()
        assert cfg["order_budget_usd"] == 100.0
        assert cfg["paper_starting_balance_usd"] == 100.0

        auto_svc = AccountAutonomyService(storage=storage)
        profiles = await auto_svc.list_accounts(scope="PRO")
        paper_prof = next(p for p in profiles if p["exchange"] == "PAPER")
        assert paper_prof["allocated_budget_usd"] == 100.0
    finally:
        await storage.close()


def test_canonical_mt5_lot_math_and_1_to_200_margin() -> None:
    # 0.01 Lot EURUSD @ 1.0960 -> $1,096 notional -> $5.48 margin at 1:200
    assert get_lot_meta("EURUSD").contract_size == 100_000.0
    assert lot_to_notional_usd("EURUSD", 0.01, 1.0960) == 1096.0
    assert margin_required_usd("EURUSD", 0.01, 1.0960, mt5_account_leverage=200) == 5.48

    # 0.01 Lot XAUUSD @ 3646.00 -> $3,646 notional -> $18.23 margin at 1:200
    assert get_lot_meta("XAUUSD").contract_size == 100.0
    assert lot_to_notional_usd("XAUUSD", 0.01, 3646.00) == 3646.0
    assert margin_required_usd("XAUUSD", 0.01, 3646.00, mt5_account_leverage=200) == 18.23

    # XAGUSD micro-sim 0.001 lot support + NAS100 1 contract/lot
    assert normalize_lot("XAGUSD", 0.001, allow_micro_sim=True) == 0.001
    assert get_lot_meta("NAS100").contract_size == 1.0
    assert margin_required_usd("NAS100", 0.01, 20000.0, mt5_account_leverage=200) == 1.00

    # Cross-JPY PnL conversion via USDJPY
    jpy_pnl = compute_lot_pnl_usd("GBPJPY", "BUY", 0.01, 195.00, 195.50, usdjpy_rate=150.0)
    assert abs(jpy_pnl - (0.50 * 1000.0 / 150.0)) < 0.05


@pytest.mark.asyncio
async def test_lot_order_breakeven_reset_and_intraday_atr_clamp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config.settings, "database_path", str(tmp_path / "pro_lot.db"))
    await init_db()
    broker = PaperBroker()

    bars = _make_gapped_intraday_bars(160, base=3646.0)
    last_px = float(bars[-1]["close"])
    tick_obj = _make_tick("XAUUSD", last_px, 0.25)

    async def _fake_candles(symbol: str, tf: str = "5m") -> list[dict[str, Any]]:
        return bars

    async def _fake_tick(symbol: str) -> TickSnapshot:
        return tick_obj.model_copy(update={"symbol": symbol})

    async def _fake_tick_profit(symbol: str, tp_tk: TickSnapshot) -> TickSnapshot:
        return tp_tk.model_copy(update={"symbol": symbol})

    monkeypatch.setattr(market_feed, "ensure_candles", _fake_candles)
    monkeypatch.setattr(market_feed, "get_latest_tick", _fake_tick)
    monkeypatch.setattr(market_feed, "latest_ticks", lambda: [tick_obj])

    # 1. Pro PaperBroker explicit lot_size + breakeven + paper-reset
    pos = await broker.open_order(
        ManualOrderRequest(
            symbol="XAUUSD",
            direction="BUY",
            entry_price=last_px,
            stop_loss=round(last_px - 6.0, 2),
            tp1=round(last_px + 10.0, 2),
            tp2=round(last_px + 16.0, 2),
            tp3=round(last_px + 22.0, 2),
            lot_size=0.01,
        ),
        live_price=last_px,
    )
    assert pos.lot_size == 0.01
    assert pos.contract_size == 100.0
    assert pos.broker_leverage_ratio == "1:200"
    assert 15.0 <= (pos.margin_used or 0.0) <= 22.0

    # Advance price into profit (+$4.00 on XAUUSD) then trigger 1-tap Breakeven Shield
    tick_profit = _make_tick("XAUUSD", round(last_px + 4.0, 2), 0.25)
    monkeypatch.setattr(market_feed, "get_latest_tick", lambda sym: _fake_tick_profit(sym, tick_profit))
    monkeypatch.setattr(market_feed, "latest_ticks", lambda: [tick_profit])
    await broker.mark_to_market({"XAUUSD": round(last_px + 4.0, 2)})
    be_pos = await broker.move_stop_to_breakeven(pos.id)
    assert be_pos is not None
    assert be_pos.stop_loss >= be_pos.entry_price
    assert be_pos.breakeven_armed is True

    reset_res = await broker.reset_paper_account(150.0)
    assert reset_res["starting_equity"] == 150.0
    assert len(await broker.list_positions("OPEN")) == 0

    # 2. PersonalWorkspaceService intraday ATR clamp + lot_size + breakeven
    storage = BrainStorage(db_path=str(tmp_path / "personal_lot.db"), database_url="")
    await storage.init()
    try:
        svc = PersonalWorkspaceService(storage=storage)
        await svc.update_config({"enabled_pairs": ["XAUUSD"], "ai_support_enabled": True})
        sig_resp = await svc.get_chart_signals("XAUUSD", "5m", include_ai=True)
        ai = sig_resp["ai_insight"]
        assert ai is not None
        sl_dist = abs(float(ai["recommended_entry"]) - float(ai["recommended_sl"]))
        res_dist = abs(float(ai["resistance_level"]) - float(ai["recommended_entry"]))
        # Must NEVER produce $158 SL or $745 Resistance on 5m XAUUSD!
        assert sl_dist <= 30.0
        assert res_dist <= 65.0

        p_trade = await svc.place_order(
            "XAUUSD",
            "BUY",
            timeframe="5m",
            lot_size=0.02,
            mt5_margin_leverage=200,
        )
        assert p_trade["lot_size"] == 0.02
        assert p_trade["quantity"] == 0.02
        assert p_trade["contract_size"] == 100.0
        assert p_trade["broker_leverage_ratio"] == "1:200"

        # Advance personal position into +$6.00 profit and verify 1-tap Breakeven Shield
        tick_profit2 = _make_tick("XAUUSD", round(float(p_trade["entry_price"]) + 6.0, 2), 0.25)
        monkeypatch.setattr(market_feed, "get_latest_tick", lambda sym: _fake_tick_profit(sym, tick_profit2))
        monkeypatch.setattr(market_feed, "latest_ticks", lambda: [tick_profit2])
        be_trade = await svc.move_stop_to_breakeven(p_trade["id"])
        assert be_trade is not None
        assert float(be_trade["stop_loss"]) >= float(be_trade["entry_price"])
        assert be_trade["breakeven_armed"] is True
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_micro_budgets_1_to_20_usd_and_spot_feed_not_falsely_delayed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify $1, $5, $10, $20 micro-budgets work end-to-end and live Spot/WS feeds never false-lock."""
    import time
    from app.assistant.memory import _extract_preference_payload
    from app.market.providers.base import Quote

    monkeypatch.setattr(config.settings, "database_path", str(tmp_path / "pro_micro.db"))
    await init_db()
    broker = PaperBroker()

    # 1. Pro PaperBroker reset accepts $1.00 and $5.00 micro-budgets
    for micro_bal in (1.0, 5.0, 10.0, 20.0):
        res = await broker.reset_paper_account(micro_bal)
        assert res["starting_equity"] == micro_bal
        assert res["equity"] == micro_bal

    # 2. Assistant NLU preference extractor never clamps to $50.0
    assert _extract_preference_payload("bütçem 1 dolar")["budget_usd"] == 1.0
    assert _extract_preference_payload("bütçeyi $5 yap")["budget_usd"] == 5.0
    assert _extract_preference_payload("10 usd")["budget_usd"] == 10.0

    # 3. PersonalWorkspaceService & AccountAutonomyService accept $1, $5, $10, $20
    bars = _make_gapped_intraday_bars(120, base=180.0)
    sol_tick = _make_tick("SOL/USDT", 180.0, 0.02)
    monkeypatch.setattr(market_feed, "ensure_candles", lambda sym, tf="5m": _async_val(bars))
    monkeypatch.setattr(market_feed, "get_latest_tick", lambda sym: _async_val(sol_tick.model_copy(update={"symbol": sym})))
    monkeypatch.setattr(market_feed, "latest_ticks", lambda: [sol_tick])

    storage = BrainStorage(db_path=str(tmp_path / "micro_brain.db"), database_url="")
    await storage.init()
    try:
        svc = PersonalWorkspaceService(storage=storage)
        for micro_b in (1.0, 5.0, 10.0, 20.0):
            cfg = await svc.update_config(
                {
                    "enabled_pairs": ["SOL/USDT", "XAUUSD"],
                    "order_budget_usd": micro_b,
                    "paper_starting_balance_usd": micro_b,
                }
            )
            assert cfg["order_budget_usd"] == micro_b
            assert cfg["paper_starting_balance_usd"] == micro_b

            st_reset = await svc.reset_paper_account(micro_b)
            assert st_reset["paper_summary"]["starting_balance_usd"] == micro_b

            tr = await svc.place_order("SOL/USDT", "BUY", timeframe="5m", budget_usd=micro_b, risk_pct_override=2.0)
            assert tr["status"] == "OPEN"
            assert float(tr["lot_size"]) >= 0.001

        auto_svc = AccountAutonomyService(storage=storage)
        created = await auto_svc.create_account(
            {
                "scope": "PERSONAL",
                "label": "Mikro $5 Test",
                "exchange": "PAPER",
                "budget_mode": "FIXED_USD",
                "budget_value": 5.0,
                "wallet_balance_usd": 10.0,
                "risk_mode": "FIXED_MARGIN_USD",
                "risk_value": 2.0,
            },
        )
        assert created["budget_value"] == 5.0
        assert created["wallet_balance_usd"] == 10.0
    finally:
        await storage.close()

    # 4. Live Swissquote Spot & Binance REST feeds at 6.5s age stay LIVE (not falsely Gecikmeli)
    now = time.time()
    market_feed.owner["XAUUSD"] = "spot"
    market_feed.providers()["spot"].health.connected = True
    market_feed.providers()["spot"].health.last_ok_ts = now
    market_feed.quotes["XAUUSD"] = Quote(
        symbol="XAUUSD",
        price=3646.0,
        bid=3645.8,
        ask=3646.2,
        change_pct=0.5,
        volume_24h=0.0,
        quote_ts=now - 25.0,
        received_ts=now - 6.5,
        provider="spot",
        provider_label="SWISSQUOTE SPOT",
        provider_symbol="XAUUSD",
        is_fallback=False,
        is_spot=True,
    )
    parity_xau = market_feed.evaluate_parity("XAUUSD")
    assert parity_xau["scalp_locked"] is False
    assert "CANLI SPOT" in parity_xau["feed_badge_tr"]

    # Fallback feed MUST still lock properly
    market_feed.quotes["XAUUSD"].is_fallback = True
    parity_fb = market_feed.evaluate_parity("XAUUSD")
    assert parity_fb["scalp_locked"] is True


async def _async_val(v: Any) -> Any:
    return v
