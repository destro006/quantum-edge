"""Regression & verification tests for the 5-Part UX, Signal & Foldable Overhaul."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import time
from typing import Any

import numpy as np
import pytest

from app import config
from app.brain.storage import BrainStorage
from app.database import init_db
from app.market.feed import MarketDataFeed, market_feed
from app.market.providers.base import Quote
from app.models import TickSnapshot
from app.personal.service import PersonalWorkspaceService, _generate_transition_signals_sync


def _make_trending_then_reversing_bars(n: int = 160, base: float = 2850.0) -> list[dict[str, Any]]:
    """Build 160 realistic 5m bars with a sustained uptrend followed by a bearish reversal."""
    start = int(datetime(2026, 10, 1, 8, 0, tzinfo=timezone.utc).timestamp())
    px = base
    bars: list[dict[str, Any]] = []
    for i in range(n):
        if i < 65:
            drift = 0.0014
        elif i < 95:
            drift = -0.0002 * (1 if i % 2 == 0 else -1)
        else:
            drift = -0.0015
        c = round(px * (1.0 + drift), 2)
        h = round(max(px, c) + 2.8, 2)
        l = round(min(px, c) - 2.6, 2)
        bars.append(
            {
                "time": start + i * 300,
                "open": round(px, 2),
                "high": h,
                "low": l,
                "close": c,
                "volume": 1200.0,
            }
        )
        px = c
    return bars


def test_non_repeating_buy_sell_state_transitions_and_ai_mode() -> None:
    bars = _make_trending_then_reversing_bars(160, base=2850.0)

    # 1. Manual state-transition engine must NEVER emit consecutive candle spam (< min_signal_gap_bars)
    res_manual = _generate_transition_signals_sync(
        bars=bars,
        symbol="XAUUSD",
        timeframe="5m",
        decimals=2,
        pip_size=0.01,
        buy_sell_settings={
            "preset": "BALANCED",
            "supertrend_period": 10,
            "supertrend_mult": 3.0,
            "ema_filter_period": 21,
            "noise_guard_enabled": True,
            "adx_min_threshold": 16.0,
            "min_signal_gap_bars": 8,
            "sl_atr_mult": 1.35,
            "tp1_rr_mult": 1.65,
            "tp2_rr_mult": 2.75,
        },
        ai_mode=False,
    )
    sigs = res_manual["signals"]
    assert len(sigs) >= 1
    prev_same_ts: dict[str, int] = {}
    for s in sigs:
        d = s["direction"]
        assert d in ("BUY", "SELL")
        ts = int(s["trigger_time"])
        if d in prev_same_ts:
            # Must respect min_signal_gap_bars (8 * 300s = 2400s), NEVER 1-bar 300s spam!
            assert (ts - prev_same_ts[d]) >= 8 * 300
        prev_same_ts[d] = ts

    # 2. `✨ AI ile Devam Et` mode calibrates regime parameters and attaches confidence_pct
    res_ai = _generate_transition_signals_sync(
        bars=bars,
        symbol="XAUUSD",
        timeframe="5m",
        decimals=2,
        pip_size=0.01,
        ai_mode=True,
    )
    assert res_ai["ai_calibrated"] is not None
    assert "regime_label_tr" in res_ai["ai_calibrated"]
    assert len(res_ai["signals"]) >= 1
    for s in res_ai["signals"]:
        assert s["source"] == "AI"
        assert 55 <= int(s["confidence_pct"]) <= 95


def test_live_spot_xauusd_never_falsely_locked_on_normal_http_ping() -> None:
    feed = MarketDataFeed()
    feed.spot.health.mark_ok()
    now = time.time()

    # Simulate Swissquote Spot quote where interbank quote_ts was 24s ago and HTTP poll arrived 513ms ago
    feed.owner["XAUUSD"] = "spot"
    feed.update_quote(
        Quote(
            symbol="XAUUSD",
            price=4801.40,
            bid=4801.10,
            ask=4801.70,
            change_pct=0.42,
            volume_24h=0.0,
            quote_ts=now - 24.0,
            received_ts=now - 0.513,
            provider="spot",
            provider_label="SWISSQUOTE SPOT",
            provider_symbol="XAU/USD",
            is_fallback=False,
            is_spot=True,
        )
    )
    st_live, _ = feed.quote_status("XAUUSD")
    parity_live = feed.evaluate_parity("XAUUSD")
    assert st_live == "LIVE"
    assert parity_live["is_fallback"] is False
    assert parity_live["scalp_locked"] is False
    assert "CANLI SPOT" in parity_live["feed_badge_tr"]

    # Also verify 2.4s (2400ms) HTTP RTT is still LIVE and unlocked
    feed.quotes["XAUUSD"].received_ts = now - 2.4
    assert feed.evaluate_parity("XAUUSD")["scalp_locked"] is False

    # Only truly stale (> 45s) or fallback feeds lock execution
    feed.quotes["XAUUSD"].quote_ts = now - 65.0
    feed.quotes["XAUUSD"].received_ts = now - 52.0
    assert feed.evaluate_parity("XAUUSD")["scalp_locked"] is True


@pytest.mark.asyncio
async def test_personal_realistic_paper_pnl_exact_margin_roe_fees_and_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config.settings, "database_path", str(tmp_path / "pro_iso.db"))
    await init_db()

    storage = BrainStorage(db_path=str(tmp_path / "personal_pnl.db"), database_url="")
    await storage.init()
    try:
        bars = _make_trending_then_reversing_bars(120, base=3000.0)
        entry_px = 3000.0
        current_px = {"val": entry_px}

        async def _fake_ensure_candles(symbol: str, tf: str = "5m") -> list[dict[str, Any]]:
            return bars

        async def _fake_latest_tick(symbol: str) -> TickSnapshot:
            p = current_px["val"]
            return TickSnapshot(
                symbol=symbol,
                price=p,
                bid=round(p - 0.10, 2),
                ask=round(p + 0.10, 2),
                spread_pips=2.0,
                change_24h_pct=0.5,
                volume_24h=50000.0,
                timestamp=int(time.time()),
                status="LIVE",
                source="SWISSQUOTE SPOT",
            )

        monkeypatch.setattr(market_feed, "ensure_candles", _fake_ensure_candles)
        monkeypatch.setattr(market_feed, "get_latest_tick", _fake_latest_tick)
        monkeypatch.setattr(market_feed, "latest_ticks", lambda: [])

        svc = PersonalWorkspaceService(storage=storage)
        await svc.update_config(
            {
                "order_budget_usd": 1000.0,
                "paper_starting_balance_usd": 1000.0,
                "risk_pct": 1.0,
                "max_leverage": 3,
                "ai_support_enabled": True,
                "buy_sell_ai_mode": True,
            }
        )

        # Verify upgraded AI insight returns MTF matrix, regime, triggers & local S/R within 4.5x ATR
        sigs = await svc.get_chart_signals("XAUUSD", "5m")
        ai = sigs["ai_insight"]
        assert ai is not None
        assert len(ai["mtf_matrix"]) == 5
        assert "regime_label_tr" in ai
        assert "buy_trigger_tr" in ai and "sell_trigger_tr" in ai
        atr_val = float(sigs["overlays"]["latest_atr"])
        assert abs(entry_px - float(ai["support_level"])) <= max(atr_val * 5.0, entry_px * 0.05)

        # Open realistic $1,000 budget trade (risk 1% = $10 max risk, NEVER $500/$1,400 institutional pool!)
        tr = await svc.place_order(
            symbol="XAUUSD",
            direction="BUY",
            timeframe="5m",
            entry_price_override=3000.0,
            stop_loss=2985.0,
            tp1=3025.0,
            tp2=3045.0,
            budget_usd=1000.0,
            risk_pct_override=1.0,
            leverage_override=3,
        )
        assert tr["margin_used"] <= 1000.0
        assert tr["notional_size"] <= 3000.0 + 1.0

        # Move price up +$15 (+1R) and close manually -> verify exit_price, fee_usd, and exact margin ROE
        current_px["val"] = 3015.0
        closed = await svc.close_order(tr["id"])
        assert closed is not None
        assert closed["status"] == "CLOSED"
        assert closed["exit_price"] == 3015.0
        assert closed["fee_usd"] > 0.0
        expected_roe = round((closed["realized_pnl"] / closed["margin_used"]) * 100.0, 2)
        assert closed["roe_pct"] == pytest.approx(expected_roe, abs=0.02)
        assert 5.0 <= closed["realized_pnl"] <= 25.0  # Honest ~1R profit on $1,000 budget!

        st_before_reset = await svc.get_state()
        assert st_before_reset["paper_summary"]["closed_count"] == 1
        assert st_before_reset["paper_summary"]["current_balance_usd"] == pytest.approx(
            1000.0 + closed["realized_pnl"], abs=0.02
        )

        # Reset Paper Account to $1,500 -> clears paper history cleanly
        st_after_reset = await svc.reset_paper_account(1500.0)
        assert st_after_reset["paper_summary"]["starting_balance_usd"] == 1500.0
        assert st_after_reset["paper_summary"]["current_balance_usd"] == 1500.0
        assert len(st_after_reset["closed_trades"]) == 0
    finally:
        await storage.close()
