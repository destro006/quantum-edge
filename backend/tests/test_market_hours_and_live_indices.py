"""Automated tests for Canonical Weekend Schedule Engine, False-Latency Elimination, and Live NAS100/US30 Bridge."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import pytest
from httpx import ASGITransport, AsyncClient

from app.brain import pruner_and_scorecard as pas
from app.brain.pruner_and_scorecard import PairExpectancyPruner
from app.database import ring_store
from app.main import app
from app.market.feed import MarketDataFeed, market_feed
from app.market.providers.base import Quote
from app.market.providers.spot_feed import (
    align_bars_to_live_scale,
    parse_cnbc_quote_payload,
    parse_tradingview_scan_payload,
)
from app.market.schedule import NY_TZ, evaluate_market_schedule


def test_saturday_weekend_schedule_and_focus_slot_protection(monkeypatch: pytest.MonkeyPatch) -> None:
    # Saturday 2026-11-28 14:00:00 UTC (09:00 EST — weekend closed for FX, Metals, Indices; open 24/7 for Crypto)
    sat_ts = datetime(2026, 11, 28, 14, 0, 0, tzinfo=timezone.utc).timestamp()
    fri_close_ts = datetime(2026, 11, 27, 17, 0, 0, tzinfo=NY_TZ).timestamp()

    for closed_sym in ("XAUUSD", "EURUSD", "NAS100", "US30"):
        sched = evaluate_market_schedule(closed_sym, now_ts=sat_ts)
        assert sched.market_open is False
        assert sched.closure_kind == "WEEKEND"
        assert "TSİ" in sched.reopens_at_tr
        assert "Piyasa Kapalı" in sched.status_label_tr

    btc_sched = evaluate_market_schedule("BTC/USDT", now_ts=sat_ts)
    assert btc_sched.market_open is True
    assert btc_sched.closure_kind == "OPEN"

    # Daily NY rollover check (Tuesday 2026-12-01 17:02 America/New_York) -> COMMODITIES rollover maintenance
    tue_rollover_ts = datetime(2026, 12, 1, 17, 2, 0, tzinfo=NY_TZ).timestamp()
    roll_sched = evaluate_market_schedule("XAUUSD", now_ts=tue_rollover_ts)
    assert roll_sched.market_open is False
    assert roll_sched.closure_kind == "DAILY_ROLLOVER"

    # Verify MarketDataFeed returns MARKET_CLOSED (never DELAYED / GECİKMELİ / YEDEK VERİ) on Saturday
    feed = MarketDataFeed()
    feed.binance.health.connected = True
    feed.binance.health.last_ok_ts = sat_ts
    feed.spot.health.connected = True
    feed.spot.health.last_ok_ts = sat_ts

    feed.quotes["BTC/USDT"] = Quote(
        symbol="BTC/USDT",
        price=94500.0,
        bid=94499.5,
        ask=94500.5,
        change_pct=1.4,
        volume_24h=12000.0,
        quote_ts=sat_ts - 1.0,
        received_ts=sat_ts - 0.12,
        provider="binance",
        provider_label="BINANCE WS",
        provider_symbol="BTCUSDT",
        is_fallback=False,
    )
    for sym, px in (("XAUUSD", 3653.50), ("EURUSD", 1.05820), ("NAS100", 26756.25), ("US30", 50814.80)):
        feed.quotes[sym] = Quote(
            symbol=sym,
            price=px,
            bid=px - 0.2,
            ask=px + 0.2,
            change_pct=0.5,
            volume_24h=0.0,
            quote_ts=fri_close_ts,
            received_ts=sat_ts - 0.215,
            provider="spot",
            provider_label="SWISSQUOTE SPOT",
            provider_symbol=sym,
            is_fallback=False,
        )

    assert feed.quote_status("BTC/USDT", now_ts=sat_ts)[0] == "LIVE"
    for sym in ("XAUUSD", "EURUSD", "NAS100", "US30"):
        st_code, _ = feed.quote_status(sym, now_ts=sat_ts)
        parity = feed.evaluate_parity(sym, now_ts=sat_ts)
        tk = feed._tick(sym, now_ts=sat_ts)
        assert st_code == "MARKET_CLOSED"
        assert parity["is_fallback"] is False
        assert parity["feed_badge_tr"] == "🌙 Piyasa Kapalı"
        assert "GECİKMELİ" not in parity["feed_badge_tr"]
        assert tk.market_open is False
        assert tk.status == "MARKET_CLOSED"
        assert "TSİ" in tk.reopens_at_tr

    # Verify Focus Pair eligibility is protected over the weekend (`XAUUSD` stays FOCUS, NOT FOCUS_FEED_LOCKED)
    orig_quotes = dict(market_feed.quotes)
    orig_owner = dict(market_feed.owner)
    try:
        market_feed.owner["XAUUSD"] = "spot"
        market_feed.quotes["XAUUSD"] = Quote(
            symbol="XAUUSD",
            price=3653.50,
            bid=3653.20,
            ask=3653.80,
            change_pct=0.4,
            volume_24h=0.0,
            quote_ts=fri_close_ts,
            received_ts=sat_ts,
            provider="spot",
            provider_label="SWISSQUOTE SPOT",
            provider_symbol="OANDA:XAUUSD",
            is_fallback=True,  # Even if a Friday close came from fallback, weekend closure must NOT lock Focus!
        )
        monkeypatch.setattr(
            market_feed,
            "effective_schedule",
            lambda s, now_ts=None: evaluate_market_schedule(s, now_ts=sat_ts),
        )
        assert pas.is_symbol_feed_locked("XAUUSD") is False

        pruner = PairExpectancyPruner()
        pruner.update(
            [],
            {
                "XAUUSD": {
                    "trades": 28,
                    "win_rate_pct": 62.0,
                    "profit_factor": 1.68,
                    "post_fee_net_pct": 14.5,
                    "positive_folds": 4,
                    "max_drawdown_pct": 4.2,
                    "avg_rr": 2.1,
                }
            },
        )
        assert "XAUUSD" in pruner.focus_set
        assert pruner.tier_for("XAUUSD") == "FOCUS"
    finally:
        market_feed.quotes.clear()
        market_feed.quotes.update(orig_quotes)
        market_feed.owner.clear()
        market_feed.owner.update(orig_owner)


def test_open_market_248ms_and_1200ms_rtt_never_flagged_delayed() -> None:
    # Tuesday 2026-12-01 14:00:00 UTC (09:00 EST — London/NY FX & Gold open)
    tue_ts = datetime(2026, 12, 1, 14, 0, 0, tzinfo=timezone.utc).timestamp()

    feed = MarketDataFeed()
    feed.spot.health.connected = True
    feed.spot.health.last_ok_ts = tue_ts

    for sym, px, lp_age_sec, rtt_sec in (
        ("XAUUSD", 3662.40, 12.0, 0.248),   # 248ms HTTP RTT
        ("EURUSD", 1.05940, 340.0, 0.185),  # Quiet interbank BBO (quote_ts 340s old) but freshly polled 185ms ago!
        ("GBPUSD", 1.27410, 8.0, 1.200),    # 1200ms cloud TLS RTT
    ):
        feed.quotes[sym] = Quote(
            symbol=sym,
            price=px,
            bid=px * 0.9999,
            ask=px * 1.0001,
            change_pct=0.25,
            volume_24h=0.0,
            quote_ts=tue_ts - lp_age_sec,
            received_ts=tue_ts - rtt_sec,
            provider="spot",
            provider_label="SWISSQUOTE SPOT",
            provider_symbol=f"OANDA:{sym}",
            is_fallback=False,
            is_spot=True,
        )
        st_code, _ = feed.quote_status(sym, now_ts=tue_ts)
        parity = feed.evaluate_parity(sym, now_ts=tue_ts)
        assert st_code == "LIVE"
        assert parity["is_fallback"] is False
        assert parity["scalp_locked"] is False
        assert "CANLI" in parity["feed_badge_tr"]
        assert "GECİKMELİ" not in parity["feed_badge_tr"]

    # True >60s stale poll during open market transitions to DELAYED
    feed.quotes["XAUUSD"].quote_ts = tue_ts - 75.0
    feed.quotes["XAUUSD"].received_ts = tue_ts - 65.0
    st_stale, _ = feed.quote_status("XAUUSD", now_ts=tue_ts)
    assert st_stale == "DELAYED"


def test_live_indices_tv_cnbc_parsers_and_basis_aligned_candles() -> None:
    # Tuesday 2026-12-01 15:30:00 UTC (10:30 EST — US regular cash & CFD session open)
    tue_open_ts = datetime(2026, 12, 1, 15, 30, 0, tzinfo=timezone.utc).timestamp()

    tv_payload = {
        "totalCount": 2,
        "data": [
            {"s": "OANDA:NAS100USD", "d": [26755.4, 26754.6, 26756.2, 26850.0, 26500.0, 1.15]},
            {"s": "OANDA:US30USD", "d": [50814.8, 50810.6, 50819.0, 50957.0, 50400.0, 0.79]},
        ],
    }
    tv_quotes = parse_tradingview_scan_payload(tv_payload, now_ts=tue_open_ts)
    assert "NAS100" in tv_quotes and "US30" in tv_quotes
    assert tv_quotes["NAS100"].is_fallback is False
    assert tv_quotes["US30"].is_fallback is False
    assert tv_quotes["NAS100"].price == pytest.approx(26755.4, abs=0.05)
    assert tv_quotes["US30"].bid == pytest.approx(50810.6)
    assert tv_quotes["US30"].ask == pytest.approx(50819.0)

    cnbc_payload = {
        "FormattedQuoteResult": {
            "FormattedQuote": [
                {
                    "symbol": "@ND.1",
                    "last": "26,756.25",
                    "change_pct": "+2.51%",
                    "last_time": "2026-12-01T10:29:55.000-0500",
                },
                {
                    "symbol": ".DJI",
                    "last": "50,774.94",
                    "change_pct": "+1.18%",
                    "last_time": "2026-12-01T10:29:50.000-0500",
                },
            ]
        }
    }
    cnbc_quotes = parse_cnbc_quote_payload(cnbc_payload, now_ts=tue_open_ts)
    assert cnbc_quotes["NAS100"].price == pytest.approx(26756.25)
    assert cnbc_quotes["NAS100"].is_fallback is False
    assert cnbc_quotes["US30"].price == pytest.approx(50774.94)
    assert cnbc_quotes["US30"].is_fallback is False

    # Verify MarketDataFeed unlocks NAS100 & US30 as LIVE (`🟢 CANLI`) when Tier 2/3 quote is active
    feed = MarketDataFeed()
    feed.spot.health.connected = True
    feed.spot.health.last_ok_ts = tue_open_ts
    feed.update_quote(tv_quotes["NAS100"])
    feed.update_quote(tv_quotes["US30"])

    for idx_sym in ("NAS100", "US30"):
        st_idx, _ = feed.quote_status(idx_sym, now_ts=tue_open_ts)
        par_idx = feed.evaluate_parity(idx_sym, now_ts=tue_open_ts)
        assert st_idx == "LIVE"
        assert par_idx["is_fallback"] is False
        assert par_idx["scalp_locked"] is False
        assert "CANLI" in par_idx["feed_badge_tr"]

    # Verify Scale-Consistent Candle Alignment (0 artificial basis jump between ^NDX 26726.0 and CFD 26755.4)
    raw_bars = [
        {"time": int(tue_open_ts) - 1800, "open": 26700.0, "high": 26715.0, "low": 26690.0, "close": 26710.0, "volume": 100.0},
        {"time": int(tue_open_ts) - 900, "open": 26710.0, "high": 26730.0, "low": 26705.0, "close": 26726.0, "volume": 120.0},
    ]
    aligned = align_bars_to_live_scale(raw_bars, 26755.4, tf_sec=900)
    assert aligned[-1]["close"] == pytest.approx(26755.4)
    assert (aligned[-1]["close"] - aligned[0]["close"]) == pytest.approx(16.0)  # Exact candle body/range preserved!

    # Sanity guard (< 5%): corrupt +12% spike tick must NOT corrupt candle close
    orig_nas_bars = ring_store.get_candles("NAS100", "15m")
    try:
        feed.store_candles("NAS100", "15m", aligned, "LIVE CFD/SPOT (ALIGNED)")
        corrupt_tick = Quote(
            symbol="NAS100",
            price=31000.0,  # >15% jump -> blocked by <5% sanity guard
            bid=30999.0,
            ask=31001.0,
            change_pct=0.0,
            volume_24h=0.0,
            quote_ts=tue_open_ts,
            received_ts=tue_open_ts,
            provider="spot",
            provider_label="TRADINGVIEW CANLI CFD",
            provider_symbol="OANDA:NAS100USD",
            is_fallback=False,
        )
        feed._apply_price_to_candles(corrupt_tick)
        assert ring_store.get_candles("NAS100", "15m")[-1]["close"] == pytest.approx(26755.4)
    finally:
        if orig_nas_bars:
            ring_store.set_candles("NAS100", "15m", orig_nas_bars)
        else:
            ring_store.candles.pop(("NAS100", "15m"), None)


@pytest.mark.asyncio
async def test_quantum_uzman_weekend_market_closed_awareness(monkeypatch: pytest.MonkeyPatch) -> None:
    sat_ts = datetime(2026, 11, 28, 14, 0, 0, tzinfo=timezone.utc).timestamp()
    fri_close_ts = datetime(2026, 11, 27, 17, 0, 0, tzinfo=NY_TZ).timestamp()

    orig_q = market_feed.quotes.get("XAUUSD")
    orig_owner = market_feed.owner.get("XAUUSD", "spot")
    try:
        market_feed.owner["XAUUSD"] = "spot"
        market_feed.quotes["XAUUSD"] = Quote(
            symbol="XAUUSD",
            price=3653.50,
            bid=3653.20,
            ask=3653.80,
            change_pct=0.4,
            volume_24h=0.0,
            quote_ts=fri_close_ts,
            received_ts=sat_ts,
            provider="spot",
            provider_label="SWISSQUOTE SPOT",
            provider_symbol="OANDA:XAUUSD",
            is_fallback=False,
        )
        monkeypatch.setattr(
            market_feed,
            "effective_schedule",
            lambda s, now_ts=None: evaluate_market_schedule(s, now_ts=sat_ts),
        )
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            r_diag = await client.post(
                "/api/assistant/command",
                json={"prompt": "Altın neden işlem açmadı?", "symbol": "XAUUSD", "timeframe": "15m"},
            )
            assert r_diag.status_code == 200
            body_diag = r_diag.json()
            assert "hafta sonu tatilinde" in body_diag["reply_tr"].lower()
            assert "test & simülasyon" in body_diag["reply_tr"].lower()

            r_qna = await client.post(
                "/api/assistant/command",
                json={"prompt": "XAUUSD ne durumda?", "symbol": "XAUUSD", "timeframe": "15m"},
            )
            assert r_qna.status_code == 200
            assert "hafta sonu tatilinde" in r_qna.json()["reply_tr"].lower()
    finally:
        market_feed.owner["XAUUSD"] = orig_owner
        if orig_q is not None:
            market_feed.quotes["XAUUSD"] = orig_q
        else:
            market_feed.quotes.pop("XAUUSD", None)
