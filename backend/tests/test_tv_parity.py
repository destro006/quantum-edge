"""Unit & Integration Tests for TradingView 1:1 Parity (Spot Feeds, Pine Script, Daily %, Anti-Stale Guard)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sys
import time

from fastapi.testclient import TestClient
import pandas as pd
import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.indicators.pine import pine_adx, pine_atr, pine_ema, pine_rma, pine_rsi, pine_session_vwap
from app.market.feed import MarketDataFeed
from app.market.instruments import get_instrument
from app.market.providers.base import Quote
from app.market.providers.spot_feed import parse_swissquote_payload
from app.services.audit_report import generate_performance_report_text
from tests.test_engines import _make_test_bars


def test_pine_rma_ema_rsi_atr_adx_and_session_vwap_exact_parity():
    # 1. Exact ta.rma & ta.ema SMA seeding check
    s = pd.Series([float(i) for i in range(1, 25)])
    r = pine_rma(s, 5)
    # Index 4 = exact SMA([1,2,3,4,5]) = 3.0
    assert r.iloc[4] == pytest.approx(3.0, rel=1e-9)
    # Index 5 = (3.0 * 4 + 6) / 5 = 3.6
    assert r.iloc[5] == pytest.approx(3.6, rel=1e-9)

    e = pine_ema(s, 5)
    # Index 4 = exact SMA([1,2,3,4,5]) = 3.0
    assert e.iloc[4] == pytest.approx(3.0, rel=1e-9)
    # Index 5 = (2/6)*6 + (4/6)*3.0 = 4.0
    assert e.iloc[5] == pytest.approx(4.0, rel=1e-9)

    # 2. RSI / ATR / ADX finite & bounded on 500 bars
    spec = get_instrument("XAUUSD")
    bars = _make_test_bars(spec, tf_sec=900, count=520, drift_pct=0.0005)
    df = pd.DataFrame(bars)
    rsi_s = pine_rsi(df["close"], 14)
    atr_s = pine_atr(df, 14)
    adx_s = pine_adx(df, 14)
    assert len(rsi_s) == 520 and 0.0 <= float(rsi_s.iloc[-1]) <= 100.0
    assert float(atr_s.iloc[-1]) > 0.0
    assert 0.0 <= float(adx_s.iloc[-1]) <= 100.0

    # 3. Session VWAP resets cleanly at 00:00 UTC boundary
    day0 = 1700006400  # Exact 00:00 UTC
    day1 = day0 + 86400
    vwap_df = pd.DataFrame(
        [
            {"time": day0, "open": 100.0, "high": 102.0, "low": 98.0, "close": 100.0, "volume": 10.0},
            {"time": day0 + 900, "open": 100.0, "high": 102.0, "low": 98.0, "close": 100.0, "volume": 10.0},
            # New UTC day jumps to 200 -> VWAP MUST reset to exact 200 hlc3 without carrying day0!
            {"time": day1, "open": 200.0, "high": 203.0, "low": 197.0, "close": 200.0, "volume": 5.0},
        ]
    )
    vw = pine_session_vwap(vwap_df)
    assert float(vw.iloc[0]) == pytest.approx(100.0, rel=1e-6)
    assert float(vw.iloc[2]) == pytest.approx(200.0, rel=1e-6)


def test_swissquote_spot_parser_daily_open_anchor_and_parity_guard():
    sample_sq = [
        {
            "topo": {"platform": "Swissquote", "server": "Live7"},
            "spreadProfilePrices": [
                {"spreadProfile": "premium", "bid": 3565.10, "ask": 3565.90},
                {"spreadProfile": "elite", "bid": 3565.30, "ask": 3565.70},
            ],
            "ts": int(time.time() * 1000),
        }
    ]
    q = parse_swissquote_payload("XAUUSD", sample_sq, now_ts=time.time())
    assert q is not None
    assert q.provider == "spot"
    assert q.provider_label == "SWISSQUOTE SPOT"
    assert q.price == pytest.approx(3565.50, rel=1e-6)
    assert q.spread_estimated is False
    assert q.is_fallback is False

    # Test Daily % anchor (UTC 00:00 for crypto, NY 17:00 for FX/Gold) & FeedParityGuard
    feed = MarketDataFeed()
    feed.binance.health.mark_ok()
    feed.yahoo.health.mark_ok()
    now = time.time()
    btc_epoch, btc_anchor = feed.session_open_epoch("CRYPTO", now)
    assert btc_anchor == "UTC 00:00"
    feed.set_daily_open("BTC/USDT", btc_epoch, 90000.0, btc_anchor)
    feed.update_quote(
        Quote(
            symbol="BTC/USDT",
            price=91800.0,
            bid=91799.0,
            ask=91801.0,
            change_pct=99.0,  # rolling 24h ignored when daily_open is set!
            volume_24h=1000.0,
            quote_ts=now,
            received_ts=now,
            provider="binance",
            provider_label="BINANCE WS",
            provider_symbol="BTCUSDT",
            is_fallback=False,
            is_spot=True,
        )
    )
    tk_btc = feed._tick("BTC/USDT")
    assert tk_btc.change_24h_pct == pytest.approx(2.0, rel=1e-3)
    assert tk_btc.daily_change_anchor == "UTC 00:00"
    assert tk_btc.tv_symbol == "BINANCE:BTCUSDT"
    assert tk_btc.scalp_locked is False

    # Stale > 3000ms locks Scalp on Crypto
    feed.quotes["BTC/USDT"].received_ts = now - 4.5
    ok_stale, reason_stale = feed.can_auto_scalp("BTC/USDT")
    assert ok_stale is False and reason_stale == "STALE_TICK_LATENCY"

    # Fallback Yahoo quote locks Scalp
    feed.owner["XAUUSD"] = "yahoo"
    feed.update_quote(
        Quote(
            symbol="XAUUSD",
            price=3565.0,
            bid=None,
            ask=None,
            change_pct=0.5,
            volume_24h=0.0,
            quote_ts=now,
            received_ts=now,
            provider="yahoo",
            provider_label="YFINANCE YEDEK",
            provider_symbol="GC=F",
            is_fallback=True,
            is_spot=False,
        )
    )
    ok_fb, reason_fb = feed.can_auto_scalp("XAUUSD")
    assert ok_fb is False and reason_fb == "FALLBACK_FEED"


def test_parity_endpoint_and_report_section7():
    txt = generate_performance_report_text()
    assert "7. TRADINGVIEW 1:1 EŞLEŞME DOĞRULAMA TABLOSU (SPOT + PINE SCRIPT)" in txt
    assert "BINANCE:BTCUSDT" in txt
    assert "OANDA:XAUUSD" in txt

    from app.main import app

    client = TestClient(app)
    r = client.get("/api/feeds/parity")
    assert r.status_code == 200
    rows = r.json()
    assert len(rows) == 17
    by_sym = {row["symbol"]: row for row in rows}
    assert by_sym["BTC/USDT"]["tv_symbol"] == "BINANCE:BTCUSDT"
    assert by_sym["XAUUSD"]["tv_symbol"] == "OANDA:XAUUSD"
