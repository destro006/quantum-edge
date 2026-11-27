"""Verification suite for 100% Turkish WhatsApp formatting, deduped news copy, and anti-spam dispatch guard."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import time

import pytest

from app import config
from app.alerts.dispatcher import (
    dispatch_signal_to_recipients,
    is_actionable_for_auto_whatsapp,
)
from app.alerts.formatter import (
    format_ai_news_check_tr,
    format_whatsapp_daily_summary,
    format_whatsapp_signal,
    format_whatsapp_trade_close,
    format_whatsapp_trade_open,
    format_whatsapp_trade_update,
)
from app.database import get_db, init_db
from app.market.instruments import get_instrument
from app.models import SignalRecord, TickSnapshot, TradePosition
from app.strategies.base import StrategyResult
from app.strategies.confluence import confluence_scorer

FORBIDDEN_ENGLISH_TOKENS = (
    "SIGNAL",
    "ACTION:",
    "NEUTRAL",
    "WATCH",
    "Confidence",
    "Entry Zone",
    "Stop Loss",
    "Risk/Reward",
    "Pattern:",
    "AI News Check",
    "Timeframe",
    "No red-folder",
    "No Red-Folder",
    "Institutional Structure",
    "Range",
    "Bullish",
    "Bearish",
)


def _assert_zero_english_leaks(text: str) -> None:
    for tok in FORBIDDEN_ENGLISH_TOKENS:
        assert tok not in text, f"Forbidden English token {tok!r} leaked in:\n{text}"


def _make_tick(symbol: str, price: float) -> TickSnapshot:
    spec = get_instrument(symbol)
    half = spec.pip_size * 1.2
    return TickSnapshot(
        symbol=symbol,
        price=price,
        bid=price - half,
        ask=price + half,
        spread_pips=2.4,
        change_24h_pct=0.75,
        volume_24h=125000.0,
        timestamp=int(time.time()),
        source="SWISSQUOTE",
        status="LIVE",
    )


def _build_signal(
    symbol: str,
    direction: str,
    tech: float,
    mom: float,
    ai_summary: str,
    htf_bias: str,
    pattern_name: str,
    block_reason: str | None = None,
) -> SignalRecord:
    spec = get_instrument(symbol)
    px = 3567.0 if symbol == "XAUUSD" else 60585.0
    tick = _make_tick(symbol, px)
    if direction == "SELL":
        entry_low, entry_high = px - 25.0, px + 25.0
        sl, tp1, tp2, tp3 = px + 600.0, px - 1050.0, px - 1700.0, px - 2400.0
    else:
        entry_low, entry_high = px - 2.3, px + 2.3
        sl, tp1, tp2, tp3 = px - 18.47, px + 29.63, px + 51.83, px + 77.73
    strat = StrategyResult(
        direction=direction,
        technical_score=tech,
        momentum_score=mom,
        entry_low=entry_low,
        entry_high=entry_high,
        stop_loss=sl,
        tp1=tp1,
        tp2=tp2,
        tp3=tp3,
        rr_ratio=2.8,
        pattern_name=pattern_name,
        timeframe="15M",
        htf_bias=htf_bias,
        reasoning="Test setup",
    )
    sig = confluence_scorer.evaluate(
        spec=spec,
        strategy=strat,
        tick=tick,
        ai_sentiment=-0.45 if direction == "SELL" and "bearish" in ai_summary.lower() else (0.45 if direction == "BUY" and "bullish" in ai_summary.lower() else 0.0),
        ai_summary=ai_summary,
        ai_provider="Local-FinLexicon",
        current_utc_hour=14,
    )
    if block_reason is not None:
        sig = sig.model_copy(update={"can_execute": False, "status": "BLOCKED", "block_reason": block_reason})
    return sig


def test_whatsapp_buy_sell_neutral_100_percent_turkish_and_deduped():
    # 1. Deduplication check on overlapping English news text
    deduped = format_ai_news_check_tr(
        "Neutral macro flow / No red-folder conflict / No Red-Folder News (Neutral)",
        ai_sentiment_score=50.0,
        has_data=True,
    )
    assert deduped == "Nötr — Kritik Haber Çakışması Yok (50)"
    assert deduped.count("Kritik Haber Çakışması Yok") == 1

    # 2. Confirmed BUY signal (XAUUSD)
    buy_sig = _build_signal(
        "XAUUSD",
        "BUY",
        tech=94.0,
        mom=90.0,
        ai_summary="Neutral macro flow / No red-folder conflict / No Red-Folder News (Neutral)",
        htf_bias="HTF 4H Bullish",
        pattern_name="Institutional Structure",
    )
    buy_sig = buy_sig.model_copy(update={"can_execute": True, "status": "QUALIFIED", "pair_tier": "FOCUS"})
    buy_msg = format_whatsapp_signal(buy_sig)
    _assert_zero_english_leaks(buy_msg)
    assert "⚡ QUANTUM EDGE SİNYALİ | XAUUSD (ALTIN)" in buy_msg
    assert "🟢 İŞLEM: AL (LONG) | Güven Skoru: %" in buy_msg
    assert "📍 Giriş Bölgesi:" in buy_msg
    assert "🛑 Zarar Kes (SL):" in buy_msg
    assert "⚖️ Risk / Ödül:" in buy_msg
    assert "⚡ Önerilen Kaldıraç:" in buy_msg
    assert "Net ROE:" in buy_msg
    assert "🛡️ Likidasyon (Güvenli):" in buy_msg
    assert "📊 Yapı: Kurumsal Piyasa Yapısı" in buy_msg
    assert "📰 AI Haber Kontrolü: Nötr — Kritik Haber Çakışması Yok (50)" in buy_msg
    assert "⏱️ Zaman Dilimi: 15D (Üst Trend: 4S Yükseliş" in buy_msg

    # 3. Confirmed SELL signal (BTC/USDT)
    sell_sig = _build_signal(
        "BTC/USDT",
        "SELL",
        tech=92.0,
        mom=89.0,
        ai_summary="DXY Weakening / No Red-Folder News (Bearish)",
        htf_bias="HTF 4H Bearish",
        pattern_name="NY Session Liquidity Sweep + Order Block + Bearish FVG",
    )
    sell_sig = sell_sig.model_copy(update={"can_execute": True, "status": "QUALIFIED"})
    sell_msg = format_whatsapp_signal(sell_sig)
    _assert_zero_english_leaks(sell_msg)
    assert "⚡ QUANTUM EDGE SİNYALİ | BTC/USDT (BITCOIN)" in sell_msg
    assert "🔴 İŞLEM: SAT (SHORT) | Güven Skoru: %" in sell_msg
    assert "📊 Yapı: NY Seansı Likidite Süpürmesi + Emir Bloğu (OB) + Düşüş FVG Boşluğu" in sell_msg
    assert "⏱️ Zaman Dilimi: 15D (Üst Trend: 4S Düşüş" in sell_msg

    # 4. NEUTRAL / vetoed signal MUST show "— (İşlem Onaysız)" and never "1x | +%0.0"
    neutral_sig = _build_signal(
        "XAUUSD",
        "NEUTRAL",
        tech=32.0,
        mom=30.0,
        ai_summary="Neutral macro flow / No red-folder conflict / No Red-Folder News (Neutral)",
        htf_bias="HTF 4H Range",
        pattern_name="Institutional Structure",
        block_reason="Spread veya Güven Eşiği Yetersiz",
    )
    neutral_msg = format_whatsapp_signal(neutral_sig)
    _assert_zero_english_leaks(neutral_msg)
    assert "🟡 DURUM: NÖTR (İZLEME) | Güven Skoru: %" in neutral_msg
    assert "🚫 Durum Notu:" in neutral_msg
    assert "⚡ Kaldıraç & Net ROE: — (İşlem Onaysız)" in neutral_msg
    assert "1x | +%0.0" not in neutral_msg
    assert "⏱️ Zaman Dilimi: 15D (Üst Trend: 4S Yatay Bant)" in neutral_msg

    # 5. Lifecycle & /ozel Personal Workspace messages
    pos = TradePosition(
        id="pos-1",
        signal_id=buy_sig.id,
        symbol="XAUUSD",
        direction="BUY",
        broker="PAPER",
        quantity=1.0,
        entry_price=3567.0,
        current_price=3618.0,
        stop_loss=3548.5,
        tp1=3596.6,
        tp2=3618.8,
        tp3=3644.7,
        unrealized_pnl=510.0,
        realized_pnl=510.0,
        status="CLOSED",
        close_reason="TAKE_PROFIT_2",
        opened_at=datetime.now(timezone.utc).isoformat(),
        leverage=5.0,
        margin_used=7134.0,
        liquidation_price=2871.46,
        roe_pct=7.15,
    )
    for txt in (
        format_whatsapp_trade_open(pos, workspace="PRO"),
        format_whatsapp_trade_update(pos, "TP1_PARTIAL", workspace="PRO"),
        format_whatsapp_trade_close(pos, workspace="PERSONAL"),
        format_whatsapp_daily_summary({"trades": 4, "wins": 3, "losses": 1, "win_rate_pct": 75.0, "net_pnl_usd": 420.5, "net_pnl_pct": 2.1, "profit_factor": 2.4}, workspace="PERSONAL"),
        format_whatsapp_signal(buy_sig, workspace="PERSONAL"),
    ):
        _assert_zero_english_leaks(txt)
    assert "💎 KİŞİSEL ALAN" in format_whatsapp_trade_close(pos, workspace="PERSONAL")


@pytest.mark.asyncio
async def test_whatsapp_auto_dispatch_blocks_neutral_and_allows_manual_test(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(config.settings, "database_path", str(tmp_path / "wa_guard.db"))
    await init_db()
    conn = await get_db()
    try:
        await conn.execute(
            "INSERT INTO recipients (id, name, phone, assigned_pairs_json, min_confidence, enabled, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("r1", "Test", "+905551112233", '["ALL"]', 50, 1, datetime.now(timezone.utc).isoformat()),
        )
        await conn.commit()
    finally:
        await conn.close()

    neutral_sig = _build_signal(
        "XAUUSD",
        "NEUTRAL",
        tech=36.0,
        mom=36.0,
        ai_summary="Neutral macro flow / No red-folder conflict",
        htf_bias="HTF 4H Range",
        pattern_name="Institutional Structure",
        block_reason="Spread veya Güven Eşiği Yetersiz",
    )
    assert is_actionable_for_auto_whatsapp(neutral_sig) is False

    # Automatic dispatch MUST drop NEUTRAL / vetoed signals (0 deliveries)
    auto_res = await dispatch_signal_to_recipients(neutral_sig)
    assert auto_res == []

    # Manual test / status button explicitly allows NÖTR delivery
    manual_res = await dispatch_signal_to_recipients(neutral_sig, force_all=True, manual_trigger=True)
    assert len(manual_res) >= 1
    assert any(d.recipient_id == "r1" for d in manual_res)
    for rec in manual_res:
        assert "🟡 DURUM: NÖTR (İZLEME)" in rec.message_preview
        assert "⚡ Kaldıraç & Net ROE: — (İşlem Onaysız)" in rec.message_preview
        _assert_zero_english_leaks(rec.message_preview)
