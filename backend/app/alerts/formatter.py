"""Rich WhatsApp Signal Message Formatter."""

from __future__ import annotations

from app.market.instruments import get_instrument
from app.models import SignalRecord


def format_whatsapp_signal(signal: SignalRecord) -> str:
    spec = get_instrument(signal.symbol)
    d = spec.decimals
    asset_tag = "GOLD" if signal.symbol == "XAUUSD" else ("SILVER" if signal.symbol == "XAGUSD" else signal.asset_class)

    if signal.direction == "BUY":
        action_line = f"🟢 ACTION: BUY (LONG) | Confidence: {signal.confidence}/100"
    elif signal.direction == "SELL":
        action_line = f"🔴 ACTION: SELL (SHORT) | Confidence: {signal.confidence}/100"
    else:
        action_line = f"🟡 ACTION: NEUTRAL (WATCH) | Confidence: {signal.confidence}/100"

    ratio_suffix = f" ({signal.broker_leverage_ratio})" if signal.broker_leverage_ratio else ""
    return (
        f"⚡ QUANTUM EDGE SIGNAL | {signal.symbol} ({asset_tag})\n"
        f"{action_line}\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"📍 Entry Zone: {signal.entry_low:.{d}f} - {signal.entry_high:.{d}f}\n"
        f"🛑 Stop Loss: {signal.stop_loss:.{d}f} (-{signal.sl_pct:.2f}%)\n"
        f"🎯 TP1: {signal.tp1:.{d}f} | TP2: {signal.tp2:.{d}f} | TP3: {signal.tp3:.{d}f}\n"
        f"⚖️ Risk/Reward: 1 : {signal.rr_ratio:.1f}\n"
        f"⚡ Kaldıraç: {signal.recommended_leverage}x{ratio_suffix} | Tahmini ROE: +%{signal.projected_roe_pct:.1f}\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"📊 Pattern: {signal.pattern_name}\n"
        f"📰 AI News Check: {signal.ai_news_check}\n"
        f"⏱️ Timeframe: {signal.timeframe} ({signal.htf_bias})"
    )
