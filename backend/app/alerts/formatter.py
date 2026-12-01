"""100% Turkish Rich WhatsApp Signal & Lifecycle Message Formatter."""

from __future__ import annotations

import re
from typing import Any

from app.i18n import _translate_text_tr
from app.market.instruments import get_instrument
from app.models import SignalRecord, TradePosition

SEPARATOR_LINE = "──────────────────────────────"

ASSET_DISPLAY_TR: dict[str, str] = {
    "XAUUSD": "ALTIN",
    "XAGUSD": "GÜMÜŞ",
    "BTC/USDT": "BITCOIN",
    "ETH/USDT": "ETHEREUM",
    "SOL/USDT": "SOLANA",
    "BNB/USDT": "BNB",
    "XRP/USDT": "XRP",
    "DOGE/USDT": "DOGECOIN",
    "EURUSD": "EURO / DOLAR",
    "GBPUSD": "STERLİN / DOLAR",
    "USDJPY": "DOLAR / YEN",
    "GBPJPY": "STERLİN / YEN",
    "AUDUSD": "AVUSTRALYA DOLARI",
    "USDCAD": "KANADA DOLARI",
    "EURJPY": "EURO / YEN",
    "NAS100": "NASDAQ 100",
    "US30": "DOW JONES 30",
}

ASSET_CLASS_TR: dict[str, str] = {
    "CRYPTO": "KRİPTO",
    "COMMODITIES": "EMTİA",
    "FOREX": "DÖVİZ",
    "INDICES": "ENDEKS",
}

_TF_REGEX = re.compile(r"\b(1M|5M|15M|30M|1H|4H|1D)\b", re.IGNORECASE)


def asset_label_tr(symbol: str, asset_class: str = "") -> str:
    if symbol in ASSET_DISPLAY_TR:
        return ASSET_DISPLAY_TR[symbol]
    return ASSET_CLASS_TR.get(asset_class.upper(), asset_class or "VARLIK")


def translate_timeframe_tr(tf: str) -> str:
    def _sub(m: re.Match[str]) -> str:
        tok = m.group(1).upper()
        if tok.endswith("M"):
            return f"{tok[:-1]}D"
        if tok.endswith("H"):
            return f"{tok[:-1]}S"
        if tok == "1D":
            return "1G"
        return tok

    return _TF_REGEX.sub(_sub, (tf or "15M").strip())


def translate_htf_bias_tr(htf_bias: str) -> str:
    raw = (htf_bias or "").strip()
    if not raw:
        return "4S Yatay Bant"
    txt = _translate_text_tr(raw)
    txt = re.sub(r"^\s*HTF\s+", "", txt, flags=re.IGNORECASE)
    txt = translate_timeframe_tr(txt)
    replacements = [
        (r"\bBullish\b", "Yükseliş"),
        (r"\bBearish\b", "Düşüş"),
        (r"\bNeutral\b", "Nötr"),
        (r"\bRange\b", "Yatay Bant"),
        (r"\bConsolidation\b", "Konsolidasyon"),
        (r"\bStructure\b", "Yapısı"),
        (r"\bLock\b", "Kilidi"),
        (r"\bScalp Bias\b", "Scalp Eğilimi"),
        (r"\bMixed\b", "Karışık"),
        (r"\bMacro\b", "Makro"),
    ]
    for pat, dst in replacements:
        txt = re.sub(pat, dst, txt, flags=re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", txt).strip()


def translate_pattern_tr(pattern: str) -> str:
    raw = (pattern or "").strip()
    if not raw:
        return "Kurumsal Piyasa Yapısı"
    txt = _translate_text_tr(raw)
    replacements = [
        (r"\bInstitutional Structure\b", "Kurumsal Piyasa Yapısı"),
        (r"\bOrder Block\b", "Emir Bloğu"),
        (r"\bLiquidity Sweep\b", "Likidite Süpürmesi"),
        (r"\bBreakout\b", "Kırılım"),
        (r"\bPullback\b", "Geri Çekilme"),
        (r"\bSqueeze\b", "Sıkışma"),
        (r"\bContinuation\b", "Devamı"),
        (r"\bRetracement\b", "Geri Çekilme"),
        (r"\bDivergence\b", "Uyumsuzluk"),
        (r"\bSession\b", "Seansı"),
        (r"\bLondon\b", "Londra"),
        (r"\bVolatility\b", "Volatilite"),
        (r"\bOpening Range\b", "Açılış Aralığı"),
        (r"\bRange\b", "Yatay Bant"),
        (r"\bBullish\b", "Yükseliş"),
        (r"\bBearish\b", "Düşüş"),
        (r"\bNeutral\b", "Nötr"),
        (r"\bStructure\b", "Piyasa Yapısı"),
    ]
    for pat, dst in replacements:
        txt = re.sub(pat, dst, txt, flags=re.IGNORECASE)
    # Normalize standalone FVG -> FVG Boşluğu without duplicating "Boşluğu"
    txt = re.sub(r"\bFVG\b(?!\s+Boşluğu)", "FVG Boşluğu", txt)
    txt = txt.replace("FVG Boşluğu Boşluğu", "FVG Boşluğu")
    return re.sub(r"\s{2,}", " ", txt).strip()


def format_ai_news_check_tr(
    raw_news: str,
    ai_sentiment_score: float | None = None,
    has_data: bool = True,
) -> str:
    raw = (raw_news or "").strip()
    low = raw.lower()
    score_val = int(round(ai_sentiment_score)) if ai_sentiment_score is not None else 50

    if "high-impact" in low or "haber kalkanı" in low or "news guard" in low or "yüksek etkili haber" in low:
        return "Yüksek Etkili Haber Kalkanı Aktif (<15dk)"

    if (
        not raw
        or "neutral macro flow" in low
        or "no red-folder" in low
        and ("neutral" in low or "conflict" in low)
        and "dxy" not in low
        and "bullish" not in low
        and "bearish" not in low
    ) or "veri yok" in low or "nötr (veri yok" in low:
        return f"Nötr — Kritik Haber Çakışması Yok ({score_val})"

    txt = _translate_text_tr(raw)
    txt = re.sub(r"\bDXY Weakening\b", "DXY Zayıflıyor", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\bNo Red-Folder News\b", "Kritik Haber Çakışması Yok", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\bNo red-folder conflict\b", "Kritik Haber Çakışması Yok", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\bNeutral macro flow\b", "Nötr makro akış", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\bBullish macro tone\b", "Yükseliş Yönlü Makro Ton", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\bBearish macro pressure\b", "Düşüş Yönlü Makro Baskı", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\bBullish\b", "Yükseliş", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\bBearish\b", "Düşüş", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\bNeutral\b", "Nötr", txt, flags=re.IGNORECASE)
    txt = txt.replace("Yüksek Etkili Haber Engeli Yok", "Kritik Haber Çakışması Yok")

    # Split on "/" or "—" and deduplicate semantically repeated clauses
    parts = [p.strip(" .") for p in re.split(r"\s*/\s*|\s+—\s+", txt) if p.strip(" .")]
    deduped: list[str] = []
    seen_norm: set[str] = set()
    for part in parts:
        # Strip trailing duplicated "(Nötr)" if Nötr already represented
        norm = re.sub(r"[^a-zçğıöşü0-9]+", "", part.lower())
        if "kritikhaberçakışmasıyok" in norm:
            # Handle trailing (Nötr) inside the same part cleanly
            clean_p = re.sub(r"\(\s*Nötr\s*\)", "", part, flags=re.IGNORECASE).strip()
            part_key = "kritikhabercakismasiyok"
            if part_key in seen_norm:
                # Preserve tone suffix like (Yükseliş)/(Düşüş) if attached
                m_tone = re.search(r"\((Yükseliş|Düşüş)\)", part)
                if m_tone and deduped and m_tone.group(0) not in deduped[-1]:
                    deduped[-1] = f"{deduped[-1]} {m_tone.group(0)}"
                continue
            seen_norm.add(part_key)
            if "(Yükseliş)" in part or "(Düşüş)" in part:
                deduped.append(part)
            else:
                deduped.append(clean_p)
            continue
        if norm in seen_norm:
            continue
        seen_norm.add(norm)
        deduped.append(part)

    out = " — ".join(deduped).strip()
    if not out or out.lower().startswith("nötr makro akış"):
        return f"Nötr — Kritik Haber Çakışması Yok ({score_val})"
    if not has_data and f"({score_val})" not in out and "(" not in out:
        out = f"{out} ({score_val})"
    return out


def translate_veto_reason_tr(signal: SignalRecord) -> str:
    if signal.block_reason:
        txt = _translate_text_tr(signal.block_reason)
        txt = txt.replace("126G", "Çoklu Rejim")
        txt = re.sub(r"\bBullish\b", "Yükseliş", txt, flags=re.IGNORECASE)
        txt = re.sub(r"\bBearish\b", "Düşüş", txt, flags=re.IGNORECASE)
        txt = re.sub(r"\bNeutral\b", "Nötr", txt, flags=re.IGNORECASE)
        return f"{txt} — İşlem Onaysız" if "onaysız" not in txt.lower() else txt
    if signal.pair_tier == "QUARANTINED":
        return f"{signal.symbol} KARANTİNA altında — İşlem Onaysız"
    if signal.direction == "NEUTRAL":
        if signal.confidence < 75:
            return f"Spread veya Güven Eşiği Yetersiz (Güven %{signal.confidence} < %75) — İşlem Onaysız"
        return "Yön Teyidi Bekleniyor — İşlem Onaysız"
    return "Risk veya Kâr/Zarar Kapısı Onaysız — İşlem Onaysız"


SIGNALS_EDGE_WARNING_TR = (
    "⚠️ GÖZLEM MODU: Sinyaller komisyon dahil 6 aylık testte kanıtlanmış bir avantaj göstermedi. "
    "Yalnızca izleme amaçlıdır; otomatik bildirim gönderilmez, gerçek parayla işlem için kullanmayın."
)


def _format_whatsapp_signal_core(signal: SignalRecord, workspace: str = "PRO") -> str:
    spec = get_instrument(signal.symbol)
    d = spec.decimals
    asset_tr = asset_label_tr(signal.symbol, signal.asset_class)
    ws_prefix = "💎 KİŞİSEL ALAN | " if workspace.upper() == "PERSONAL" else ""

    pattern_tr = translate_pattern_tr(signal.pattern_name)
    news_tr = format_ai_news_check_tr(
        signal.ai_news_check,
        ai_sentiment_score=signal.pillars.ai_sentiment_score,
        has_data=signal.ai_news_has_data,
    )
    tf_tr = translate_timeframe_tr(signal.timeframe)
    htf_tr = translate_htf_bias_tr(signal.htf_bias)

    is_actionable = bool(
        signal.can_execute
        and signal.direction in ("BUY", "SELL")
        and signal.block_reason is None
        and signal.pair_tier != "QUARANTINED"
    )

    if is_actionable:
        # Turkish-first action header + broker order-side token (matches trade lifecycle messages)
        if signal.direction == "BUY":
            action_line = (
                f"🟢 İŞLEM: AL (LONG) | Güven Skoru: %{signal.confidence}\n"
                f"🧾 Broker Emri: BUY (AL)"
            )
        else:
            action_line = (
                f"🔴 İŞLEM: SAT (SHORT) | Güven Skoru: %{signal.confidence}\n"
                f"🧾 Broker Emri: SELL (SAT)"
            )

        ratio_suffix = f" ({signal.broker_leverage_ratio})" if signal.broker_leverage_ratio else ""
        if signal.projected_roe_tp2_pct > signal.projected_roe_pct and signal.projected_roe_pct > 0:
            roe_str = f"+%{signal.projected_roe_pct:.1f} – %{signal.projected_roe_tp2_pct:.1f}"
        else:
            roe_str = f"+%{signal.projected_roe_pct:.1f}"
        liq_str = f"{signal.liquidation_price:.{d}f}" if signal.liquidation_price > 0 else "—"

        return (
            f"⚡ {ws_prefix}QUANTUM EDGE SİNYALİ | {signal.symbol} ({asset_tr})\n"
            f"{action_line}\n"
            f"{SEPARATOR_LINE}\n"
            f"📍 Giriş Bölgesi: {signal.entry_low:.{d}f} - {signal.entry_high:.{d}f}\n"
            f"🛑 Zarar Kes (SL): {signal.stop_loss:.{d}f} (-%{signal.sl_pct:.2f})\n"
            f"🎯 TP1: {signal.tp1:.{d}f} | TP2: {signal.tp2:.{d}f} | TP3: {signal.tp3:.{d}f}\n"
            f"⚖️ Risk / Ödül: 1 : {signal.rr_ratio:.1f}\n"
            f"⚡ Önerilen Kaldıraç: {signal.recommended_leverage}x{ratio_suffix} | Net ROE: {roe_str}\n"
            f"🛡️ Likidasyon (Güvenli): {liq_str}\n"
            f"{SEPARATOR_LINE}\n"
            f"📊 Yapı: {pattern_tr}\n"
            f"📰 AI Haber Kontrolü: {news_tr}\n"
            f"⏱️ Zaman Dilimi: {tf_tr} (Üst Trend: {htf_tr})"
        )

    veto_reason_tr = translate_veto_reason_tr(signal)
    return (
        f"⚡ {ws_prefix}QUANTUM EDGE SİNYALİ | {signal.symbol} ({asset_tr})\n"
        f"🟡 DURUM: NÖTR (İZLEME) | Güven Skoru: %{signal.confidence}\n"
        f"🚫 Durum Notu: {veto_reason_tr}\n"
        f"{SEPARATOR_LINE}\n"
        f"📍 Referans Bölgesi: {signal.entry_low:.{d}f} - {signal.entry_high:.{d}f}\n"
        f"🛑 Referans SL: {signal.stop_loss:.{d}f} (-%{signal.sl_pct:.2f})\n"
        f"🎯 Referans TP1: {signal.tp1:.{d}f} | TP2: {signal.tp2:.{d}f} | TP3: {signal.tp3:.{d}f}\n"
        f"⚖️ Risk / Ödül: 1 : {signal.rr_ratio:.1f}\n"
        f"⚡ Kaldıraç & Net ROE: — (İşlem Onaysız)\n"
        f"{SEPARATOR_LINE}\n"
        f"📊 Yapı: {pattern_tr}\n"
        f"📰 AI Haber Kontrolü: {news_tr}\n"
        f"⏱️ Zaman Dilimi: {tf_tr} (Üst Trend: {htf_tr})"
    )


def format_whatsapp_signal(signal: SignalRecord, workspace: str = "PRO") -> str:
    body = _format_whatsapp_signal_core(signal, workspace)
    try:
        from app.config import settings

        if settings.signals_observation_mode:
            return f"{body}\n{SEPARATOR_LINE}\n{SIGNALS_EDGE_WARNING_TR}"
    except Exception:
        pass
    return body


def format_whatsapp_trade_open(pos: TradePosition, workspace: str = "PRO") -> str:
    spec = get_instrument(pos.symbol)
    d = spec.decimals
    asset_tr = asset_label_tr(pos.symbol, spec.asset_class)
    ws_tag = "💎 KİŞİSEL ALAN" if workspace.upper() == "PERSONAL" else "⚡ QUANTUM EDGE"
    dir_tr = "🟢 BUY (AL)" if pos.direction == "BUY" else "🔴 SELL (SAT)"
    liq_str = f"{pos.liquidation_price:.{d}f}" if pos.liquidation_price > 0 else "—"
    broker_tr = "Deneme Hesabı" if pos.broker == "PAPER" else pos.broker
    return (
        f"{ws_tag} | İŞLEM AÇILDI | {pos.symbol} ({asset_tr})\n"
        f"{dir_tr} | Hesap: {broker_tr}\n"
        f"{SEPARATOR_LINE}\n"
        f"📍 Giriş Fiyatı: {pos.entry_price:.{d}f}\n"
        f"🛑 Zarar Kes (SL): {pos.stop_loss:.{d}f}\n"
        f"🎯 TP1: {pos.tp1:.{d}f} | TP2: {pos.tp2:.{d}f} | TP3: {pos.tp3:.{d}f}\n"
        f"⚡ Kaldıraç: {pos.leverage:.1f}x | Teminat: ${pos.margin_used:.2f}\n"
        f"🛡️ Likidasyon (Güvenli): {liq_str}"
    )


def format_whatsapp_trade_update(
    pos: TradePosition,
    event_type: str = "TP1_PARTIAL",
    workspace: str = "PRO",
) -> str:
    spec = get_instrument(pos.symbol)
    d = spec.decimals
    asset_tr = asset_label_tr(pos.symbol, spec.asset_class)
    ws_tag = "💎 KİŞİSEL ALAN" if workspace.upper() == "PERSONAL" else "⚡ QUANTUM EDGE"
    event_map = {
        "TP1_PARTIAL": "🎯 KISMİ KÂR ALINDI (TP1)",
        "BREAKEVEN": "🛡️ BAŞABAŞ KORUMASI AKTİF",
        "TRAILING": "📈 İZ SÜREN STOP GÜNCELLENDİ",
    }
    title_tr = event_map.get(event_type.upper(), "🔄 POZİSYON GÜNCELLENDİ")
    dir_tr = "BUY (AL)" if pos.direction == "BUY" else "SELL (SAT)"
    return (
        f"{ws_tag} | {title_tr} | {pos.symbol} ({asset_tr})\n"
        f"Yön: {dir_tr} | Güncel Fiyat: {pos.current_price:.{d}f}\n"
        f"{SEPARATOR_LINE}\n"
        f"🛑 Yeni Stop (SL): {pos.stop_loss:.{d}f}\n"
        f"💰 Anlık K/Z: {pos.unrealized_pnl:+.2f} USD (ROE %{pos.roe_pct:+.1f})"
    )


def format_whatsapp_tp1_partial(
    symbol: str,
    direction: str,
    current_price: float,
    new_stop: float,
    partial_pnl: float,
    partial_pct: float | None = None,
    workspace: str = "PRO",
) -> str:
    """Turkish TP1_PARTIAL lifecycle push: partial scale-out + stop moved to breakeven + `BE_LOCK_R`."""
    from app.execution.paper_broker import BE_LOCK_R, TP1_PARTIAL_FRACTION

    if partial_pct is None:
        partial_pct = TP1_PARTIAL_FRACTION * 100.0
    be_txt = f"başabaş+{BE_LOCK_R:.2f}R"
    spec = get_instrument(symbol)
    d = spec.decimals
    asset_tr = asset_label_tr(spec.symbol, spec.asset_class)
    ws_tag = "💎 KİŞİSEL ALAN" if workspace.upper() == "PERSONAL" else "⚡ QUANTUM EDGE"
    dir_tr = "BUY (AL)" if str(direction).upper() == "BUY" else "SELL (SAT)"
    runner_pct = max(0.0, 100.0 - float(partial_pct))
    if float(partial_pct) <= 0.0:
        return (
            f"{ws_tag} | 🛡️ TP1 Başabaş+Komisyon Koruması | {spec.symbol} ({asset_tr})\n"
            f"Yön: {dir_tr} | Güncel Fiyat: {float(current_price):.{d}f}\n"
            f"{SEPARATOR_LINE}\n"
            f"🛡️ Stop {be_txt} seviyesine kilitlendi: {float(new_stop):.{d}f}\n"
            f"📈 Mikro pozisyon (%100) bölünmeden 2.2×ATR iz süren stop (Chandelier) ile takipte"
        )
    return (
        f"{ws_tag} | 🎯 TP1 Kısmi Kâr Alındı (%{partial_pct:.0f}) | {spec.symbol} ({asset_tr})\n"
        f"Yön: {dir_tr} | Güncel Fiyat: {float(current_price):.{d}f}\n"
        f"{SEPARATOR_LINE}\n"
        f"💰 Gerçekleşen Kısmi K/Z: {float(partial_pnl):+.2f} USD\n"
        f"🛡️ Stop {be_txt} seviyesine taşındı: {float(new_stop):.{d}f}\n"
        f"📈 Kalan %{runner_pct:.0f} pozisyon 2.2×ATR iz süren stop (Chandelier) ile takipte"
    )


def format_whatsapp_trade_close(pos: TradePosition, workspace: str = "PRO") -> str:
    spec = get_instrument(pos.symbol)
    d = spec.decimals
    asset_tr = asset_label_tr(pos.symbol, spec.asset_class)
    ws_tag = "💎 KİŞİSEL ALAN" if workspace.upper() == "PERSONAL" else "⚡ QUANTUM EDGE"
    reason_map = {
        "TAKE_PROFIT_1": "🎯 TP1 Hedefi ile Kapandı",
        "TAKE_PROFIT_2": "🎯 TP2 Hedefi ile Kapandı",
        "TAKE_PROFIT_3": "🎯 TP3 Tam Hedef ile Kapandı",
        "STOP_LOSS": "🛑 Zarar Kes (SL) ile Kapandı",
        "BREAKEVEN": "🛡️ Başabaş ile Kapandı",
        "MANUAL_CLOSE": "✋ Manuel Kapatıldı",
    }
    reason_tr = reason_map.get(str(pos.close_reason or "").upper(), "📌 Pozisyon Kapandı")
    pnl_val = float(pos.realized_pnl)
    icon = "✅" if pnl_val > 0 else ("⚠️" if pnl_val == 0 else "🛑")
    return (
        f"{ws_tag} | İŞLEM KAPANDI | {pos.symbol} ({asset_tr})\n"
        f"{icon} {reason_tr}\n"
        f"{SEPARATOR_LINE}\n"
        f"📍 Giriş: {pos.entry_price:.{d}f} → Çıkış: {pos.current_price:.{d}f}\n"
        f"💵 Net Gerçekleşen K/Z: {pnl_val:+.2f} USD | Net ROE: %{pos.roe_pct:+.1f}"
    )


def format_whatsapp_daily_summary(stats: dict[str, Any], workspace: str = "PRO") -> str:
    ws_tag = "💎 KİŞİSEL ALAN" if workspace.upper() == "PERSONAL" else "⚡ QUANTUM EDGE"
    trades = int(stats.get("trades", 0))
    wins = int(stats.get("wins", 0))
    losses = int(stats.get("losses", 0))
    wr = float(stats.get("win_rate_pct", 0.0))
    net_usd = float(stats.get("net_pnl_usd", 0.0))
    net_pct = float(stats.get("net_pnl_pct", 0.0))
    pf = float(stats.get("profit_factor", 0.0))
    return (
        f"{ws_tag} | GÜNLÜK PERFORMANS ÖZETİ\n"
        f"{SEPARATOR_LINE}\n"
        f"📊 Toplam İşlem: {trades} ({wins} Kârlı / {losses} Zararlı)\n"
        f"🏆 Başarı Oranı: %{wr:.1f} | Kâr Faktörü: {pf:.2f}\n"
        f"💵 Günlük Net K/Z: {net_usd:+.2f} USD (%{net_pct:+.2f})"
    )
