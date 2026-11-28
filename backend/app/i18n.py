"""Turkish (tr) / English (en) API response localization for signals, overlays, AI summaries, alpha scanner, and sim."""

from __future__ import annotations

import re
from typing import Any, Literal

from fastapi import Request

from app.models import AlphaScannerResponse, NewsItem, PairAnalysisResponse, SignalRecord

Locale = Literal["tr", "en"]


def resolve_locale(request: Request | None = None, query_locale: str | None = None) -> Locale:
    raw = query_locale or (request.headers.get("X-Locale") if request else None) or "tr"
    return "en" if str(raw).strip().lower().startswith("en") else "tr"


_PHRASE_MAP_TR: list[tuple[str, str]] = [
    ("HTF 4H Bullish", "4S Yükseliş Trendi"),
    ("HTF 4H Bearish", "4S Düşüş Trendi"),
    ("HTF 4H Neutral", "4S Nötr Yapı"),
    ("HTF 4H Range", "4S Yatay Bant"),
    ("HTF 15m+1H Bullish Lock", "15D+1S Yükseliş Kilidi"),
    ("HTF 15m+1H Bearish Lock", "15D+1S Düşüş Kilidi"),
    ("HTF 1H Bullish Scalp Bias", "1S Yükseliş Scalp Eğilimi"),
    ("HTF 1H Bearish Scalp Bias", "1S Düşüş Scalp Eğilimi"),
    ("Macro 4H/1D Bullish Structure", "Makro 4S/1G Yükseliş Yapısı"),
    ("Macro 4H/1D Bearish Structure", "Makro 4S/1G Düşüş Yapısı"),
    ("Swing Bullish Continuation (EMA 50)", "Swing Yükseliş Devamı (EMA 50)"),
    ("Swing Bearish Continuation (EMA 50)", "Swing Düşüş Devamı (EMA 50)"),
    ("Macro Consolidation", "Makro Konsolidasyon"),
    ("Scalp Mixed", "Scalp Karışık Yapı"),
    ("Volatility Squeeze Breakout", "Volatilite Sıkışması Kırılımı"),
    ("BB/KC Compression", "BB/KC Sıkışma Bölgesi"),
    ("MTF VWAP Continuation", "Çoklu TF VWAP Devamı"),
    ("SSL Sweep", "Alt Likidite Süpürmesi (SSL)"),
    ("BSL Sweep", "Üst Likidite Süpürmesi (BSL)"),
    ("Bull Sweep", "Alt Likidite Süpürmesi"),
    ("Bear Sweep", "Üst Likidite Süpürmesi"),
    ("Bull MSS", "Yükseliş MSS"),
    ("Bear MSS", "Düşüş MSS"),
    ("Orderflow Spike", "Hacim Akışı Patlaması"),
    ("NY Session Liquidity Sweep", "NY Seansı Likidite Süpürmesi"),
    ("London Session Liquidity Sweep", "Londra Seansı Likidite Süpürmesi"),
    ("Institutional Liquidity Sweep", "Kurumsal Likidite Süpürmesi"),
    ("NY Session Structure", "NY Seansı Yapısı"),
    ("London Session Structure", "Londra Seansı Yapısı"),
    ("Institutional Structure", "Kurumsal Piyasa Yapısı"),
    ("DXY Weakening", "DXY Zayıflıyor"),
    ("Bullish FVG", "Yükseliş FVG Boşluğu"),
    ("Bearish FVG", "Düşüş FVG Boşluğu"),
    ("Order Block", "Emir Bloğu (OB)"),
    ("Bullish OB", "Alış Emir Bloğu"),
    ("Bearish OB", "Satış Emir Bloğu"),
    ("Bull FVG", "Yükseliş FVG Boşluğu"),
    ("Bear FVG", "Düşüş FVG Boşluğu"),
    ("Opening Range Breakout", "Açılış Aralığı Kırılımı (ORB)"),
    ("EMA 20/50/200 Ribbon", "EMA 20/50/200 Trend Bandı"),
    ("Hidden Divergence", "Gizli Uyumsuzluk"),
    ("EMA 9/21 Micro Pullback", "EMA 9/21 Mikro Geri Çekilme"),
    ("EMA 9/21 Scalp", "EMA 9/21 Scalp"),
    ("Volume Burst", "Hacim Patlaması"),
    ("Macro 4H Retracement (EMA 50/200 + Fib 0.618)", "Makro 4S Geri Çekilme (EMA 50/200 + Fib 0.618)"),
    ("HIGH-IMPACT RED-FOLDER NEWS <15m (News Guard Active)", "Yüksek Etkili Haber Kalkanı Aktif (<15dk)"),
    ("No live news feed reachable (Neutral)", "Canlı haber akışı alınamıyor (Nötr)"),
    ("No asset-specific headline on the live wire (Neutral)", "Pariteye özel başlık yok — Kritik Haber Çakışması Yok (50)"),
    ("Neutral macro flow / No red-folder conflict", "Nötr — Kritik Haber Çakışması Yok"),
    ("No Red-Folder News", "Kritik Haber Çakışması Yok"),
    ("No red-folder conflict", "Kritik Haber Çakışması Yok"),
    ("Bullish macro tone", "Yükseliş yönlü makro ton"),
    ("Bearish macro pressure", "Düşüş yönlü makro baskı"),
    ("(Bullish)", "(Yükseliş)"),
    ("(Bearish)", "(Düşüş)"),
    ("(Neutral)", "(Nötr)"),
    ("4H + 1H BULL LOCK", "4S + 1S ALIM KİLİDİ"),
    ("4H + 1H BEAR LOCK", "4S + 1S SATIM KİLİDİ"),
    ("COUNTER-TREND BLOCKED", "TERS TREND ENGELLENDİ"),
    ("Major Daily Res", "Günlük Ana Direnç"),
    ("Major Daily Sup", "Günlük Ana Destek"),
    ("72H Swing High", "72S Tepe"),
    ("72H Swing Low", "72S Dip"),
    ("BSL / Asia High", "Asya Tepe / BSL"),
    ("SSL / Asia Low", "Asya Dip / SSL"),
    ("ORB High", "ORB Üst"),
    ("ORB Low", "ORB Alt"),
    ("Micro High", "Mikro Tepe"),
    ("Micro Low", "Mikro Dip"),
]


def _translate_text_tr(text: str) -> str:
    if not text:
        return text
    out = text
    for src, dst in _PHRASE_MAP_TR:
        out = out.replace(src, dst)
    # Regex-based dynamic reason translations
    out = re.sub(
        r"AI News Contradiction \(sentiment ([^)]+) opposes (BUY|SELL)\)",
        r"AI Haber Çelişkisi (duygu \1, \2 yönüne ters)",
        out,
    )
    out = re.sub(
        r"R:R ([\d.]+) below 1:([\d.]+) minimum gate",
        r"R:R 1:\1 oranı minimum 1:\2 kapısının altında",
        out,
    )
    out = re.sub(
        r"Spread ([\d.]+) exceeds ([\d.]+) pips max",
        r"Spread \1 pip, maksimum \2 pip sınırını aşıyor",
        out,
    )
    out = re.sub(
        r"Red-Folder High-Impact USD News Guard window \(<(\d+)m\)",
        r"Yüksek Etkili USD Haber Koruma penceresi aktif (<\1dk)",
        out,
    )
    out = re.sub(
        r"Alpha (\d+) < min (\d+)",
        r"Fırsat Skoru \1 < min \2",
        out,
    )
    out = re.sub(
        r"R:R 1:([\d.]+) < min 1:([\d.]+)",
        r"R:R 1:\1 < min 1:\2",
        out,
    )
    out = out.replace("Hard Trend-Lock failed (counter-trend / HTF mismatch)", "Trend Kilidi geçemedi (ters trend / HTF uyumsuzluğu)")
    return out


def localize_signal(sig: SignalRecord, locale: str = "tr") -> SignalRecord:
    if locale == "en":
        return sig
    return sig.model_copy(
        update={
            "htf_bias": _translate_text_tr(sig.htf_bias),
            "pattern_name": _translate_text_tr(sig.pattern_name),
            "ai_news_check": _translate_text_tr(sig.ai_news_check),
            "reasoning": _translate_text_tr(sig.reasoning),
            "block_reason": _translate_text_tr(sig.block_reason) if sig.block_reason else None,
        }
    )


def localize_analysis(analysis: PairAnalysisResponse, locale: str = "tr") -> PairAnalysisResponse:
    if locale == "en":
        return analysis
    zones = [z.model_copy(update={"label": _translate_text_tr(z.label)}) for z in analysis.zones]
    lines = [ln.model_copy(update={"label": _translate_text_tr(ln.label)}) for ln in analysis.price_lines]
    markers = [m.model_copy(update={"text": _translate_text_tr(m.text)}) for m in analysis.markers]
    return analysis.model_copy(
        update={
            "zones": zones,
            "price_lines": lines,
            "markers": markers,
            "signal": localize_signal(analysis.signal, locale),
        }
    )


def localize_alpha_response(snap: AlphaScannerResponse, locale: str = "tr") -> AlphaScannerResponse:
    if locale == "en":
        return snap

    def _loc_opp(o):
        return o.model_copy(
            update={
                "trend_lock_label": _translate_text_tr(o.trend_lock_label),
                "ai_catalyst": _translate_text_tr(o.ai_catalyst),
                "filter_reasons": [_translate_text_tr(r) for r in o.filter_reasons],
                "signal": localize_signal(o.signal, locale),
            }
        )

    return snap.model_copy(
        update={
            "top3": [_loc_opp(o) for o in snap.top3],
            "radar_top3": [_loc_opp(o) for o in snap.radar_top3],
            "opportunities": [_loc_opp(o) for o in snap.opportunities],
        }
    )


def localize_news_item(item: NewsItem, locale: str = "tr") -> NewsItem:
    if locale == "en":
        if item.original_title:
            return item.model_copy(update={"title": item.original_title})
        return item
    updates: dict[str, Any] = {}
    if item.title_tr:
        updates["title"] = item.title_tr
    if not item.causal_chain_tr:
        updates["ai_summary"] = _translate_text_tr(item.ai_summary)
    return item.model_copy(update=updates) if updates else item


_ENGINE_TR: dict[str, tuple[str, str]] = {
    "crypto": (
        "Sıkışma + Hacim Akışı Motoru",
        "Çoklu zaman dilimi trend uyumu (4S/1S + 15D/5D), BB-KC Volatilite Sıkışması, Hacim Delta patlaması, VWAP ve Fonlama/OI filtresi.",
    ),
    "gold_smc": (
        "Kurumsal SMC / ICT + Makro Motoru",
        "Londra/NY Killzone likidite süpürmeleri (Asya Tepe/Dip stop avları), MSS/CHoCH, FVG, Emir Blokları, DXY ters korelasyonu ve USD Haber Kalkanı.",
    ),
    "forex_majors": (
        "ORB + EMA Bandı + ADX Motoru",
        "Açılış Aralığı Kırılımı (ORB) + Londra/NY kesişim momentumu, 20/50/200 Kurumsal EMA Bandı, RSI/MACD gizli uyumsuzluk, ADX (>25) ve spread kapısı.",
    ),
}


def localize_engines(engines: list[dict[str, str]], locale: str = "tr") -> list[dict[str, str]]:
    if locale == "en":
        return engines
    out = []
    for eng in engines:
        tr = _ENGINE_TR.get(eng["key"])
        out.append({"key": eng["key"], "name": tr[0], "description": tr[1]} if tr else eng)
    return out


_CHECK_TR: dict[str, str] = {
    "Trades logged": "Kayıtlı işlem",
    "Win rate >= 55%": "Başarı oranı >= %55",
    "Profit factor >= 1.50": "Kâr çarpanı >= 1.50",
    "Max drawdown <= 4%": "Maks. düşüş <= %4",
    "Positive net PnL": "Pozitif net kâr",
}


def localize_sim_state(state: dict[str, Any], locale: str = "tr") -> dict[str, Any]:
    if locale == "en":
        return state
    dm = state.get("data_mode")
    if isinstance(dm, dict):
        live_c = len(dm.get("live_symbols", []))
        del_c = len(dm.get("delayed_symbols", []))
        stale_c = len(dm.get("stale_symbols", []))
        disc_c = len(dm.get("disconnected_symbols", []))
        parts = [f"{live_c} canlı"]
        if del_c:
            parts.append(f"{del_c} gecikmeli")
        if stale_c:
            parts.append(f"{stale_c} piyasa kapalı")
        if disc_c:
            parts.append(f"{disc_c} bağlı değil")
        dm["note"] = "Sadece gerçek piyasa verisi: " + ", ".join(parts) + ". Canlı kotasyonu olmayan paritelerde işlem açılmaz."

    sc = state.get("scorecard")
    if isinstance(sc, dict):
        verdict = sc.get("verdict")
        if verdict == "NOT_STARTED":
            sc["verdict_note"] = "72 saatlik otonom deneme başlatıldığında canlıya geçiş karnesi burada oluşur."
        elif verdict == "IN_PROGRESS":
            sc["verdict_note"] = "Deneme devam ediyor — tüm istatistikler canlı piyasa fiyatlarıyla güncellenmektedir."
        elif verdict == "READY_FOR_LIVE":
            sc["verdict_note"] = "72 saatlik deneme tüm kâr ve risk kapılarını canlı fiyatlarla geçti."
        elif verdict == "NOT_READY":
            sc["verdict_note"] = "Canlı işleme geçmeden önce başarısız kontrolleri gözden geçirin."
        for chk in sc.get("checks", []):
            chk["label"] = _CHECK_TR.get(chk.get("label", ""), chk.get("label", ""))

    nm = state.get("news_meter")
    if isinstance(nm, dict):
        src_nm = str(nm.get("source") or "")
        if "No positions or elite pairs yet" in src_nm:
            nm["source"] = "Canlı 𝕏 & Makro Akışı · Açık piyasa pariteleri izleniyor"
        elif "open simulated position" in src_nm:
            nm["source"] = re.sub(r"(\d+) open simulated position\(s\)", r"\1 açık simülasyon pozisyonu izleniyor", src_nm)
        elif "elite pair" in src_nm:
            nm["source"] = re.sub(r"(\d+) elite pair\(s\) on watch", r"\1 kilitli elit parite izleniyor", src_nm)

    for ev in state.get("events", []):
        if isinstance(ev, dict) and ev.get("message"):
            msg = str(ev["message"])
            msg = msg.replace("$100,000 simulated capital", "$100.00 sanal sermayeyle")
            msg = msg.replace("72H autonomous trial started on", "72 saatlik otonom deneme başlatıldı:")
            msg = msg.replace("72H autonomous trial resumed", "72 saatlik otonom deneme kaldığı yerden devam ediyor")
            msg = msg.replace(
                "Trial paused — clock and new entries stopped; open positions stay protected",
                "Deneme duraklatıldı — sayaç ve yeni girişler durdu; açık pozisyon korumaları aktif",
            )
            ev["message"] = _translate_text_tr(msg)

    for opp in state.get("opportunities", []):
        if "ai_catalyst" in opp:
            opp["ai_catalyst"] = _translate_text_tr(opp["ai_catalyst"])
        if "news_headline" in opp:
            opp["news_headline"] = _translate_text_tr(opp["news_headline"])
    for ep in state.get("elite_pairs", []):
        if "trend_lock_label" in ep:
            ep["trend_lock_label"] = _translate_text_tr(ep["trend_lock_label"])
        if ep.get("reasons_tr"):
            ep["reasons"] = list(ep["reasons_tr"])
    for sp in state.get("standby_pairs", []):
        if "trend_lock_label" in sp:
            sp["trend_lock_label"] = _translate_text_tr(sp["trend_lock_label"])
        if sp.get("reasons_tr"):
            sp["reasons"] = list(sp["reasons_tr"])
    return state
