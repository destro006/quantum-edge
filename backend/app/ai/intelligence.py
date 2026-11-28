"""3-Tier Ultra-Fast AI Intelligence Layer: Groq -> Google Gemini -> Local FinLexicon."""

from __future__ import annotations

import json
import re
from typing import Any

import httpx

from app.ai.news_feed import fetch_raw_headlines, get_economic_calendar
from app.config import settings
from app.models import NewsItem

# Financial lexicon tailored for Crypto, Gold (XAU), and G10 Forex macro headlines
BULLISH_LEXICON: dict[str, float] = {
    "inflow": 0.45,
    "inflows": 0.45,
    "surge": 0.40,
    "surges": 0.40,
    "breakout": 0.38,
    "rally": 0.38,
    "bullish": 0.50,
    "accumulation": 0.35,
    "softens": 0.25,
    "cool": 0.22,
    "dovish": 0.38,
    "rate cut": 0.35,
    "stabilizes": 0.20,
    "peak": 0.22,
    "expands": 0.30,
    "approval": 0.42,
    "etf": 0.20,
    "weakening": 0.25,
    "holds above": 0.30,
    "jumps": 0.25,
    "soars": 0.35,
    "record high": 0.35,
    "rebounds": 0.22,
    "rises": 0.12,
    "gains": 0.15,
    "upgrade": 0.25,
}

BEARISH_LEXICON: dict[str, float] = {
    "hawkish": -0.45,
    "crash": -0.60,
    "plunge": -0.55,
    "hack": -0.65,
    "exploit": -0.60,
    "liquidation": -0.40,
    "liquidations": -0.40,
    "outflow": -0.45,
    "outflows": -0.45,
    "bearish": -0.50,
    "recession": -0.35,
    "hotter": -0.32,
    "inflation spike": -0.40,
    "ban": -0.55,
    "lawsuit": -0.35,
    "resistance": -0.12,
    "tightening": -0.35,
    "elevated": -0.10,
    "bear market": -0.40,
    "bear-market": -0.40,
    "sell-off": -0.35,
    "selloff": -0.35,
    "slides": -0.20,
    "drops": -0.18,
    "falls": -0.12,
    "freeze": -0.30,
    "downgrade": -0.25,
    "sanctions": -0.25,
}


def local_finlexicon_score(title: str, symbol: str | None = None) -> tuple[float, str]:
    """Deterministic <1ms FinLexicon sentiment scorer with DXY inverse awareness for Gold/EUR."""
    low = title.lower()
    score = 0.0
    hits: list[str] = []

    for term, weight in BULLISH_LEXICON.items():
        if term in low:
            score += weight
            hits.append(term)
    for term, weight in BEARISH_LEXICON.items():
        if term in low:
            score += weight
            hits.append(term)

    # DXY weakness is bullish for Gold / EURUSD / GBPUSD
    if ("dxy" in low or "dollar" in low) and any(k in low for k in ("softens", "weak", "drops", "cools")):
        if symbol in (None, "XAUUSD", "XAGUSD", "EURUSD", "GBPUSD"):
            score += 0.32
        elif symbol in ("USDJPY",):
            score -= 0.28

    # Invert for USD-base quote pairs when USD weakens
    if symbol == "USDJPY" and "yen" in low and "elevated" in low:
        score += 0.15

    score = max(-0.95, min(0.95, round(score, 2)))
    if score >= 0.20:
        summary = f"Bullish macro tone ({', '.join(hits[:2]) or 'risk-on'})."
    elif score <= -0.20:
        summary = f"Bearish macro pressure ({', '.join(hits[:2]) or 'risk-off'})."
    else:
        summary = "Neutral macro flow / No red-folder conflict."
    return score, summary


class AIIntelligenceService:
    def __init__(self) -> None:
        self._cached_news: list[NewsItem] = []

    async def _call_groq(self, prompt: str, max_tokens: int = 260) -> str | None:
        if not settings.groq_api_key:
            return None
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {settings.groq_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": settings.groq_model or "llama-3.3-70b-versatile",
            "messages": [
                {"role": "system", "content": "You are an institutional quantitative macro analyst. Respond concisely."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.1,
            "max_tokens": max_tokens,
        }
        try:
            async with httpx.AsyncClient(timeout=4.0) as client:
                r = await client.post(url, headers=headers, json=payload)
                if r.status_code == 200:
                    data = r.json()
                    return data["choices"][0]["message"]["content"].strip()
        except Exception:
            return None
        return None

    async def _call_gemini(self, prompt: str) -> str | None:
        if not settings.gemini_api_key:
            return None
        model = settings.gemini_model or "gemini-2.5-flash"
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={settings.gemini_api_key}"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.15, "maxOutputTokens": 320},
        }
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                r = await client.post(url, json=payload)
                if r.status_code == 200:
                    data = r.json()
                    return data["candidates"][0]["content"]["parts"][0]["text"].strip()
        except Exception:
            return None
        return None

    async def refresh_news(self) -> list[NewsItem]:
        from app.news.service import news_intel_service

        self._refresh_attempted = True
        items = await news_intel_service.refresh_all()
        self._cached_news = items
        return items

    async def get_news(self) -> list[NewsItem]:
        from app.news.service import news_intel_service

        items = await news_intel_service.get_news_items()
        self._cached_news = items
        return items

    async def get_asset_sentiment(self, symbol: str, style: str = "INTRADAY") -> tuple[float, str, str, bool]:
        from app.news.service import news_intel_service

        intel = await news_intel_service.get_pair_intelligence(symbol, style=style)
        return (
            float(intel["sentiment"]),
            str(intel["summary_tr"]),
            str(intel["provider"]),
            bool(intel["news_guard_active"]),
        )

    async def generate_pair_brief(
        self,
        symbol: str,
        technical_summary: str,
        locale: str = "tr",
    ) -> dict[str, Any]:
        news = await self.get_news()
        rel = [n.title for n in news if symbol in n.assets][:4] or [n.title for n in news[:3]]
        lang_instr = (
            "Respond in clear, institutional Turkish (Türkçe) using standard trading terms (SL, TP, EMA, FVG)."
            if locale == "tr"
            else "Respond in sharp institutional English."
        )
        prompt = (
            f"Asset: {symbol}\nTechnical Context: {technical_summary}\nRecent Headlines:\n- "
            + ("\n- ".join(rel) if rel else "No live headlines")
            + f"\n{lang_instr}\nWrite a sharp 3-sentence institutional trading desk brief covering bias, key invalidation, and macro risk."
        )

        # Prefer Gemini for deep multi-timeframe synthesis, or Groq if only Groq is set
        reply = await self._call_gemini(prompt)
        provider = f"Gemini ({settings.gemini_model})" if reply else ""
        if not reply:
            reply = await self._call_groq(prompt, max_tokens=220)
            provider = f"Groq ({settings.groq_model})" if reply else ""
        if not reply:
            sent, summary, _, guard = await self.get_asset_sentiment(symbol)
            provider = "Local-FinLexicon"
            if locale == "tr":
                guard_tr = "AKTİF — yüksek riskli veri nedeniyle kaldıraç düşürülmeli" if guard else "TEMİZ — standart %1.0 risk boyutlandırması uygun"
                reply = (
                    f"{symbol} için makro haber duygusu {sent:+.2f} düzeyinde ({summary}). "
                    f"Teknik yapı özeti: {technical_summary}. "
                    f"Yüksek etkili haber kalkanı: {guard_tr}."
                )
            else:
                reply = (
                    f"{symbol} macro sentiment registers {sent:+.2f} ({summary}). "
                    f"Technical structure context: {technical_summary} "
                    f"Red-folder guard is {'ENGAGED — reduce leverage' if guard else 'CLEAR — standard 1.0% risk sizing permitted'}."
                )

        return {"symbol": symbol, "provider": provider, "brief": reply}

    async def generate_signal_learning_review(
        self,
        stats: dict[str, Any],
    ) -> dict[str, str]:
        """Generate a concise 2-3 sentence 100% Turkish AI Root-Cause & Rule Adjustment Review (Groq -> Gemini -> Quant fallback)."""
        milestone = int(stats.get("closed_milestone", stats.get("trades_analyzed", 5)))
        analyzed = int(stats.get("trades_analyzed", 5))
        wr = float(stats.get("win_rate_pct", 0.0))
        pf = float(stats.get("profit_factor", 0.0))
        net_r = float(stats.get("net_r", 0.0))
        avg_mfe = float(stats.get("avg_mfe_r", 0.0))
        avg_mae = float(stats.get("avg_mae_r", 0.0))
        dom_path = str(stats.get("dominant_pathology_tr") or "Standart Risk Dağılımı")
        top_pair = str(stats.get("best_pair_summary") or "verisi dengeli")
        weak_pair = str(stats.get("worst_pair_summary") or "zayıf küme görülmedi")
        calib_summary = str(stats.get("calibration_summary_tr") or "Confluence ağırlıkları nötr izlemede tutuldu")

        prompt = (
            "Sen kurumsal bir nicel (quant) algoritma denetçisisin. Yalnızca %100 Türkçe (2-3 kısa ve net cümle) yanıt ver.\n"
            f"Son {analyzed} onaylı sinyal simülasyonu kapandı (Toplam Eşik #{milestone}): "
            f"Başarı Oranı %{wr:.1f}, Kâr Faktörü (PF) {pf:.2f}, Net {net_r:+.2f}R, Ort. MFE +{avg_mfe:.2f}R, Ort. MAE -{avg_mae:.2f}R.\n"
            f"Baskın Patoloji: {dom_path}. En Güçlü Küme: {top_pair}. En Zayıf Küme: {weak_pair}.\n"
            f"Uygulanan Kalibrasyon: {calib_summary}.\n"
            "Kayıpların veya kazançların kök nedenini ve devreye alınan Confluence puan kalibrasyonu / Bayezyen kural ayarını 2-3 cümlede özetle."
        )

        reply = await self._call_groq(prompt, max_tokens=220)
        provider = f"Groq ({settings.groq_model})" if reply else ""
        if not reply:
            reply = await self._call_gemini(prompt)
            provider = f"Gemini ({settings.gemini_model})" if reply else ""

        if not reply:
            provider = "Local-Quant-PostMortem"
            if "Kârdan Dönüş" in dom_path:
                action_tr = (
                    f"Ort. MFE +{avg_mfe:.2f}R seviyesine ulaşıp geri dönen işlemlerde kâr korumasını güçlendirmek için "
                    f"+0.25R komisyon-dahil başabaş kilidi ve 2.2x ATR Chandelier iz süren stop ile {calib_summary}."
                )
            elif "Sahte Kırılım" in dom_path or "Testere" in dom_path:
                action_tr = (
                    f"Düşük hacimli/testere kırılımlarını elemek üzere zayıf kurulumlara dinamik Confluence cezası uygulanarak "
                    f"{calib_summary} ve Bayezyen evrim döngüsü tetiklendi."
                )
            else:
                action_tr = (
                    f"Pozitif beklentili kurulumları ödüllendirmek ve zayıf parite/stil kümelerini baskılamak amacıyla "
                    f"{calib_summary}; aktif paritelerde Bayezyen parametre evrimi güncellendi."
                )
            reply = (
                f"#{milestone}. kapanan onaylı sinyal eşiğinde son {analyzed} işlem %{wr:.1f} başarı oranı, "
                f"PF {pf:.2f} ve net {net_r:+.2f}R üretti (Baskın doku: {dom_path}; Güçlü: {top_pair}; Zayıf: {weak_pair}). "
                f"{action_tr}"
            )

        return {"provider": provider, "review_tr": reply.strip()}


ai_intelligence = AIIntelligenceService()
