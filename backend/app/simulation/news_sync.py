"""NewsSyncOptimizer — every simulated entry, hold and exit is fused with real-time AI news analysis."""

from __future__ import annotations

import time
from typing import Any

from app.ai.intelligence import ai_intelligence
from app.ai.news_feed import get_economic_calendar
from app.market.instruments import get_instrument
from app.models import InstrumentSpec
from app.simulation.models import NewsSyncDecision

IMPACT_WEIGHTS: dict[str, float] = {"HIGH": 1.0, "MEDIUM": 0.6, "LOW": 0.3}
WEIGHT_GAIN = 1.6  # amplifies averaged headline sentiment into a decisive directional weight


def classify_news_weight(weight: float, guard_active: bool) -> dict[str, Any]:
    """Map a directional news weight (-1..+1) to concrete execution adjustments."""
    if guard_active and weight < 0.45:
        return {
            "label": "UNCERTAIN",
            "entry_priority_boost": -6.0,
            "size_multiplier": 0.6,
            "trail_atr_mult": 1.4,
            "allow_tp_extension": False,
            "tighten_stop": True,
            "force_exit": False,
        }
    if weight >= 0.45:
        return {
            "label": "STRONG_TAILWIND",
            "entry_priority_boost": 8.0,
            "size_multiplier": 1.25,
            "trail_atr_mult": 3.0,
            "allow_tp_extension": True,
            "tighten_stop": False,
            "force_exit": False,
        }
    if weight >= 0.15:
        return {
            "label": "TAILWIND",
            "entry_priority_boost": 4.0,
            "size_multiplier": 1.10,
            "trail_atr_mult": 2.6,
            "allow_tp_extension": True,
            "tighten_stop": False,
            "force_exit": False,
        }
    if weight > -0.15:
        return {
            "label": "NEUTRAL",
            "entry_priority_boost": 0.0,
            "size_multiplier": 1.0,
            "trail_atr_mult": 2.2,
            "allow_tp_extension": False,
            "tighten_stop": False,
            "force_exit": False,
        }
    if weight > -0.45:
        return {
            "label": "UNCERTAIN",
            "entry_priority_boost": -6.0,
            "size_multiplier": 0.7,
            "trail_atr_mult": 1.4,
            "allow_tp_extension": False,
            "tighten_stop": True,
            "force_exit": False,
        }
    return {
        "label": "CONTRADICTION",
        "entry_priority_boost": -20.0,
        "size_multiplier": 0.0,
        "trail_atr_mult": 1.0,
        "allow_tp_extension": False,
        "tighten_stop": True,
        "force_exit": True,
    }


def _currencies(spec: InstrumentSpec) -> set[str]:
    if spec.asset_class == "FOREX":
        return {spec.symbol[:3], spec.symbol[3:6]}
    return {"USD"}


def _rationale(label: str, direction: str, guard: bool) -> str:
    side = "ALIM" if direction == "BUY" else ("SATIM" if direction == "SELL" else "kurulum")
    if guard and label == "UNCERTAIN":
        return "Yüksek etkili makro veri penceresi: boyut ×0.60, stop 1.0×ATR'ye daraltıldı, hedef uzatma kapalı."
    return {
        "STRONG_TAILWIND": f"Haber akışı {side} yönünü güçlü doğruluyor: giriş önceliği +8, boyut ×1.25, iz süren hedef uzatma açık.",
        "TAILWIND": f"Haber akışı {side} yönünü destekliyor: giriş önceliği +4, boyut ×1.10, iz süren hedef uzatma açık.",
        "NEUTRAL": "Belirleyici haber şoku yok: standart pozisyon boyutu ve 2.2×ATR Chandelier iz süren stop.",
        "UNCERTAIN": "Karışık / değişen haber akışı: boyut ×0.70, stop 1.0×ATR'ye daraltıldı, hedef uzatma kapalı.",
        "CONTRADICTION": f"Son dakika haberi {side} yönüyle çelişiyor: yeni giriş engellendi, açık işlem anında kapatılır.",
    }.get(label, "")


def neutral_decision(symbol: str, direction: str) -> NewsSyncDecision:
    cls = classify_news_weight(0.0, False)
    return NewsSyncDecision(
        symbol=symbol,
        direction=direction,
        raw_sentiment=0.0,
        news_weight=0.0,
        impact_label=cls["label"],
        entry_priority_boost=cls["entry_priority_boost"],
        size_multiplier=cls["size_multiplier"],
        trail_atr_mult=cls["trail_atr_mult"],
        allow_tp_extension=cls["allow_tp_extension"],
        tighten_stop=cls["tighten_stop"],
        force_exit=cls["force_exit"],
        guard_active=False,
        headline="Canlı 𝕏 & makro haber akışı izleniyor (Nötr)",
        provider="Quantum-NLP",
        rationale=_rationale(cls["label"], direction, False),
        evaluated_ts=0.0,
    )


class NewsSyncOptimizer:
    async def evaluate(self, symbol: str, direction: str) -> NewsSyncDecision:
        spec = get_instrument(symbol)
        news = await ai_intelligence.get_news()
        relevant = [n for n in news if spec.symbol in n.assets]
        ccys = _currencies(spec)
        guard = any(ev.guard_active and ev.currency in ccys for ev in get_economic_calendar())

        if relevant:
            weights = [IMPACT_WEIGHTS.get(n.impact, 0.5) for n in relevant]
            raw = sum(n.sentiment_score * w for n, w in zip(relevant, weights)) / max(sum(weights), 1e-9)
            top = max(relevant, key=lambda n: abs(n.sentiment_score) * IMPACT_WEIGHTS.get(n.impact, 0.5))
            headline = getattr(top, "title_tr", None) or top.title
            provider = top.provider
        else:
            raw = 0.0
            headline, provider = "Pariteye özel son dakika başlığı yok — Kritik Haber Çakışması Yok", "Quantum-NLP"

        if direction == "BUY":
            directional = raw
        elif direction == "SELL":
            directional = -raw
        else:
            directional = 0.0

        weight = round(max(-1.0, min(1.0, directional * WEIGHT_GAIN)), 3)
        cls = classify_news_weight(weight, guard)
        return NewsSyncDecision(
            symbol=spec.symbol,
            direction=direction,
            raw_sentiment=round(raw, 3),
            news_weight=weight,
            impact_label=cls["label"],
            entry_priority_boost=cls["entry_priority_boost"],
            size_multiplier=cls["size_multiplier"],
            trail_atr_mult=cls["trail_atr_mult"],
            allow_tp_extension=cls["allow_tp_extension"],
            tighten_stop=cls["tighten_stop"],
            force_exit=cls["force_exit"],
            guard_active=guard,
            headline=headline,
            provider=provider,
            rationale=_rationale(cls["label"], direction, guard),
            evaluated_ts=time.time(),
        )


news_sync_optimizer = NewsSyncOptimizer()
