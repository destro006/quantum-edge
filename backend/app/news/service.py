"""Unified Real-Time X (Twitter) + Macro Causality + Groq/Gemini Turkish Synthesis & Shockwave Intelligence Service."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import logging
import re
import time
from typing import Any

import httpx

from app.ai.news_feed import feed_status, get_economic_calendar
from app.config import settings
from app.models import NewsItem
from app.news.causality import (
    CREDIBILITY_MULTIPLIERS,
    NewsEventCluster,
    classify_credibility_tier,
    compute_decayed_weight,
    deterministic_translate_to_tr,
    evaluate_cross_asset_causality,
    evaluate_priced_in_and_shockwave,
    make_cluster_id,
    merge_or_insert_cluster,
    normalize_tokens_for_jaccard,
)
from app.news.impact_learner import NewsImpactLearner
from app.news.x_stream import (
    EXPANDED_RSS_FEEDS,
    fetch_expanded_macro_rss,
    fetch_optional_xai_grok_posts,
    fetch_treeofalpha_rest_seed,
    run_treeofalpha_ws_listener,
)

logger = logging.getLogger("quantum_edge.news.service")


class InstitutionalNewsIntelligenceService:
    """
    Central orchestrator for:
    - Real-time X (`wss://news.treeofalpha.com/ws` + REST fallback + optional xAI Grok) & Multi-Asset RSS
    - Jaccard Event Clustering (`>= 0.65` within 30m) & Source Credibility Tiers
    - Groq -> Gemini -> Deterministic Financial Turkish synthesis + Cross-Asset Macro Causality
    - Self-learning `+5m / +15m / +60m` source reliability weights (`0.3x .. 1.5x`)
    - `priced_in` (`Fiyatlandı`) exhaustion check & 5-minute `shockwave_active` breaker
    """

    def __init__(self, learner: NewsImpactLearner | None = None) -> None:
        self.learner = learner or NewsImpactLearner()
        self._clusters: list[NewsEventCluster] = []
        self._hydrated_from_db = False
        self._refresh_attempted = False
        self._lock = asyncio.Lock()
        # Lock-free O(1) RAM cache keyed by (symbol, style) -> (computed_at_ts, intel_dict)
        self._cached_symbol_intel: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}
        self.intel_version: int = 0
        self.x_ws_status: dict[str, Any] = {
            "connected": False,
            "messages_received": 0,
            "last_msg_ts": 0.0,
            "last_error": "",
        }

    def _invalidate_intel_cache(self) -> None:
        self.intel_version += 1
        self._cached_symbol_intel.clear()

    def _custom_watchlist_tokens(self) -> list[str]:
        raw = getattr(settings, "custom_x_watchlist", "") or ""
        return [tok.strip() for tok in raw.split(",") if tok.strip()]

    def _live_price_map(self) -> dict[str, float]:
        try:
            from app.market.feed import market_feed

            return {
                t.symbol: float(t.price)
                for t in market_feed.latest_ticks()
                if t.price and t.price > 0
            }
        except Exception:
            return {}

    async def ensure_loaded(self) -> None:
        if self._hydrated_from_db:
            return
        self._hydrated_from_db = True
        try:
            saved = await self.learner.load_recent_clusters(limit=80)
            if saved:
                self._clusters = saved
                self._invalidate_intel_cache()
        except Exception:
            logger.debug("Could not load persisted news clusters", exc_info=True)

    async def _call_groq_or_gemini_batch(self, clusters: list[NewsEventCluster]) -> tuple[dict[str, dict[str, Any]], str]:
        """Enrich up to 8 un-enriched clusters into 100% natural financial Turkish via Groq -> Gemini."""
        groq_key = (settings.groq_api_key or "").strip()
        gemini_key = (settings.gemini_api_key or "").strip()
        if not (groq_key or gemini_key) or not clusters:
            return {}, ""

        batch = clusters[:8]
        lines = "\n".join(f"{c.id} | [{c.source_name}] {c.title_en}" for c in batch)
        prompt = (
            "Sen kurumsal bir nicel (quant) makro ve kripto haber analistisin. "
            "Aşağıdaki İngilizce X (Twitter) ve piyasa haberlerini %100 doğal finansal Türkçeye çevir, "
            "-1.0 ile +1.0 arası duygu puanla, 0..100 aciliyet puanla ve kısa nedensellik zinciri yaz.\n"
            "YALNIZCA geçerli bir JSON dizisi döndür:\n"
            '[{"id":"...","title_tr":"...","summary_tr":"...","causal_chain_tr":"Şahin Fed -> DXY ↑ -> XAUUSD ↓","sentiment":-0.72,"urgency_score":86}]\n\n'
            + lines
        )

        raw_reply: str | None = None
        provider_label = ""
        if groq_key:
            try:
                async with httpx.AsyncClient(timeout=4.5) as client:
                    r = await client.post(
                        "https://api.groq.com/openai/v1/chat/completions",
                        headers={
                            "Authorization": f"Bearer {groq_key}",
                            "Content-Type": "application/json",
                        },
                        json={
                            "model": settings.groq_model or "llama-3.3-70b-versatile",
                            "messages": [
                                {"role": "system", "content": "Return strictly valid JSON array in Turkish."},
                                {"role": "user", "content": prompt},
                            ],
                            "temperature": 0.1,
                            "max_tokens": 900,
                        },
                    )
                    if r.status_code == 200:
                        raw_reply = r.json()["choices"][0]["message"]["content"].strip()
                        provider_label = f"Groq ({settings.groq_model or 'llama-3.3-70b-versatile'})"
            except Exception:
                raw_reply = None

        if not raw_reply and gemini_key:
            try:
                model = settings.gemini_model or "gemini-2.5-flash"
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={gemini_key}"
                async with httpx.AsyncClient(timeout=5.5) as client:
                    r = await client.post(
                        url,
                        json={
                            "contents": [{"parts": [{"text": prompt}]}],
                            "generationConfig": {"temperature": 0.15, "maxOutputTokens": 950},
                        },
                    )
                    if r.status_code == 200:
                        raw_reply = r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                        provider_label = f"Gemini ({model})"
            except Exception:
                raw_reply = None

        if not raw_reply:
            return {}, ""

        m = re.search(r"\[.*\]", raw_reply, re.DOTALL)
        if not m:
            return {}, ""
        try:
            rows = json.loads(m.group(0))
            out: dict[str, dict[str, Any]] = {}
            for row in rows:
                if isinstance(row, dict) and row.get("id"):
                    out[str(row["id"])] = row
            return out, provider_label
        except Exception:
            return {}, ""

    def build_cluster_from_raw(
        self,
        raw: dict[str, Any],
        live_prices: dict[str, float] | None = None,
    ) -> NewsEventCluster:
        """Build a rich deterministic `NewsEventCluster` from any raw X tweet or RSS headline (<1ms)."""
        title_en = str(raw.get("title") or "").strip()
        source_name = str(raw.get("source") or "Makro Akış").strip()
        source_handle = str(raw.get("source_handle") or "").strip()
        raw_pub = raw.get("published_ts")
        has_pub = bool(raw.get("has_published_ts", raw_pub is not None and float(raw_pub or 0.0) > 0.0))
        if has_pub and raw_pub is not None and float(raw_pub) > 0.0:
            pub_ts = float(raw_pub)
            pub_at = str(
                raw.get("published_at")
                or datetime.fromtimestamp(pub_ts, tz=timezone.utc).isoformat()
            )
            avail_ts = float(raw["available_ts"]) if raw.get("available_ts") is not None else pub_ts
        else:
            has_pub = False
            pub_ts = 0.0
            pub_at = str(raw.get("published_at") or "")
            avail_ts = float(raw["available_ts"]) if raw.get("available_ts") is not None else time.time()
        hinted = list(raw.get("hinted_symbols") or [])

        tier, _ = classify_credibility_tier(source_name, source_handle)
        causality = evaluate_cross_asset_causality(
            title_en,
            source_name=source_name,
            source_handle=source_handle,
            hinted_symbols=hinted,
            custom_watchlist=self._custom_watchlist_tokens(),
        )
        if raw.get("origin") in ("TREEOFALPHA", "XAI_GROK") and causality.source_type == "MACRO_WIRE":
            if source_handle or "𝕏" in source_name or "treeofalpha" in source_name.lower():
                causality.source_type = "X_TWEET"

        title_tr, summary_tr = deterministic_translate_to_tr(
            title_en,
            sentiment=causality.sentiment,
            affected_symbols=causality.affected_symbols,
            causal_chain_tr=causality.causal_chain_tr,
            source_type=causality.source_type,
        )

        px_map = live_prices if live_prices is not None else self._live_price_map()
        snap = {
            sym: float(px_map[sym])
            for sym in causality.affected_symbols
            if sym in px_map and px_map[sym] > 0
        }
        cid = str(raw.get("id") or "").strip() or make_cluster_id(source_name, title_en)
        return NewsEventCluster(
            id=cid,
            source_type=causality.source_type,
            source_name=source_name,
            source_handle=source_handle,
            credibility_tier=tier,
            corroboration_count=1,
            corroborating_sources=[source_handle or source_name],
            urgency_score=causality.urgency_score,
            sentiment=causality.sentiment,
            title_en=title_en,
            title_tr=title_tr,
            summary_tr=summary_tr,
            causal_chain_tr=causality.causal_chain_tr,
            affected_symbols=causality.affected_symbols,
            symbol_impacts=causality.symbol_impacts,
            published_at=pub_at,
            published_ts=pub_ts,
            tokens=normalize_tokens_for_jaccard(title_en),
            price_snapshot=snap,
            provider="Quant-X-Macro-NLP",
            url=str(raw.get("url") or ""),
            llm_enriched=False,
            available_ts=avail_ts,
            has_published_ts=has_pub,
        )

    async def ingest_raw_event(
        self,
        raw: dict[str, Any],
        *,
        persist: bool = True,
        broadcast_ws: bool = True,
        live_prices_override: dict[str, float] | None = None,
    ) -> NewsEventCluster:
        """Ingest a single live X tweet or wire item, deduplicate/cluster, track t=0 impact, and broadcast if urgent."""
        await self.ensure_loaded()
        px_map = live_prices_override if live_prices_override is not None else self._live_price_map()
        candidate = self.build_cluster_from_raw(raw, live_prices=px_map)

        async with self._lock:
            merged, is_new = merge_or_insert_cluster(self._clusters, candidate)
            self._clusters.sort(key=lambda c: c.published_ts if c.published_ts > 0.0 else c.available_ts, reverse=True)
            del self._clusters[90:]
            self._invalidate_intel_cache()

        if is_new and (settings.groq_api_key or settings.gemini_api_key) and merged.urgency_score >= 70:
            enriched_map, prov = await self._call_groq_or_gemini_batch([merged])
            if merged.id in enriched_map:
                row = enriched_map[merged.id]
                if row.get("title_tr"):
                    merged.title_tr = str(row["title_tr"])[:220]
                if row.get("summary_tr"):
                    merged.summary_tr = str(row["summary_tr"])[:260]
                if row.get("causal_chain_tr"):
                    merged.causal_chain_tr = str(row["causal_chain_tr"])[:260]
                if "sentiment" in row:
                    merged.sentiment = max(-1.0, min(1.0, float(row["sentiment"])))
                if "urgency_score" in row:
                    merged.urgency_score = max(10, min(99, int(row["urgency_score"])))
                merged.provider = prov
                merged.llm_enriched = True
                self._invalidate_intel_cache()

        if persist:
            try:
                await self.learner.save_cluster(merged)
                if is_new:
                    await self.learner.register_impact_tracking(merged, px_map)
            except Exception:
                logger.debug("Failed persisting news cluster", exc_info=True)

        if broadcast_ws and is_new:
            try:
                from app.services.engine_loop import ws_hub

                item_model = self._cluster_to_news_item(merged, px_map)
                await ws_hub.broadcast("news_item", item_model.model_dump())
                if item_model.shockwave_active:
                    await ws_hub.broadcast("news_shockwave", item_model.model_dump())
            except Exception:
                pass

        return merged

    async def refresh_all(self) -> list[NewsItem]:
        """Refresh TreeOfAlpha REST seed + Multi-Asset RSS + Optional xAI Grok + Groq/Gemini Turkish batch."""
        self._refresh_attempted = True
        await self.ensure_loaded()

        toa_task = fetch_treeofalpha_rest_seed(limit=30)
        rss_task = fetch_expanded_macro_rss(limit=36)
        grok_task = fetch_optional_xai_grok_posts()

        toa_items, (rss_items, rss_ok, rss_err), grok_items = await asyncio.gather(
            toa_task, rss_task, grok_task
        )
        feed_status.update(
            {
                "news_sources_ok": rss_ok + (1 if toa_items or self.x_ws_status.get("connected") else 0),
                "news_sources_total": len(EXPANDED_RSS_FEEDS) + 1,
                "news_last_error": rss_err,
                "x_stream_connected": bool(self.x_ws_status.get("connected")),
            }
        )

        px_map = self._live_price_map()
        combined_raw = [*grok_items, *toa_items, *rss_items]
        combined_raw.sort(key=lambda r: float(r.get("published_ts") or 0.0))

        newly_added: list[NewsEventCluster] = []
        async with self._lock:
            for raw in combined_raw:
                cand = self.build_cluster_from_raw(raw, live_prices=px_map)
                merged, is_new = merge_or_insert_cluster(self._clusters, cand)
                if is_new:
                    newly_added.append(merged)
            self._clusters.sort(key=lambda c: c.published_ts if c.published_ts > 0.0 else c.available_ts, reverse=True)
            del self._clusters[90:]

        # Enrich top un-enriched clusters via Groq -> Gemini if keys are set
        unenriched = [c for c in self._clusters[:10] if not c.llm_enriched]
        if unenriched and (settings.groq_api_key or settings.gemini_api_key):
            enriched_map, prov = await self._call_groq_or_gemini_batch(unenriched[:8])
            for c in unenriched[:8]:
                if c.id in enriched_map:
                    row = enriched_map[c.id]
                    if row.get("title_tr"):
                        c.title_tr = str(row["title_tr"])[:220]
                    if row.get("summary_tr"):
                        c.summary_tr = str(row["summary_tr"])[:260]
                    if row.get("causal_chain_tr"):
                        c.causal_chain_tr = str(row["causal_chain_tr"])[:260]
                    if "sentiment" in row:
                        c.sentiment = max(-1.0, min(1.0, float(row["sentiment"])))
                    if "urgency_score" in row:
                        c.urgency_score = max(10, min(99, int(row["urgency_score"])))
                    c.provider = prov
                    c.llm_enriched = True

        # Persist top clusters & register t=0 impact tracking
        self._invalidate_intel_cache()
        try:
            for c in (newly_added or self._clusters[:12])[:25]:
                await self.learner.save_cluster(c)
                await self.learner.register_impact_tracking(c, px_map)
            if px_map:
                await self.learner.evaluate_pending_outcomes(px_map)
                self._invalidate_intel_cache()
        except Exception:
            logger.debug("News refresh persistence warning", exc_info=True)

        return await self.get_news_items()

    def _cluster_to_news_item(
        self,
        c: NewsEventCluster,
        px_map: dict[str, float] | None = None,
        now_ts: float | None = None,
    ) -> NewsItem:
        now = now_ts if now_ts is not None else time.time()
        prices = px_map if px_map is not None else self._live_price_map()
        learned_w, rel_pct = self.learner.get_source_reliability(
            c.source_name, c.source_handle, c.credibility_tier
        )
        primary_sym = c.affected_symbols[0] if c.affected_symbols else "XAUUSD"
        sym_sent = float(c.symbol_impacts.get(primary_sym, c.sentiment))
        cur_px = prices.get(primary_sym)
        ev_px = c.price_snapshot.get(primary_sym)

        atr_val: float | None = None
        try:
            from app.execution.paper_broker import resolve_live_atr

            atr_val = resolve_live_atr(primary_sym)
        except Exception:
            atr_val = None

        pi_sw = evaluate_priced_in_and_shockwave(
            sentiment_for_symbol=sym_sent,
            urgency_score=c.urgency_score,
            credibility_tier=c.credibility_tier,
            corroboration_count=c.corroboration_count,
            published_ts=c.published_ts,
            now_ts=now,
            price_now=cur_px,
            price_at_event=ev_px,
            atr_val=atr_val,
            title_tr=c.title_tr,
            has_published_ts=c.has_published_ts,
            available_ts=c.available_ts,
        )

        impact_lvl = (
            "HIGH"
            if c.urgency_score >= 75
            else ("MEDIUM" if c.urgency_score >= 48 else "LOW")
        )
        eff_sent = max(-0.99, min(0.99, round(c.sentiment * min(1.25, learned_w), 2)))

        return NewsItem(
            id=c.id,
            title=c.title_tr or c.title_en,
            title_tr=c.title_tr or c.title_en,
            original_title=c.title_en,
            source=c.source_name,
            source_type=c.source_type,
            source_handle=c.source_handle,
            credibility_tier=c.credibility_tier,
            corroboration_count=c.corroboration_count,
            published_at=c.published_at,
            assets=c.affected_symbols or ["XAUUSD"],
            sentiment_score=eff_sent,
            urgency_score=c.urgency_score,
            impact=impact_lvl,  # type: ignore[arg-type]
            ai_summary=c.causal_chain_tr or c.summary_tr,
            summary_tr=c.summary_tr,
            causal_chain_tr=c.causal_chain_tr,
            symbol_impacts=c.symbol_impacts,
            priced_in=bool(pi_sw["priced_in"]),
            priced_in_note_tr=str(pi_sw["priced_in_note_tr"]),
            shockwave_active=bool(pi_sw["shockwave_active"]),
            learned_reliability_weight=learned_w,
            reliability_pct=rel_pct,
            provider=c.provider,
            url=c.url,
        )

    async def get_news_items(self, limit: int = 50) -> list[NewsItem]:
        await self.ensure_loaded()
        if not self._clusters and not self._refresh_attempted:
            return await self.refresh_all()
        now = time.time()
        px_map = self._live_price_map()
        return [self._cluster_to_news_item(c, px_map, now) for c in self._clusters[:limit]]

    def get_cached_pair_intel_sync(
        self,
        symbol: str,
        *,
        style: str = "INTRADAY",
        live_price: float | None = None,
        atr_val: float | None = None,
        rsi_val: float | None = None,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        """
        100% Non-blocking O(1) pure-RAM intelligence reader (<0.02ms).
        Strictly ZERO HTTP calls, ZERO LLM calls, and ZERO SQLite queries in the signal hot path.
        """
        now = now_ts if now_ts is not None else time.time()
        st_key = (symbol, style.upper())
        # Fast O(1) hit when no explicit test overrides (now_ts / rsi_val) are passed
        if now_ts is None and rsi_val is None:
            cached = self._cached_symbol_intel.get(st_key)
            if cached is not None and (now - cached[0]) < 8.0:
                return cached[1]

        calendar = get_economic_calendar(now_ts=now)
        news_guard_active = any(ev.guard_active for ev in calendar)

        relevant: list[tuple[NewsEventCluster, float, float]] = []
        for c in self._clusters:
            if symbol not in c.affected_symbols and symbol not in c.symbol_impacts:
                continue
            if not c.has_published_ts or c.published_ts <= 0.0:
                continue
            if c.published_ts > now + 60.0 or (c.available_ts > 0.0 and c.available_ts > now + 1.0):
                continue
            tier_mult = CREDIBILITY_MULTIPLIERS.get(c.credibility_tier, 0.8)
            if c.credibility_tier == "TIER_3_SOCIAL_UNVERIFIED" and c.corroboration_count < 2:
                tier_mult = 0.25
            learned_w, _ = self.learner.get_source_reliability(c.source_name, c.source_handle, c.credibility_tier)
            decay = compute_decayed_weight(c.published_ts, now_ts=now, style=style)
            if decay < 0.04:
                continue
            raw_imp = float(c.symbol_impacts.get(symbol, c.sentiment))
            eff_w = tier_mult * learned_w * decay * (1.15 if c.urgency_score >= 80 else 1.0)
            relevant.append((c, raw_imp, eff_w))

        if not relevant:
            summary = (
                "Yüksek Etkili Haber Kalkanı Aktif (<15dk)"
                if news_guard_active
                else "Nötr — Kritik Haber Çakışması Yok (50)"
            )
            empty_res: dict[str, Any] = {
                "sentiment": 0.0,
                "summary_tr": summary,
                "provider": "—",
                "news_guard_active": news_guard_active,
                "has_data": False,
                "top_catalyst": None,
                "causal_chain_tr": "",
                "urgency_score": 0,
                "priced_in": False,
                "priced_in_note_tr": "",
                "shockwave_active": False,
                "shockwave_direction": "NEUTRAL",
                "shockwave_note_tr": "",
                "reliability_pct": 75,
                "source_type": "MACRO_WIRE",
            }
            if now_ts is None and rsi_val is None:
                self._cached_symbol_intel[st_key] = (now, empty_res)
            return empty_res

        relevant.sort(key=lambda tup: abs(tup[1]) * tup[2] * (tup[0].urgency_score / 50.0), reverse=True)
        total_w = sum(tup[2] for tup in relevant)
        weighted_sent = (
            round(max(-0.98, min(0.98, sum(tup[1] * tup[2] for tup in relevant) / max(total_w, 1e-6))), 2)
        )

        top_c, top_imp, _ = relevant[0]
        _, rel_pct = self.learner.get_source_reliability(top_c.source_name, top_c.source_handle, top_c.credibility_tier)

        px_now = live_price
        if px_now is None:
            px_now = self._live_price_map().get(symbol)
        ev_px = top_c.price_snapshot.get(symbol)
        eff_atr = atr_val
        if eff_atr is None:
            try:
                from app.execution.paper_broker import resolve_live_atr

                eff_atr = resolve_live_atr(symbol)
            except Exception:
                eff_atr = None

        pi_sw = evaluate_priced_in_and_shockwave(
            sentiment_for_symbol=top_imp,
            urgency_score=top_c.urgency_score,
            credibility_tier=top_c.credibility_tier,
            corroboration_count=top_c.corroboration_count,
            published_ts=top_c.published_ts,
            now_ts=now,
            price_now=px_now,
            price_at_event=ev_px,
            atr_val=eff_atr,
            rsi_val=rsi_val,
            title_tr=top_c.title_tr,
            has_published_ts=top_c.has_published_ts,
            available_ts=top_c.available_ts,
        )

        tone_tr = "Yükseliş" if weighted_sent >= 0.12 else ("Düşüş" if weighted_sent <= -0.12 else "Nötr")
        badge_prefix = "𝕏" if top_c.source_type == "X_TWEET" else "Makro"
        if news_guard_active:
            summary_tr = f"Yüksek Etkili Haber Kalkanı Aktif (<15dk) · {badge_prefix}: {top_c.title_tr[:95]}"
        else:
            summary_tr = f"[{badge_prefix} · {top_c.source_handle or top_c.source_name}] {top_c.title_tr[:110]} ({tone_tr})"

        out = {
            "sentiment": weighted_sent,
            "summary_tr": summary_tr,
            "provider": top_c.provider,
            "news_guard_active": news_guard_active,
            "has_data": True,
            "top_catalyst": {
                "id": top_c.id,
                "title_tr": top_c.title_tr,
                "causal_chain_tr": top_c.causal_chain_tr,
                "source_name": top_c.source_name,
                "source_handle": top_c.source_handle,
                "source_type": top_c.source_type,
                "urgency_score": top_c.urgency_score,
                "sentiment": round(top_imp, 2),
                "corroboration_count": top_c.corroboration_count,
                "reliability_pct": rel_pct,
                "published_at": top_c.published_at,
                "published_ts": top_c.published_ts if top_c.has_published_ts else None,
                "available_ts": top_c.available_ts if top_c.available_ts > 0.0 else None,
                "has_published_ts": top_c.has_published_ts,
                "freshness_age_sec": round(max(0.0, now - top_c.published_ts), 1)
                if (top_c.has_published_ts and top_c.published_ts > 0.0 and now >= top_c.published_ts)
                else None,
            },
            "causal_chain_tr": top_c.causal_chain_tr,
            "urgency_score": top_c.urgency_score,
            "priced_in": bool(pi_sw["priced_in"]),
            "priced_in_note_tr": str(pi_sw["priced_in_note_tr"]),
            "shockwave_active": bool(pi_sw["shockwave_active"]),
            "shockwave_direction": str(pi_sw["shockwave_direction"]),
            "shockwave_note_tr": str(pi_sw["shockwave_note_tr"]),
            "reliability_pct": rel_pct,
            "source_type": top_c.source_type,
        }
        if now_ts is None and rsi_val is None:
            self._cached_symbol_intel[st_key] = (now, out)
        return out

    async def get_pair_intelligence(
        self,
        symbol: str,
        *,
        style: str = "INTRADAY",
        live_price: float | None = None,
        atr_val: float | None = None,
        rsi_val: float | None = None,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        """
        Async wrapper over `get_cached_pair_intel_sync` (hydrating once from local DB if uninitialized,
        NEVER triggering outbound HTTP or LLM calls in the signal path).
        """
        if not self._hydrated_from_db:
            await self.ensure_loaded()
        return self.get_cached_pair_intel_sync(
            symbol,
            style=style,
            live_price=live_price,
            atr_val=atr_val,
            rsi_val=rsi_val,
            now_ts=now_ts,
        )

    def get_recent_breaking_shocks(
        self,
        *,
        min_urgency: int = 88,
        max_age_sec: float = 1800.0,
        watch_symbols: set[str] | None = None,
        now_ts: float | None = None,
    ) -> list[NewsEventCluster]:
        """Return verified high-urgency (`>= 88`) clusters for deduplicated mobile shockwave push."""
        now = now_ts if now_ts is not None else time.time()
        out: list[NewsEventCluster] = []
        for c in self._clusters:
            if c.urgency_score < min_urgency:
                continue
            if not c.has_published_ts or c.published_ts <= 0.0:
                continue
            if c.available_ts > 0.0 and c.available_ts > now + 1.0:
                continue
            age_sec = now - c.published_ts
            if age_sec < -5.0 or age_sec > max_age_sec:
                continue
            if c.credibility_tier == "TIER_3_SOCIAL_UNVERIFIED" and c.corroboration_count < 2:
                continue
            if watch_symbols and not watch_symbols.intersection(c.affected_symbols):
                continue
            out.append(c)
        return out


news_intel_service = InstitutionalNewsIntelligenceService()


async def background_x_stream_loop() -> None:
    """Background real-time TreeOfAlpha X/Wire WebSocket listener."""
    await news_intel_service.ensure_loaded()
    await run_treeofalpha_ws_listener(
        on_raw_event=lambda ev: news_intel_service.ingest_raw_event(ev, persist=True, broadcast_ws=True),
        ws_status_sink=news_intel_service.x_ws_status,
    )


async def background_impact_learner_loop() -> None:
    """Periodic +5m / +15m / +60m realized impact scorer updating source reliability weights."""
    while True:
        try:
            px_map = news_intel_service._live_price_map()
            if px_map:
                await news_intel_service.learner.evaluate_pending_outcomes(px_map)
        except asyncio.CancelledError:
            break
        except Exception:
            pass
        await asyncio.sleep(30.0)
