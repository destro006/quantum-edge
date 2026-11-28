"""Self-Learning Source Accuracy Tracker (`+5m`, `+15m`, `+60m` realized market impact in `quantum_brain.db`)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import time
from typing import Any

import aiosqlite

from app.config import settings
from app.news.causality import NewsEventCluster, normalize_tokens_for_jaccard

logger = logging.getLogger("quantum_edge.news.impact_learner")

NEWS_DDL = """
CREATE TABLE IF NOT EXISTS news_event_clusters (
    id TEXT PRIMARY KEY,
    source_type TEXT NOT NULL,
    source_name TEXT NOT NULL,
    source_handle TEXT NOT NULL DEFAULT '',
    credibility_tier TEXT NOT NULL,
    corroboration_count INTEGER NOT NULL DEFAULT 1,
    corroborating_sources_json TEXT NOT NULL DEFAULT '[]',
    urgency_score INTEGER NOT NULL DEFAULT 50,
    sentiment DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    title_en TEXT NOT NULL,
    title_tr TEXT NOT NULL,
    summary_tr TEXT NOT NULL,
    causal_chain_tr TEXT NOT NULL DEFAULT '',
    affected_symbols_json TEXT NOT NULL DEFAULT '[]',
    symbol_impacts_json TEXT NOT NULL DEFAULT '{}',
    published_at TEXT NOT NULL,
    published_ts DOUBLE PRECISION NOT NULL,
    price_snapshot_json TEXT NOT NULL DEFAULT '{}',
    provider TEXT NOT NULL DEFAULT 'Quant-Macro-NLP',
    url TEXT NOT NULL DEFAULT '',
    llm_enriched INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_news_clusters_pub_ts ON news_event_clusters(published_ts DESC);

CREATE TABLE IF NOT EXISTS news_impact_outcomes (
    id TEXT PRIMARY KEY,
    event_id TEXT NOT NULL,
    source_key TEXT NOT NULL,
    symbol TEXT NOT NULL,
    predicted_dir TEXT NOT NULL,
    urgency_score INTEGER NOT NULL DEFAULT 60,
    t0_ts DOUBLE PRECISION NOT NULL,
    t0_price DOUBLE PRECISION NOT NULL,
    m5_price DOUBLE PRECISION,
    m15_price DOUBLE PRECISION,
    m60_price DOUBLE PRECISION,
    m5_hit INTEGER,
    m15_hit INTEGER,
    m60_hit INTEGER,
    resolved_stage INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_news_outcomes_stage ON news_impact_outcomes(resolved_stage, t0_ts);

CREATE TABLE IF NOT EXISTS news_source_reliability (
    source_key TEXT PRIMARY KEY,
    total_evaluated INTEGER NOT NULL DEFAULT 0,
    directional_hits INTEGER NOT NULL DEFAULT 0,
    hit_rate_pct DOUBLE PRECISION NOT NULL DEFAULT 75.0,
    learned_weight DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    updated_at TEXT NOT NULL
);
"""


def normalize_source_key(source_name: str, source_handle: str = "") -> str:
    h = (source_handle or "").strip().lstrip("@").lower()
    if h:
        return f"@{h}"
    s = (source_name or "macro_wire").strip().lower()
    return s[:48] or "macro_wire"


class NewsImpactLearner:
    """
    Tracks t=0 entry price of high-impact news/X alerts and measures realized move at
    +5m, +15m, and +60m to dynamically calibrate `learned_reliability_weight` (0.30x .. 1.50x).
    """

    def __init__(self, db_path: str | None = None) -> None:
        self._explicit_db_path = db_path
        self._initialized_path: str = ""
        self._weights_cache: dict[str, tuple[float, int]] = {}

    def _db_path(self) -> str:
        if self._explicit_db_path:
            return self._explicit_db_path
        return settings.brain_db_path

    async def _open_conn(self) -> aiosqlite.Connection:
        conn = await aiosqlite.connect(self._db_path())
        await conn.execute("PRAGMA journal_mode=WAL;")
        await conn.execute("PRAGMA synchronous=NORMAL;")
        await conn.execute("PRAGMA temp_store=MEMORY;")
        await conn.execute("PRAGMA cache_size=-64000;")
        await conn.execute("PRAGMA mmap_size=268435456;")
        await conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    async def ensure_schema(self) -> None:
        db_p = self._db_path()
        if self._initialized_path == db_p and Path(db_p).exists():
            return
        Path(db_p).parent.mkdir(parents=True, exist_ok=True)
        conn = await self._open_conn()
        try:
            await conn.executescript(NEWS_DDL)
            await conn.commit()
            conn.row_factory = aiosqlite.Row
            cur = await conn.execute("SELECT source_key, learned_weight, hit_rate_pct FROM news_source_reliability")
            rows = await cur.fetchall()
            for r in rows:
                self._weights_cache[str(r["source_key"])] = (
                    float(r["learned_weight"]),
                    int(round(float(r["hit_rate_pct"]))),
                )
        finally:
            await conn.close()
        self._initialized_path = db_p

    def get_source_reliability(self, source_name: str, source_handle: str = "", tier: str = "TIER_2_VERIFIED_DESK") -> tuple[float, int]:
        """Return `(learned_reliability_weight, reliability_pct)` synchronously from warm cache."""
        key = normalize_source_key(source_name, source_handle)
        if key in self._weights_cache:
            return self._weights_cache[key]
        default_pct = 86 if tier == "TIER_1_OFFICIAL_WIRE" else (78 if tier == "TIER_2_VERIFIED_DESK" else 58)
        default_w = 1.08 if tier == "TIER_1_OFFICIAL_WIRE" else (1.0 if tier == "TIER_2_VERIFIED_DESK" else 0.72)
        return default_w, default_pct

    async def save_cluster(self, cluster: NewsEventCluster) -> None:
        await self.ensure_schema()
        conn = await self._open_conn()
        try:
            await conn.execute(
                """
                INSERT OR REPLACE INTO news_event_clusters (
                    id, source_type, source_name, source_handle, credibility_tier,
                    corroboration_count, corroborating_sources_json, urgency_score, sentiment,
                    title_en, title_tr, summary_tr, causal_chain_tr,
                    affected_symbols_json, symbol_impacts_json, published_at, published_ts,
                    price_snapshot_json, provider, url, llm_enriched
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cluster.id,
                    cluster.source_type,
                    cluster.source_name,
                    cluster.source_handle,
                    cluster.credibility_tier,
                    int(cluster.corroboration_count),
                    json.dumps(cluster.corroborating_sources),
                    int(cluster.urgency_score),
                    float(cluster.sentiment),
                    cluster.title_en,
                    cluster.title_tr,
                    cluster.summary_tr,
                    cluster.causal_chain_tr,
                    json.dumps(cluster.affected_symbols),
                    json.dumps(cluster.symbol_impacts),
                    cluster.published_at,
                    float(cluster.published_ts),
                    json.dumps(cluster.price_snapshot),
                    cluster.provider,
                    cluster.url,
                    1 if cluster.llm_enriched else 0,
                ),
            )
            await conn.commit()
        finally:
            await conn.close()

    async def load_recent_clusters(self, limit: int = 80) -> list[NewsEventCluster]:
        await self.ensure_schema()
        conn = await self._open_conn()
        try:
            conn.row_factory = aiosqlite.Row
            cur = await conn.execute(
                "SELECT * FROM news_event_clusters ORDER BY published_ts DESC LIMIT ?",
                (limit,),
            )
            rows = await cur.fetchall()
        finally:
            await conn.close()
        out: list[NewsEventCluster] = []
        for r in rows:
            title_en = str(r["title_en"])
            out.append(
                NewsEventCluster(
                    id=str(r["id"]),
                    source_type=r["source_type"],  # type: ignore[arg-type]
                    source_name=str(r["source_name"]),
                    source_handle=str(r["source_handle"] or ""),
                    credibility_tier=r["credibility_tier"],  # type: ignore[arg-type]
                    corroboration_count=int(r["corroboration_count"] or 1),
                    corroborating_sources=json.loads(r["corroborating_sources_json"] or "[]"),
                    urgency_score=int(r["urgency_score"] or 50),
                    sentiment=float(r["sentiment"] or 0.0),
                    title_en=title_en,
                    title_tr=str(r["title_tr"]),
                    summary_tr=str(r["summary_tr"]),
                    causal_chain_tr=str(r["causal_chain_tr"] or ""),
                    affected_symbols=json.loads(r["affected_symbols_json"] or "[]"),
                    symbol_impacts=json.loads(r["symbol_impacts_json"] or "{}"),
                    published_at=str(r["published_at"]),
                    published_ts=float(r["published_ts"]),
                    tokens=normalize_tokens_for_jaccard(title_en),
                    price_snapshot=json.loads(r["price_snapshot_json"] or "{}"),
                    provider=str(r["provider"] or "Quant-Macro-NLP"),
                    url=str(r["url"] or ""),
                    llm_enriched=bool(r["llm_enriched"]),
                )
            )
        return out

    async def register_impact_tracking(
        self,
        cluster: NewsEventCluster,
        live_prices: dict[str, float],
    ) -> int:
        """Record t=0 entry_price for high-impact directional catalysts so +5m/+15m/+60m moves can be scored."""
        if cluster.urgency_score < 55:
            return 0
        await self.ensure_schema()
        source_key = normalize_source_key(cluster.source_name, cluster.source_handle)
        now_iso = datetime.now(timezone.utc).isoformat()
        registered = 0

        async with aiosqlite.connect(self._db_path()) as conn:
            for sym in cluster.affected_symbols[:3]:
                imp = float(cluster.symbol_impacts.get(sym, cluster.sentiment))
                if abs(imp) < 0.25:
                    continue
                px = live_prices.get(sym) or cluster.price_snapshot.get(sym)
                if not px or px <= 0:
                    continue
                pred_dir = "BUY" if imp > 0 else "SELL"
                oid = f"{cluster.id}:{sym}"
                await conn.execute(
                    """
                    INSERT OR IGNORE INTO news_impact_outcomes (
                        id, event_id, source_key, symbol, predicted_dir, urgency_score,
                        t0_ts, t0_price, resolved_stage, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                    """,
                    (
                        oid,
                        cluster.id,
                        source_key,
                        sym,
                        pred_dir,
                        int(cluster.urgency_score),
                        float(cluster.published_ts),
                        float(px),
                        now_iso,
                    ),
                )
                registered += 1
            await conn.commit()
        return registered

    async def evaluate_pending_outcomes(
        self,
        live_prices: dict[str, float],
        now_ts: float | None = None,
    ) -> dict[str, dict[str, float]]:
        """
        Evaluate pending news impact outcomes at +5m (300s), +15m (900s), and +60m (3600s),
        updating `learned_reliability_weight` bounded cleanly between `0.30x` and `1.50x`.
        """
        await self.ensure_schema()
        now = now_ts if now_ts is not None else time.time()
        now_iso = datetime.now(timezone.utc).isoformat()
        touched_sources: set[str] = set()

        async with aiosqlite.connect(self._db_path()) as conn:
            conn.row_factory = aiosqlite.Row
            cur = await conn.execute(
                "SELECT * FROM news_impact_outcomes WHERE resolved_stage < 3 ORDER BY t0_ts ASC LIMIT 200"
            )
            rows = await cur.fetchall()

            for r in rows:
                sym = str(r["symbol"])
                cur_px = live_prices.get(sym)
                if not cur_px or cur_px <= 0:
                    continue
                elapsed = now - float(r["t0_ts"])
                t0_px = float(r["t0_price"])
                pred_dir = str(r["predicted_dir"])
                stage = int(r["resolved_stage"])

                def _is_hit(px_val: float) -> int:
                    diff = (px_val - t0_px) if pred_dir == "BUY" else (t0_px - px_val)
                    # Require meaningful directional move (> 0.015% of entry price)
                    return 1 if diff > (t0_px * 0.00015) else 0

                m5_px = r["m5_price"]
                m15_px = r["m15_price"]
                m60_px = r["m60_price"]
                m5_hit = r["m5_hit"]
                m15_hit = r["m15_hit"]
                m60_hit = r["m60_hit"]
                next_stage = stage

                if elapsed >= 300.0 and stage < 1:
                    m5_px = float(cur_px)
                    m5_hit = _is_hit(m5_px)
                    next_stage = 1
                if elapsed >= 900.0 and stage < 2:
                    m15_px = float(cur_px)
                    m15_hit = _is_hit(m15_px)
                    next_stage = 2
                if elapsed >= 3600.0 and stage < 3:
                    m60_px = float(cur_px)
                    m60_hit = _is_hit(m60_px)
                    next_stage = 3

                if next_stage != stage:
                    await conn.execute(
                        """
                        UPDATE news_impact_outcomes
                        SET m5_price = ?, m15_price = ?, m60_price = ?,
                            m5_hit = ?, m15_hit = ?, m60_hit = ?,
                            resolved_stage = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (m5_px, m15_px, m60_px, m5_hit, m15_hit, m60_hit, next_stage, now_iso, r["id"]),
                    )
                    touched_sources.add(str(r["source_key"]))

            updated_stats: dict[str, dict[str, float]] = {}
            for skey in touched_sources:
                scur = await conn.execute(
                    """
                    SELECT m5_hit, m15_hit, m60_hit
                    FROM news_impact_outcomes
                    WHERE source_key = ? AND resolved_stage >= 1
                    """,
                    (skey,),
                )
                srows = await scur.fetchall()
                total_pts = 0.0
                hit_pts = 0.0
                for sr in srows:
                    # Weighted multi-horizon score (+5m: 0.25, +15m: 0.40, +60m: 0.35)
                    for h_val, h_w in ((sr["m5_hit"], 0.25), (sr["m15_hit"], 0.40), (sr["m60_hit"], 0.35)):
                        if h_val is not None:
                            total_pts += h_w
                            hit_pts += float(h_val) * h_w

                # Smoothed Bayesian reliability -> [0.30x .. 1.50x]
                bayes_acc = (hit_pts + 2.2) / (total_pts + 4.0)
                hit_pct = round(max(15.0, min(98.0, bayes_acc * 100.0)), 1)
                learned_w = round(max(0.30, min(1.50, 0.30 + bayes_acc * 1.20)), 3)

                await conn.execute(
                    """
                    INSERT OR REPLACE INTO news_source_reliability (
                        source_key, total_evaluated, directional_hits, hit_rate_pct, learned_weight, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (skey, len(srows), int(round(hit_pts)), hit_pct, learned_w, now_iso),
                )
                self._weights_cache[skey] = (learned_w, int(round(hit_pct)))
                updated_stats[skey] = {
                    "learned_weight": learned_w,
                    "hit_rate_pct": hit_pct,
                    "samples": float(len(srows)),
                }

            await conn.commit()
        return updated_stats
