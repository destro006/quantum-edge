"""Dual-Backend Persistent Storage for 24/7 AI Brain (PostgreSQL Priority 1 + WAL SQLite Fallback)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import time
from typing import Any
import uuid

import aiosqlite

from app.config import settings

try:
    import asyncpg  # type: ignore
except ImportError:
    asyncpg = None

logger = logging.getLogger("quantum_edge.brain.storage")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


PG_DDL = """
CREATE TABLE IF NOT EXISTS ai_brain_state (
    id INTEGER PRIMARY KEY,
    brain_version INTEGER NOT NULL DEFAULT 1,
    cumulative_profit_gain DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    total_lessons INTEGER NOT NULL DEFAULT 0,
    active_champion_id TEXT NOT NULL DEFAULT 'champion-v1',
    total_promotions INTEGER NOT NULL DEFAULT 0,
    last_saved_at TEXT NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pair_rule_profiles (
    symbol TEXT NOT NULL,
    style TEXT NOT NULL,
    regime TEXT NOT NULL,
    version INTEGER NOT NULL DEFAULT 1,
    is_champion INTEGER NOT NULL DEFAULT 1,
    payload_json TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (symbol, style, regime)
);

CREATE TABLE IF NOT EXISTS trade_lessons (
    id TEXT PRIMARY KEY,
    symbol TEXT NOT NULL,
    style TEXT NOT NULL,
    regime TEXT NOT NULL,
    direction TEXT NOT NULL,
    leverage DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    pnl_r DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    pnl_pct DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    roe_pct DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    mfe_r DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    mae_r DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    adx DOUBLE PRECISION NOT NULL DEFAULT 20.0,
    chop DOUBLE PRECISION NOT NULL DEFAULT 50.0,
    ewo DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    rsi4 DOUBLE PRECISION NOT NULL DEFAULT 50.0,
    vwap_dist DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    relative_vol DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    spread_ratio DOUBLE PRECISION NOT NULL DEFAULT 0.4,
    news_sentiment DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    utc_hour INTEGER NOT NULL DEFAULT 12,
    htf_alignment DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    outcome INTEGER NOT NULL DEFAULT 0,
    source TEXT NOT NULL DEFAULT 'REPLAY',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS shadow_experiments (
    id TEXT PRIMARY KEY,
    symbol TEXT NOT NULL,
    style TEXT NOT NULL,
    regime TEXT NOT NULL,
    champion_version INTEGER NOT NULL DEFAULT 1,
    challenger_version INTEGER NOT NULL DEFAULT 2,
    status TEXT NOT NULL DEFAULT 'RUNNING',
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS evolution_audit_log (
    id TEXT PRIMARY KEY,
    brain_version INTEGER NOT NULL DEFAULT 1,
    event_type TEXT NOT NULL,
    symbol TEXT NOT NULL,
    style TEXT NOT NULL,
    summary_tr TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


SQLITE_DDL = """
CREATE TABLE IF NOT EXISTS ai_brain_state (
    id INTEGER PRIMARY KEY,
    brain_version INTEGER NOT NULL DEFAULT 1,
    cumulative_profit_gain REAL NOT NULL DEFAULT 0.0,
    total_lessons INTEGER NOT NULL DEFAULT 0,
    active_champion_id TEXT NOT NULL DEFAULT 'champion-v1',
    total_promotions INTEGER NOT NULL DEFAULT 0,
    last_saved_at TEXT NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pair_rule_profiles (
    symbol TEXT NOT NULL,
    style TEXT NOT NULL,
    regime TEXT NOT NULL,
    version INTEGER NOT NULL DEFAULT 1,
    is_champion INTEGER NOT NULL DEFAULT 1,
    payload_json TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (symbol, style, regime)
);

CREATE TABLE IF NOT EXISTS trade_lessons (
    id TEXT PRIMARY KEY,
    symbol TEXT NOT NULL,
    style TEXT NOT NULL,
    regime TEXT NOT NULL,
    direction TEXT NOT NULL,
    leverage REAL NOT NULL DEFAULT 1.0,
    pnl_r REAL NOT NULL DEFAULT 0.0,
    pnl_pct REAL NOT NULL DEFAULT 0.0,
    roe_pct REAL NOT NULL DEFAULT 0.0,
    mfe_r REAL NOT NULL DEFAULT 0.0,
    mae_r REAL NOT NULL DEFAULT 0.0,
    adx REAL NOT NULL DEFAULT 20.0,
    chop REAL NOT NULL DEFAULT 50.0,
    ewo REAL NOT NULL DEFAULT 0.0,
    rsi4 REAL NOT NULL DEFAULT 50.0,
    vwap_dist REAL NOT NULL DEFAULT 0.0,
    relative_vol REAL NOT NULL DEFAULT 1.0,
    spread_ratio REAL NOT NULL DEFAULT 0.4,
    news_sentiment REAL NOT NULL DEFAULT 0.0,
    utc_hour INTEGER NOT NULL DEFAULT 12,
    htf_alignment REAL NOT NULL DEFAULT 1.0,
    outcome INTEGER NOT NULL DEFAULT 0,
    source TEXT NOT NULL DEFAULT 'REPLAY',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS shadow_experiments (
    id TEXT PRIMARY KEY,
    symbol TEXT NOT NULL,
    style TEXT NOT NULL,
    regime TEXT NOT NULL,
    champion_version INTEGER NOT NULL DEFAULT 1,
    challenger_version INTEGER NOT NULL DEFAULT 2,
    status TEXT NOT NULL DEFAULT 'RUNNING',
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS evolution_audit_log (
    id TEXT PRIMARY KEY,
    brain_version INTEGER NOT NULL DEFAULT 1,
    event_type TEXT NOT NULL,
    symbol TEXT NOT NULL,
    style TEXT NOT NULL,
    summary_tr TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


class BrainStorage:
    """
    Zero-reset persistent storage for AI Brain state, regime profiles, trade lessons,
    Champion vs Challenger shadow experiments, and evolution audit logs.
    Supports PostgreSQL (via `DATABASE_URL` + `asyncpg`) and SQLite WAL (`quantum_brain.db`).
    """

    def __init__(self, db_path: str | None = None, database_url: str | None = None) -> None:
        self._explicit_db_path = db_path
        self._explicit_db_url = database_url
        self._pool: Any = None
        self._sqlite_path: str = ""
        self.backend_type: str = "LOCAL_WAL"
        self.is_persistent: bool = True
        self.status_label_tr: str = "Kalıcı Hafıza: Yerel SQLite (WAL)"
        self.last_save_ms: float = 0.0
        self.last_error: str = ""

    def _effective_url(self) -> str:
        if self._explicit_db_url is not None:
            return self._explicit_db_url.strip()
        return (settings.database_url or os.environ.get("DATABASE_URL", "")).strip()

    def _effective_sqlite_path(self) -> str:
        if self._explicit_db_path:
            return self._explicit_db_path
        return settings.brain_db_path

    async def init(self) -> None:
        db_url = self._effective_url()
        if db_url.startswith("postgres") and asyncpg is not None:
            try:
                self._pool = await asyncpg.create_pool(db_url, min_size=1, max_size=6, timeout=8.0)
                async with self._pool.acquire() as conn:
                    await conn.execute(PG_DDL)
                self.backend_type = "POSTGRESQL"
                self.is_persistent = True
                self.status_label_tr = "Kalıcı Hafıza: PostgreSQL Bağlı"
                self.last_error = ""
                return
            except Exception as exc:
                self.last_error = f"PostgreSQL init fallback: {exc}"
                logger.warning("PostgreSQL unavailable (%s); falling back to SQLite WAL", exc)
                self._pool = None

        self._sqlite_path = self._effective_sqlite_path()
        Path(self._sqlite_path).parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(self._sqlite_path) as conn:
            await conn.execute("PRAGMA journal_mode=WAL;")
            await conn.execute("PRAGMA synchronous=NORMAL;")
            await conn.execute("PRAGMA busy_timeout=5000;")
            await conn.executescript(SQLITE_DDL)
            await conn.commit()

        has_data_dir = bool((settings.data_dir or os.environ.get("DATA_DIR", "")).strip())
        on_railway = bool(os.environ.get("RAILWAY_ENVIRONMENT"))
        if has_data_dir:
            self.backend_type = "VOLUME_WAL"
            self.is_persistent = True
            self.status_label_tr = "Kalıcı Hafıza: Kalıcı Disk (/data WAL)"
        elif on_railway:
            self.backend_type = "EPHEMERAL_SQLITE"
            self.is_persistent = False
            self.status_label_tr = "Uyarı: Geçici Disk (PostgreSQL veya /data Volume Ekleyin)"
        else:
            self.backend_type = "LOCAL_WAL"
            self.is_persistent = True
            self.status_label_tr = "Kalıcı Hafıza: Yerel SQLite (WAL)"

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    async def _sqlite_conn(self) -> aiosqlite.Connection:
        conn = await aiosqlite.connect(self._sqlite_path or self._effective_sqlite_path())
        conn.row_factory = aiosqlite.Row
        await conn.execute("PRAGMA journal_mode=WAL;")
        await conn.execute("PRAGMA synchronous=NORMAL;")
        await conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def storage_status(self) -> dict[str, Any]:
        return {
            "backend_type": self.backend_type,
            "is_persistent": self.is_persistent,
            "status_label_tr": self.status_label_tr,
            "db_target": "PostgreSQL (DATABASE_URL)" if self._pool is not None else self._sqlite_path,
            "last_save_ms": round(self.last_save_ms, 2),
            "last_error": self.last_error,
        }

    # ------------------------------------------------------------------ Brain State (monotonic version)
    async def load_brain_state(self) -> dict[str, Any] | None:
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                row = await conn.fetchrow("SELECT * FROM ai_brain_state WHERE id = 1")
                if not row:
                    return None
                payload = json.loads(row["payload_json"])
                payload["brain_version"] = max(1, int(row["brain_version"]))
                payload["cumulative_profit_gain"] = float(row["cumulative_profit_gain"])
                payload["total_lessons"] = int(row["total_lessons"])
                payload["active_champion_id"] = str(row["active_champion_id"])
                payload["total_promotions"] = int(row["total_promotions"])
                payload["last_saved_at"] = str(row["last_saved_at"])
                return payload

        conn = await self._sqlite_conn()
        try:
            cur = await conn.execute("SELECT * FROM ai_brain_state WHERE id = 1")
            row = await cur.fetchone()
            if not row:
                return None
            payload = json.loads(row["payload_json"])
            payload["brain_version"] = max(1, int(row["brain_version"]))
            payload["cumulative_profit_gain"] = float(row["cumulative_profit_gain"])
            payload["total_lessons"] = int(row["total_lessons"])
            payload["active_champion_id"] = str(row["active_champion_id"])
            payload["total_promotions"] = int(row["total_promotions"])
            payload["last_saved_at"] = str(row["last_saved_at"])
            return payload
        finally:
            await conn.close()

    async def save_brain_state(
        self,
        brain_version: int,
        cumulative_profit_gain: float,
        total_lessons: int,
        active_champion_id: str,
        total_promotions: int,
        extra_payload: dict[str, Any] | None = None,
    ) -> str:
        t0 = time.perf_counter()
        existing = await self.load_brain_state()
        safe_version = max(1, int(brain_version), int((existing or {}).get("brain_version", 1)))
        now_iso = _now_iso()
        payload = {
            **(extra_payload or {}),
            "brain_version": safe_version,
            "cumulative_profit_gain": round(float(cumulative_profit_gain), 3),
            "total_lessons": int(total_lessons),
            "active_champion_id": active_champion_id,
            "total_promotions": int(total_promotions),
            "last_saved_at": now_iso,
        }
        p_json = json.dumps(payload)

        if self._pool is not None:
            async with self._pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO ai_brain_state
                        (id, brain_version, cumulative_profit_gain, total_lessons, active_champion_id, total_promotions, last_saved_at, payload_json)
                    VALUES (1, $1, $2, $3, $4, $5, $6, $7)
                    ON CONFLICT (id) DO UPDATE SET
                        brain_version = GREATEST(ai_brain_state.brain_version, EXCLUDED.brain_version),
                        cumulative_profit_gain = EXCLUDED.cumulative_profit_gain,
                        total_lessons = EXCLUDED.total_lessons,
                        active_champion_id = EXCLUDED.active_champion_id,
                        total_promotions = EXCLUDED.total_promotions,
                        last_saved_at = EXCLUDED.last_saved_at,
                        payload_json = EXCLUDED.payload_json
                    """,
                    safe_version,
                    float(cumulative_profit_gain),
                    int(total_lessons),
                    active_champion_id,
                    int(total_promotions),
                    now_iso,
                    p_json,
                )
        else:
            conn = await self._sqlite_conn()
            try:
                await conn.execute(
                    """
                    INSERT INTO ai_brain_state
                        (id, brain_version, cumulative_profit_gain, total_lessons, active_champion_id, total_promotions, last_saved_at, payload_json)
                    VALUES (1, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        brain_version = MAX(ai_brain_state.brain_version, excluded.brain_version),
                        cumulative_profit_gain = excluded.cumulative_profit_gain,
                        total_lessons = excluded.total_lessons,
                        active_champion_id = excluded.active_champion_id,
                        total_promotions = excluded.total_promotions,
                        last_saved_at = excluded.last_saved_at,
                        payload_json = excluded.payload_json
                    """,
                    (
                        safe_version,
                        float(cumulative_profit_gain),
                        int(total_lessons),
                        active_champion_id,
                        int(total_promotions),
                        now_iso,
                        p_json,
                    ),
                )
                await conn.commit()
            finally:
                await conn.close()

        self.last_save_ms = (time.perf_counter() - t0) * 1000.0
        return now_iso

    # ------------------------------------------------------------------ Pair Regime Profiles
    async def upsert_pair_profile(
        self,
        symbol: str,
        style: str,
        regime: str,
        version: int,
        payload: dict[str, Any],
        is_champion: bool = True,
    ) -> None:
        t0 = time.perf_counter()
        now_iso = _now_iso()
        p_json = json.dumps(payload)
        champ_int = 1 if is_champion else 0
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO pair_rule_profiles (symbol, style, regime, version, is_champion, payload_json, updated_at)
                    VALUES ($1, $2, $3, $4, $5, $6, $7)
                    ON CONFLICT (symbol, style, regime) DO UPDATE SET
                        version = EXCLUDED.version,
                        is_champion = EXCLUDED.is_champion,
                        payload_json = EXCLUDED.payload_json,
                        updated_at = EXCLUDED.updated_at
                    """,
                    symbol,
                    style,
                    regime,
                    int(version),
                    champ_int,
                    p_json,
                    now_iso,
                )
        else:
            conn = await self._sqlite_conn()
            try:
                await conn.execute(
                    """
                    INSERT INTO pair_rule_profiles (symbol, style, regime, version, is_champion, payload_json, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(symbol, style, regime) DO UPDATE SET
                        version = excluded.version,
                        is_champion = excluded.is_champion,
                        payload_json = excluded.payload_json,
                        updated_at = excluded.updated_at
                    """,
                    (symbol, style, regime, int(version), champ_int, p_json, now_iso),
                )
                await conn.commit()
            finally:
                await conn.close()
        self.last_save_ms = (time.perf_counter() - t0) * 1000.0

    async def load_pair_profiles(self) -> list[dict[str, Any]]:
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                rows = await conn.fetch("SELECT * FROM pair_rule_profiles ORDER BY updated_at DESC")
                return [
                    {
                        "symbol": r["symbol"],
                        "style": r["style"],
                        "regime": r["regime"],
                        "version": int(r["version"]),
                        "is_champion": bool(r["is_champion"]),
                        "updated_at": str(r["updated_at"]),
                        "profile": json.loads(r["payload_json"]),
                    }
                    for r in rows
                ]
        conn = await self._sqlite_conn()
        try:
            cur = await conn.execute("SELECT * FROM pair_rule_profiles ORDER BY updated_at DESC")
            rows = await cur.fetchall()
            return [
                {
                    "symbol": r["symbol"],
                    "style": r["style"],
                    "regime": r["regime"],
                    "version": int(r["version"]),
                    "is_champion": bool(r["is_champion"]),
                    "updated_at": str(r["updated_at"]),
                    "profile": json.loads(r["payload_json"]),
                }
                for r in rows
            ]
        finally:
            await conn.close()

    # ------------------------------------------------------------------ Trade Lessons (ML Memory)
    async def record_lessons_batch(self, lessons: list[dict[str, Any]]) -> int:
        if not lessons:
            return 0
        t0 = time.perf_counter()
        tuples = []
        for lsn in lessons:
            tuples.append(
                (
                    str(lsn.get("id") or uuid.uuid4()),
                    str(lsn["symbol"]),
                    str(lsn.get("style", "INTRADAY")),
                    str(lsn.get("regime", "LOW_VOL")),
                    str(lsn.get("direction", "BUY")),
                    float(lsn.get("leverage", 1.0)),
                    float(lsn.get("pnl_r", 0.0)),
                    float(lsn.get("pnl_pct", 0.0)),
                    float(lsn.get("roe_pct", 0.0)),
                    float(lsn.get("mfe_r", 0.0)),
                    float(lsn.get("mae_r", 0.0)),
                    float(lsn.get("adx", 20.0)),
                    float(lsn.get("chop", 50.0)),
                    float(lsn.get("ewo", 0.0)),
                    float(lsn.get("rsi4", 50.0)),
                    float(lsn.get("vwap_dist", 0.0)),
                    float(lsn.get("relative_vol", 1.0)),
                    float(lsn.get("spread_ratio", 0.4)),
                    float(lsn.get("news_sentiment", 0.0)),
                    int(lsn.get("utc_hour", 12)),
                    float(lsn.get("htf_alignment", 1.0)),
                    int(lsn.get("outcome", 1 if float(lsn.get("pnl_r", 0.0)) > 0 else 0)),
                    str(lsn.get("source", "REPLAY")),
                    str(lsn.get("created_at") or _now_iso()),
                )
            )

        if self._pool is not None:
            async with self._pool.acquire() as conn:
                await conn.executemany(
                    """
                    INSERT INTO trade_lessons (
                        id, symbol, style, regime, direction, leverage, pnl_r, pnl_pct, roe_pct,
                        mfe_r, mae_r, adx, chop, ewo, rsi4, vwap_dist, relative_vol, spread_ratio,
                        news_sentiment, utc_hour, htf_alignment, outcome, source, created_at
                    ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18,$19,$20,$21,$22,$23,$24)
                    ON CONFLICT (id) DO NOTHING
                    """,
                    tuples,
                )
        else:
            conn = await self._sqlite_conn()
            try:
                await conn.executemany(
                    """
                    INSERT OR IGNORE INTO trade_lessons (
                        id, symbol, style, regime, direction, leverage, pnl_r, pnl_pct, roe_pct,
                        mfe_r, mae_r, adx, chop, ewo, rsi4, vwap_dist, relative_vol, spread_ratio,
                        news_sentiment, utc_hour, htf_alignment, outcome, source, created_at
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    tuples,
                )
                await conn.commit()
            finally:
                await conn.close()
        self.last_save_ms = (time.perf_counter() - t0) * 1000.0
        return len(tuples)

    async def record_lesson(self, lesson: dict[str, Any]) -> None:
        await self.record_lessons_batch([lesson])

    async def load_lessons(self, limit: int = 2000) -> list[dict[str, Any]]:
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                rows = await conn.fetch(
                    "SELECT * FROM trade_lessons ORDER BY created_at DESC LIMIT $1",
                    int(limit),
                )
                return [dict(r) for r in rows]
        conn = await self._sqlite_conn()
        try:
            cur = await conn.execute(
                "SELECT * FROM trade_lessons ORDER BY created_at DESC LIMIT ?",
                (int(limit),),
            )
            rows = await cur.fetchall()
            return [dict(r) for r in rows]
        finally:
            await conn.close()

    # ------------------------------------------------------------------ Shadow A/B Experiments
    async def upsert_shadow_experiment(self, exp: dict[str, Any]) -> None:
        now_iso = _now_iso()
        p_json = json.dumps(exp)
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO shadow_experiments
                        (id, symbol, style, regime, champion_version, challenger_version, status, payload_json, created_at, updated_at)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
                    ON CONFLICT (id) DO UPDATE SET
                        status = EXCLUDED.status,
                        payload_json = EXCLUDED.payload_json,
                        updated_at = EXCLUDED.updated_at
                    """,
                    str(exp["id"]),
                    str(exp["symbol"]),
                    str(exp["style"]),
                    str(exp["regime"]),
                    int(exp["champion_version"]),
                    int(exp["challenger_version"]),
                    str(exp["status"]),
                    p_json,
                    str(exp.get("created_at") or now_iso),
                    now_iso,
                )
        else:
            conn = await self._sqlite_conn()
            try:
                await conn.execute(
                    """
                    INSERT INTO shadow_experiments
                        (id, symbol, style, regime, champion_version, challenger_version, status, payload_json, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        status = excluded.status,
                        payload_json = excluded.payload_json,
                        updated_at = excluded.updated_at
                    """,
                    (
                        str(exp["id"]),
                        str(exp["symbol"]),
                        str(exp["style"]),
                        str(exp["regime"]),
                        int(exp["champion_version"]),
                        int(exp["challenger_version"]),
                        str(exp["status"]),
                        p_json,
                        str(exp.get("created_at") or now_iso),
                        now_iso,
                    ),
                )
                await conn.commit()
            finally:
                await conn.close()

    async def load_shadow_experiments(self, limit: int = 50) -> list[dict[str, Any]]:
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                rows = await conn.fetch(
                    "SELECT payload_json FROM shadow_experiments ORDER BY updated_at DESC LIMIT $1",
                    int(limit),
                )
                return [json.loads(r["payload_json"]) for r in rows]
        conn = await self._sqlite_conn()
        try:
            cur = await conn.execute(
                "SELECT payload_json FROM shadow_experiments ORDER BY updated_at DESC LIMIT ?",
                (int(limit),),
            )
            rows = await cur.fetchall()
            return [json.loads(r["payload_json"]) for r in rows]
        finally:
            await conn.close()

    # ------------------------------------------------------------------ Evolution Audit Log
    async def append_audit_log(
        self,
        brain_version: int,
        event_type: str,
        symbol: str,
        style: str,
        summary_tr: str,
        metrics: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        entry = {
            "id": str(uuid.uuid4()),
            "brain_version": int(brain_version),
            "event_type": event_type,
            "symbol": symbol,
            "style": style,
            "summary_tr": summary_tr,
            "metrics": metrics or {},
            "created_at": _now_iso(),
        }
        m_json = json.dumps(entry["metrics"])
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO evolution_audit_log (id, brain_version, event_type, symbol, style, summary_tr, metrics_json, created_at)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
                    """,
                    entry["id"],
                    entry["brain_version"],
                    entry["event_type"],
                    entry["symbol"],
                    entry["style"],
                    entry["summary_tr"],
                    m_json,
                    entry["created_at"],
                )
        else:
            conn = await self._sqlite_conn()
            try:
                await conn.execute(
                    """
                    INSERT INTO evolution_audit_log (id, brain_version, event_type, symbol, style, summary_tr, metrics_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        entry["id"],
                        entry["brain_version"],
                        entry["event_type"],
                        entry["symbol"],
                        entry["style"],
                        entry["summary_tr"],
                        m_json,
                        entry["created_at"],
                    ),
                )
                await conn.commit()
            finally:
                await conn.close()
        return entry

    async def load_audit_log(self, limit: int = 80) -> list[dict[str, Any]]:
        if self._pool is not None:
            async with self._pool.acquire() as conn:
                rows = await conn.fetch(
                    "SELECT * FROM evolution_audit_log ORDER BY created_at DESC LIMIT $1",
                    int(limit),
                )
                return [
                    {
                        "id": r["id"],
                        "brain_version": int(r["brain_version"]),
                        "event_type": r["event_type"],
                        "symbol": r["symbol"],
                        "style": r["style"],
                        "summary_tr": r["summary_tr"],
                        "metrics": json.loads(r["metrics_json"]),
                        "created_at": str(r["created_at"]),
                    }
                    for r in rows
                ]
        conn = await self._sqlite_conn()
        try:
            cur = await conn.execute(
                "SELECT * FROM evolution_audit_log ORDER BY created_at DESC LIMIT ?",
                (int(limit),),
            )
            rows = await cur.fetchall()
            return [
                {
                    "id": r["id"],
                    "brain_version": int(r["brain_version"]),
                    "event_type": r["event_type"],
                    "symbol": r["symbol"],
                    "style": r["style"],
                    "summary_tr": r["summary_tr"],
                    "metrics": json.loads(r["metrics_json"]),
                    "created_at": str(r["created_at"]),
                }
                for r in rows
            ]
        finally:
            await conn.close()

    # ------------------------------------------------------------------ Backup & Restore
    async def export_backup(self) -> dict[str, Any]:
        return {
            "exported_at": _now_iso(),
            "schema": "quantum-brain-v1",
            "brain_state": await self.load_brain_state(),
            "pair_rule_profiles": await self.load_pair_profiles(),
            "trade_lessons": await self.load_lessons(limit=2500),
            "shadow_experiments": await self.load_shadow_experiments(limit=80),
            "evolution_audit_log": await self.load_audit_log(limit=120),
        }

    async def import_backup(self, payload: dict[str, Any]) -> dict[str, Any]:
        state = payload.get("brain_state") or {}
        if state:
            await self.save_brain_state(
                brain_version=int(state.get("brain_version", 1)),
                cumulative_profit_gain=float(state.get("cumulative_profit_gain", 0.0)),
                total_lessons=int(state.get("total_lessons", 0)),
                active_champion_id=str(state.get("active_champion_id", "champion-v1")),
                total_promotions=int(state.get("total_promotions", 0)),
                extra_payload=state,
            )
        profiles_count = 0
        for p in payload.get("pair_rule_profiles", []):
            await self.upsert_pair_profile(
                symbol=str(p["symbol"]),
                style=str(p["style"]),
                regime=str(p["regime"]),
                version=int(p.get("version", 1)),
                payload=p.get("profile") or p,
                is_champion=bool(p.get("is_champion", True)),
            )
            profiles_count += 1
        lessons = payload.get("trade_lessons", [])
        imported_lessons = await self.record_lessons_batch(lessons)
        for exp in payload.get("shadow_experiments", []):
            await self.upsert_shadow_experiment(exp)
        return {
            "ok": True,
            "restored_version": max(1, int(state.get("brain_version", 1))),
            "profiles_restored": profiles_count,
            "lessons_restored": imported_lessons,
        }
