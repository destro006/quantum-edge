"""
Persistent runtime configuration & instant O(1) master ON/OFF state for APEX (`APEX_TRUTH_V1_2`).

Stored in dedicated SQLite database `qe_apex_signals.db` inside `settings.resolved_data_dir`
with lean WAL pragmas and `/tmp` fallback only on genuine disk-full / read-only volume errors.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import sqlite3
import threading
from typing import Any, Literal, Optional

from app.config import settings
from app.core.volume_guard import (
    apply_lean_wal_pragmas_sync,
    is_sqlite_disk_full_error,
    resolve_tmp_fallback_db_path,
)

logger = logging.getLogger("quantum_edge.apex.config")

StrictnessMode = Literal["INSTITUTIONAL", "BALANCED"]
VALID_STRICTNESS_MODES: tuple[str, ...] = ("INSTITUTIONAL", "BALANCED")

APEX_DB_FILENAME = "qe_apex_signals.db"
APEX_TMP_FALLBACK_FILENAME = "qe_apex_signals_fallback.db"

CONFIG_DDL = """
CREATE TABLE IF NOT EXISTS apex_runtime_config (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    payload_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""

_STATE_LOCK = threading.RLock()
_CONFIG_CACHE: Optional[dict[str, Any]] = None
_CONFIG_CACHE_DB_KEY: str = ""
_TMP_FALLBACK_ACTIVE: bool = False


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return default


def default_apex_config() -> dict[str, Any]:
    """Build default runtime settings with clean environment variable fallbacks."""
    raw_mode = os.environ.get("APEX_STRICTNESS_MODE", "INSTITUTIONAL").strip().upper()
    mode: StrictnessMode = "BALANCED" if raw_mode == "BALANCED" else "INSTITUTIONAL"
    return {
        "enabled": _env_bool("APEX_ENGINE_ENABLED", True),
        "chart_overlay_default": _env_bool("APEX_CHART_OVERLAY_DEFAULT", True),
        "test_trader_enabled": _env_bool("APEX_TEST_TRADER_ENABLED", False),
        "alerts_enabled": _env_bool("APEX_ALERTS_ENABLED", False),
        "strictness_mode": mode,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }


def normalize_apex_config(raw: Optional[dict[str, Any]], base: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Normalize and validate an APEX configuration payload."""
    seed = dict(base) if isinstance(base, dict) else default_apex_config()
    if isinstance(raw, dict):
        if "enabled" in raw and raw["enabled"] is not None:
            seed["enabled"] = bool(raw["enabled"])
        if "chart_overlay_default" in raw and raw["chart_overlay_default"] is not None:
            seed["chart_overlay_default"] = bool(raw["chart_overlay_default"])
        if "test_trader_enabled" in raw and raw["test_trader_enabled"] is not None:
            seed["test_trader_enabled"] = bool(raw["test_trader_enabled"])
        if "alerts_enabled" in raw and raw["alerts_enabled"] is not None:
            seed["alerts_enabled"] = bool(raw["alerts_enabled"])
        if "strictness_mode" in raw and raw["strictness_mode"] is not None:
            cand = str(raw["strictness_mode"]).strip().upper()
            if cand in VALID_STRICTNESS_MODES:
                seed["strictness_mode"] = cand
        if "updated_at" in raw and isinstance(raw["updated_at"], str) and raw["updated_at"]:
            seed["updated_at"] = raw["updated_at"]
    if seed.get("strictness_mode") not in VALID_STRICTNESS_MODES:
        seed["strictness_mode"] = "INSTITUTIONAL"
    if not seed.get("updated_at"):
        seed["updated_at"] = datetime.now(timezone.utc).isoformat()
    return seed


def resolve_apex_db_path() -> Path:
    """Authoritative SQLite path for APEX (`qe_apex_signals.db` in `settings.resolved_data_dir`)."""
    if _TMP_FALLBACK_ACTIVE:
        return resolve_tmp_fallback_db_path(APEX_TMP_FALLBACK_FILENAME)
    explicit = os.environ.get("APEX_DB_PATH", "").strip()
    if explicit:
        p = Path(explicit)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p
    d = Path(settings.resolved_data_dir)
    d.mkdir(parents=True, exist_ok=True)
    return d / APEX_DB_FILENAME


def open_apex_connection_sync(db_path: Optional[Path] = None) -> tuple[sqlite3.Connection, Path, bool]:
    """
    Open a volume-safe SQLite connection to `qe_apex_signals.db`.
    Falls back to `/tmp` strictly on genuine disk-full / I/O / readonly errors.
    """
    global _TMP_FALLBACK_ACTIVE
    target = db_path or resolve_apex_db_path()
    is_tmp = _TMP_FALLBACK_ACTIVE and db_path is None
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(target), timeout=12.0)
        conn.row_factory = sqlite3.Row
        apply_lean_wal_pragmas_sync(conn, is_tmp=is_tmp, db_path=target)
        return conn, target, is_tmp
    except BaseException as exc:
        if db_path is not None or not is_sqlite_disk_full_error(exc):
            raise
        logger.warning("[APEX] Primary DB open hit disk limit on %s (%s); switching to /tmp fallback", target, exc)
        _TMP_FALLBACK_ACTIVE = True
        fb = resolve_tmp_fallback_db_path(APEX_TMP_FALLBACK_FILENAME)
        fb.parent.mkdir(parents=True, exist_ok=True)
        conn_fb = sqlite3.connect(str(fb), timeout=12.0)
        conn_fb.row_factory = sqlite3.Row
        apply_lean_wal_pragmas_sync(conn_fb, is_tmp=True, db_path=fb)
        return conn_fb, fb, True


def reset_apex_config_cache_for_tests() -> None:
    """Clear in-memory config cache when test fixtures swap `DATA_DIR` / `APEX_DB_PATH`."""
    global _CONFIG_CACHE, _CONFIG_CACHE_DB_KEY, _TMP_FALLBACK_ACTIVE
    with _STATE_LOCK:
        _CONFIG_CACHE = None
        _CONFIG_CACHE_DB_KEY = ""
        _TMP_FALLBACK_ACTIVE = False


def load_apex_config_sync(db_path: Optional[Path] = None) -> dict[str, Any]:
    """Load persistent APEX config from SQLite, seeding defaults if empty."""
    global _CONFIG_CACHE, _CONFIG_CACHE_DB_KEY
    target_key = str((db_path or resolve_apex_db_path()).resolve())
    with _STATE_LOCK:
        if _CONFIG_CACHE is not None and _CONFIG_CACHE_DB_KEY == target_key:
            return dict(_CONFIG_CACHE)

    conn, actual_path, _ = open_apex_connection_sync(db_path)
    try:
        conn.executescript(CONFIG_DDL)
        row = conn.execute("SELECT payload_json, updated_at FROM apex_runtime_config WHERE id = 1").fetchone()
        if row is not None and row["payload_json"]:
            try:
                parsed = json.loads(str(row["payload_json"]))
            except Exception:
                parsed = {}
            cfg = normalize_apex_config(parsed)
            cfg["updated_at"] = str(row["updated_at"] or cfg["updated_at"])
        else:
            cfg = default_apex_config()
            now_iso = cfg["updated_at"]
            conn.execute(
                """
                INSERT INTO apex_runtime_config (id, payload_json, updated_at)
                VALUES (1, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
                """,
                (json.dumps(cfg, ensure_ascii=False), now_iso),
            )
            conn.commit()
    finally:
        conn.close()

    with _STATE_LOCK:
        _CONFIG_CACHE = dict(cfg)
        _CONFIG_CACHE_DB_KEY = str(actual_path.resolve())
    return dict(cfg)


def update_apex_config_sync(patch: dict[str, Any], db_path: Optional[Path] = None) -> dict[str, Any]:
    """Atomically update and persist APEX runtime config without server restart."""
    global _CONFIG_CACHE, _CONFIG_CACHE_DB_KEY
    current = load_apex_config_sync(db_path=db_path)
    now_iso = datetime.now(timezone.utc).isoformat()
    updated = normalize_apex_config({**patch, "updated_at": now_iso}, base=current)

    conn, actual_path, _ = open_apex_connection_sync(db_path)
    try:
        conn.executescript(CONFIG_DDL)
        conn.execute(
            """
            INSERT INTO apex_runtime_config (id, payload_json, updated_at)
            VALUES (1, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                payload_json = excluded.payload_json,
                updated_at = excluded.updated_at
            """,
            (json.dumps(updated, ensure_ascii=False), now_iso),
        )
        conn.commit()
    finally:
        conn.close()

    with _STATE_LOCK:
        _CONFIG_CACHE = dict(updated)
        _CONFIG_CACHE_DB_KEY = str(actual_path.resolve())
    return dict(updated)


def is_apex_enabled_fast() -> bool:
    """
    O(1) non-blocking check used by background loops.
    Returns cached boolean immediately if hydrated; otherwise checks env fallback without blocking I/O.
    """
    with _STATE_LOCK:
        if _CONFIG_CACHE is not None:
            return bool(_CONFIG_CACHE.get("enabled", True))
    return _env_bool("APEX_ENGINE_ENABLED", True)


async def get_apex_config(db_path: Optional[Path] = None) -> dict[str, Any]:
    """Async wrapper running SQLite config read off the event loop."""
    return await asyncio.to_thread(load_apex_config_sync, db_path)


async def update_apex_config(patch: dict[str, Any], db_path: Optional[Path] = None) -> dict[str, Any]:
    """Async wrapper running SQLite config write off the event loop."""
    return await asyncio.to_thread(update_apex_config_sync, patch, db_path)
