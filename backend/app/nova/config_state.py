"""Persistent runtime configuration state for the isolated NOVA multi-timeframe signal system."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import os
from pathlib import Path
import sqlite3
from typing import Any, Optional

DDL_CONFIG = """
CREATE TABLE IF NOT EXISTS nova_runtime_config (
    key TEXT PRIMARY KEY,
    val TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""

_DEFAULT_ENABLED = (os.getenv("NOVA_ENGINE_ENABLED", "true").strip().lower() not in ("0", "false", "no", "off"))


def nova_db_path() -> Path:
    from app.config import settings

    p = Path(settings.resolved_data_dir) / "qe_nova_signals.db"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _connect_sync(db_path: Optional[Path] = None) -> sqlite3.Connection:
    from app.core.volume_guard import is_sqlite_disk_full_error, resolve_tmp_fallback_db_path

    target = db_path or nova_db_path()
    try:
        conn = sqlite3.connect(str(target), timeout=12.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA temp_store=MEMORY")
        conn.executescript(DDL_CONFIG)
        return conn
    except Exception as exc:
        if is_sqlite_disk_full_error(exc):
            tmp_p = resolve_tmp_fallback_db_path("qe_nova_signals_fallback.db")
            conn = sqlite3.connect(str(tmp_p), timeout=12.0)
            conn.row_factory = sqlite3.Row
            conn.executescript(DDL_CONFIG)
            return conn
        raise


def _parse_bool(raw: Any, default: bool) -> bool:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def get_nova_config_sync(db_path: Optional[Path] = None) -> dict[str, Any]:
    conn = _connect_sync(db_path)
    try:
        rows = {str(r["key"]): (str(r["val"]), str(r["updated_at"])) for r in conn.execute("SELECT key, val, updated_at FROM nova_runtime_config")}
    finally:
        conn.close()

    def _b(k: str, d: bool) -> bool:
        return _parse_bool(rows[k][0], d) if k in rows else d

    updated = max((v[1] for v in rows.values()), default="")
    return {
        "enabled": _b("enabled", _DEFAULT_ENABLED),
        "chart_overlay_default": _b("chart_overlay_default", True),
        "test_trader_enabled": _b("test_trader_enabled", False),
        "alerts_enabled": _b("alerts_enabled", False),
        "consensus_only": _b("consensus_only", False),
        "updated_at": updated or datetime.now(timezone.utc).isoformat(),
    }


def update_nova_config_sync(patch: dict[str, Any], db_path: Optional[Path] = None) -> dict[str, Any]:
    allowed = ("enabled", "chart_overlay_default", "test_trader_enabled", "alerts_enabled", "consensus_only")
    now = datetime.now(timezone.utc).isoformat()
    conn = _connect_sync(db_path)
    try:
        for k in allowed:
            if k in patch and patch[k] is not None:
                val_str = "true" if _parse_bool(patch[k], False) else "false"
                conn.execute(
                    "INSERT INTO nova_runtime_config (key, val, updated_at) VALUES (?, ?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET val=excluded.val, updated_at=excluded.updated_at",
                    (k, val_str, now),
                )
        conn.commit()
    finally:
        conn.close()
    return get_nova_config_sync(db_path)


async def get_nova_config(db_path: Optional[Path] = None) -> dict[str, Any]:
    return await asyncio.to_thread(get_nova_config_sync, db_path)


async def update_nova_config(patch: dict[str, Any], db_path: Optional[Path] = None) -> dict[str, Any]:
    return await asyncio.to_thread(update_nova_config_sync, patch, db_path)
