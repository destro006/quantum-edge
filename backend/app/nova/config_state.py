"""Persistent runtime configuration state for the isolated NOVA V2 multi-timeframe signal system."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import os
from pathlib import Path
import sqlite3
import threading
from typing import Any, Optional

# Process-wide WAL initialization registry: `PRAGMA journal_mode=WAL` acquires an exclusive lock in SQLite,
# so it MUST execute at most ONCE per DB file path per process across all NOVA stores.
_INITIALIZED_WAL_PATHS: set[str] = set()
_WAL_INIT_LOCK = threading.Lock()


def _norm_db_key(db_path: Path) -> str:
    try:
        return str(Path(db_path).resolve())
    except Exception:
        return str(db_path)


def ensure_wal_once_sync(conn: sqlite3.Connection, db_path: Path) -> None:
    key = _norm_db_key(db_path)
    if key in _INITIALIZED_WAL_PATHS:
        return
    with _WAL_INIT_LOCK:
        if key in _INITIALIZED_WAL_PATHS:
            return
        conn.execute("PRAGMA journal_mode=WAL;")
        _INITIALIZED_WAL_PATHS.add(key)


def open_ro_conn_sync(db_path: Optional[Path] = None, *, timeout: float = 2.0) -> Optional[sqlite3.Connection]:
    """
    Opens a zero-lock read-only SQLite connection (`?mode=ro`, `isolation_level=None`, `query_only=ON`).
    Never acquires store mutexes and never runs `PRAGMA journal_mode=WAL`, so readers never stall behind active writers.
    Returns `None` if the database file does not exist yet.
    """
    target = Path(db_path) if db_path is not None else nova_db_path()
    if not target.exists():
        return None
    try:
        conn = sqlite3.connect(
            f"file:{target.as_posix()}?mode=ro",
            uri=True,
            timeout=float(timeout),
            isolation_level=None,
        )
    except sqlite3.OperationalError:
        if not target.exists():
            return None
        conn = sqlite3.connect(str(target), timeout=float(timeout), isolation_level=None)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA busy_timeout=1500;")
        conn.execute("PRAGMA query_only=ON;")
    except sqlite3.Error:
        pass
    return conn

DDL_CONFIG = """
CREATE TABLE IF NOT EXISTS nova_runtime_config (
    key TEXT PRIMARY KEY,
    val TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""

_DEFAULT_ENABLED = os.getenv("NOVA_ENGINE_ENABLED", "true").strip().lower() not in ("0", "false", "no", "off")

ALLOWED_NOVA_CONFIG_KEYS: tuple[str, ...] = (
    "enabled",
    "chart_overlay_default",
    "test_trader_enabled",
    "alerts_enabled",
    "consensus_only",
    "aplus_only",
    "htf_filter_enabled",
    "orderflow_filter_enabled",
    "session_news_shield_enabled",
    "dynamic_exit_enabled",
    "adaptive_weights_enabled",
)


def nova_db_path() -> Path:
    from app.config import settings

    p = Path(settings.resolved_data_dir) / "qe_nova_signals.db"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


_CONFIG_SCHEMA_READY: set[str] = set()
_CONFIG_MEM_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_CONFIG_TTL_SEC = 30.0


def _connect_sync(db_path: Optional[Path] = None) -> sqlite3.Connection:
    from app.core.volume_guard import is_sqlite_disk_full_error, resolve_tmp_fallback_db_path

    target = db_path or nova_db_path()
    t_str = _norm_db_key(target)
    try:
        conn = sqlite3.connect(str(target), timeout=12.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=12000")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA temp_store=MEMORY")
        ensure_wal_once_sync(conn, target)
        if t_str not in _CONFIG_SCHEMA_READY or not target.exists():
            conn.executescript(DDL_CONFIG)
            _CONFIG_SCHEMA_READY.add(t_str)
        return conn
    except Exception as exc:
        if is_sqlite_disk_full_error(exc):
            tmp_p = resolve_tmp_fallback_db_path("qe_nova_signals_fallback.db")
            conn = sqlite3.connect(str(tmp_p), timeout=12.0)
            conn.row_factory = sqlite3.Row
            ensure_wal_once_sync(conn, tmp_p)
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
    import time as _time

    target = db_path or nova_db_path()
    key = _norm_db_key(target)
    now_m = _time.monotonic()
    hit = _CONFIG_MEM_CACHE.get(key)
    if hit is not None and (now_m - hit[0]) < _CONFIG_TTL_SEC:
        return dict(hit[1])

    rows: dict[str, tuple[str, str]] = {}
    ro = open_ro_conn_sync(target)
    if ro is not None:
        try:
            rows = {
                str(r["key"]): (str(r["val"]), str(r["updated_at"]))
                for r in ro.execute("SELECT key, val, updated_at FROM nova_runtime_config")
            }
        except sqlite3.Error:
            rows = {}
        finally:
            ro.close()

    def _b(k: str, d: bool) -> bool:
        return _parse_bool(rows[k][0], d) if k in rows else d

    updated = max((v[1] for v in rows.values()), default="")
    out = {
        "enabled": _b("enabled", _DEFAULT_ENABLED),
        "chart_overlay_default": _b("chart_overlay_default", True),
        "test_trader_enabled": _b("test_trader_enabled", False),
        "alerts_enabled": _b("alerts_enabled", False),
        "consensus_only": _b("consensus_only", False),
        "aplus_only": _b("aplus_only", False),
        "htf_filter_enabled": _b("htf_filter_enabled", True),
        "orderflow_filter_enabled": _b("orderflow_filter_enabled", True),
        "session_news_shield_enabled": _b("session_news_shield_enabled", True),
        "dynamic_exit_enabled": _b("dynamic_exit_enabled", True),
        "adaptive_weights_enabled": _b("adaptive_weights_enabled", True),
        "updated_at": updated or datetime.now(timezone.utc).isoformat(),
    }
    _CONFIG_MEM_CACHE[key] = (now_m, dict(out))
    return out


def update_nova_config_sync(patch: dict[str, Any], db_path: Optional[Path] = None) -> dict[str, Any]:
    key = str(db_path or nova_db_path())
    _CONFIG_MEM_CACHE.pop(key, None)
    now = datetime.now(timezone.utc).isoformat()
    conn = _connect_sync(db_path)
    try:
        for k in ALLOWED_NOVA_CONFIG_KEYS:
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
    _CONFIG_MEM_CACHE.pop(key, None)
    return get_nova_config_sync(db_path)


async def get_nova_config(db_path: Optional[Path] = None) -> dict[str, Any]:
    import time as _time

    key = str(db_path or nova_db_path())
    hit = _CONFIG_MEM_CACHE.get(key)
    if hit is not None and (_time.monotonic() - hit[0]) < _CONFIG_TTL_SEC:
        return dict(hit[1])
    return await asyncio.to_thread(get_nova_config_sync, db_path)


async def update_nova_config(patch: dict[str, Any], db_path: Optional[Path] = None) -> dict[str, Any]:
    return await asyncio.to_thread(update_nova_config_sync, patch, db_path)
