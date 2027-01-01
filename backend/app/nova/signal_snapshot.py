"""
NOVA V12.2 cold-start snapshot cache for `/api/nova/signals`.

The last evaluated payload of each (symbol, timeframe, range) is persisted in SQLite on the data volume together with
the fingerprint of the slot that produced it (`slot_fp`). Right after a deploy the in-memory eval cache is empty and a
full evaluation can take tens of seconds; during that boot window the endpoint answers at once from the snapshot
(stale-while-revalidate) while the fresh evaluation runs in the background. A snapshot is served only when its slot
fingerprint equals the slot that is active NOW, so a registry change never shows the previous config's signals.

The payload goes out through the same endpoint, so the response-level AuthGuard redaction applies to it unchanged.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import zlib
from pathlib import Path
from typing import Any, Optional

SNAPSHOT_BOOT_WINDOW_SEC = 300.0  # serve snapshots while the process warms up (the governor sweep starts at 60 s)
SNAPSHOT_MAX_AGE_SEC = 24 * 3600.0
SNAPSHOT_SAVE_MIN_INTERVAL_SEC = 60.0

_DDL = """
CREATE TABLE IF NOT EXISTS nova_signal_snapshot (
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    range_key TEXT NOT NULL,
    slot_fp TEXT NOT NULL,
    saved_ts REAL NOT NULL,
    payload BLOB NOT NULL,
    PRIMARY KEY (symbol, timeframe, range_key)
)
"""
_LOCK = threading.Lock()
_LAST_SAVE: dict[tuple[str, str, str, str], float] = {}
BOOT_TS = time.time()


def snapshot_db_path() -> Path:
    from app.config import settings

    p = Path(settings.resolved_data_dir) / "qe_nova_snapshots.db"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


_INIT_PATHS: set[str] = set()


def _connect(db_path: Optional[Path] = None) -> sqlite3.Connection:
    p = Path(db_path or snapshot_db_path())
    conn = sqlite3.connect(str(p), timeout=5.0)
    key = str(p.resolve())
    if key not in _INIT_PATHS:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(_DDL)
        _INIT_PATHS.add(key)
    return conn


def _ro_connect(db_path: Optional[Path] = None) -> Optional[sqlite3.Connection]:
    p = Path(db_path or snapshot_db_path())
    if not p.exists():
        return None
    try:
        conn = sqlite3.connect(f"file:{p.as_posix()}?mode=ro", uri=True, timeout=1.5, isolation_level=None)
        conn.execute("PRAGMA busy_timeout=1500;")
        conn.execute("PRAGMA query_only=ON;")
        return conn
    except sqlite3.Error:
        return None


def in_boot_window(now_ts: Optional[float] = None) -> bool:
    return (float(now_ts if now_ts is not None else time.time()) - BOOT_TS) <= SNAPSHOT_BOOT_WINDOW_SEC


def save_snapshot_sync(
    symbol: str, timeframe: str, range_key: str, slot_fp: str, payload: dict[str, Any],
    *, db_path: Optional[Path] = None, now_ts: Optional[float] = None, force: bool = False,
) -> bool:
    """Persists the payload (at most once per SNAPSHOT_SAVE_MIN_INTERVAL_SEC per key). Returns True when written."""
    if not slot_fp or not isinstance(payload, dict):
        return False
    now = float(now_ts if now_ts is not None else time.time())
    key = (str(db_path or ""), symbol, timeframe, range_key)
    with _LOCK:
        if not force and now - _LAST_SAVE.get(key, 0.0) < SNAPSHOT_SAVE_MIN_INTERVAL_SEC:
            return False
        _LAST_SAVE[key] = now
    from fastapi.encoders import jsonable_encoder

    blob = zlib.compress(json.dumps(jsonable_encoder(payload), ensure_ascii=False, separators=(",", ":")).encode(), 6)
    conn = _connect(db_path)
    try:
        conn.execute(
            "INSERT OR REPLACE INTO nova_signal_snapshot (symbol, timeframe, range_key, slot_fp, saved_ts, payload)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (symbol, timeframe, range_key, slot_fp, now, sqlite3.Binary(blob)),
        )
        conn.commit()
    finally:
        conn.close()
    return True


def load_snapshot_sync(
    symbol: str, timeframe: str, range_key: str, slot_fp: str,
    *, db_path: Optional[Path] = None, now_ts: Optional[float] = None, max_age_sec: float = SNAPSHOT_MAX_AGE_SEC,
) -> Optional[dict[str, Any]]:
    """The persisted payload when it was produced by the slot active now (same `slot_fp`) and is fresh enough."""
    if not slot_fp:
        return None
    conn = _ro_connect(db_path)
    if conn is None:
        return None
    try:
        row = conn.execute(
            "SELECT slot_fp, saved_ts, payload FROM nova_signal_snapshot WHERE symbol=? AND timeframe=? AND range_key=?",
            (symbol, timeframe, range_key),
        ).fetchone()
    except sqlite3.Error:
        return None
    finally:
        conn.close()
    if not row or str(row[0]) != slot_fp:
        return None
    age = float(now_ts if now_ts is not None else time.time()) - float(row[1])
    if age > max_age_sec:
        return None
    try:
        payload = json.loads(zlib.decompress(bytes(row[2])).decode())
    except Exception:
        return None
    payload["served_from_snapshot"] = True
    payload["snapshot_age_sec"] = round(max(age, 0.0), 1)
    return payload
