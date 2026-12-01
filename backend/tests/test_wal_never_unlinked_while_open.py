"""Unlinking a database's -wal/-shm while another connection has it open splits the WAL in two: the open
connection keeps writing to the deleted file, new connections start a fresh one. Writes vanish and pages mix
(production saw "malformed database schema ... orphan index" on the brain DB right after boot)."""

from __future__ import annotations

from pathlib import Path
import sqlite3

from app.core.volume_guard import checkpoint_and_unlink_wal_sync


def test_maintenance_keeps_writes_of_an_open_connection_visible(tmp_path: Path) -> None:
    db = tmp_path / "brain.db"
    live = sqlite3.connect(str(db), isolation_level=None)
    live.execute("PRAGMA journal_mode=WAL;")
    live.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT)")
    live.execute("INSERT INTO t (v) VALUES ('before')")

    checkpoint_and_unlink_wal_sync(db)  # boot / periodic maintenance while `live` stays open

    live.execute("INSERT INTO t (v) VALUES ('after')")
    fresh = sqlite3.connect(str(db))
    try:
        rows = [r[0] for r in fresh.execute("SELECT v FROM t ORDER BY id")]
        assert rows == ["before", "after"]
        assert fresh.execute("PRAGMA quick_check").fetchone()[0] == "ok"
    finally:
        fresh.close()
        live.close()
