"""Production: "malformed database schema (sqlite_autoindex_arena_closed_trades_1) - orphan index". SQLite then
refuses even to read sqlite_master, so the boot repair gave up with "schema unreadable" and the brain DB stayed
broken. The repair must rebuild such a file and keep every readable table."""

from __future__ import annotations

from pathlib import Path
import sqlite3

from app.core.sqlite_salvage import quick_check_readonly, repair_database_if_corrupt


def _make_orphan_index_db(p: Path) -> None:
    c = sqlite3.connect(str(p))
    c.execute("CREATE TABLE test_workspace_config (id INTEGER PRIMARY KEY, payload_json TEXT)")
    c.execute("INSERT INTO test_workspace_config VALUES (1, '{\"autonomous_engine\": \"SUPERTREND_4H\"}')")
    c.execute("CREATE TABLE arena_closed_trades (id TEXT PRIMARY KEY, pnl REAL)")
    c.execute("INSERT INTO arena_closed_trades VALUES ('a', 1.0)")
    c.execute("CREATE TABLE trade_lessons (id INTEGER PRIMARY KEY, txt TEXT)")
    c.executemany("INSERT INTO trade_lessons (txt) VALUES (?)", [(f"l{i}",) for i in range(50)])
    c.commit()
    # Same damage as production: the table's schema row is gone, its automatic index row is left behind
    c.execute("PRAGMA writable_schema=ON")
    c.execute("DELETE FROM sqlite_master WHERE type='table' AND name='arena_closed_trades'")
    c.commit()
    c.close()


def test_orphan_index_database_is_rebuilt_with_its_readable_tables(tmp_path: Path) -> None:
    db = tmp_path / "quantum_brain.db"
    _make_orphan_index_db(db)
    before = quick_check_readonly(db)
    assert before["ok"] is False and "orphan index" in " ".join(before["errors"]).lower() or "malformed" in " ".join(before["errors"]).lower()

    rep = repair_database_if_corrupt(db)

    assert rep.get("repaired") is True, rep
    assert quick_check_readonly(db)["ok"] is True
    c = sqlite3.connect(str(db))
    try:
        assert c.execute("SELECT payload_json FROM test_workspace_config WHERE id = 1").fetchone()[0].find("SUPERTREND_4H") > 0
        assert c.execute("SELECT COUNT(*) FROM trade_lessons").fetchone()[0] == 50
    finally:
        c.close()
