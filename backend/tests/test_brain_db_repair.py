"""Boot-time repair of a damaged brain DB keeps every readable row and yields a clean file."""

from __future__ import annotations

from pathlib import Path
import sqlite3

from app.core.sqlite_salvage import quick_check_readonly, repair_database_if_corrupt


def _build(db: Path, rows: int = 4000) -> None:
    conn = sqlite3.connect(str(db))
    conn.execute("PRAGMA page_size=4096")
    conn.execute("CREATE TABLE lessons (id TEXT PRIMARY KEY, symbol TEXT, pnl_r REAL, note TEXT)")
    conn.execute("CREATE INDEX idx_lessons_symbol ON lessons(symbol)")
    conn.execute("CREATE TABLE state (k TEXT PRIMARY KEY, v TEXT)")
    conn.executemany(
        "INSERT INTO lessons VALUES (?, ?, ?, ?)",
        [(f"l{i}", f"S{i % 7}", (i % 5) - 2.0, "x" * 120) for i in range(rows)],
    )
    conn.execute("INSERT INTO state VALUES ('brain_version', '12')")
    conn.commit()
    conn.close()


def _smash_page(db: Path, page_no: int, page_size: int = 4096) -> None:
    with open(db, "r+b") as f:
        f.seek((page_no - 1) * page_size)
        f.write(b"\xde\xad\xbe\xef" * (page_size // 4))


def test_healthy_db_is_left_untouched(tmp_path: Path):
    db = tmp_path / "quantum_brain.db"
    _build(db, rows=50)
    before = db.read_bytes()
    rep = repair_database_if_corrupt(db)
    assert rep["repaired"] is False
    assert db.read_bytes() == before


def test_corrupt_db_is_rebuilt_from_readable_rows(tmp_path: Path):
    db = tmp_path / "quantum_brain.db"
    _build(db)
    pages = db.stat().st_size // 4096
    _smash_page(db, pages // 2)
    _smash_page(db, pages // 2 + 1)
    assert quick_check_readonly(db)["ok"] is False

    rep = repair_database_if_corrupt(db)

    assert rep["repaired"] is True and rep["check_after"]["ok"] is True
    conn = sqlite3.connect(str(db))
    n = conn.execute("SELECT COUNT(*) FROM lessons").fetchone()[0]
    assert conn.execute("SELECT v FROM state WHERE k='brain_version'").fetchone()[0] == "12"
    assert conn.execute("SELECT name FROM sqlite_master WHERE name='idx_lessons_symbol'").fetchone()
    conn.close()
    assert 3000 <= n < 4000  # only rows on the smashed pages are lost
    # the damaged original is kept next to it for forensics
    assert list(tmp_path.glob("quantum_brain.db.corrupt_*"))
