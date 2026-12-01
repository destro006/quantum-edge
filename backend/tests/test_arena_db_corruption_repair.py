"""
Regression: a damaged brain DB page under the Arena tables made `/api/arena/state` return HTTP 500
("database disk image is malformed") forever, because the generic rescue uses `VACUUM INTO`, which
aborts on corrupted pages. The Arena now salvages every readable row into its own fresh DB file.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sqlite3

import pytest

from app.brain.disk_guard import _sweep_non_essential_data_files
from app.core.sqlite_salvage import is_corruption_error, quick_check_readonly, salvage_tables_to_new_db
from app.notifications.mobile_push import MobilePushService
from app.simulation.live_arena_3mode import ARENA_DDL, ARENA_DEDICATED_DB_NAME, LiveThreeModeArenaEngine


def _page_size(db: Path) -> int:
    c = sqlite3.connect(str(db))
    try:
        return int(c.execute("PRAGMA page_size").fetchone()[0])
    finally:
        c.close()


def _root_page(db: Path, table: str) -> int:
    c = sqlite3.connect(str(db))
    try:
        return int(c.execute("SELECT rootpage FROM sqlite_master WHERE name=?", (table,)).fetchone()[0])
    finally:
        c.close()


def _smash_page(db: Path, page_no: int) -> None:
    ps = _page_size(db)
    with open(db, "r+b") as fh:
        fh.seek((page_no - 1) * ps)
        fh.write(b"\xa5" * ps)


def _first_child_of_interior(db: Path, page_no: int) -> int:
    ps = _page_size(db)
    with open(db, "rb") as fh:
        fh.seek((page_no - 1) * ps)
        page = fh.read(ps)
    hdr = 100 if page_no == 1 else 0
    assert page[hdr] == 0x05, "expected an interior table b-tree page"
    first_cell = int.from_bytes(page[hdr + 12 : hdr + 14], "big")
    return int.from_bytes(page[first_cell : first_cell + 4], "big")


def _seed_arena_db(db: Path, n_closed: int = 1500) -> None:
    c = sqlite3.connect(str(db))
    try:
        c.execute("PRAGMA journal_mode=DELETE")
        c.executescript(ARENA_DDL)
        c.execute(
            "INSERT INTO arena_open_positions (id, mode_id, symbol, opened_ts, payload_json) VALUES (?,?,?,?,?)",
            ("pos-1", "SNIPER", "BTC/USDT", 1.0, json.dumps({"id": "pos-1", "symbol": "BTC/USDT", "mode_id": "SNIPER"})),
        )
        for i in range(n_closed):
            c.execute(
                "INSERT INTO arena_closed_trades (id, mode_id, symbol, day_key_tr, closed_ts, payload_json) VALUES (?,?,?,?,?,?)",
                (f"t{i}", "ACTIVE", "ETH/USDT", "2026-11-30", float(i), json.dumps({"id": f"t{i}", "pad": "x" * 200})),
            )
        c.commit()
    finally:
        c.close()


def test_is_corruption_error_only_matches_damaged_files() -> None:
    assert is_corruption_error(sqlite3.DatabaseError("database disk image is malformed"))
    assert is_corruption_error(sqlite3.DatabaseError("file is not a database"))
    assert not is_corruption_error(sqlite3.OperationalError("database is locked"))
    assert not is_corruption_error(RuntimeError("database disk image is malformed"))


def test_salvage_skips_damaged_leaf_and_keeps_the_rest(tmp_path: Path) -> None:
    src = tmp_path / "brain.db"
    _seed_arena_db(src)
    leaf = _first_child_of_interior(src, _root_page(src, "arena_closed_trades"))
    _smash_page(src, leaf)
    with pytest.raises(sqlite3.DatabaseError):
        c = sqlite3.connect(str(src))
        try:
            c.execute("SELECT sum(length(payload_json)) FROM arena_closed_trades").fetchone()
        finally:
            c.close()

    dst = tmp_path / "arena.db"
    rep = salvage_tables_to_new_db(src, dst, ARENA_DDL, ["arena_open_positions", "arena_closed_trades"])
    assert rep["ok"] is True
    assert rep["tables"]["arena_open_positions"]["copied"] == 1
    closed = rep["tables"]["arena_closed_trades"]
    assert closed["damaged_ranges"] >= 1
    assert 1000 <= closed["copied"] < 1500  # only the rows of the smashed leaf are lost
    assert quick_check_readonly(dst)["ok"] is True
    assert quick_check_readonly(src)["ok"] is False  # source is never modified


def test_arena_state_recovers_from_malformed_open_positions(tmp_path: Path) -> None:
    db = tmp_path / "quantum_brain.db"
    _seed_arena_db(db, n_closed=50)
    _smash_page(db, _root_page(db, "arena_open_positions"))

    eng = LiveThreeModeArenaEngine(db_path=str(db), push_svc=MobilePushService(db_path=str(tmp_path / "push.db")))
    state = asyncio.run(eng.get_state())

    assert "modes" in state
    rep = state["db_repair"]
    assert "malformed" in rep["trigger_error"]
    assert rep["destination"] == str(tmp_path / ARENA_DEDICATED_DB_NAME)
    assert rep["tables"]["arena_closed_trades"]["copied"] == 50
    assert rep["tables"]["arena_open_positions"]["copied"] == 0  # its root page is gone
    assert "error" not in rep["tables"]["arena_open_positions"]
    assert eng._db_path() == tmp_path / ARENA_DEDICATED_DB_NAME
    assert quick_check_readonly(tmp_path / ARENA_DEDICATED_DB_NAME)["ok"] is True


def test_sweep_keeps_hot_rollback_journal(tmp_path: Path) -> None:
    (tmp_path / "quantum_brain.db").write_bytes(b"db")
    hot = tmp_path / "quantum_brain.db-journal"
    hot.write_bytes(b"\x01" * 512)
    empty = tmp_path / "qe_other.db-journal"
    (tmp_path / "qe_other.db").write_bytes(b"db")
    empty.write_bytes(b"")
    orphan = tmp_path / "gone.db-journal"
    orphan.write_bytes(b"\x01" * 64)

    _sweep_non_essential_data_files(tmp_path)

    assert hot.exists(), "a non-empty journal next to its DB may be hot and must never be deleted"
    assert not empty.exists()
    assert not orphan.exists()



class _EverySeekFails:
    """Mirrors the live failure: schema reads work, but every rowid seek into the table raises."""

    def __init__(self, real: sqlite3.Connection) -> None:
        self._real = real

    def execute(self, sql: str, params: tuple = ()):  # noqa: ANN201
        if sql.lstrip().upper().startswith("PRAGMA"):
            return self._real.execute(sql, params)
        self._real.execute("SELECT " + ", ".join("?" for _ in params), params)  # real int64 binding
        raise sqlite3.DatabaseError("database disk image is malformed")


def test_salvage_survives_table_with_unreadable_root(tmp_path: Path) -> None:
    """Every seek fails, so the skip-ahead must stop below SQLite's int64 rowid limit (live OverflowError)."""
    from app.core.sqlite_salvage import _copy_table_rows

    src_db = tmp_path / "brain.db"
    _seed_arena_db(src_db, n_closed=5)
    dst = sqlite3.connect(str(tmp_path / "out.db"))
    dst.executescript(ARENA_DDL)
    src = sqlite3.connect(str(src_db))
    try:
        res = _copy_table_rows(_EverySeekFails(src), dst, "arena_open_positions")  # type: ignore[arg-type]
    finally:
        src.close()
        dst.close()
    assert res["copied"] == 0
    assert res["damaged_ranges"] == 1
