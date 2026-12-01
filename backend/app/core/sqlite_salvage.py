"""
Row-level SQLite salvage for corrupted ("database disk image is malformed") databases.

`VACUUM INTO` / `.backup` abort on the first damaged page, so they cannot rescue a malformed file.
This module copies every READABLE row of the requested tables into a brand-new database file:

* the damaged source is only ever read (never written, never moved),
* each table is read in rowid pages; when a page read fails, the reader skips ahead with a doubling
  rowid step until it reaches readable rows again (rows on damaged pages are lost, everything else
  is kept),
* the new file is built under a temporary name, must pass `PRAGMA quick_check == 'ok'`, and is then
  moved into place atomically. An existing destination (plus its `-wal`/`-shm`/`-journal`) is moved
  aside first, so a stale WAL can never be replayed into the fresh file.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import sqlite3
import time
from typing import Any, Iterable
import uuid

logger = logging.getLogger("qe.sqlite_salvage")

_CORRUPTION_MARKERS: tuple[str, ...] = (
    "database disk image is malformed",
    "file is not a database",
    "database corruption",
    "malformed database schema",
)
_PAGE_ROWS = 500
_MAX_SKIP_PROBES = 64
_MAX_ROWID = 2**63 - 1


def is_corruption_error(exc: BaseException) -> bool:
    """True for SQLite errors that mean the file itself is damaged (not locked / busy / full)."""
    if not isinstance(exc, sqlite3.DatabaseError):
        return False
    msg = str(exc).lower()
    return any(m in msg for m in _CORRUPTION_MARKERS)


def _table_columns(conn: sqlite3.Connection, table: str) -> list[str]:
    try:
        return [str(r[1]) for r in conn.execute(f'PRAGMA table_info("{table}")').fetchall()]
    except sqlite3.DatabaseError:
        return []


def _copy_table_rows(src: sqlite3.Connection, dst: sqlite3.Connection, table: str) -> dict[str, Any]:
    dst_cols = _table_columns(dst, table)
    src_cols = _table_columns(src, table)
    cols = [c for c in dst_cols if c in src_cols]
    if not cols:
        return {"copied": 0, "damaged_ranges": 0, "note": "missing_in_source"}

    col_sql = ", ".join(f'"{c}"' for c in cols)
    ins_sql = f'INSERT OR REPLACE INTO "{table}" ({col_sql}) VALUES ({", ".join("?" for _ in cols)})'
    sel_sql = f'SELECT rowid, {col_sql} FROM "{table}" WHERE rowid > ? ORDER BY rowid LIMIT {_PAGE_ROWS}'

    copied = 0
    damaged_ranges = 0
    last = -(2**63)
    while True:
        try:
            rows = src.execute(sel_sql, (last,)).fetchall()
        except sqlite3.DatabaseError:
            damaged_ranges += 1
            if last == -(2**63):
                last = 0  # rowids are normally positive; start probing from 0
            recovered = False
            step = 1
            for _ in range(_MAX_SKIP_PROBES):
                probe = last + step
                if probe >= _MAX_ROWID:
                    break  # the table b-tree is unreachable past this point (e.g. damaged root page)
                try:
                    rows = src.execute(sel_sql, (probe,)).fetchall()
                    last = probe
                    recovered = True
                    break
                except sqlite3.DatabaseError:
                    step *= 2
            if not recovered:
                break
        if not rows:
            break
        for r in rows:
            try:
                dst.execute(ins_sql, tuple(r[1:]))
                copied += 1
            except sqlite3.Error:
                pass
        last = int(rows[-1][0])
    return {"copied": copied, "damaged_ranges": damaged_ranges}


def _move_aside_family(db: Path, suffix_tag: str) -> list[str]:
    moved: list[str] = []
    for sfx in ("", "-wal", "-shm", "-journal"):
        p = Path(f"{db}{sfx}") if sfx else db
        if p.exists():
            target = Path(f"{db}.{suffix_tag}{sfx}")
            try:
                os.replace(str(p), str(target))
                moved.append(str(target))
            except OSError:
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass
    return moved


def salvage_tables_to_new_db(
    src_db: str | Path,
    dst_db: str | Path,
    ddl: str,
    tables: Iterable[str],
) -> dict[str, Any]:
    """
    Builds `dst_db` from `ddl` and copies every readable row of `tables` from `src_db` into it.
    Returns a report; raises only if the fresh file itself fails `quick_check`.
    """
    src_p, dst_p = Path(src_db), Path(dst_db)
    tag = f"corrupt_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    building = dst_p.with_name(f"{dst_p.name}.building_{uuid.uuid4().hex[:8]}")
    dst_p.parent.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {"source": str(src_p), "destination": str(dst_p), "tables": {}, "ok": False}
    out = sqlite3.connect(str(building), timeout=15.0, isolation_level=None)
    try:
        out.execute("PRAGMA journal_mode=DELETE;")
        out.executescript(ddl)
        try:
            src = sqlite3.connect(str(src_p), timeout=15.0)
            src.execute("PRAGMA writable_schema=ON")  # read rows despite a damaged schema (read-only use)
        except sqlite3.Error as exc:
            src = None
            report["source_error"] = str(exc)
        if src is not None:
            try:
                out.execute("BEGIN")
                for t in tables:
                    try:
                        report["tables"][t] = _copy_table_rows(src, out, t)
                    except (sqlite3.Error, OverflowError, ValueError) as exc:
                        report["tables"][t] = {"copied": 0, "error": str(exc)}
                out.execute("COMMIT")
            finally:
                src.close()
        chk = out.execute("PRAGMA quick_check;").fetchone()
        if not chk or str(chk[0]).strip().lower() != "ok":
            raise RuntimeError(f"salvaged database failed quick_check: {chk}")
    except BaseException:
        out.close()
        for sfx in ("", "-journal"):
            try:
                Path(f"{building}{sfx}").unlink(missing_ok=True)
            except OSError:
                pass
        raise
    out.close()

    if dst_p.resolve() == src_p.resolve() or dst_p.exists():
        report["moved_aside"] = _move_aside_family(dst_p, tag)
    else:
        for sfx in ("-wal", "-shm", "-journal"):
            try:
                Path(f"{dst_p}{sfx}").unlink(missing_ok=True)
            except OSError:
                pass
    os.replace(str(building), str(dst_p))
    report["ok"] = True
    report["rows_copied"] = sum(int(v.get("copied", 0)) for v in report["tables"].values())
    report["damaged_ranges"] = sum(int(v.get("damaged_ranges", 0)) for v in report["tables"].values())
    logger.warning("[SQLiteSalvage] %s -> %s: %s", src_p, dst_p, report)
    return report


def _read_source_schema(src_db: Path) -> tuple[str, list[str]]:
    """CREATE statements (tables first, then indexes/triggers/views) and table names from the damaged file."""
    conn = sqlite3.connect(str(src_db), timeout=15.0)
    try:
        # A damaged schema (e.g. "orphan index") makes SQLite refuse to read sqlite_master at all;
        # writable_schema lets this read-only pass see the schema rows anyway (nothing is written here).
        conn.execute("PRAGMA writable_schema=ON")
        rows = conn.execute(
            "SELECT type, name, sql, tbl_name FROM sqlite_master WHERE sql IS NOT NULL AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
    finally:
        conn.close()
    table_names = {str(r[1]) for r in rows if str(r[0]) == "table"}
    # Skip indexes / triggers whose table is gone (the orphan that broke the schema)
    rows = [r for r in rows if str(r[0]) in ("table", "view") or str(r[3]) in table_names]
    order = {"table": 0, "index": 1, "view": 2, "trigger": 3}
    rows = sorted(rows, key=lambda r: order.get(str(r[0]), 9))
    ddl = ";\n".join(str(r[2]) for r in rows) + ";"
    tables = [str(r[1]) for r in rows if str(r[0]) == "table"]
    return ddl, tables


def _prune_old_corrupt_copies(db: Path, keep: int = 1) -> list[str]:
    copies = sorted(db.parent.glob(f"{db.name}.corrupt_*"), key=lambda p: p.stat().st_mtime, reverse=True)
    main_copies = [p for p in copies if not p.name.endswith(("-wal", "-shm", "-journal"))]
    removed: list[str] = []
    for old in main_copies[keep:]:
        for sfx in ("", "-wal", "-shm", "-journal"):
            p = Path(f"{old}{sfx}")
            try:
                if p.exists():
                    p.unlink()
                    removed.append(str(p))
            except OSError:
                pass
    return removed


def repair_database_if_corrupt(
    db: str | Path, fallback_ddl: str = "", fallback_tables: Iterable[str] = ()
) -> dict[str, Any]:
    """
    Boot-time repair: runs `PRAGMA quick_check`; when the file is damaged, rebuilds it in place from every
    readable row (schema taken from the damaged file itself, or `fallback_ddl` if its schema is unreadable).
    The damaged file is kept next to it as `<name>.corrupt_<ts>` (only the newest copy is kept).
    Must run BEFORE any connection to `db` is opened.
    """
    p = Path(db)
    chk = quick_check_readonly(p)
    if chk.get("ok") is not False:
        return {"repaired": False, "check": chk}
    try:
        ddl, tables = _read_source_schema(p)
    except sqlite3.Error as exc:
        if not fallback_ddl:
            return {"repaired": False, "check": chk, "error": f"schema unreadable: {exc}"}
        ddl, tables = fallback_ddl, list(fallback_tables)
    report = salvage_tables_to_new_db(p, p, ddl, tables)
    report["repaired"] = True
    report["check_before"] = chk
    report["check_after"] = quick_check_readonly(p)
    report["pruned_old_copies"] = _prune_old_corrupt_copies(p)
    return report


def quick_check_readonly(db: str | Path, max_errors: int = 5) -> dict[str, Any]:
    """Read-only `PRAGMA quick_check(N)`; never modifies the file."""
    p = Path(db)
    if not p.exists():
        return {"path": str(p), "ok": None, "detail": "missing"}
    t0 = time.monotonic()
    try:
        conn = sqlite3.connect(str(p), timeout=30.0)
        try:
            rows = conn.execute(f"PRAGMA quick_check({int(max_errors)});").fetchall()
        finally:
            conn.close()
        msgs = [str(r[0]) for r in rows]
        ok = msgs == ["ok"]
        return {"path": str(p), "ok": ok, "errors": [] if ok else msgs[:max_errors], "seconds": round(time.monotonic() - t0, 2)}
    except sqlite3.Error as exc:
        return {"path": str(p), "ok": False, "errors": [str(exc)], "seconds": round(time.monotonic() - t0, 2)}
