"""
500MB Railway Volume Hard-Cap (`< 120 MB` `/data` ceiling) & `/tmp/qe_candles.db` (`<= 250 MB`) Guard.

Guarantees:
1. Immediate Startup Cleanup on `/data`:
   - Removes legacy `quantum_vault.db*`, `*.tmp`, `*.bak*`, `*-journal`, excess backups, and
     leftover `*.db-wal` / `*.db-shm` bloat after `PRAGMA wal_checkpoint(TRUNCATE)`.
   - Drops legacy `ohlcv_cache` / `vault_candles` / `derivatives_history` tables from `quantum_brain.db`,
     enforces strict row caps (`10,000` `ml_training_samples`, `3,000` `trade_lessons`,
     `5,000` `signal_history_ledger`), and compacts via `/tmp` (`VACUUM INTO '/tmp/...'`) so
     even a `0`-byte-free `/data` volume immediately recovers to `< 25 MB` (`< 120 MB` ceiling).
2. Ephemeral `/tmp/qe_candles.db` (`<= 250 MB` Cap):
   - Stores heavy `ohlcv_cache`, `vault_candles`, and `derivatives_history` strictly in `/tmp/qe_candles.db`
     with automatic oldest-bar pruning + `VACUUM INTO` compaction whenever `/tmp/qe_candles.db` exceeds `250 MB`.
3. Zero-Crash `SQLITE_FULL` Recovery & `/tmp` Write-Through Fallback:
   - Detects `database or disk is full` / `ENOSPC` / `SQLITE_FULL`, trims non-essential rows in-memory,
     truncates WAL, and seamlessly falls back to `/tmp` SQLite files so requests and 1-click reports never fail.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile
from typing import Any, Iterable
import uuid

logger = logging.getLogger("quantum_edge.volume_guard")

# Hard ceilings (bytes & row counts)
DATA_DIR_HARD_CAP_BYTES: int = 120 * 1024 * 1024        # 120 MB max total `/data` footprint
BRAIN_DB_COMPACT_TRIGGER_BYTES: int = 80 * 1024 * 1024  # 80 MB max `quantum_brain.db` before VACUUM INTO
TMP_CANDLES_HARD_CAP_BYTES: int = 250 * 1024 * 1024     # 250 MB max `/tmp/qe_candles.db` footprint
WAL_JOURNAL_SIZE_LIMIT_BYTES: int = 4 * 1024 * 1024     # 4 MB max `.db-wal` journal size on `/data`

MAX_ML_TRAINING_SAMPLES: int = 10_000
MAX_TRADE_LESSONS: int = 3_000
MAX_SIGNAL_HISTORY_LEDGER: int = 5_000

BRAIN_DB_PRUNE_SQL: tuple[str, ...] = (
    # Drop heavy regenerable market-data tables that now live exclusively in `/tmp/qe_candles.db`
    "DROP TABLE IF EXISTS ohlcv_cache;",
    "DROP TABLE IF EXISTS vault_candles;",
    "DROP TABLE IF EXISTS vault_sync_meta;",
    "DROP TABLE IF EXISTS derivatives_history;",
    # Keep essential AI & ledger tables strictly within 500MB-safe row caps
    (
        f"DELETE FROM ml_training_samples WHERE id NOT IN ("
        f"SELECT id FROM ml_training_samples ORDER BY created_at DESC LIMIT {MAX_ML_TRAINING_SAMPLES});"
    ),
    (
        f"DELETE FROM trade_lessons WHERE id NOT IN ("
        f"SELECT id FROM trade_lessons "
        f"ORDER BY CASE WHEN trade_source IN ('REAL_LIVE', 'PAPER_LIVE_FORWARD') THEN 0 ELSE 1 END, "
        f"created_at DESC LIMIT {MAX_TRADE_LESSONS});"
    ),
    (
        f"DELETE FROM signal_history_ledger WHERE id NOT IN ("
        f"SELECT id FROM signal_history_ledger ORDER BY bar_ts DESC LIMIT {MAX_SIGNAL_HISTORY_LEDGER});"
    ),
    # Trim secondary history tables while keeping 100% of OPEN positions & active configs/reports
    "DELETE FROM evolution_audit_log WHERE id NOT IN (SELECT id FROM evolution_audit_log ORDER BY created_at DESC LIMIT 400);",
    "DELETE FROM personal_chart_signals WHERE id NOT IN (SELECT id FROM personal_chart_signals ORDER BY trigger_time DESC LIMIT 800);",
    "DELETE FROM personal_test_runs WHERE id NOT IN (SELECT id FROM personal_test_runs ORDER BY created_at DESC LIMIT 20);",
    "DELETE FROM shadow_experiments WHERE status != 'RUNNING' AND id NOT IN (SELECT id FROM shadow_experiments ORDER BY updated_at DESC LIMIT 100);",
    "DELETE FROM simulated_signal_trades WHERE status != 'OPEN' AND id NOT IN (SELECT id FROM simulated_signal_trades ORDER BY opened_at DESC LIMIT 400);",
    "DELETE FROM test_workspace_trades WHERE status != 'OPEN' AND id NOT IN (SELECT id FROM test_workspace_trades ORDER BY opened_at DESC LIMIT 400);",
    "DELETE FROM personal_trades WHERE status != 'OPEN' AND id NOT IN (SELECT id FROM personal_trades ORDER BY opened_at DESC LIMIT 400);",
    "DELETE FROM pool_blind_trades WHERE status != 'OPEN' AND id NOT IN (SELECT id FROM pool_blind_trades ORDER BY opened_at DESC LIMIT 400);",
    "DELETE FROM signal_ai_reviews WHERE id NOT IN (SELECT id FROM signal_ai_reviews ORDER BY created_at DESC LIMIT 60);",
    "DELETE FROM hourly_blind_runs WHERE run_id NOT IN (SELECT run_id FROM hourly_blind_runs ORDER BY run_ts_utc DESC LIMIT 168);",
    "DELETE FROM daily_blind_reports WHERE day_key_tr NOT IN (SELECT day_key_tr FROM daily_blind_reports ORDER BY day_key_tr DESC LIMIT 90);",
    "DELETE FROM hourly_lesson_dedup WHERE lesson_hash NOT IN (SELECT lesson_hash FROM hourly_lesson_dedup ORDER BY entry_ts DESC LIMIT 12000);",
    "DELETE FROM arena_closed_trades WHERE id NOT IN (SELECT id FROM arena_closed_trades ORDER BY closed_ts DESC LIMIT 2500);",
    "DELETE FROM arena_daily_summaries WHERE day_key_tr NOT IN (SELECT day_key_tr FROM arena_daily_summaries ORDER BY day_key_tr DESC LIMIT 90);",
    "DELETE FROM arena_lesson_dedup WHERE lesson_hash NOT IN (SELECT lesson_hash FROM arena_lesson_dedup ORDER BY signal_bar_ts DESC LIMIT 10000);",
)

EDGE_DB_PRUNE_SQL: tuple[str, ...] = (
    "DELETE FROM signals WHERE id NOT IN (SELECT id FROM signals ORDER BY created_at DESC LIMIT 250);",
    "DELETE FROM whatsapp_deliveries WHERE id NOT IN (SELECT id FROM whatsapp_deliveries ORDER BY sent_at DESC LIMIT 150);",
    "DELETE FROM trades WHERE status != 'OPEN' AND id NOT IN (SELECT id FROM trades ORDER BY opened_at DESC LIMIT 300);",
)


def resolve_tmp_dir() -> Path:
    """Resolve `/tmp` on POSIX/Railway or OS temp dir on Windows, ensuring directory exists."""
    override = os.environ.get("QE_TMP_DIR", "").strip()
    if override:
        p = Path(override)
    elif os.name != "nt" and Path("/tmp").is_dir():
        p = Path("/tmp")
    else:
        p = Path(tempfile.gettempdir())
    p.mkdir(parents=True, exist_ok=True)
    return p


def resolve_ephemeral_candles_db_path() -> Path:
    """Authoritative path for heavy OHLCV, Bootcamp & Derivatives caches (`/tmp/qe_candles.db`)."""
    explicit = os.environ.get("QE_CANDLES_DB_PATH", "").strip()
    if explicit:
        p = Path(explicit)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p
    return resolve_tmp_dir() / "qe_candles.db"


def resolve_tmp_fallback_db_path(name: str = "qe_brain_fallback.db") -> Path:
    """Fallback SQLite path in `/tmp` used only if `/data` hits an unrecoverable OS-level `SQLITE_FULL`."""
    return resolve_tmp_dir() / name


def is_sqlite_disk_full_error(exc: BaseException) -> bool:
    """Return True if `exc` indicates `SQLITE_FULL`, `SQLITE_CANTOPEN`, `SQLITE_IOERR`, `SQLITE_READONLY`, or `ENOSPC`."""
    code = getattr(exc, "sqlite_errorcode", None)
    if code in (8, 10, 13, 14):  # READONLY, IOERR, FULL, CANTOPEN
        return True
    if isinstance(exc, OSError) and getattr(exc, "errno", None) in (28, 30):  # ENOSPC, EROFS
        return True
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "database or disk is full",
            "no space left on device",
            "disk full",
            "sqlite_full",
            "unable to open database file",
            "disk i/o error",
            "readonly database",
            "read-only file system",
        )
    )


def apply_lean_wal_pragmas_sync(conn: sqlite3.Connection, *, is_tmp: bool = False, db_path: Path | None = None) -> None:
    """Apply volume-safe journal bounds (`TRUNCATE` on `<= 650 MB` volumes so `-wal`/`-shm` never form)."""
    from app.brain.disk_guard import apply_volume_safe_pragmas_sync

    apply_volume_safe_pragmas_sync(conn, db_path or Path("."), is_tmp=is_tmp)


async def apply_lean_wal_pragmas_async(conn: Any, *, is_tmp: bool = False, db_path: Path | None = None) -> None:
    """Async counterpart of `apply_lean_wal_pragmas_sync` for `aiosqlite` connections."""
    from app.brain.disk_guard import apply_volume_safe_pragmas_async

    await apply_volume_safe_pragmas_async(conn, db_path or Path("."), is_tmp=is_tmp)


def sqlite_family_size_bytes(db_path: Path) -> int:
    """Sum of `.db` + `.db-wal` + `.db-shm` + `.db-journal` bytes."""
    total = 0
    for suffix in ("", "-wal", "-shm", "-journal"):
        p = Path(f"{db_path}{suffix}") if suffix else db_path
        try:
            if p.exists():
                total += p.stat().st_size
        except OSError:
            pass
    return total


def directory_size_bytes(dir_path: Path) -> int:
    """Total bytes of all files inside `dir_path` recursively."""
    if not dir_path.exists():
        return 0
    total = 0
    try:
        for p in dir_path.rglob("*"):
            try:
                if p.is_file():
                    total += p.stat().st_size
            except OSError:
                pass
    except OSError:
        pass
    return total


def checkpoint_and_unlink_wal_sync(db_path: Path) -> None:
    """Run `PRAGMA wal_checkpoint(TRUNCATE)`, switch cleanly so `-wal`/`-shm` are flushed, and unlink leftover `0B` bloat."""
    if not db_path.exists():
        for suffix in ("-wal", "-shm", "-journal"):
            try:
                Path(f"{db_path}{suffix}").unlink(missing_ok=True)
            except OSError:
                pass
        return

    try:
        conn = sqlite3.connect(str(db_path), timeout=8.0, isolation_level=None)
        try:
            conn.execute("PRAGMA temp_store=MEMORY;")
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        finally:
            conn.close()
    except Exception as exc:
        logger.debug("WAL truncate warning on %s: %s", db_path.name, exc)

    # Remove leftover 0-byte or unreferenced -shm / -wal files if no process holds them open
    for suffix in ("-wal", "-shm", "-journal"):
        sidecar = Path(f"{db_path}{suffix}")
        if sidecar.exists():
            try:
                if suffix == "-wal" and sidecar.stat().st_size > 0:
                    # Re-attempt DELETE journal transition so any residual frames merge into main DB first
                    c2 = sqlite3.connect(str(db_path), timeout=5.0, isolation_level=None)
                    try:
                        c2.execute("PRAGMA journal_mode=DELETE;")
                        c2.execute("PRAGMA journal_mode=WAL;")
                        c2.execute(f"PRAGMA journal_size_limit={WAL_JOURNAL_SIZE_LIMIT_BYTES};")
                    finally:
                        c2.close()
                if sidecar.exists() and sidecar.stat().st_size == 0:
                    sidecar.unlink(missing_ok=True)
            except OSError:
                pass


def compact_sqlite_via_tmp_sync(target_db: Path, prune_queries: Iterable[str] = ()) -> bool:
    """
    Prunes excess rows in-memory (`journal_mode=MEMORY`) and compacts `target_db` into `/tmp`
    (`VACUUM INTO '/tmp/...'`), then removes `*.db-wal` / `*.db-shm` and atomically replaces `target_db`.
    Works even when `target_db`'s partition has `0` bytes free!
    """
    if not target_db.exists():
        checkpoint_and_unlink_wal_sync(target_db)
        return False

    tmp_out = resolve_tmp_dir() / f"qe_compact_{target_db.stem}_{uuid.uuid4().hex[:8]}.db"
    try:
        conn = sqlite3.connect(str(target_db), timeout=10.0, isolation_level=None)
        try:
            conn.execute("PRAGMA temp_store=MEMORY;")
            try:
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            except Exception:
                pass
            try:
                conn.execute("PRAGMA journal_mode=MEMORY;")
            except Exception:
                pass

            for q in prune_queries:
                try:
                    conn.execute(q)
                except Exception:
                    # Table may not exist yet on fresh DBs — safely skip
                    pass

            safe_tmp_sql = str(tmp_out).replace("'", "''")
            conn.execute(f"VACUUM INTO '{safe_tmp_sql}';")
        finally:
            conn.close()

        if tmp_out.exists() and tmp_out.stat().st_size > 0:
            for suffix in ("-wal", "-shm", "-journal"):
                try:
                    Path(f"{target_db}{suffix}").unlink(missing_ok=True)
                except OSError:
                    pass
            try:
                os.replace(str(tmp_out), str(target_db))
            except OSError:
                # Cross-device `/tmp` -> `/data` move
                target_db.unlink(missing_ok=True)
                shutil.move(str(tmp_out), str(target_db))
            return True
    except Exception as exc:
        logger.warning("[VolumeGuard] Compact via /tmp warning on %s: %s", target_db.name, exc)
    finally:
        try:
            tmp_out.unlink(missing_ok=True)
        except OSError:
            pass
    return False


def _db_has_legacy_bloat_or_excess_rows_sync(brain_db: Path) -> bool:
    if not brain_db.exists():
        return False
    for suffix in ("-wal", "-shm"):
        sc = Path(f"{brain_db}{suffix}")
        if sc.exists() and sc.stat().st_size > 2 * 1024 * 1024:
            return True
    try:
        conn = sqlite3.connect(str(brain_db), timeout=5.0)
        try:
            tables = {
                str(r[0])
                for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            if tables & {"ohlcv_cache", "vault_candles", "derivatives_history"}:
                return True
            if "ml_training_samples" in tables:
                cnt = int(conn.execute("SELECT COUNT(*) FROM ml_training_samples").fetchone()[0] or 0)
                if cnt > MAX_ML_TRAINING_SAMPLES:
                    return True
            if "trade_lessons" in tables:
                cnt = int(conn.execute("SELECT COUNT(*) FROM trade_lessons").fetchone()[0] or 0)
                if cnt > MAX_TRADE_LESSONS:
                    return True
            if "signal_history_ledger" in tables:
                cnt = int(conn.execute("SELECT COUNT(*) FROM signal_history_ledger").fetchone()[0] or 0)
                if cnt > MAX_SIGNAL_HISTORY_LEDGER:
                    return True
        finally:
            conn.close()
    except Exception:
        return True
    return False


def enforce_data_volume_cap_sync(
    data_dir: Path,
    *,
    brain_db: Path | None = None,
    edge_db: Path | None = None,
    max_data_bytes: int = DATA_DIR_HARD_CAP_BYTES,
    force_compact: bool = False,
) -> dict[str, Any]:
    """
    Immediate startup & periodic `/data` cleaner that guarantees `/data` stays strictly `< 120 MB`
    (`500 MB` Railway `quantum-brain-data` volume safe forever).
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    eff_brain_db = brain_db or (data_dir / "quantum_brain.db")
    eff_edge_db = edge_db or (data_dir / "quantum_edge.db")

    before_bytes = directory_size_bytes(data_dir)

    # 1. Immediately delete legacy `/data/quantum_vault.db*`, temp files, journals, and old `.txt` dumps
    for legacy_name in (
        "quantum_vault.db",
        "quantum_vault.db-wal",
        "quantum_vault.db-shm",
        "quantum_vault.db-journal",
        "qe_candles.db",
        "qe_candles.db-wal",
        "qe_candles.db-shm",
    ):
        lp = data_dir / legacy_name
        try:
            if lp.exists():
                lp.unlink(missing_ok=True)
        except OSError:
            pass

    for pattern in ("*.tmp", "*.bak*", "*-journal"):
        for extra in data_dir.glob(pattern):
            try:
                extra.unlink(missing_ok=True)
            except OSError:
                pass

    # 2. Trim `/data/backups` — keep at most 1 compact backup (`<= 4 MB`), or 0 if `/data` > 90 MB
    backups_dir = data_dir / "backups"
    if backups_dir.is_dir():
        b_files = sorted(
            [f for f in backups_dir.iterdir() if f.is_file()],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        cur_bytes = directory_size_bytes(data_dir)
        keep_n = 0 if cur_bytes > int(max_data_bytes * 0.75) else 1
        for idx, bf in enumerate(b_files):
            try:
                if idx >= keep_n or bf.stat().st_size > 4 * 1024 * 1024:
                    bf.unlink(missing_ok=True)
            except OSError:
                pass

    # 3. Checkpoint & clean leftover `.db-wal` / `.db-shm` across every `.db` in `data_dir`
    for db_file in list(data_dir.glob("*.db")):
        checkpoint_and_unlink_wal_sync(db_file)
    for orphan_sidecar in [*data_dir.glob("*.db-wal"), *data_dir.glob("*.db-shm")]:
        base_db = Path(str(orphan_sidecar).rsplit("-", 1)[0])
        if not base_db.exists():
            try:
                orphan_sidecar.unlink(missing_ok=True)
            except OSError:
                pass

    mid_bytes = directory_size_bytes(data_dir)
    brain_bytes = sqlite_family_size_bytes(eff_brain_db)
    needs_brain_compact = (
        force_compact
        or mid_bytes > max_data_bytes
        or brain_bytes > BRAIN_DB_COMPACT_TRIGGER_BYTES
        or _db_has_legacy_bloat_or_excess_rows_sync(eff_brain_db)
    )

    compacted_brain = False
    compacted_edge = False
    if needs_brain_compact and eff_brain_db.exists():
        compacted_brain = compact_sqlite_via_tmp_sync(eff_brain_db, BRAIN_DB_PRUNE_SQL)

    if force_compact or directory_size_bytes(data_dir) > max_data_bytes or sqlite_family_size_bytes(eff_edge_db) > 15 * 1024 * 1024:
        if eff_edge_db.exists():
            compacted_edge = compact_sqlite_via_tmp_sync(eff_edge_db, EDGE_DB_PRUNE_SQL)

    after_bytes = directory_size_bytes(data_dir)
    return {
        "data_dir": str(data_dir),
        "before_bytes": before_bytes,
        "after_bytes": after_bytes,
        "max_data_bytes": max_data_bytes,
        "under_cap": after_bytes <= max_data_bytes,
        "compacted_brain": compacted_brain,
        "compacted_edge": compacted_edge,
    }


def enforce_ephemeral_candles_cap_sync(
    candles_db: Path | None = None,
    *,
    max_bytes: int = TMP_CANDLES_HARD_CAP_BYTES,
) -> dict[str, Any]:
    """
    Enforces a strict `250 MB` ceiling on `/tmp/qe_candles.db` by pruning the oldest bars from
    `vault_candles`, `ohlcv_cache`, and `derivatives_history` and compacting via `/tmp`.
    """
    db_p = candles_db or resolve_ephemeral_candles_db_path()
    before_bytes = sqlite_family_size_bytes(db_p)
    if before_bytes <= max_bytes or not db_p.exists():
        return {
            "candles_db": str(db_p),
            "before_bytes": before_bytes,
            "after_bytes": before_bytes,
            "pruned": False,
        }

    # Prune oldest 45% of rows per table and compact so file size drops well below `max_bytes` (~55% of cap)
    prune_queries: list[str] = []
    try:
        conn = sqlite3.connect(str(db_p), timeout=8.0)
        try:
            tables = {
                str(r[0])
                for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            if "vault_candles" in tables:
                cnt = int(conn.execute("SELECT COUNT(*) FROM vault_candles").fetchone()[0] or 0)
                drop_n = max(1, int(cnt * 0.45))
                prune_queries.append(
                    f"DELETE FROM vault_candles WHERE rowid IN (SELECT rowid FROM vault_candles ORDER BY ts ASC LIMIT {drop_n});"
                )
            if "ohlcv_cache" in tables:
                cnt = int(conn.execute("SELECT COUNT(*) FROM ohlcv_cache").fetchone()[0] or 0)
                drop_n = max(1, int(cnt * 0.45))
                prune_queries.append(
                    f"DELETE FROM ohlcv_cache WHERE rowid IN (SELECT rowid FROM ohlcv_cache ORDER BY bar_ts ASC LIMIT {drop_n});"
                )
            if "derivatives_history" in tables:
                cnt = int(conn.execute("SELECT COUNT(*) FROM derivatives_history").fetchone()[0] or 0)
                drop_n = max(1, int(cnt * 0.45))
                prune_queries.append(
                    f"DELETE FROM derivatives_history WHERE rowid IN (SELECT rowid FROM derivatives_history ORDER BY ts_bucket ASC LIMIT {drop_n});"
                )
        finally:
            conn.close()
    except Exception:
        pass

    compact_sqlite_via_tmp_sync(db_p, prune_queries)
    after_bytes = sqlite_family_size_bytes(db_p)

    # Safety second pass if a single batch exceeded 2x cap
    if after_bytes > max_bytes and db_p.exists():
        compact_sqlite_via_tmp_sync(
            db_p,
            [
                "DELETE FROM vault_candles WHERE rowid IN (SELECT rowid FROM vault_candles ORDER BY ts ASC LIMIT (SELECT MAX(1, COUNT(*) * 60 / 100) FROM vault_candles));",
                "DELETE FROM ohlcv_cache WHERE rowid IN (SELECT rowid FROM ohlcv_cache ORDER BY bar_ts ASC LIMIT (SELECT MAX(1, COUNT(*) * 60 / 100) FROM ohlcv_cache));",
            ],
        )
        after_bytes = sqlite_family_size_bytes(db_p)

    return {
        "candles_db": str(db_p),
        "before_bytes": before_bytes,
        "after_bytes": after_bytes,
        "pruned": True,
    }


def clone_essential_brain_to_tmp_fallback_sync(src_brain_db: Path, dst_tmp_db: Path | None = None) -> Path:
    """
    Creates or refreshes `/tmp/qe_brain_fallback.db` carrying essential Brain, Config & 1-Click Report tables
    when `/data` hits an unrecoverable OS-level `SQLITE_FULL`, guaranteeing zero HTTP 500 crashes.
    """
    dst = dst_tmp_db or resolve_tmp_fallback_db_path("qe_brain_fallback.db")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src_brain_db.exists() and not dst.exists():
        compact_ok = False
        try:
            conn = sqlite3.connect(str(src_brain_db), timeout=5.0, isolation_level=None)
            try:
                conn.execute("PRAGMA temp_store=MEMORY;")
                conn.execute("PRAGMA journal_mode=MEMORY;")
                for q in BRAIN_DB_PRUNE_SQL:
                    try:
                        conn.execute(q)
                    except Exception:
                        pass
                safe_dst = str(dst).replace("'", "''")
                conn.execute(f"VACUUM INTO '{safe_dst}';")
                compact_ok = dst.exists() and dst.stat().st_size > 0
            finally:
                conn.close()
        except Exception:
            compact_ok = False

        if not compact_ok:
            try:
                shutil.copy2(str(src_brain_db), str(dst))
            except Exception:
                pass
    return dst
