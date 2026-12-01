"""
OS-Level Zero-Byte Disk Rescue (`rescue_data_volume_via_tmp`) & Journal Mode Guard.

Why this module exists:
When a 500 MB Railway volume (`/data`) hits `0 bytes` free, calling `sqlite3.connect('/data/quantum_brain.db')`
in `WAL` mode immediately fails with `OperationalError: unable to open database file / disk I/O error /
database or disk is full` BEFORE any SQL query can run, because SQLite cannot allocate the `32 KB` `-shm`
index file on `/data`!

Solution (`rescue_data_volume_via_tmp`):
1. NEVER calls `sqlite3.connect` on `/data` first!
2. Deletes non-essential files on `/data` via pure OS `unlink` (`qe_ohlcv_cache*`, `qe_candles*`,
   `quantum_vault*`, `*.tmp`, `*.bak*`, `*.journal`, `*-journal`, `*.log`, old backups).
3. Copies `/data/quantum_brain.db` (+ `-wal` and `-shm` if present) via `shutil.copy2` into
   `/tmp/rescue_brain/` (where gigabytes of container ephemeral space are free).
4. Inside `/tmp/rescue_brain/`:
   - Runs `PRAGMA wal_checkpoint(TRUNCATE);`
   - Drops heavy candle tables (`ohlcv_cache`, `candle_vault`, `vault_candles`, `derivatives_history`)
     and recreates empty compatibility schemas so zero legacy queries ever raise `no such table`.
   - Prunes oversized history rows (`ml_training_samples` <= 8,000, `signal_history_ledger` <= 4,000,
     `trade_lessons` <= 2,500, `pool_blind_trades` <= 2,000).
   - Executes `VACUUM INTO '/tmp/rescue_brain/clean.db'` and verifies `PRAGMA quick_check == 'ok'`.
5. Only AFTER `clean.db` passes `PRAGMA quick_check == 'ok'`:
   - Unlinks `/data/quantum_brain.db-wal`, `-shm`, `-journal`, and the bloated `/data/quantum_brain.db`
     FIRST (freeing hundreds of MB immediately!), then copies `clean.db` back to `/data/quantum_brain.db`.
   - Uses `PRAGMA journal_mode=TRUNCATE` (`temp_store=MEMORY`) whenever `/data` total capacity `<= 650 MB`
     so `-wal` and `-shm` can NEVER balloon or lock out a 500 MB volume again!
6. Ultimate Fail-Safe: If `/data` is read-only, unmounted, or still raises `OSError`/`OperationalError`,
   seamlessly redirects `settings.brain_db_path` & `settings.database_path` in memory to `/tmp/rescue_brain/`
   so the FastAPI backend NEVER returns `HTTP 500`.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile
import threading
import time
from typing import Any, Iterable
import uuid

from app.core.volume_guard import (
    BACKUP_MAX_FILE_BYTES,
    BACKUPS_KEEP,
    DATA_DIR_HARD_CAP_BYTES,
    IS_LARGE_VOLUME,
    MAX_ML_TRAINING_SAMPLES,
    MAX_SIGNAL_HISTORY_LEDGER,
    MAX_TRADE_LESSONS,
    VOLUME_TOTAL_BYTES,
    WAL_JOURNAL_SIZE_LIMIT_BYTES,
    candles_live_on_data_volume,
    row_cap,
)

logger = logging.getLogger("quantum_edge.disk_guard")

# Free-space floor below which the full `/tmp` rescue + compaction runs on boot (large volume only;
# small 500 MB volumes keep the legacy "rescue every boot" behaviour).
LARGE_VOLUME_RESCUE_FREE_FLOOR_BYTES: int = max(300 * 1024 * 1024, int(VOLUME_TOTAL_BYTES * 0.10))

SMALL_VOLUME_THRESHOLD_BYTES: int = 650 * 1024 * 1024  # <= 650 MB volumes use TRUNCATE journal (0 WAL bloat)
RESCUE_TRIGGER_DB_BYTES: int = 45 * 1024 * 1024        # Compact on boot if DB+WAL > 45 MB or has WAL/bloat

COMPATIBILITY_EMPTY_TABLES_DDL: str = """
CREATE TABLE IF NOT EXISTS ohlcv_cache (
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    bar_ts INTEGER NOT NULL,
    open REAL NOT NULL,
    high REAL NOT NULL,
    low REAL NOT NULL,
    close REAL NOT NULL,
    volume REAL NOT NULL DEFAULT 0.0,
    taker_buy_vol REAL,
    PRIMARY KEY (symbol, timeframe, bar_ts)
);

CREATE TABLE IF NOT EXISTS candle_vault (
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    ts INTEGER NOT NULL,
    open REAL NOT NULL,
    high REAL NOT NULL,
    low REAL NOT NULL,
    close REAL NOT NULL,
    volume REAL NOT NULL DEFAULT 0.0,
    taker_buy_vol REAL,
    PRIMARY KEY (symbol, timeframe, ts)
);

CREATE TABLE IF NOT EXISTS signal_history_ledger (
    id TEXT PRIMARY KEY,
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    mode TEXT NOT NULL,
    bar_ts INTEGER NOT NULL,
    direction TEXT NOT NULL,
    entry_price REAL NOT NULL,
    sl_price REAL NOT NULL,
    tp1_price REAL NOT NULL,
    tp2_price REAL NOT NULL,
    score REAL NOT NULL,
    combo_label_tr TEXT NOT NULL DEFAULT '',
    outcome TEXT NOT NULL DEFAULT 'OPEN',
    realized_r REAL NOT NULL DEFAULT 0.0,
    resolved_ts INTEGER,
    created_at TEXT NOT NULL DEFAULT '',
    UNIQUE(symbol, timeframe, mode, bar_ts)
);

CREATE TABLE IF NOT EXISTS ai_autopilot_configs (
    scope TEXT PRIMARY KEY,
    payload_json TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS one_click_reports (
    id INTEGER PRIMARY KEY,
    payload_json TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS hourly_trainer_state (
    id INTEGER PRIMARY KEY,
    enabled INTEGER NOT NULL DEFAULT 1,
    last_run_ts REAL NOT NULL DEFAULT 0.0,
    last_run_iso TEXT NOT NULL DEFAULT '',
    next_run_ts REAL NOT NULL DEFAULT 0.0,
    rotation_cursor INTEGER NOT NULL DEFAULT 0,
    total_runs_all_time INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS hourly_blind_runs (
    run_id TEXT PRIMARY KEY,
    run_ts_utc REAL NOT NULL,
    run_iso_utc TEXT NOT NULL,
    hour_label_tr TEXT NOT NULL,
    day_key_tr TEXT NOT NULL,
    engine_version TEXT NOT NULL,
    generation INTEGER NOT NULL,
    new_lessons_learned INTEGER NOT NULL DEFAULT 0,
    rules_updated INTEGER NOT NULL DEFAULT 0,
    trades_count INTEGER NOT NULL DEFAULT 0,
    wins_count INTEGER NOT NULL DEFAULT 0,
    losses_count INTEGER NOT NULL DEFAULT 0,
    win_rate_pct REAL NOT NULL DEFAULT 0.0,
    rr_ratio REAL NOT NULL DEFAULT 0.0,
    profit_factor REAL NOT NULL DEFAULT 0.0,
    net_pnl_usd REAL NOT NULL DEFAULT 0.0,
    ending_equity_usd REAL NOT NULL DEFAULT 100.0,
    ev_r REAL NOT NULL DEFAULT 0.0,
    max_dd_pct REAL NOT NULL DEFAULT 0.0,
    passing_pairs_str TEXT NOT NULL DEFAULT '0/0',
    promoted_weights INTEGER NOT NULL DEFAULT 1,
    top_pairs_json TEXT NOT NULL DEFAULT '[]',
    muted_pairs_json TEXT NOT NULL DEFAULT '[]',
    ai_note_tr TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS daily_blind_reports (
    day_key_tr TEXT PRIMARY KEY,
    updated_at TEXT NOT NULL,
    engine_version TEXT NOT NULL,
    generation INTEGER NOT NULL,
    runs_completed INTEGER NOT NULL DEFAULT 0,
    first_run_pf REAL NOT NULL DEFAULT 0.0,
    first_run_pnl_usd REAL NOT NULL DEFAULT 0.0,
    latest_run_pf REAL NOT NULL DEFAULT 0.0,
    latest_run_pnl_usd REAL NOT NULL DEFAULT 0.0,
    latest_equity_usd REAL NOT NULL DEFAULT 100.0,
    best_run_pnl_usd REAL NOT NULL DEFAULT 0.0,
    avg_pf REAL NOT NULL DEFAULT 0.0,
    avg_ev_r REAL NOT NULL DEFAULT 0.0,
    total_new_lessons_today INTEGER NOT NULL DEFAULT 0,
    promoted_pairs_json TEXT NOT NULL DEFAULT '[]',
    muted_chop_pairs_json TEXT NOT NULL DEFAULT '[]',
    daily_copyable_report_text TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS arena_mode_portfolios (
    mode_id TEXT PRIMARY KEY,
    payload_json TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS arena_open_positions (
    id TEXT PRIMARY KEY,
    mode_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    opened_ts REAL NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS arena_closed_trades (
    id TEXT PRIMARY KEY,
    mode_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    day_key_tr TEXT NOT NULL,
    closed_ts REAL NOT NULL,
    net_pnl_usd REAL NOT NULL DEFAULT 0.0,
    fee_usd REAL NOT NULL DEFAULT 0.0,
    realized_r REAL NOT NULL DEFAULT 0.0,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS arena_daily_summaries (
    day_key_tr TEXT PRIMARY KEY,
    updated_at TEXT NOT NULL,
    engine_version TEXT NOT NULL,
    best_mode_id TEXT NOT NULL DEFAULT 'SNIPER',
    lessons_learned INTEGER NOT NULL DEFAULT 0,
    payload_json TEXT NOT NULL,
    report_text TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS arena_lesson_dedup (
    lesson_hash TEXT PRIMARY KEY,
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    signal_bar_ts INTEGER NOT NULL,
    created_at TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS arena_push_settings (
    id INTEGER PRIMARY KEY,
    payload_json TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT ''
);
"""

RESCUE_BRAIN_PRUNE_SQL: tuple[str, ...] = (
    "DROP TABLE IF EXISTS ohlcv_cache;",
    "DROP TABLE IF EXISTS candle_vault;",
    "DROP TABLE IF EXISTS vault_candles;",
    "DROP TABLE IF EXISTS vault_sync_meta;",
    "DROP TABLE IF EXISTS derivatives_history;",
    f"DELETE FROM ml_training_samples WHERE id NOT IN (SELECT id FROM ml_training_samples ORDER BY created_at DESC LIMIT {int(MAX_ML_TRAINING_SAMPLES * 0.8)});",
    f"DELETE FROM signal_history_ledger WHERE id NOT IN (SELECT id FROM signal_history_ledger ORDER BY bar_ts DESC LIMIT {int(MAX_SIGNAL_HISTORY_LEDGER * 0.8)});",
    (
        "DELETE FROM trade_lessons WHERE id NOT IN ("
        "SELECT id FROM trade_lessons "
        "ORDER BY CASE WHEN trade_source IN ('REAL_LIVE', 'PAPER_LIVE_FORWARD') THEN 0 ELSE 1 END, "
        f"created_at DESC LIMIT {MAX_TRADE_LESSONS * 5 // 6});"
    ),
    "DELETE FROM pool_blind_trades WHERE status != 'OPEN' AND id NOT IN (SELECT id FROM pool_blind_trades ORDER BY opened_at DESC LIMIT 2000);",
    "DELETE FROM evolution_audit_log WHERE id NOT IN (SELECT id FROM evolution_audit_log ORDER BY created_at DESC LIMIT 300);",
    "DELETE FROM personal_chart_signals WHERE id NOT IN (SELECT id FROM personal_chart_signals ORDER BY trigger_time DESC LIMIT 600);",
    "DELETE FROM personal_test_runs WHERE id NOT IN (SELECT id FROM personal_test_runs ORDER BY created_at DESC LIMIT 15);",
    "DELETE FROM shadow_experiments WHERE status != 'RUNNING' AND id NOT IN (SELECT id FROM shadow_experiments ORDER BY updated_at DESC LIMIT 80);",
    "DELETE FROM simulated_signal_trades WHERE status != 'OPEN' AND id NOT IN (SELECT id FROM simulated_signal_trades ORDER BY opened_at DESC LIMIT 300);",
    "DELETE FROM test_workspace_trades WHERE status != 'OPEN' AND id NOT IN (SELECT id FROM test_workspace_trades ORDER BY opened_at DESC LIMIT 300);",
    "DELETE FROM personal_trades WHERE status != 'OPEN' AND id NOT IN (SELECT id FROM personal_trades ORDER BY opened_at DESC LIMIT 300);",
    "DELETE FROM hourly_blind_runs WHERE run_id NOT IN (SELECT run_id FROM hourly_blind_runs ORDER BY run_ts_utc DESC LIMIT 168);",
    "DELETE FROM daily_blind_reports WHERE day_key_tr NOT IN (SELECT day_key_tr FROM daily_blind_reports ORDER BY day_key_tr DESC LIMIT 90);",
    "DELETE FROM hourly_lesson_dedup WHERE lesson_hash NOT IN (SELECT lesson_hash FROM hourly_lesson_dedup ORDER BY entry_ts DESC LIMIT 12000);",
    "DELETE FROM arena_closed_trades WHERE id NOT IN (SELECT id FROM arena_closed_trades ORDER BY closed_ts DESC LIMIT 2500);",
    "DELETE FROM arena_daily_summaries WHERE day_key_tr NOT IN (SELECT day_key_tr FROM arena_daily_summaries ORDER BY day_key_tr DESC LIMIT 90);",
    "DELETE FROM arena_lesson_dedup WHERE lesson_hash NOT IN (SELECT lesson_hash FROM arena_lesson_dedup ORDER BY signal_bar_ts DESC LIMIT 10000);",
)

RESCUE_EDGE_PRUNE_SQL: tuple[str, ...] = (
    "DELETE FROM signals WHERE id NOT IN (SELECT id FROM signals ORDER BY created_at DESC LIMIT 200);",
    "DELETE FROM whatsapp_deliveries WHERE id NOT IN (SELECT id FROM whatsapp_deliveries ORDER BY sent_at DESC LIMIT 120);",
    "DELETE FROM trades WHERE status != 'OPEN' AND id NOT IN (SELECT id FROM trades ORDER BY opened_at DESC LIMIT 250);",
)

_LAST_RESCUE_REPORT: dict[str, Any] = {}


def get_last_rescue_report() -> dict[str, Any]:
    return dict(_LAST_RESCUE_REPORT)


def _resolve_rescue_tmp_dir() -> Path:
    override = os.environ.get("QE_TMP_DIR", "").strip()
    if override:
        base = Path(override)
    elif os.name != "nt" and Path("/tmp").is_dir():
        base = Path("/tmp")
    else:
        base = Path(tempfile.gettempdir())
    d = base / "rescue_brain"
    d.mkdir(parents=True, exist_ok=True)
    return d


def preferred_sqlite_journal_mode(db_path: Path) -> str:
    """
    Returns `'TRUNCATE'` on small volumes (`<= 650 MB`, e.g. 500 MB Railway volume) or low free space
    (`< 150 MB`) so `-wal` and `32KB` `-shm` files are NEVER created on `/data`, and `'WAL'` otherwise.
    """
    forced = os.environ.get("QE_SQLITE_JOURNAL_MODE", "").strip().upper()
    if forced in ("DELETE", "TRUNCATE", "MEMORY", "WAL"):
        return forced
    try:
        parent = db_path.parent if db_path.parent.exists() else Path(".")
        usage = shutil.disk_usage(str(parent))
        if usage.total <= SMALL_VOLUME_THRESHOLD_BYTES or usage.free < 150 * 1024 * 1024:
            return "TRUNCATE"
    except Exception:
        pass
    return "WAL"


def apply_volume_safe_pragmas_sync(conn: sqlite3.Connection, db_path: Path, *, is_tmp: bool = False) -> str:
    mode = "WAL" if is_tmp else preferred_sqlite_journal_mode(db_path)
    conn.execute(f"PRAGMA journal_mode={mode};")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA temp_store=MEMORY;")
    conn.execute("PRAGMA busy_timeout=10000;")
    if mode == "WAL":
        conn.execute(f"PRAGMA wal_autocheckpoint={400 if is_tmp else (1000 if IS_LARGE_VOLUME else 200)};")
        conn.execute(f"PRAGMA journal_size_limit={16 * 1024 * 1024 if is_tmp else WAL_JOURNAL_SIZE_LIMIT_BYTES};")
    return mode


async def apply_volume_safe_pragmas_async(conn: Any, db_path: Path, *, is_tmp: bool = False) -> str:
    mode = "WAL" if is_tmp else preferred_sqlite_journal_mode(db_path)
    await conn.execute(f"PRAGMA journal_mode={mode};")
    await conn.execute("PRAGMA synchronous=NORMAL;")
    await conn.execute("PRAGMA temp_store=MEMORY;")
    await conn.execute("PRAGMA busy_timeout=10000;")
    if mode == "WAL":
        await conn.execute(f"PRAGMA wal_autocheckpoint={400 if is_tmp else (1000 if IS_LARGE_VOLUME else 200)};")
        await conn.execute(f"PRAGMA journal_size_limit={16 * 1024 * 1024 if is_tmp else WAL_JOURNAL_SIZE_LIMIT_BYTES};")
    return mode


def _family_bytes(db_path: Path) -> int:
    total = 0
    for sfx in ("", "-wal", "-shm", "-journal"):
        p = Path(f"{db_path}{sfx}") if sfx else db_path
        try:
            if p.exists():
                total += p.stat().st_size
        except OSError:
            pass
    return total


def _is_hot_rollback_journal(f: Path, size: int) -> bool:
    """
    A non-empty `X.db-journal` next to an existing `X.db` may be a HOT rollback journal (an interrupted
    or in-flight transaction). Deleting it makes SQLite unable to roll back the half-written pages, which
    corrupts the database ("database disk image is malformed"). Zero-length journals are harmless.
    """
    if size <= 0:
        return False
    name = f.name
    for sfx in ("-journal", ".journal"):
        if name.endswith(sfx):
            return (f.parent / name[: -len(sfx)]).exists()
    return False


def _sweep_non_essential_data_files(data_dir: Path) -> int:
    """Pure OS-level `unlink` sweep on `data_dir` (NEVER opens SQLite!). Returns reclaimed bytes."""
    if not data_dir.exists():
        return 0
    reclaimed = 0
    patterns = [
        "quantum_vault.db*",
        "qe_ohlcv_cache*",
        "*.tmp",
        "*.bak*",
        "*.journal",
        "*-journal",
        "*.log",
    ]
    if not candles_live_on_data_volume():
        patterns.append("qe_candles*")  # legacy bloat on small volumes; the persistent vault on large ones
    for pat in patterns:
        for f in data_dir.glob(pat):
            try:
                if f.is_file():
                    sz = f.stat().st_size
                    if _is_hot_rollback_journal(f, sz):
                        continue
                    f.unlink(missing_ok=True)
                    reclaimed += sz
            except OSError:
                pass

    # Delete orphaned `-wal` / `-shm` whose base `.db` does not exist
    for side in [*data_dir.glob("*.db-wal"), *data_dir.glob("*.db-shm")]:
        base = Path(str(side).rsplit("-", 1)[0])
        if not base.exists():
            try:
                sz = side.stat().st_size
                side.unlink(missing_ok=True)
                reclaimed += sz
            except OSError:
                pass

    # Prune backups directory when low on space or > 1 snapshot
    backups_dir = data_dir / "backups"
    if backups_dir.is_dir():
        bfiles = sorted(
            [p for p in backups_dir.iterdir() if p.is_file()],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        try:
            free_b = shutil.disk_usage(str(data_dir)).free
        except Exception:
            free_b = 999_999_999
        keep_n = 0 if free_b < 150 * 1024 * 1024 else BACKUPS_KEEP
        max_backup = BACKUP_MAX_FILE_BYTES if IS_LARGE_VOLUME else 3 * 1024 * 1024
        for idx, bf in enumerate(bfiles):
            try:
                sz = bf.stat().st_size
                if idx >= keep_n or sz > max_backup:
                    bf.unlink(missing_ok=True)
                    reclaimed += sz
            except OSError:
                pass
    return reclaimed


def _rescue_single_db_file_via_tmp(
    src_db: Path,
    rescue_dir: Path,
    clean_filename: str,
    prune_sql: Iterable[str],
    compat_ddl: str = "",
) -> dict[str, Any]:
    """
    Copies `src_db` (+ `-wal`/`-shm`) to `rescue_dir` in `/tmp` WITHOUT opening `src_db` in-place!
    Compacts into `clean_db`, verifies `PRAGMA quick_check == 'ok'`, unlinks bloated `src_db*` FIRST,
    and copies `clean_db` back to `src_db` (falling back to `clean_db` in `/tmp` if `/data` refuses writes).
    """
    uid = uuid.uuid4().hex[:8]
    stage_db = rescue_dir / f"stage_{uid}_{src_db.name}"
    clean_db = rescue_dir / clean_filename
    before_bytes = _family_bytes(src_db)

    if not src_db.exists() or src_db.stat().st_size == 0:
        # Clean any stray sidecars on `/data`
        for sfx in ("-wal", "-shm", "-journal"):
            try:
                Path(f"{src_db}{sfx}").unlink(missing_ok=True)
            except OSError:
                pass
        # Probe whether `src_db` parent is writable; if not, initialize `clean_db` in `/tmp`
        try:
            src_db.parent.mkdir(parents=True, exist_ok=True)
            probe = src_db.parent / f".qe_write_probe_{uid}"
            probe.write_bytes(b"ok")
            probe.unlink(missing_ok=True)
            return {
                "source": str(src_db),
                "active_path": str(src_db),
                "before_bytes": before_bytes,
                "after_bytes": _family_bytes(src_db),
                "used_tmp_fallback": False,
                "rescued": False,
            }
        except OSError as exc:
            logger.warning("[DiskGuard] %s is not writable (%s); redirecting %s to /tmp!", src_db.parent, exc, src_db.name)
            c_tmp = sqlite3.connect(str(clean_db), timeout=10.0)
            try:
                apply_volume_safe_pragmas_sync(c_tmp, clean_db, is_tmp=True)
                if compat_ddl:
                    c_tmp.executescript(compat_ddl)
                c_tmp.commit()
            finally:
                c_tmp.close()
            return {
                "source": str(src_db),
                "active_path": str(clean_db),
                "before_bytes": before_bytes,
                "after_bytes": _family_bytes(clean_db),
                "used_tmp_fallback": True,
                "rescued": True,
            }

    try:
        # 1. Pure OS-level byte copy to `/tmp/rescue_brain/` (ZERO SQLite calls on `/data`!)
        # `-journal` too: a hot rollback journal must travel with the DB so SQLite rolls the staged copy
        # back to a consistent state instead of compacting half-written pages.
        for sfx in ("", "-wal", "-shm", "-journal"):
            s_file = Path(f"{src_db}{sfx}") if sfx else src_db
            d_file = Path(f"{stage_db}{sfx}") if sfx else stage_db
            if s_file.exists():
                shutil.copy2(str(s_file), str(d_file))

        try:
            clean_db.unlink(missing_ok=True)
        except OSError:
            pass
        if clean_db.exists():
            # Previous `clean.db` is still open (e.g. it is the active `/tmp` fallback) -> never collide
            clean_db = rescue_dir / f"{clean_db.stem}_{uid}{clean_db.suffix}"

        # 2. Open staged copy exclusively inside `/tmp/rescue_brain/`
        s_conn = sqlite3.connect(str(stage_db), timeout=15.0, isolation_level=None)
        try:
            s_conn.execute("PRAGMA temp_store=MEMORY;")
            try:
                s_conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            except Exception:
                pass
            try:
                s_conn.execute("PRAGMA journal_mode=MEMORY;")
            except Exception:
                pass

            for q in prune_sql:
                try:
                    s_conn.execute(q)
                except Exception:
                    pass

            if compat_ddl:
                try:
                    s_conn.executescript(compat_ddl)
                except Exception:
                    pass

            safe_clean_sql = str(clean_db).replace("'", "''")
            s_conn.execute(f"VACUUM INTO '{safe_clean_sql}';")
        finally:
            s_conn.close()

        # 3. Verify `clean_db` integrity (`PRAGMA quick_check == 'ok'`) and stamp non-WAL header
        if not clean_db.exists() or clean_db.stat().st_size == 0:
            raise RuntimeError(f"clean_db was not produced for {src_db.name}")

        v_conn = sqlite3.connect(str(clean_db), timeout=10.0, isolation_level=None)
        try:
            v_conn.execute("PRAGMA temp_store=MEMORY;")
            v_conn.execute("PRAGMA journal_mode=DELETE;")
            chk_row = v_conn.execute("PRAGMA quick_check;").fetchone()
            quick_ok = bool(chk_row and str(chk_row[0]).strip().lower() == "ok")
        finally:
            v_conn.close()

        if not quick_ok:
            raise RuntimeError(f"PRAGMA quick_check failed on {clean_db}")

        # 4. ONLY AFTER `clean_db` is verified: unlink `/data` bloat FIRST, then copy `clean_db` back!
        try:
            for sfx in ("-wal", "-shm", "-journal", ""):
                target_f = Path(f"{src_db}{sfx}") if sfx else src_db
                target_f.unlink(missing_ok=True)
            shutil.copy2(str(clean_db), str(src_db))

            # Verify opening `src_db` on `/data` with volume-safe journal mode
            p_conn = sqlite3.connect(str(src_db), timeout=8.0, isolation_level=None)
            try:
                apply_volume_safe_pragmas_sync(p_conn, src_db, is_tmp=False)
            finally:
                p_conn.close()

            after_bytes = _family_bytes(src_db)
            return {
                "source": str(src_db),
                "active_path": str(src_db),
                "before_bytes": before_bytes,
                "after_bytes": after_bytes,
                "quick_check": "ok",
                "used_tmp_fallback": False,
                "rescued": True,
            }
        except (OSError, sqlite3.Error) as write_back_exc:
            logger.error(
                "[DiskGuard] Could not write/open compacted %s on /data (%s); serving seamlessly from %s!",
                src_db,
                write_back_exc,
                clean_db,
            )
            return {
                "source": str(src_db),
                "active_path": str(clean_db),
                "before_bytes": before_bytes,
                "after_bytes": _family_bytes(clean_db),
                "quick_check": "ok",
                "used_tmp_fallback": True,
                "rescued": True,
            }
    finally:
        for sfx in ("", "-wal", "-shm", "-journal"):
            try:
                (Path(f"{stage_db}{sfx}") if sfx else stage_db).unlink(missing_ok=True)
            except OSError:
                pass


def _large_volume_rescue_needed(data_dir: Path, brain_db: Path) -> bool:
    try:
        data_dir.mkdir(parents=True, exist_ok=True)
        probe = data_dir / f".qe_write_probe_{uuid.uuid4().hex[:8]}"
        probe.write_bytes(b"ok")
        probe.unlink(missing_ok=True)
    except OSError:
        return True
    try:
        if shutil.disk_usage(str(data_dir)).free < LARGE_VOLUME_RESCUE_FREE_FLOOR_BYTES:
            return True
    except Exception:
        return True
    return _family_bytes(brain_db) > DATA_DIR_HARD_CAP_BYTES


# A rescue copies, unlinks and replaces the DB file. Two at once on the same file (e.g. several modules
# reacting to the same error from worker threads) left every other connection with "disk I/O error".
# Rescues are serialized process-wide, and a repeat request for the same files within a few seconds
# reuses the rescue that just finished.
_RESCUE_LOCK = threading.Lock()
_RECENT_RESCUES: dict[tuple[str, str, str], tuple[float, dict[str, Any]]] = {}
RESCUE_REUSE_WINDOW_SEC = 10.0


def rescue_data_volume_via_tmp(
    data_dir: str | Path | None = None,
    *,
    brain_db_path: str | Path | None = None,
    edge_db_path: str | Path | None = None,
    apply_runtime_overrides: bool = True,
) -> dict[str, Any]:
    """
    Executes full OS-level `/tmp/rescue_brain/` compaction & recovery BEFORE FastAPI opens SQLite
    (or on-demand if any route encounters `sqlite3.OperationalError`). Serialized; see `_RESCUE_LOCK`.
    """
    from app.config import settings

    eff_data_dir = Path(data_dir) if data_dir is not None else settings.resolved_data_dir
    key = (
        str(eff_data_dir),
        str(Path(brain_db_path) if brain_db_path is not None else eff_data_dir / "quantum_brain.db"),
        str(Path(edge_db_path) if edge_db_path is not None else Path(settings.database_path)),
    )
    with _RESCUE_LOCK:
        recent = _RECENT_RESCUES.get(key)
        if recent is not None and time.monotonic() - recent[0] < RESCUE_REUSE_WINDOW_SEC:
            return dict(recent[1])
        report = _rescue_data_volume_via_tmp_locked(
            data_dir,
            brain_db_path=brain_db_path,
            edge_db_path=edge_db_path,
            apply_runtime_overrides=apply_runtime_overrides,
        )
        _RECENT_RESCUES[key] = (time.monotonic(), dict(report))
        return report


def _rescue_data_volume_via_tmp_locked(
    data_dir: str | Path | None = None,
    *,
    brain_db_path: str | Path | None = None,
    edge_db_path: str | Path | None = None,
    apply_runtime_overrides: bool = True,
) -> dict[str, Any]:
    global _LAST_RESCUE_REPORT
    from app.config import set_runtime_brain_db_override, settings

    eff_data_dir = Path(data_dir) if data_dir is not None else settings.resolved_data_dir
    eff_brain_db = Path(brain_db_path) if brain_db_path is not None else (eff_data_dir / "quantum_brain.db")
    eff_edge_db = Path(edge_db_path) if edge_db_path is not None else Path(settings.database_path)

    rescue_dir = _resolve_rescue_tmp_dir()
    swept_bytes = _sweep_non_essential_data_files(eff_data_dir)

    # Large volume: the full copy -> VACUUM -> copy-back rescue is only needed when space is actually low,
    # the brain DB outgrew its cap, or `/data` refuses writes. Otherwise boot stays fast as the DB grows.
    if IS_LARGE_VOLUME and not _large_volume_rescue_needed(eff_data_dir, eff_brain_db):
        report = {
            "ok": True,
            "data_dir": str(eff_data_dir),
            "rescue_dir": str(rescue_dir),
            "swept_non_essential_bytes": swept_bytes,
            "skipped": "HEALTHY_LARGE_VOLUME",
            "volume_total_mb": round(VOLUME_TOTAL_BYTES / (1024 * 1024), 1),
            "brain": {"source": str(eff_brain_db), "active_path": str(eff_brain_db), "rescued": False, "used_tmp_fallback": False},
            "edge": None,
            "journal_mode": preferred_sqlite_journal_mode(eff_brain_db),
        }
        _LAST_RESCUE_REPORT = report
        return report

    brain_res = _rescue_single_db_file_via_tmp(
        src_db=eff_brain_db,
        rescue_dir=rescue_dir,
        clean_filename="clean.db",
        prune_sql=RESCUE_BRAIN_PRUNE_SQL,
        compat_ddl=COMPATIBILITY_EMPTY_TABLES_DDL,
    )

    edge_res: dict[str, Any] | None = None
    if eff_edge_db.resolve() != eff_brain_db.resolve():
        edge_res = _rescue_single_db_file_via_tmp(
            src_db=eff_edge_db,
            rescue_dir=rescue_dir,
            clean_filename="clean_edge.db",
            prune_sql=RESCUE_EDGE_PRUNE_SQL,
            compat_ddl="",
        )

    if apply_runtime_overrides:
        if brain_res.get("used_tmp_fallback"):
            set_runtime_brain_db_override(str(brain_res["active_path"]))
        if edge_res and edge_res.get("used_tmp_fallback"):
            settings.database_path = str(edge_res["active_path"])

    report = {
        "ok": True,
        "data_dir": str(eff_data_dir),
        "rescue_dir": str(rescue_dir),
        "swept_non_essential_bytes": swept_bytes,
        "brain": brain_res,
        "edge": edge_res,
        "journal_mode": preferred_sqlite_journal_mode(Path(brain_res["active_path"])),
    }
    _LAST_RESCUE_REPORT = report
    return report
