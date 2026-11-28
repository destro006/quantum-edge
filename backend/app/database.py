"""SQLite persistence and in-memory ring buffer storage."""

from __future__ import annotations

import json
import logging
from collections import deque
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile
from typing import Any, Optional
import uuid

import aiosqlite

from app.config import settings

logger = logging.getLogger("quantum_edge.database")


def _compact_sqlite_via_tmp(target_db: Path, prune_queries: list[str]) -> None:
    """Prune transient rows in-memory and compact via `/tmp` (`VACUUM INTO`) so 0-byte-free volumes recover."""
    if not target_db.exists():
        return
    tmp_out = Path(tempfile.gettempdir()) / f"qe_compact_{target_db.name}_{uuid.uuid4().hex[:8]}.db"
    try:
        conn_s = sqlite3.connect(str(target_db), timeout=10.0, isolation_level=None)
        try:
            conn_s.execute("PRAGMA temp_store=MEMORY;")
            conn_s.execute("PRAGMA journal_mode=MEMORY;")
            for q in prune_queries:
                try:
                    conn_s.execute(q)
                except Exception:
                    pass
            safe_tmp_sql = str(tmp_out).replace("'", "''")
            conn_s.execute(f"VACUUM INTO '{safe_tmp_sql}';")
        finally:
            conn_s.close()

        if tmp_out.exists() and tmp_out.stat().st_size > 0:
            for suffix in ("-wal", "-shm", "-journal", ""):
                p = Path(f"{target_db}{suffix}") if suffix else target_db
                try:
                    p.unlink(missing_ok=True)
                except Exception:
                    pass
            shutil.move(str(tmp_out), str(target_db))
    except Exception as exc:
        print(f"[VolumeGuard] Compact warning on {target_db.name}: {exc}", flush=True)
    finally:
        try:
            tmp_out.unlink(missing_ok=True)
        except Exception:
            pass


def _reclaim_volume_headroom_sync(db_path: Path, force_compact: bool = False) -> None:
    """Ensure SQLite volume has abundant free space before running schema migrations."""
    data_dir = db_path.parent
    data_dir.mkdir(parents=True, exist_ok=True)
    try:
        usage = shutil.disk_usage(str(data_dir))
        free_mb = usage.free / (1024 * 1024)
        total_mb = usage.total / (1024 * 1024)
    except Exception:
        free_mb, total_mb = 9999.0, 9999.0

    # 1. Prune excess backup snapshots (keep newest 1 compact snapshot) & temp/bak files
    backups_dir = data_dir / "backups"
    if backups_dir.is_dir():
        b_files = sorted(
            [f for f in backups_dir.iterdir() if f.is_file()],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        keep_cnt = 0 if free_mb < 80.0 else 1
        for old_b in b_files[keep_cnt:]:
            try:
                old_b.unlink(missing_ok=True)
            except Exception:
                pass

    for pattern in ("*.tmp", "*.bak*", "*-journal"):
        for extra in data_dir.glob(pattern):
            try:
                extra.unlink(missing_ok=True)
            except Exception:
                pass

    # 2. Reclaim replaceable OHLCV cache (`quantum_vault.db`) when volume headroom < 180MB
    vault_db = data_dir / "quantum_vault.db"
    vault_wal = data_dir / "quantum_vault.db-wal"
    vault_shm = data_dir / "quantum_vault.db-shm"
    vault_bytes = sum(p.stat().st_size for p in (vault_db, vault_wal, vault_shm) if p.exists())
    if vault_db.exists() and (force_compact or free_mb < 180.0 or vault_bytes > 60 * 1024 * 1024):
        for vp in (vault_wal, vault_shm, vault_db):
            try:
                vp.unlink(missing_ok=True)
            except Exception:
                pass
        print("[VolumeGuard] Removed replaceable quantum_vault.db OHLCV cache.", flush=True)

    try:
        free_mb = shutil.disk_usage(str(data_dir)).free / (1024 * 1024)
    except Exception:
        pass

    # 3. When volume free space is still < 180MB (or DB files + WAL > 120MB), compact DBs via /tmp!
    edge_bytes = sum(
        Path(f"{db_path}{s}").stat().st_size
        for s in ("", "-wal", "-shm")
        if Path(f"{db_path}{s}").exists()
    )
    brain_path = data_dir / "quantum_brain.db"
    brain_bytes = sum(
        Path(f"{brain_path}{s}").stat().st_size
        for s in ("", "-wal", "-shm")
        if Path(f"{brain_path}{s}").exists()
    )

    if force_compact or free_mb < 180.0 or (edge_bytes + brain_bytes) > 120 * 1024 * 1024:
        print(
            f"[VolumeGuard] Low volume headroom ({free_mb:.1f}MB / {total_mb:.1f}MB; "
            f"edge={edge_bytes / 1048576:.1f}MB, brain={brain_bytes / 1048576:.1f}MB) -> compacting via /tmp...",
            flush=True,
        )
        # List top files in data_dir for clear diagnostics
        try:
            items = sorted(
                [(p.name, p.stat().st_size / 1048576) for p in data_dir.rglob("*") if p.is_file()],
                key=lambda x: x[1],
                reverse=True,
            )[:10]
            print(f"[VolumeGuard] Largest files before compact: {items}", flush=True)
        except Exception:
            pass

        _compact_sqlite_via_tmp(
            brain_path,
            [
                "DELETE FROM evolution_audit_log WHERE id NOT IN (SELECT id FROM evolution_audit_log ORDER BY created_at DESC LIMIT 800)",
                "DELETE FROM personal_chart_signals WHERE id NOT IN (SELECT id FROM personal_chart_signals ORDER BY trigger_time DESC LIMIT 1500)",
                "DELETE FROM shadow_experiments WHERE status != 'RUNNING' AND id NOT IN (SELECT id FROM shadow_experiments ORDER BY updated_at DESC LIMIT 200)",
                "DELETE FROM simulated_signal_trades WHERE id NOT IN (SELECT id FROM simulated_signal_trades ORDER BY opened_at DESC LIMIT 400)",
                "DELETE FROM test_workspace_trades WHERE id NOT IN (SELECT id FROM test_workspace_trades ORDER BY opened_at DESC LIMIT 400)",
                "DELETE FROM trade_lessons WHERE trade_source = 'HISTORICAL_REPLAY' AND id NOT IN (SELECT id FROM trade_lessons ORDER BY created_at DESC LIMIT 12000)",
            ],
        )
        _compact_sqlite_via_tmp(
            db_path,
            [
                "DELETE FROM signals WHERE id NOT IN (SELECT id FROM signals ORDER BY created_at DESC LIMIT 250)",
                "DELETE FROM whatsapp_deliveries WHERE id NOT IN (SELECT id FROM whatsapp_deliveries ORDER BY sent_at DESC LIMIT 150)",
            ],
        )
        try:
            after_mb = shutil.disk_usage(str(data_dir)).free / (1024 * 1024)
            print(f"[VolumeGuard] Compaction complete! Free space now: {after_mb:.1f}MB / {total_mb:.1f}MB", flush=True)
        except Exception:
            pass


class RingBufferStore:
    """Zero-dependency high-frequency in-memory ring buffers (550 bars for 500+ Pine warmup) + O(1) last-bar DataFrame cache."""

    def __init__(self, max_candles: int = 550, max_ticks: int = 120) -> None:
        self.candles: dict[tuple[str, str], deque[dict[str, Any]]] = {}
        self.ticks: dict[str, deque[dict[str, Any]]] = {}
        self.max_candles = max_candles
        self.max_ticks = max_ticks
        self.closed_bar_version: dict[tuple[str, str], int] = {}
        # key -> (n_bars, first_ts, prev_closed_ts, prev_closed_px, last_ts, col_arrays_dict)
        self._col_cache: dict[tuple[str, str], tuple[int, int, int, float, int, dict[str, Any]]] = {}

    def _bump_closed_version(self, key: tuple[str, str]) -> None:
        self.closed_bar_version[key] = self.closed_bar_version.get(key, 0) + 1
        self._col_cache.pop(key, None)

    def set_candles(self, symbol: str, timeframe: str, bars: list[dict[str, Any]]) -> None:
        key = (symbol, timeframe)
        buf = deque(bars[-self.max_candles :], maxlen=self.max_candles)
        self.candles[key] = buf
        self._bump_closed_version(key)

    def get_candles(self, symbol: str, timeframe: str) -> list[dict[str, Any]]:
        buf = self.candles.get((symbol, timeframe))
        return list(buf) if buf else []

    def get_cached_df(self, symbol: str, timeframe: str) -> Any:
        """
        Return a `pd.DataFrame` for `(symbol, timeframe)` in `<0.02ms` on intra-bar ticks by reusing
        cached closed-bar NumPy columns and updating ONLY index `-1` (`open/high/low/close/volume`).
        Rebuilds full column arrays ONLY when a new bar opens or historical bars are replaced.
        """
        import numpy as np
        import pandas as pd

        key = (symbol, timeframe)
        buf = self.candles.get(key)
        if not buf:
            return pd.DataFrame(columns=["time", "open", "high", "low", "close", "volume"])

        n = len(buf)
        first_ts = int(buf[0]["time"])
        last_bar = buf[-1]
        last_ts = int(last_bar["time"])
        last_sig = (
            last_ts,
            float(last_bar["open"]),
            float(last_bar["high"]),
            float(last_bar["low"]),
            float(last_bar["close"]),
            float(last_bar.get("volume", 0.0)),
        )
        prev_ts = int(buf[-2]["time"]) if n >= 2 else 0
        prev_px = float(buf[-2]["close"]) if n >= 2 else 0.0

        cached = self._col_cache.get(key)
        if (
            cached is not None
            and cached[0] == n
            and cached[1] == first_ts
            and cached[2] == prev_ts
            and cached[3] == prev_px
        ):
            if cached[4] == last_sig:
                return cached[6]
            if cached[4][0] == last_ts:
                cols = cached[5]
                t_arr = cols["time"].copy()
                o_arr = cols["open"].copy()
                h_arr = cols["high"].copy()
                l_arr = cols["low"].copy()
                c_arr = cols["close"].copy()
                v_arr = cols["volume"].copy()
                t_arr[-1] = last_ts
                o_arr[-1] = last_sig[1]
                h_arr[-1] = last_sig[2]
                l_arr[-1] = last_sig[3]
                c_arr[-1] = last_sig[4]
                v_arr[-1] = last_sig[5]
                df_inc = pd.DataFrame(
                    {
                        "time": t_arr,
                        "open": o_arr,
                        "high": h_arr,
                        "low": l_arr,
                        "close": c_arr,
                        "volume": v_arr,
                    },
                    copy=False,
                )
                memo_inc: dict[str, Any] = {}
                s_close_inc = df_inc["close"]
                s_close_inc.__dict__["_qe_memo"] = memo_inc
                s_close_inc.__dict__["_qe_np"] = c_arr
                df_inc.__dict__["_qe_memo"] = memo_inc
                df_inc.__dict__["_qe_cols"] = (t_arr, o_arr, h_arr, l_arr, c_arr, v_arr)
                df_inc.__dict__["_qe_close_s"] = s_close_inc
                self._col_cache[key] = (n, first_ts, prev_ts, prev_px, last_sig, cols, df_inc)
                return df_inc

        t_arr = np.fromiter((int(b["time"]) for b in buf), dtype=np.int64, count=n)
        o_arr = np.fromiter((float(b["open"]) for b in buf), dtype=np.float64, count=n)
        h_arr = np.fromiter((float(b["high"]) for b in buf), dtype=np.float64, count=n)
        l_arr = np.fromiter((float(b["low"]) for b in buf), dtype=np.float64, count=n)
        c_arr = np.fromiter((float(b["close"]) for b in buf), dtype=np.float64, count=n)
        v_arr = np.fromiter((float(b.get("volume", 0.0)) for b in buf), dtype=np.float64, count=n)

        base_cols = {
            "time": t_arr,
            "open": o_arr,
            "high": h_arr,
            "low": l_arr,
            "close": c_arr,
            "volume": v_arr,
        }
        t_c = t_arr.copy()
        o_c = o_arr.copy()
        h_c = h_arr.copy()
        l_c = l_arr.copy()
        c_c = c_arr.copy()
        v_c = v_arr.copy()
        df_full = pd.DataFrame(
            {
                "time": t_c,
                "open": o_c,
                "high": h_c,
                "low": l_c,
                "close": c_c,
                "volume": v_c,
            },
            copy=False,
        )
        memo_full: dict[str, Any] = {}
        s_close_full = df_full["close"]
        s_close_full.__dict__["_qe_memo"] = memo_full
        s_close_full.__dict__["_qe_np"] = c_c
        df_full.__dict__["_qe_memo"] = memo_full
        df_full.__dict__["_qe_cols"] = (t_c, o_c, h_c, l_c, c_c, v_c)
        df_full.__dict__["_qe_close_s"] = s_close_full
        self._col_cache[key] = (
            n,
            first_ts,
            prev_ts,
            prev_px,
            last_sig,
            base_cols,
            df_full,
        )
        return df_full

    def append_candle(self, symbol: str, timeframe: str, bar: dict[str, Any]) -> None:
        key = (symbol, timeframe)
        buf = self.candles.get(key)
        if buf is None:
            self.candles[key] = deque([bar], maxlen=self.max_candles)
        else:
            buf.append(bar)
        self._bump_closed_version(key)

    def push_tick(self, symbol: str, tick: dict[str, Any]) -> None:
        if symbol not in self.ticks:
            self.ticks[symbol] = deque(maxlen=self.max_ticks)
        self.ticks[symbol].append(tick)

    def latest_tick(self, symbol: str) -> Optional[dict[str, Any]]:
        buf = self.ticks.get(symbol)
        return buf[-1] if buf else None


ring_store = RingBufferStore()

SQLITE_TURBO_PRAGMAS: tuple[str, ...] = (
    "PRAGMA journal_mode=WAL;",
    "PRAGMA synchronous=NORMAL;",
    "PRAGMA temp_store=MEMORY;",
    "PRAGMA cache_size=-64000;",
    "PRAGMA mmap_size=268435456;",
    "PRAGMA busy_timeout=5000;",
)


async def apply_sqlite_turbo_pragmas(conn: aiosqlite.Connection) -> None:
    """Apply WAL + memory-mapped I/O + 64MB RAM page cache pragmas to any aiosqlite connection."""
    for stmt in SQLITE_TURBO_PRAGMAS:
        try:
            await conn.execute(stmt)
        except Exception:
            pass


# Paths whose core schema (signals/trades/runtime_settings ...) is verified in this process.
_SCHEMA_READY_PATHS: set[str] = set()


async def _connect_raw(db_path: Path) -> aiosqlite.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = await aiosqlite.connect(str(db_path), timeout=15.0)
    conn.row_factory = aiosqlite.Row
    await conn.execute("PRAGMA busy_timeout=15000;")
    await apply_sqlite_turbo_pragmas(conn)
    return conn


async def get_db() -> aiosqlite.Connection:
    """Open a connection; self-heal the core schema when the DB file is fresh/missing tables.

    Prevents `OperationalError: no such table: runtime_settings` (HTTP 500) when a request or
    background loop reaches the DB before `init_db()` finished, after the Volume Guard recycled
    the file, or when `DATABASE_PATH` points to a brand-new volume.
    """
    db_path = Path(settings.database_path)
    key = str(db_path.resolve()) if db_path.parent.exists() else str(db_path)
    if not db_path.exists():
        _SCHEMA_READY_PATHS.discard(key)
    conn = await _connect_raw(db_path)
    if key in _SCHEMA_READY_PATHS:
        return conn
    try:
        cur = await conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='runtime_settings'"
        )
        has_core = await cur.fetchone() is not None
    except Exception:
        has_core = False
    if has_core:
        _SCHEMA_READY_PATHS.add(key)
        return conn
    await conn.close()
    await _create_core_schema(db_path)
    return await _connect_raw(db_path)


async def init_db() -> None:
    _reclaim_volume_headroom_sync(Path(settings.database_path))
    await _create_core_schema(Path(settings.database_path))


async def _create_core_schema(db_path: Path) -> None:
    conn = await _connect_raw(db_path)
    try:
        await conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS signals (
                id TEXT PRIMARY KEY,
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                direction TEXT NOT NULL,
                status TEXT NOT NULL,
                confidence INTEGER NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS recipients (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                phone TEXT NOT NULL,
                assigned_pairs_json TEXT NOT NULL,
                min_confidence INTEGER NOT NULL DEFAULT 75,
                enabled INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS whatsapp_deliveries (
                id TEXT PRIMARY KEY,
                signal_id TEXT NOT NULL,
                symbol TEXT NOT NULL,
                recipient_id TEXT NOT NULL,
                recipient_name TEXT NOT NULL,
                recipient_phone TEXT NOT NULL,
                status TEXT NOT NULL,
                mode TEXT NOT NULL,
                latency_ms INTEGER NOT NULL,
                message_preview TEXT NOT NULL,
                error TEXT,
                sent_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS trades (
                id TEXT PRIMARY KEY,
                signal_id TEXT,
                symbol TEXT NOT NULL,
                direction TEXT NOT NULL,
                broker TEXT NOT NULL,
                quantity REAL NOT NULL,
                entry_price REAL NOT NULL,
                current_price REAL NOT NULL,
                stop_loss REAL NOT NULL,
                tp1 REAL NOT NULL,
                tp2 REAL NOT NULL,
                tp3 REAL NOT NULL,
                unrealized_pnl REAL NOT NULL DEFAULT 0,
                realized_pnl REAL NOT NULL DEFAULT 0,
                status TEXT NOT NULL,
                close_reason TEXT,
                opened_at TEXT NOT NULL,
                closed_at TEXT,
                leverage REAL NOT NULL DEFAULT 1.0,
                effective_leverage REAL NOT NULL DEFAULT 1.0,
                broker_leverage_ratio TEXT NOT NULL DEFAULT '',
                margin_used REAL NOT NULL DEFAULT 0.0,
                notional_size REAL NOT NULL DEFAULT 0.0,
                liquidation_price REAL NOT NULL DEFAULT 0.0,
                roe_pct REAL NOT NULL DEFAULT 0.0,
                account_id TEXT,
                initial_quantity REAL NOT NULL DEFAULT 0.0,
                initial_stop_loss REAL NOT NULL DEFAULT 0.0,
                tp1_hit INTEGER NOT NULL DEFAULT 0,
                breakeven_armed INTEGER NOT NULL DEFAULT 0,
                best_price REAL NOT NULL DEFAULT 0.0,
                mfe_r REAL NOT NULL DEFAULT 0.0,
                mae_r REAL NOT NULL DEFAULT 0.0,
                entry_snapshot_json TEXT NOT NULL DEFAULT '{}',
                lot_size REAL NOT NULL DEFAULT 0.0,
                contract_size REAL NOT NULL DEFAULT 1.0
            );

            CREATE TABLE IF NOT EXISTS runtime_settings (
                key TEXT PRIMARY KEY,
                value_json TEXT NOT NULL
            );
            """
        )

        # Safe column migration for existing SQLite databases
        cur = await conn.execute("PRAGMA table_info(trades)")
        existing_cols = {row["name"] for row in await cur.fetchall()}
        trade_migrations = {
            "leverage": "REAL NOT NULL DEFAULT 1.0",
            "effective_leverage": "REAL NOT NULL DEFAULT 1.0",
            "broker_leverage_ratio": "TEXT NOT NULL DEFAULT ''",
            "margin_used": "REAL NOT NULL DEFAULT 0.0",
            "notional_size": "REAL NOT NULL DEFAULT 0.0",
            "liquidation_price": "REAL NOT NULL DEFAULT 0.0",
            "roe_pct": "REAL NOT NULL DEFAULT 0.0",
            "account_id": "TEXT",
            "initial_quantity": "REAL NOT NULL DEFAULT 0.0",
            "initial_stop_loss": "REAL NOT NULL DEFAULT 0.0",
            "tp1_hit": "INTEGER NOT NULL DEFAULT 0",
            "breakeven_armed": "INTEGER NOT NULL DEFAULT 0",
            "best_price": "REAL NOT NULL DEFAULT 0.0",
            "mfe_r": "REAL NOT NULL DEFAULT 0.0",
            "mae_r": "REAL NOT NULL DEFAULT 0.0",
            "entry_snapshot_json": "TEXT NOT NULL DEFAULT '{}'",
            "lot_size": "REAL NOT NULL DEFAULT 0.0",
            "contract_size": "REAL NOT NULL DEFAULT 1.0",
        }
        for col_name, col_def in trade_migrations.items():
            if col_name not in existing_cols:
                await conn.execute(f"ALTER TABLE trades ADD COLUMN {col_name} {col_def}")

        # Idempotent backfill for TP1 scale-out & lot_size state on legacy rows
        # (initial_quantity <- quantity, initial_stop_loss <- stop_loss, best_price <- entry_price, lot_size <- quantity)
        await conn.execute(
            "UPDATE trades SET initial_quantity = quantity WHERE initial_quantity IS NULL OR initial_quantity <= 0"
        )
        await conn.execute(
            "UPDATE trades SET initial_stop_loss = stop_loss WHERE initial_stop_loss IS NULL OR initial_stop_loss <= 0"
        )
        await conn.execute(
            "UPDATE trades SET best_price = entry_price WHERE best_price IS NULL OR best_price <= 0"
        )
        await conn.execute(
            "UPDATE trades SET lot_size = quantity WHERE lot_size IS NULL OR lot_size <= 0"
        )

        # Seed default recipients if empty so WhatsApp Alerts UI is ready out-of-the-box
        cur = await conn.execute("SELECT COUNT(*) AS cnt FROM recipients")
        row = await cur.fetchone()
        if row and row["cnt"] == 0:
            now = datetime.now(timezone.utc).isoformat()
            seeds = [
                (
                    str(uuid.uuid4()),
                    "Desk Lead (Personal)",
                    "+14155550101",
                    json.dumps(["ALL"]),
                    75,
                    1,
                    now,
                ),
                (
                    str(uuid.uuid4()),
                    "VIP Gold & Crypto Desk",
                    "+447700900123",
                    json.dumps(["XAUUSD", "BTC/USDT", "SOL/USDT"]),
                    80,
                    1,
                    now,
                ),
            ]
            await conn.executemany(
                """
                INSERT INTO recipients (id, name, phone, assigned_pairs_json, min_confidence, enabled, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                seeds,
            )

        # Seed default paper account equity ($100.00) & guardrails if missing
        default_sim_bal = float(getattr(settings, "default_sim_balance_usd", 100.0) or 100.0)
        cur = await conn.execute("SELECT key FROM runtime_settings WHERE key = 'paper_balance'")
        if not await cur.fetchone():
            await conn.execute(
                "INSERT INTO runtime_settings (key, value_json) VALUES (?, ?)",
                ("paper_balance", json.dumps({"equity": default_sim_bal, "starting_equity": default_sim_bal, "daily_pnl": 0.0})),
            )

        # Idempotent one-time $100.00 simulation capital cleanup (`sim_balance_100_migrated_v1`):
        # Purges legacy $100k/$1k PAPER/SIM demo rows & resets paper_balance + sim_state cleanly to $100.00
        # without touching real CCXT/XM_MT5 broker trades!
        cur_mig = await conn.execute(
            "SELECT value_json FROM runtime_settings WHERE key = 'sim_balance_100_migrated_v1'"
        )
        if not await cur_mig.fetchone():
            del_cur = await conn.execute("DELETE FROM trades WHERE UPPER(broker) LIKE 'PAPER%'")
            purged_paper_trades = max(0, int(del_cur.rowcount or 0))
            await conn.execute("DELETE FROM runtime_settings WHERE key = 'sim_state'")
            await conn.execute(
                """
                INSERT INTO runtime_settings (key, value_json) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json
                """,
                (
                    "paper_balance",
                    json.dumps({"equity": default_sim_bal, "starting_equity": default_sim_bal, "daily_pnl": 0.0}),
                ),
            )
            await conn.execute(
                "INSERT INTO runtime_settings (key, value_json) VALUES (?, ?)",
                (
                    "sim_balance_100_migrated_v1",
                    json.dumps(
                        {
                            "migrated_at": datetime.now(timezone.utc).isoformat(),
                            "starting_equity": default_sim_bal,
                            "purged_paper_trades": purged_paper_trades,
                        }
                    ),
                ),
            )

        # Strict 3-Workspace Isolation (`strict_test_isolation_v1`):
        # Move any remaining PAPER / SIM rows out of PRO live book into TEST_PAPER tag
        cur_iso = await conn.execute(
            "SELECT value_json FROM runtime_settings WHERE key = 'strict_test_isolation_v1'"
        )
        if not await cur_iso.fetchone():
            iso_cur = await conn.execute(
                "UPDATE trades SET broker = 'TEST_PAPER' WHERE UPPER(broker) LIKE 'PAPER%' OR UPPER(broker) LIKE 'SIM%'"
            )
            moved_pro_paper = max(0, int(iso_cur.rowcount or 0))
            await conn.execute(
                "INSERT INTO runtime_settings (key, value_json) VALUES (?, ?)",
                (
                    "strict_test_isolation_v1",
                    json.dumps(
                        {
                            "migrated_at": datetime.now(timezone.utc).isoformat(),
                            "moved_pro_paper_rows": moved_pro_paper,
                        }
                    ),
                ),
            )

        cur = await conn.execute("SELECT key FROM runtime_settings WHERE key = 'guardrails'")
        if not await cur.fetchone():
            await conn.execute(
                "INSERT INTO runtime_settings (key, value_json) VALUES (?, ?)",
                (
                    "guardrails",
                    json.dumps(
                        {
                            "auto_execute_enabled": False,
                            "kill_switch_active": False,
                            "active_broker": "PAPER",
                            "max_risk_per_trade_pct": 1.0,
                            "max_daily_drawdown_pct": 3.0,
                            "max_open_positions": None,
                            "news_guard_block": True,
                            "min_confidence_exec": 75,
                            "max_leverage": 20,
                            "default_leverage_mode": "AUTO",
                            "mt5_account_leverage": 200,
                        }
                    ),
                ),
            )

        # Sync module-level LeverageRiskEngine policy cache & migrate legacy 3-position / 0 cap -> unlimited (None)
        cur = await conn.execute("SELECT value_json FROM runtime_settings WHERE key = 'guardrails'")
        g_row = await cur.fetchone()
        if g_row:
            try:
                from app.execution.leverage import set_leverage_policy

                g_data = json.loads(g_row["value_json"])
                if g_data.get("max_open_positions") in (3, 0):
                    g_data["max_open_positions"] = None
                    await conn.execute(
                        "UPDATE runtime_settings SET value_json = ? WHERE key = 'guardrails'",
                        (json.dumps(g_data),),
                    )
                set_leverage_policy(
                    int(g_data.get("max_leverage", 20)),
                    int(g_data.get("mt5_account_leverage", 500)),
                )
            except Exception:
                pass

        cur = await conn.execute("SELECT key FROM runtime_settings WHERE key = 'alpha_filter'")
        if not await cur.fetchone():
            await conn.execute(
                "INSERT INTO runtime_settings (key, value_json) VALUES (?, ?)",
                (
                    "alpha_filter",
                    json.dumps(
                        {
                            "preset": "BALANCED",
                            "strictness": 55,
                            "min_alpha_score": 78,
                            "min_rr": 2.2,
                            "strong_trend_only": False,
                            "asset_class": "ALL",
                            "timeframe_scope": "INTRADAY",
                            "cooldown_minutes": 15,
                            "whatsapp_auto_forward_top3": False,
                        }
                    ),
                ),
            )

        await conn.commit()
        _SCHEMA_READY_PATHS.add(str(db_path.resolve()))
    finally:
        await conn.close()


async def get_setting(key: str, default: Any = None) -> Any:
    conn = await get_db()
    try:
        cur = await conn.execute("SELECT value_json FROM runtime_settings WHERE key = ?", (key,))
        row = await cur.fetchone()
        if not row:
            return default
        return json.loads(row["value_json"])
    finally:
        await conn.close()


async def set_setting(key: str, value: Any) -> None:
    conn = await get_db()
    try:
        await conn.execute(
            """
            INSERT INTO runtime_settings (key, value_json) VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json
            """,
            (key, json.dumps(value)),
        )
        await conn.commit()
    finally:
        await conn.close()
