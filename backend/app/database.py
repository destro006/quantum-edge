"""SQLite persistence and in-memory ring buffer storage."""

from __future__ import annotations

import json
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
import uuid

import aiosqlite

from app.config import settings


class RingBufferStore:
    """Zero-dependency high-frequency in-memory ring buffers (550 bars for 500+ Pine warmup)."""

    def __init__(self, max_candles: int = 550, max_ticks: int = 120) -> None:
        self.candles: dict[tuple[str, str], deque[dict[str, Any]]] = {}
        self.ticks: dict[str, deque[dict[str, Any]]] = {}
        self.max_candles = max_candles
        self.max_ticks = max_ticks

    def set_candles(self, symbol: str, timeframe: str, bars: list[dict[str, Any]]) -> None:
        buf = deque(bars[-self.max_candles :], maxlen=self.max_candles)
        self.candles[(symbol, timeframe)] = buf

    def get_candles(self, symbol: str, timeframe: str) -> list[dict[str, Any]]:
        buf = self.candles.get((symbol, timeframe))
        return list(buf) if buf else []

    def append_candle(self, symbol: str, timeframe: str, bar: dict[str, Any]) -> None:
        buf = self.candles.get((symbol, timeframe))
        if buf is None:
            self.candles[(symbol, timeframe)] = deque([bar], maxlen=self.max_candles)
        else:
            buf.append(bar)

    def push_tick(self, symbol: str, tick: dict[str, Any]) -> None:
        if symbol not in self.ticks:
            self.ticks[symbol] = deque(maxlen=self.max_ticks)
        self.ticks[symbol].append(tick)

    def latest_tick(self, symbol: str) -> Optional[dict[str, Any]]:
        buf = self.ticks.get(symbol)
        return buf[-1] if buf else None


ring_store = RingBufferStore()


async def get_db() -> aiosqlite.Connection:
    db_path = Path(settings.database_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = await aiosqlite.connect(str(db_path))
    conn.row_factory = aiosqlite.Row
    return conn


async def init_db() -> None:
    conn = await get_db()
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
