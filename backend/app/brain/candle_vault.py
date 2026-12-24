"""HistoricalCandleVault — Persistent 30-90 Day Multi-Regime OHLCV Cache for Walk-Forward Optimization."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import logging
from pathlib import Path
import sqlite3
import time
from typing import Any

import httpx

from app.config import settings
from app.core.volume_guard import (
    IS_LARGE_VOLUME,
    TMP_CANDLES_HARD_CAP_BYTES,
    apply_lean_wal_pragmas_sync,
    enforce_ephemeral_candles_cap_sync,
    sqlite_family_size_bytes,
)
from app.market.instruments import INSTRUMENTS
from app.market.providers.binance import VENUES as BINANCE_VENUES, _pair as binance_pair
from app.market.providers.yahoo import HEADERS as YAHOO_HEADERS, YAHOO_CRYPTO_HISTORY, YAHOO_SYMBOLS

logger = logging.getLogger("quantum_edge.brain.vault")

VAULT_DDL = """
CREATE TABLE IF NOT EXISTS vault_candles (
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    ts INTEGER NOT NULL,
    open REAL NOT NULL,
    high REAL NOT NULL,
    low REAL NOT NULL,
    close REAL NOT NULL,
    volume REAL NOT NULL,
    PRIMARY KEY (symbol, timeframe, ts)
);

CREATE TABLE IF NOT EXISTS vault_sync_meta (
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    source TEXT NOT NULL,
    bar_count INTEGER NOT NULL,
    last_ts INTEGER NOT NULL,
    synced_at TEXT NOT NULL,
    synced_ts REAL NOT NULL,
    PRIMARY KEY (symbol, timeframe)
);

CREATE INDEX IF NOT EXISTS idx_vault_candles_ts ON vault_candles(ts);
"""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class HistoricalCandleVault:
    """
    Stores 30-90 days of real 5m, 15m, and 1h OHLCV candles in SQLite WAL (`quantum_vault.db`)
    so Bayesian Walk-Forward optimization runs off-loop without hammering exchange rate limits.
    """

    SYNC_TTL_SEC = 6 * 3600.0

    def __init__(self, db_path: str | None = None, max_tmp_bytes: int = TMP_CANDLES_HARD_CAP_BYTES) -> None:
        self._explicit_db_path = db_path
        self.max_tmp_bytes = int(max_tmp_bytes)
        self._initialized_path: str | None = None
        self._last_full_sync_ts: float = 0.0
        self._cached_summary: dict[str, Any] | None = None
        self._summary_dirty: bool = False

    @property
    def db_path(self) -> str:
        if self._explicit_db_path:
            return self._explicit_db_path
        return settings.ephemeral_candles_db_path

    def _connect(self) -> sqlite3.Connection:
        p = Path(self.db_path)
        was_missing = not p.exists()
        p.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(p), timeout=10.0)
        conn.row_factory = sqlite3.Row
        apply_lean_wal_pragmas_sync(conn, is_tmp=True)
        conn.execute("PRAGMA foreign_keys=ON;")
        if was_missing or self._initialized_path != str(p):
            conn.executescript(VAULT_DDL)
            cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(vault_candles)").fetchall()}
            if "taker_buy_vol" not in cols:
                conn.execute("ALTER TABLE vault_candles ADD COLUMN taker_buy_vol REAL")
            conn.commit()
            self._initialized_path = str(p)
        return conn

    def store_bars_sync(self, symbol: str, timeframe: str, bars: list[dict[str, Any]], source: str) -> int:
        if not bars:
            return 0
        rows = [
            (
                symbol,
                timeframe,
                int(b["time"]),
                float(b["open"]),
                float(b["high"]),
                float(b["low"]),
                float(b["close"]),
                float(b.get("volume", 0.0)),
                float(b["taker_buy_vol"]) if b.get("taker_buy_vol") is not None else None,
            )
            for b in bars
        ]
        now_ts = time.time()
        last_bar_ts = max(r[2] for r in rows)
        conn = self._connect()
        try:
            conn.executemany(
                """
                INSERT OR REPLACE INTO vault_candles (symbol, timeframe, ts, open, high, low, close, volume, taker_buy_vol)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            # 15m+ keeps 120 days (200 days on a large volume, so 6-month backtests stay on real bars); 1m/5m keep 30d
            retention_days = 30 if timeframe in ("1m", "5m") else (200 if IS_LARGE_VOLUME else 120)
            cutoff_ts = int(last_bar_ts - retention_days * 86400)
            conn.execute(
                "DELETE FROM vault_candles WHERE symbol = ? AND timeframe = ? AND ts < ?",
                (symbol, timeframe, cutoff_ts),
            )
            cnt_row = conn.execute(
                "SELECT COUNT(*) AS cnt, MAX(ts) AS max_ts FROM vault_candles WHERE symbol = ? AND timeframe = ?",
                (symbol, timeframe),
            ).fetchone()
            total_cnt = int(cnt_row["cnt"]) if cnt_row else len(rows)
            max_ts = int(cnt_row["max_ts"] or last_bar_ts) if cnt_row else last_bar_ts
            conn.execute(
                """
                INSERT OR REPLACE INTO vault_sync_meta (symbol, timeframe, source, bar_count, last_ts, synced_at, synced_ts)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (symbol, timeframe, source, total_cnt, max_ts, _now_iso(), now_ts),
            )
            conn.commit()
            try:
                conn.execute("PRAGMA wal_checkpoint(PASSIVE);")
            except Exception:
                pass
            self._summary_dirty = True  # keep the last known summary (never flash "0 mum / 0 gün" between refreshes)
        finally:
            conn.close()

        db_p = Path(self.db_path)
        if sqlite_family_size_bytes(db_p) > self.max_tmp_bytes:
            enforce_ephemeral_candles_cap_sync(db_p, max_bytes=self.max_tmp_bytes)
            self._initialized_path = None
        return total_cnt

    def get_bars_sync(self, symbol: str, timeframe: str, limit: int = 8640) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT ts AS time, open, high, low, close, volume, taker_buy_vol
                FROM vault_candles
                WHERE symbol = ? AND timeframe = ?
                ORDER BY ts DESC
                LIMIT ?
                """,
                (symbol, timeframe, int(limit)),
            ).fetchall()
            if not rows:
                return []
            out = [
                {
                    "time": int(r["time"]),
                    "open": float(r["open"]),
                    "high": float(r["high"]),
                    "low": float(r["low"]),
                    "close": float(r["close"]),
                    "volume": float(r["volume"]),
                    **({"taker_buy_vol": float(r["taker_buy_vol"])} if r["taker_buy_vol"] is not None else {}),
                }
                for r in reversed(rows)
            ]
            return out
        finally:
            conn.close()

    def get_bars_columnar_sync(self, symbol: str, timeframe: str, limit: int = 8640) -> Any:
        """Compact float64 NumPy ndarray for fast zero-copy pickling across ProcessPoolExecutor boundaries."""
        import numpy as np

        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT ts, open, high, low, close, volume
                FROM vault_candles
                WHERE symbol = ? AND timeframe = ?
                ORDER BY ts DESC
                LIMIT ?
                """,
                (symbol, timeframe, int(limit)),
            ).fetchall()
            if not rows:
                return None
            arr = np.empty((len(rows), 6), dtype=np.float64)
            n = len(rows)
            for idx, r in enumerate(reversed(rows)):
                arr[idx, 0] = r[0]
                arr[idx, 1] = r[1]
                arr[idx, 2] = r[2]
                arr[idx, 3] = r[3]
                arr[idx, 4] = r[4]
                arr[idx, 5] = r[5]
            return arr
        finally:
            conn.close()

    def _needs_sync_sync(self, symbol: str, timeframe: str, min_bars: int) -> bool:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT bar_count, synced_ts FROM vault_sync_meta WHERE symbol = ? AND timeframe = ?",
                (symbol, timeframe),
            ).fetchone()
            if not row:
                return True
            if int(row["bar_count"]) < min_bars:
                return True
            return (time.time() - float(row["synced_ts"])) >= self.SYNC_TTL_SEC
        finally:
            conn.close()

    async def _fetch_binance_range(
        self,
        client: httpx.AsyncClient,
        symbol: str,
        tf: str,
        days: int,
    ) -> tuple[list[dict[str, Any]], str]:
        pair = binance_pair(symbol)
        end_ms = int(time.time() * 1000)
        start_ms = end_ms - days * 86400 * 1000
        tf_ms = {"5m": 300_000, "15m": 900_000, "30m": 1_800_000, "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000}.get(tf, 900_000)
        bases = BINANCE_VENUES[0]["rest"] + BINANCE_VENUES[1]["rest"]

        for base in bases:
            try:
                cursor = start_ms
                collected: dict[int, dict[str, Any]] = {}
                pages = max(16, int((end_ms - start_ms) // (tf_ms * 1000)) + 2)
                for _ in range(pages):  # 1000 bars per page; enough pages for the full requested span
                    r = await client.get(
                        f"{base}/api/v3/klines",
                        params={"symbol": pair, "interval": tf, "startTime": cursor, "endTime": end_ms, "limit": 1000},
                    )
                    if r.status_code != 200:
                        break
                    arr = r.json()
                    if not arr:
                        break
                    for k in arr:
                        ts = int(k[0] // 1000)
                        collected[ts] = {
                            "time": ts,
                            "open": float(k[1]),
                            "high": float(k[2]),
                            "low": float(k[3]),
                            "close": float(k[4]),
                            "volume": float(k[5]),
                            "taker_buy_vol": float(k[9]) if len(k) > 9 and k[9] is not None else None,
                        }
                    last_open_ms = int(arr[-1][0])
                    if len(arr) < 1000 or last_open_ms + tf_ms >= end_ms:
                        break
                    cursor = last_open_ms + tf_ms
                    await asyncio.sleep(0.10)
                if len(collected) >= 120:
                    bars = [collected[t] for t in sorted(collected)]
                    return bars, f"BINANCE VAULT ({base.split('//')[-1]})"
            except Exception:
                continue
        return [], ""

    async def _fetch_yahoo_range(
        self,
        client: httpx.AsyncClient,
        ysym: str,
        tf: str,
    ) -> tuple[list[dict[str, Any]], str]:
        if tf == "5m":
            interval, rng = "5m", "30d"
        elif tf in ("15m", "30m"):
            interval, rng = tf, "60d"
        elif tf in ("1h", "4h"):
            interval, rng = "60m", "6mo"
        else:
            interval, rng = "1d", "1y"
        for base in ("https://query1.finance.yahoo.com", "https://query2.finance.yahoo.com"):
            try:
                r = await client.get(
                    f"{base}/v8/finance/chart/{ysym}",
                    params={"interval": interval, "range": rng},
                    headers=YAHOO_HEADERS,
                )
                if r.status_code != 200:
                    continue
                res = r.json()["chart"]["result"][0]
                ts = res.get("timestamp") or []
                q = ((res.get("indicators") or {}).get("quote") or [{}])[0]
                opens, highs, lows, closes, vols = (q.get(k) or [] for k in ("open", "high", "low", "close", "volume"))
                bars = []
                for i, t in enumerate(ts):
                    if i >= len(opens) or None in (opens[i], highs[i], lows[i], closes[i]):
                        continue
                    v = vols[i] if i < len(vols) and vols[i] is not None else 0.0
                    bars.append(
                        {
                            "time": int(t),
                            "open": float(opens[i]),
                            "high": float(highs[i]),
                            "low": float(lows[i]),
                            "close": float(closes[i]),
                            "volume": float(v),
                        }
                    )
                if len(bars) >= 120:
                    return bars, f"YFINANCE VAULT ({rng})"
            except Exception:
                continue
        return [], ""

    async def sync_symbol_tf(
        self, client: httpx.AsyncClient, symbol: str, tf: str, force: bool = False, days: int | None = None
    ) -> int:
        if days is None:
            days = 30 if tf == "5m" else (60 if tf == "15m" else 90)
        min_bars = 800 if tf == "5m" else 500
        if not force and not await asyncio.to_thread(self._needs_sync_sync, symbol, tf, min_bars):
            return len(await asyncio.to_thread(self.get_bars_sync, symbol, tf, 9000))

        spec = INSTRUMENTS.get(symbol)
        bars: list[dict[str, Any]] = []
        src = ""
        if spec and spec.asset_class == "CRYPTO":
            bars, src = await self._fetch_binance_range(client, symbol, tf, days)
            if not bars and symbol in YAHOO_CRYPTO_HISTORY:
                bars, src = await self._fetch_yahoo_range(client, YAHOO_CRYPTO_HISTORY[symbol], tf)
        elif symbol in YAHOO_SYMBOLS:
            bars, src = await self._fetch_yahoo_range(client, YAHOO_SYMBOLS[symbol], tf)

        if bars:
            return await asyncio.to_thread(self.store_bars_sync, symbol, tf, bars, src)
        return 0

    async def sync_symbol_range(self, symbol: str, tf: str, days: int) -> int:
        """Force-fetch `days` of real history for one series (used by shifted-window backtests)."""
        async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
            return await self.sync_symbol_tf(client, symbol, tf, force=True, days=max(1, int(days)))

    async def sync_portfolio(
        self,
        symbols: list[str] | None = None,
        timeframes: tuple[str, ...] = ("5m", "15m", "1h"),
        force: bool = False,
    ) -> dict[str, Any]:
        targets = symbols or list(INSTRUMENTS.keys())
        updated = 0
        async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
            for sym in targets:
                for tf in timeframes:
                    try:
                        cnt = await self.sync_symbol_tf(client, sym, tf, force=force)
                        if cnt > 0:
                            updated += 1
                    except Exception:
                        continue
                    await asyncio.sleep(0.08)
        self._last_full_sync_ts = time.time()
        return await asyncio.to_thread(self.refresh_summary_sync)

    def summary(self) -> dict[str, Any]:
        """O(1) cached metadata summary; avoids synchronous full-table SQLite scans on the event loop."""
        if self._cached_summary is not None:
            return {**self._cached_summary, "stale": bool(self._summary_dirty)}
        return {
            "db_path": self.db_path,
            "symbols_cached": 0,
            "series_count": 0,
            "total_bars": 0,
            "coverage_days": 0.0,
            "vault_span_days": 0.0,
            "evaluated_15m_days": 0.0,
            "last_sync_at": None,
        }

    def refresh_summary_sync(self) -> dict[str, Any]:
        try:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT symbol, timeframe, bar_count, last_ts, synced_at FROM vault_sync_meta"
                ).fetchall()
                total_bars = sum(int(r["bar_count"]) for r in rows)
                symbols = sorted({str(r["symbol"]) for r in rows})
                last_sync = max((str(r["synced_at"]) for r in rows), default=None)
                span_row = conn.execute(
                    "SELECT MIN(ts) AS min_ts, MAX(ts) AS max_ts FROM vault_candles"
                ).fetchone()
                vault_span_days = 0.0
                if span_row and span_row["min_ts"] and span_row["max_ts"]:
                    vault_span_days = round((int(span_row["max_ts"]) - int(span_row["min_ts"])) / 86400.0, 1)
                span_15m = conn.execute(
                    "SELECT MIN(ts) AS min_ts, MAX(ts) AS max_ts FROM vault_candles WHERE timeframe = '15m'"
                ).fetchone()
                eval_15m_days = 0.0
                if span_15m and span_15m["min_ts"] and span_15m["max_ts"]:
                    eval_15m_days = round((int(span_15m["max_ts"]) - int(span_15m["min_ts"])) / 86400.0, 1)
                self._cached_summary = {
                    "db_path": self.db_path,
                    "symbols_cached": len(symbols),
                    "series_count": len(rows),
                    "total_bars": total_bars,
                    "coverage_days": vault_span_days,
                    "vault_span_days": vault_span_days,
                    "evaluated_15m_days": eval_15m_days,
                    "last_sync_at": last_sync,
                }
                self._summary_dirty = False
                return dict(self._cached_summary)
            finally:
                conn.close()
        except Exception as exc:
            return {
                "db_path": self.db_path,
                "symbols_cached": 0,
                "series_count": 0,
                "total_bars": 0,
                "coverage_days": 0.0,
                "last_sync_at": None,
                "error": str(exc),
            }


candle_vault = HistoricalCandleVault()
