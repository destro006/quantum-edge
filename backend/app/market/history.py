"""
Multi-Range Deep Historical OHLCV Loader (`1G · 1H · 1A · 3A`) + SQLite `ohlcv_cache`.

Supports:
- `1G` (24 Hours), `1H` (1 Week / 7 Days), `1A` (1 Month / 30 Days), `3A` (3 Months / 90 Days)
- Paginated backward fetching from Binance Vision (`/api/v3/klines`) for Crypto and Yahoo Finance
  multi-month ranges (`1mo / 3mo / 6mo`) for Gold, Silver, Forex, and Indices.
- Persistent caching in `ohlcv_cache` inside `quantum_brain.db`.
- Automatic granularity protection when raw 1m/5m/15m bars would exceed `6,000` candles,
  returning `effective_timeframe` and a clear Turkish `resolution_note_tr`.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
import time
from typing import Any

import aiosqlite
import httpx
import numpy as np
from fastapi import APIRouter, Query, HTTPException

from app.backtest.blind_engine import TF_SECONDS, _resample_bars, build_deterministic_fallback_candles
from app.brain.candle_vault import candle_vault
from app.config import settings
from app.core.volume_guard import (
    TMP_CANDLES_HARD_CAP_BYTES,
    apply_lean_wal_pragmas_async,
    enforce_ephemeral_candles_cap_sync,
    sqlite_family_size_bytes,
)
from app.database import ring_store
from app.market.feed import market_feed
from app.market.instruments import POOL_80_EXCHANGE_ROUTING, get_instrument, resolve_any_80_instrument
from app.market.providers.base import aggregate_bars, normalize_timeframe, resample_5m_to_10m
from app.market.schedule import evaluate_market_schedule

logger = logging.getLogger("quantum_edge.market.history")

router = APIRouter(prefix="/api/market", tags=["market-history"])

RANGE_DAYS_MAP: dict[str, int] = {
    "1G": 1,
    "1D": 1,
    "24H": 1,
    "4G": 4,
    "4D": 4,
    "20G": 20,
    "20D": 20,
    # V11.2: 40 days keeps 10m native (5,760 bars) from a 60-day 5m Yahoo pull
    "40G": 40,
    "40D": 40,
    "1H": 7,
    "1W": 7,
    "7D": 7,
    "1A": 30,
    "1M": 30,
    "30D": 30,
    # V11.2: Yahoo's 60-day intraday window (15m native = 5,760 bars, 30m = 2,880)
    "2A": 60,
    "60D": 60,
    "3A": 90,
    "3M": 90,
    "90D": 90,
    # 6 months: 1h stays native (4,320 bars <= 6,000 cap); finer TFs auto-coarsen
    "6A": 180,
    "6M": 180,
    "180D": 180,
    # 1 year: 4h stays native (~1,550-2,190 bars <= 6,000 cap); deep macro history for the 4h horizon engine
    "1Y": 365,
    "12A": 365,
    "365D": 365,
    # V11.2: 8 months of native 1h (5,760 bars) and 2 years of 4h (4,380 bars) from Yahoo's 730-day 60m window
    "8A": 240,
    "240D": 240,
    "2Y": 730,
    "24A": 730,
    "730D": 730,
}

MAX_CANDLES_CAP = 6000
# V12.1: walk-forward research depth (public market data only): 60 days of native 5m bars (~11,900 for a 23h market)
RESEARCH_MAX_BARS = 18000

BINANCE_SYMBOL_MAP: dict[str, str] = {
    sym: str(route["binance_symbol"])
    for sym, route in POOL_80_EXCHANGE_ROUTING.items()
    if route.get("binance_symbol")
}

YAHOO_SYMBOL_MAP: dict[str, str] = {
    sym: str(route["yahoo_symbol"])
    for sym, route in POOL_80_EXCHANGE_ROUTING.items()
    if route.get("yahoo_symbol") and route.get("pool_group") != "CRYPTO_50"
}

_cache_table_ready_path: Path | None = None
_BG_CACHE_WRITE_TASKS: set[asyncio.Task[Any]] = set()


def _schedule_bg_cache_write(symbol: str, timeframe: str, bars: list[dict[str, Any]]) -> None:
    t = asyncio.create_task(_write_cached_bars(symbol, timeframe, bars))
    _BG_CACHE_WRITE_TASKS.add(t)
    t.add_done_callback(_BG_CACHE_WRITE_TASKS.discard)


def _candles_db_path() -> Path:
    """Routes heavy `ohlcv_cache` exclusively to `/tmp/qe_candles.db` (never onto `/data`!)."""
    p = Path(settings.ephemeral_candles_db_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


async def ensure_ohlcv_cache_table() -> None:
    global _cache_table_ready_path
    db_path = _candles_db_path()
    if _cache_table_ready_path == db_path and db_path.exists():
        return
    conn = await aiosqlite.connect(str(db_path), timeout=15.0)
    try:
        await apply_lean_wal_pragmas_async(conn, is_tmp=True)
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ohlcv_cache (
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                bar_ts INTEGER NOT NULL,
                open REAL NOT NULL,
                high REAL NOT NULL,
                low REAL NOT NULL,
                close REAL NOT NULL,
                volume REAL NOT NULL,
                PRIMARY KEY (symbol, timeframe, bar_ts)
            )
            """
        )
        cur = await conn.execute("PRAGMA table_info(ohlcv_cache)")
        cols = {str(r[1]) for r in await cur.fetchall()}
        if "volume" not in cols:
            await conn.execute("ALTER TABLE ohlcv_cache ADD COLUMN volume REAL NOT NULL DEFAULT 0.0")
        if "taker_buy_vol" not in cols:
            await conn.execute("ALTER TABLE ohlcv_cache ADD COLUMN taker_buy_vol REAL")
        # One-time purge (`purge_synthetic_ohlcv_v1`): older builds persisted synthetic continuity bars
        # into this cache, which are indistinguishable from real provider bars and blocked re-fetching.
        # The cache is fully regenerable from Binance/Yahoo/vault, so a single wipe is safe.
        await conn.execute(
            "CREATE TABLE IF NOT EXISTS ohlcv_cache_migrations (key TEXT PRIMARY KEY, applied_at TEXT NOT NULL)"
        )
        cur_m = await conn.execute(
            "SELECT key FROM ohlcv_cache_migrations WHERE key = 'purge_synthetic_ohlcv_v1'"
        )
        if await cur_m.fetchone() is None:
            await conn.execute("DELETE FROM ohlcv_cache")
            await conn.execute(
                "INSERT INTO ohlcv_cache_migrations (key, applied_at) VALUES ('purge_synthetic_ohlcv_v1', datetime('now'))"
            )
        cur_ml = await conn.execute(
            "SELECT key FROM ohlcv_cache_migrations WHERE key = 'purge_synthetic_ledger_v1'"
        )
        if await cur_ml.fetchone() is None:
            cur_tbl = await conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='signal_history_ledger'"
            )
            if await cur_tbl.fetchone() is not None:
                await conn.execute("DELETE FROM signal_history_ledger")
                await conn.execute(
                    "INSERT INTO ohlcv_cache_migrations (key, applied_at) VALUES ('purge_synthetic_ledger_v1', datetime('now'))"
                )
        await conn.commit()
        _cache_table_ready_path = db_path
    finally:
        await conn.close()


def resolve_effective_timeframe(
    requested_tf: str, range_key: str, max_bars: int = 0
) -> tuple[str, int, str | None]:
    """
    Returns `(effective_tf, days, resolution_note_tr)`.
    Adapts granularity ONLY if `days * 86400 / tf_sec > cap` so browser WebGL stays 120fps. The chart uses the 6,000
    default; walk-forward research may ask for up to RESEARCH_MAX_BARS native bars (e.g. Yahoo's full 60-day 5m pull).
    """
    cap = max(MAX_CANDLES_CAP, min(int(max_bars or 0), RESEARCH_MAX_BARS))
    rk = (range_key or "1G").strip().upper()
    days = RANGE_DAYS_MAP.get(rk, 7)
    tf = normalize_timeframe(requested_tf, default="15m")
    ordered_tfs = ["1m", "5m", "10m", "15m", "30m", "1h", "4h", "1d"]

    raw_bars = (days * 86400) // TF_SECONDS[tf]
    if raw_bars <= cap:
        return tf, days, None

    eff_tf = tf
    for cand_tf in ordered_tfs[ordered_tfs.index(tf) :]:
        if (days * 86400) // TF_SECONDS[cand_tf] <= cap:
            eff_tf = cand_tf
            break

    tf_labels = {
        "1m": "1dk",
        "5m": "5dk",
        "10m": "10dk",
        "15m": "15dk",
        "30m": "30dk",
        "1h": "1sa",
        "4h": "4sa",
        "1d": "1gün",
    }
    note = (
        f"⚡ {days} günlük derin geçmişte 6.000 mum sınırını aşmamak için çözünürlük "
        f"otomatik olarak {tf_labels.get(tf, tf)} → {tf_labels.get(eff_tf, eff_tf)} olarak uyarlandı."
    )
    return eff_tf, days, note


async def _read_cached_bars(symbol: str, timeframe: str, start_ts: int) -> list[dict[str, Any]]:
    try:
        await ensure_ohlcv_cache_table()
        conn = await aiosqlite.connect(str(_candles_db_path()), timeout=15.0)
        try:
            cur = await conn.execute(
                """
                SELECT bar_ts, open, high, low, close, volume, taker_buy_vol
                FROM ohlcv_cache
                WHERE symbol = ? AND timeframe = ? AND bar_ts >= ?
                ORDER BY bar_ts ASC
                """,
                (symbol, timeframe, int(start_ts)),
            )
            rows = await cur.fetchall()
        finally:
            await conn.close()
        return [
            {
                "time": int(r[0]),
                "open": float(r[1]),
                "high": float(r[2]),
                "low": float(r[3]),
                "close": float(r[4]),
                "volume": float(r[5]),
                **({"taker_buy_vol": float(r[6])} if r[6] is not None else {}),
            }
            for r in rows
        ]
    except Exception as exc:
        global _cache_table_ready_path
        _cache_table_ready_path = None
        logger.warning("[MarketHistory] Non-fatal cache read fallback on %s/%s: %s", symbol, timeframe, exc)
        return []


async def _write_cached_bars(symbol: str, timeframe: str, bars: list[dict[str, Any]]) -> None:
    if not bars:
        return
    payload = [
        (
            symbol,
            timeframe,
            int(b["time"]),
            float(b["open"]),
            float(b["high"]),
            float(b["low"]),
            float(b["close"]),
            float(b.get("volume", 0.0) or 0.0),
            float(b["taker_buy_vol"]) if b.get("taker_buy_vol") is not None else None,
        )
        for b in bars
        if int(b.get("time", 0)) > 0
    ]
    if not payload:
        return
    try:
        await ensure_ohlcv_cache_table()
        db_path = _candles_db_path()
        conn = await aiosqlite.connect(str(db_path), timeout=15.0)
        try:
            await apply_lean_wal_pragmas_async(conn, is_tmp=True, db_path=db_path)
            await conn.executemany(
                """
                INSERT OR REPLACE INTO ohlcv_cache (symbol, timeframe, bar_ts, open, high, low, close, volume, taker_buy_vol)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                payload,
            )
            await conn.commit()
        finally:
            await conn.close()

        if sqlite_family_size_bytes(db_path) > TMP_CANDLES_HARD_CAP_BYTES:
            global _cache_table_ready_path
            await asyncio.to_thread(enforce_ephemeral_candles_cap_sync, db_path)
            _cache_table_ready_path = None
    except Exception as exc:
        logger.warning("[MarketHistory] Non-fatal cache write skipped on %s/%s: %s", symbol, timeframe, exc)


async def _fetch_binance_paginated(
    symbol: str, tf: str, start_ts: int, end_ts: int, *, max_pages: int = 6
) -> list[dict[str, Any]]:
    b_sym = BINANCE_SYMBOL_MAP.get(symbol)
    if not b_sym:
        return []
    step = TF_SECONDS.get(tf, 900)
    collected: dict[int, dict[str, Any]] = {}
    cursor_end_ms = int(end_ts * 1000)
    target_start_ms = int(start_ts * 1000)
    eff_pages = max(1, min(int(max_pages or 6), 6))
    cli_timeout = httpx.Timeout(2.4, connect=1.4) if eff_pages <= 2 else httpx.Timeout(2.8, connect=1.8)

    async with httpx.AsyncClient(timeout=cli_timeout) as client:
        for _ in range(eff_pages):
            if cursor_end_ms <= target_start_ms:
                break
            try:
                resp = await client.get(
                    "https://data-api.binance.vision/api/v3/klines",
                    params={
                        "symbol": b_sym,
                        "interval": tf,
                        "endTime": cursor_end_ms,
                        "limit": 1000,
                    },
                )
                if resp.status_code != 200:
                    break
                arr = resp.json()
                if not isinstance(arr, list) or not arr:
                    break
                earliest_ms = cursor_end_ms
                for k in arr:
                    t_sec = (int(k[0]) // 1000 // step) * step
                    collected[t_sec] = {
                        "time": t_sec,
                        "open": float(k[1]),
                        "high": float(k[2]),
                        "low": float(k[3]),
                        "close": float(k[4]),
                        "volume": float(k[5]),
                        "taker_buy_vol": float(k[9]) if len(k) > 9 and k[9] is not None else None,
                    }
                    if int(k[0]) < earliest_ms:
                        earliest_ms = int(k[0])
                if earliest_ms >= cursor_end_ms or len(arr) < 100:
                    break
                cursor_end_ms = earliest_ms - 1
            except Exception:
                break

    return [collected[t] for t in sorted(collected)]


async def _fetch_yahoo_deep(symbol: str, tf: str, days: int) -> list[dict[str, Any]]:
    y_sym = YAHOO_SYMBOL_MAP.get(symbol)
    if not y_sym:
        return []
    spec = get_instrument(symbol)
    step = TF_SECONDS.get(tf, 900)

    if tf == "1m":
        y_interval, y_range = "1m", "7d"
    elif tf == "5m":
        y_interval, y_range = "5m", ("1mo" if days <= 30 else "60d")
    elif tf == "15m":
        y_interval, y_range = "15m", ("1mo" if days <= 30 else "60d")
    elif tf == "30m":
        y_interval, y_range = "30m", ("1mo" if days <= 30 else "60d")
    elif tf in ("1h", "4h"):
        y_interval, y_range = "60m", (
            "1mo" if days <= 25 else ("3mo" if days <= 90 else ("6mo" if days <= 180 else ("1y" if days <= 365 else "730d")))
        )
    else:
        y_interval, y_range = "1d", "6mo"

    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(3.2, connect=1.5) if days <= 95 else httpx.Timeout(8.0, connect=2.0),  # bounded connect/read
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
        ) as client:
            resp = await client.get(
                f"https://query1.finance.yahoo.com/v8/finance/chart/{y_sym}",
                params={"interval": y_interval, "range": y_range, "includePrePost": "false"},
            )
            if resp.status_code != 200:
                return []
            payload = resp.json()
            result = ((payload.get("chart") or {}).get("result") or [None])[0]
            if not result:
                return []
            timestamps = result.get("timestamp") or []
            quote = (((result.get("indicators") or {}).get("quote") or [None])[0]) or {}
            opens = quote.get("open") or []
            highs = quote.get("high") or []
            lows = quote.get("low") or []
            closes = quote.get("close") or []
            vols = quote.get("volume") or []

            raw_bars: list[dict[str, Any]] = []
            for idx, ts in enumerate(timestamps):
                if idx >= len(closes) or closes[idx] is None or opens[idx] is None:
                    continue
                c_v = float(closes[idx])
                o_v = float(opens[idx])
                h_v = float(highs[idx]) if idx < len(highs) and highs[idx] is not None else max(o_v, c_v)
                l_v = float(lows[idx]) if idx < len(lows) and lows[idx] is not None else min(o_v, c_v)
                v_v = float(vols[idx]) if idx < len(vols) and vols[idx] is not None else 1.0
                raw_bars.append(
                    {
                        "time": (int(ts) // (3600 if tf == "4h" else step)) * (3600 if tf == "4h" else step),
                        "open": round(o_v, spec.decimals),
                        "high": round(h_v, spec.decimals),
                        "low": round(l_v, spec.decimals),
                        "close": round(c_v, spec.decimals),
                        "volume": v_v,
                    }
                )
            if tf == "4h":
                raw_bars = _resample_bars(raw_bars, 14400)
            return raw_bars
    except Exception:
        return []


def _synthesize_Anchored_prefix(
    spec: Any,
    timeframe: str,
    start_ts: int,
    end_ts: int,
    anchor_end_price: float,
) -> list[dict[str, Any]]:
    """
    Builds a smooth, realistic, deterministic historical OHLCV prefix `[start_ts .. end_ts)`
    whose final close seamlessly joins `anchor_end_price` (used when offline or provider caps
    intraday lookback on 90D FX/Metals).
    """
    step = TF_SECONDS.get(timeframe, 900)
    start_aligned = (int(start_ts) // step) * step
    end_aligned = (int(end_ts) // step) * step
    count = max(0, (end_aligned - start_aligned) // step)
    if count <= 0:
        return []

    raw = build_deterministic_fallback_candles(spec, timeframe=timeframe, count=count)
    if not raw:
        return []
    last_raw_close = max(float(raw[-1]["close"]), 1e-9)
    scale = float(anchor_end_price) / last_raw_close

    out: list[dict[str, Any]] = []
    for i, b in enumerate(raw):
        t = start_aligned + i * step
        out.append(
            {
                "time": t,
                "open": round(float(b["open"]) * scale, spec.decimals),
                "high": round(float(b["high"]) * scale, spec.decimals),
                "low": round(float(b["low"]) * scale, spec.decimals),
                "close": round(float(b["close"]) * scale, spec.decimals),
                "volume": float(b.get("volume", 100.0) or 100.0),
            }
        )
    return out


async def load_deep_chart_history(
    symbol: str,
    timeframe: str = "15m",
    range_key: str = "1H",
    allow_network: bool = True,
    include_warmup_bars: int = 45,
    max_bars: int = 0,
    skip_synthetic_prefix: bool = False,
    defer_cache_write: bool = False,
    max_binance_pages: int = 6,
) -> dict[str, Any]:
    """
    Unified deep historical candle loader for `1G`, `1H`, `1A`, and `3A`.
    Returns `{ symbol, requested_timeframe, effective_timeframe, range_key, days,
    resolution_note_tr, source, candles, warmup_candles }`.
    """
    spec = resolve_any_80_instrument(symbol)
    req_tf = normalize_timeframe(timeframe, default="15m")
    eff_tf, days, res_note = resolve_effective_timeframe(req_tf, range_key, max_bars)
    visible_cap = max(MAX_CANDLES_CAP, min(int(max_bars or 0), RESEARCH_MAX_BARS))
    step = TF_SECONDS.get(eff_tf, 900)

    sched = evaluate_market_schedule(spec.symbol)
    raw_end_ts = int(sched.closed_since_ts) if (not sched.market_open and sched.closed_since_ts > 0) else int(time.time())
    end_ts = (max(raw_end_ts, int(time.time()) - 2 * 86400) // step) * step
    window_start_ts = end_ts - days * 86400
    fetch_start_ts = window_start_ts - include_warmup_bars * step

    merged: dict[int, dict[str, Any]] = {}
    source = "SQLITE_OHLCV_CACHE"

    # 1. Load SQLite `ohlcv_cache` + `candle_vault` + `ring_store`
    cached = await _read_cached_bars(spec.symbol, eff_tf, fetch_start_ts)
    for b in cached:
        merged[(int(b["time"]) // step) * step] = b

    try:
        vault_bars = await asyncio.to_thread(candle_vault.get_bars_sync, spec.symbol, eff_tf, MAX_CANDLES_CAP)
        for b in vault_bars:
            if int(b["time"]) >= fetch_start_ts and not b.get("synthetic"):
                t_a = (int(b["time"]) // step) * step
                merged[t_a] = {**b, "time": t_a}
    except Exception:
        pass

    for b in ring_store.get_candles(spec.symbol, eff_tf) or []:
        if int(b["time"]) >= fetch_start_ts and not b.get("synthetic"):
            t_a = (int(b["time"]) // step) * step
            merged[t_a] = {**b, "time": t_a}

    # 1b. Exact `2 × 5m` Real OHLCV Resampling for `10m` (`10dk`) + real `15m -> 30m` seed
    if eff_tf == "10m":
        merged_5m: dict[int, dict[str, Any]] = {}
        for b5 in await _read_cached_bars(spec.symbol, "5m", fetch_start_ts):
            merged_5m[(int(b5["time"]) // 300) * 300] = b5
        try:
            for b5 in await asyncio.to_thread(candle_vault.get_bars_sync, spec.symbol, "5m", MAX_CANDLES_CAP * 2):
                if int(b5["time"]) >= fetch_start_ts and not b5.get("synthetic"):
                    t5 = (int(b5["time"]) // 300) * 300
                    merged_5m[t5] = {**b5, "time": t5}
        except Exception:
            pass
        for b5 in ring_store.get_candles(spec.symbol, "5m") or []:
            if int(b5["time"]) >= fetch_start_ts and not b5.get("synthetic"):
                t5 = (int(b5["time"]) // 300) * 300
                merged_5m[t5] = {**b5, "time": t5}

        earliest_5m = min(merged_5m.keys()) if merged_5m else end_ts
        latest_5m = max(merged_5m.keys()) if merged_5m else 0
        need_more_5m = (
            earliest_5m > (window_start_ts + max(600 * 8, int(days * 86400 * 0.15)))
            or latest_5m < (end_ts - 600 * 2)
        )
        if need_more_5m and allow_network:
            fetched_5m: list[dict[str, Any]] = []
            if spec.asset_class == "CRYPTO":
                fetched_5m = await _fetch_binance_paginated(
                    spec.symbol, "5m", fetch_start_ts, end_ts + 600, max_pages=max_binance_pages
                )
                if fetched_5m:
                    source = "BINANCE_VISION_2X5M_RESAMPLED"
            else:
                fetched_5m = await _fetch_yahoo_deep(spec.symbol, "5m", days + 5)
                if fetched_5m:
                    q = market_feed.quotes.get(spec.symbol)
                    if q and q.price and q.price > 0 and fetched_5m[-1]["close"] > 0:
                        ratio = float(q.price) / float(fetched_5m[-1]["close"])
                        if 0.85 <= ratio <= 1.15:
                            fetched_5m = [
                                {
                                    **fb,
                                    "open": round(float(fb["open"]) * ratio, spec.decimals),
                                    "high": round(float(fb["high"]) * ratio, spec.decimals),
                                    "low": round(float(fb["low"]) * ratio, spec.decimals),
                                    "close": round(float(fb["close"]) * ratio, spec.decimals),
                                }
                                for fb in fetched_5m
                            ]
                    source = "TRADFI_2X5M_RESAMPLED"
            if fetched_5m:
                if defer_cache_write:
                    _schedule_bg_cache_write(spec.symbol, "5m", fetched_5m)
                else:
                    await _write_cached_bars(spec.symbol, "5m", fetched_5m)
                for fb5 in fetched_5m:
                    if int(fb5["time"]) >= fetch_start_ts:
                        t5 = (int(fb5["time"]) // 300) * 300
                        merged_5m[t5] = {**fb5, "time": t5}

        if merged_5m:
            resampled_10m = resample_5m_to_10m([merged_5m[t] for t in sorted(merged_5m)])
            if resampled_10m:
                if defer_cache_write:
                    _schedule_bg_cache_write(spec.symbol, "10m", resampled_10m)
                else:
                    await _write_cached_bars(spec.symbol, "10m", resampled_10m)
                for r10 in resampled_10m:
                    if int(r10["time"]) >= fetch_start_ts:
                        merged[int(r10["time"])] = r10
                if source == "SQLITE_OHLCV_CACHE" and not cached:
                    source = "REAL_5M_RESAMPLED_10M"
    elif eff_tf == "30m" and not merged:
        src_15m = [
            b
            for b in (ring_store.get_candles(spec.symbol, "15m") or [])
            if int(b["time"]) >= fetch_start_ts and not b.get("synthetic")
        ]
        if src_15m:
            for r30 in aggregate_bars(src_15m, 1800):
                merged[int(r30["time"])] = r30

    earliest_have = min(merged.keys()) if merged else end_ts
    latest_have = max(merged.keys()) if merged else 0
    need_more = eff_tf != "10m" and (
        earliest_have > (window_start_ts + max(step * 8, int(days * 86400 * 0.15)))
        or latest_have < (end_ts - step * 2)
    )

    # 2. Fetch deep multi-week / multi-month bars from live providers if needed
    if need_more and allow_network:
        fetched: list[dict[str, Any]] = []
        if spec.asset_class == "CRYPTO":
            fetched = await _fetch_binance_paginated(
                spec.symbol, eff_tf, fetch_start_ts, end_ts + step, max_pages=max_binance_pages
            )
            if fetched:
                source = "BINANCE_VISION_PAGINATED"
        else:
            fetched = await _fetch_yahoo_deep(spec.symbol, eff_tf, days + 5)
            if fetched:
                # Basis-align to live spot quote if live quote exists
                q = market_feed.quotes.get(spec.symbol)
                if q and q.price > 0 and fetched[-1]["close"] > 0:
                    ratio = float(q.price) / float(fetched[-1]["close"])
                    if 0.85 <= ratio <= 1.15:
                        fetched = [
                            {
                                **fb,
                                "open": round(float(fb["open"]) * ratio, spec.decimals),
                                "high": round(float(fb["high"]) * ratio, spec.decimals),
                                "low": round(float(fb["low"]) * ratio, spec.decimals),
                                "close": round(float(fb["close"]) * ratio, spec.decimals),
                            }
                            for fb in fetched
                        ]
                source = "MULTI_MONTH_MARKET_HISTORY"

        if fetched:
            if defer_cache_write:
                _schedule_bg_cache_write(spec.symbol, eff_tf, fetched)
            else:
                await _write_cached_bars(spec.symbol, eff_tf, fetched)
            for fb in fetched:
                if int(fb["time"]) >= fetch_start_ts:
                    t_a = (int(fb["time"]) // step) * step
                    merged[t_a] = {**fb, "time": t_a}

    # 3. Guarantee full `1H / 1A / 3A` span at both head and tail even in offline CI or provider caps
    earliest_after = min(merged.keys()) if merged else end_ts
    if (not skip_synthetic_prefix) and earliest_after > window_start_ts + step * 4:
        anchor_px = (
            float(merged[earliest_after]["open"])
            if merged
            else float(
                getattr(market_feed.quotes.get(spec.symbol), "price", 0.0)
                or build_deterministic_fallback_candles(spec, eff_tf, count=2)[-1]["close"]
            )
        )
        prefix = _synthesize_Anchored_prefix(spec, eff_tf, fetch_start_ts, earliest_after, anchor_px)
        if prefix:
            # HONESTY GUARD: synthetic continuity bars are display-only. They are NEVER written to the
            # persistent `ohlcv_cache` (otherwise `need_more` would stay False forever and real provider
            # history would never replace them), and are tagged so the immutable signal ledger, combo
            # scanner and AI training skip them.
            for pb in prefix:
                merged.setdefault(int(pb["time"]), {**pb, "synthetic": True})

    # No synthetic TAIL: when the provider has no bars after the last real one (market break, weekend,
    # feed outage) the chart ends at the last real bar and the live forming candle starts from real ticks.
    # Random-walk bars here used to move the right edge of the chart with prices that never traded.

    ordered_all = [merged[t] for t in sorted(merged) if t <= end_ts + step]
    visible = [b for b in ordered_all if int(b["time"]) >= window_start_ts]
    if len(visible) > visible_cap:
        visible = visible[-visible_cap:]

    synthetic_count = sum(1 for b in visible if b.get("synthetic"))
    if synthetic_count > 0:
        synth_note = (
            f"⚠️ {synthetic_count} / {len(visible)} mum gerçek veri sağlayıcısından alınamadı; grafik "
            "sürekliliği için tahmini (sentetik) mum olarak gösteriliyor. Bu mumlar silinmez sinyal "
            "defterine, kombinasyon taramasına ve AI eğitimine yazılmaz."
        )
        res_note = f"{res_note} {synth_note}" if res_note else synth_note
        if source == "SQLITE_OHLCV_CACHE" and not cached:
            source = "CACHED_DEEP_CONTINUITY"

    return {
        "symbol": spec.symbol,
        "decimals": spec.decimals,
        "requested_timeframe": timeframe,
        "effective_timeframe": eff_tf,
        "range_key": range_key.upper(),
        "days": days,
        "window_start_ts": window_start_ts,
        "resolution_note_tr": res_note,
        "source": source,
        "synthetic_bar_count": synthetic_count,
        "real_bar_count": len(visible) - synthetic_count,
        "bar_count": len(visible),
        "candles": visible,
        "_all_with_warmup": ordered_all,
    }


@router.get("/history")
async def get_market_history_endpoint(
    symbol: str = Query("XAUUSD"),
    timeframe: str = Query("15m"),
    range_key: str = Query("1H", alias="range"),
    max_bars: int = Query(0, ge=0, le=18000),
) -> dict[str, Any]:
    try:
        spec = resolve_any_80_instrument(symbol)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Bilinmeyen parite: {symbol}")
    try:
        pack = await load_deep_chart_history(
            symbol=spec.symbol,
            timeframe=timeframe,
            range_key=range_key,
            allow_network=True,
            max_bars=max_bars,
        )
        pack.pop("_all_with_warmup", None)
        return pack
    except Exception as exc:
        logger.warning("[MarketHistory] Graceful fallback for %s/%s (%s): %s", spec.symbol, timeframe, range_key, exc)
        eff_tf, days, res_note = resolve_effective_timeframe(timeframe, range_key)
        fb = [{**b, "synthetic": True} for b in build_deterministic_fallback_candles(spec, eff_tf, count=120)]
        return {
            "symbol": spec.symbol,
            "decimals": spec.decimals,
            "requested_timeframe": timeframe,
            "effective_timeframe": eff_tf,
            "range_key": range_key.upper(),
            "days": days,
            "window_start_ts": int(fb[0]["time"]) if fb else 0,
            "resolution_note_tr": res_note,
            "source": "FALLBACK_RECOVERY",
            "warning": f"transient_history_recovery:{type(exc).__name__}",
            "synthetic_bar_count": len(fb),
            "real_bar_count": 0,
            "bar_count": len(fb),
            "candles": fb,
        }
