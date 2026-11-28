"""
Low-Overhead Multi-Exchange Pool Collector (`Binance` + `OKX` + `Bybit` + `TradFi`).

Design Guarantees:
1. Multiplexed Batch Ticker Calls:
   - Updates all 50 Crypto pairs in ONE HTTP call per venue (`Binance` `/api/v3/ticker/24hr`,
     `OKX` `/api/v5/market/tickers?instType=SWAP`, `Bybit` `/v5/market/tickers?category=linear`)
     — zero per-symbol HTTP spam!
   - Computes live spread in bps across all reachable venues and picks `best_exchange`
     (`"BINANCE" | "OKX" | "BYBIT"`).
2. Open-Market-Only TradFi Batch Polling:
   - Reuses `market_feed.quotes` for active core pairs and polls Yahoo v7/v8 quotes ONLY
     when `evaluate_market_schedule(sym).market_open == True` with rate-limit cooldowns.
3. Zero Synthetic Candle Caching:
   - `fetch_real_pool_candles` fetches strictly genuine exchange/provider OHLCV bars and
     stores them in `candle_vault` ONLY when real provider bars were returned (`len >= 25`).
     Synthetic fallback bars are NEVER generated or cached here!
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import logging
import time
from typing import Any

import httpx

from app.brain.candle_vault import candle_vault
from app.database import ring_store
from app.market.feed import market_feed
from app.market.instruments import (
    INSTRUMENTS,
    POOL_80_EXCHANGE_ROUTING,
    POOL_80_INSTRUMENTS,
    get_instrument,
    get_pool_routing,
)
from app.market.providers.base import aggregate_bars, normalize_timeframe, resample_5m_to_10m
from app.market.schedule import evaluate_market_schedule

logger = logging.getLogger("quantum_edge.pool.collector")

BINANCE_TICKER_URLS = (
    "https://data-api.binance.vision/api/v3/ticker/24hr",
    "https://api.binance.com/api/v3/ticker/24hr",
)
BINANCE_KLINES_URLS = (
    "https://data-api.binance.vision/api/v3/klines",
    "https://api.binance.com/api/v3/klines",
)
OKX_TICKERS_URL = "https://www.okx.com/api/v5/market/tickers?instType=SWAP"
OKX_SPOT_TICKERS_URL = "https://www.okx.com/api/v5/market/tickers?instType=SPOT"
OKX_CANDLES_URL = "https://www.okx.com/api/v5/market/candles"
BYBIT_TICKERS_URL = "https://api.bybit.com/v5/market/tickers?category=linear"
BYBIT_KLINE_URL = "https://api.bybit.com/v5/market/kline"

YAHOO_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124.0 Safari/537.36",
    "Accept": "application/json",
}


@dataclass
class PoolTickerSnapshot:
    symbol: str
    price: float = 0.0
    bid: float = 0.0
    ask: float = 0.0
    change_24h_pct: float = 0.0
    volume_24h_usd: float = 0.0
    spread_bps: float = 0.0
    best_exchange: str = "BINANCE"
    venues_online: list[str] = field(default_factory=list)
    venue_spreads_bps: dict[str, float] = field(default_factory=dict)
    market_open: bool = True
    updated_ts: float = 0.0


def _safe_float(v: Any, default: float = 0.0) -> float:
    if v is None or v == "":
        return default
    try:
        out = float(v)
        return out if out == out else default
    except (TypeError, ValueError):
        return default


def _compute_spread_bps(bid: float, ask: float, mid: float, fallback_bps: float = 2.5) -> float:
    if bid > 0 and ask >= bid and mid > 0:
        bps = ((ask - bid) / mid) * 10000.0
        return round(max(0.1, min(250.0, bps)), 2)
    return fallback_bps


class MultiExchangePoolCollector:
    """Memory-bounded batch ticker & genuine OHLCV collector for the 80-Pair Pool."""

    CRYPTO_TTL_SEC = 12.0
    TRADFI_TTL_SEC = 45.0

    def __init__(self) -> None:
        self.tickers: dict[str, PoolTickerSnapshot] = {}
        self.exchanges_online: set[str] = set()
        self._last_crypto_sync_ts: float = 0.0
        self._last_tradfi_sync_ts: float = 0.0
        self._lock = asyncio.Lock()

        # Reverse lookup maps built once at boot (O(1) memory, zero allocations per tick)
        self._binance_to_sym: dict[str, str] = {}
        self._okx_swap_to_sym: dict[str, str] = {}
        self._okx_spot_to_sym: dict[str, str] = {}
        self._bybit_to_sym: dict[str, tuple[str, float]] = {}

        for sym, route in POOL_80_EXCHANGE_ROUTING.items():
            spec = POOL_80_INSTRUMENTS[sym]
            sched = evaluate_market_schedule(sym)
            default_venue = "BINANCE" if spec.asset_class == "CRYPTO" else "TRADFI"
            self.tickers[sym] = PoolTickerSnapshot(
                symbol=sym,
                best_exchange=default_venue,
                market_open=sched.market_open,
            )
            if route.get("pool_group") == "CRYPTO_50":
                self._binance_to_sym[str(route["binance_symbol"])] = sym
                self._okx_swap_to_sym[str(route["okx_inst_id"])] = sym
                self._okx_spot_to_sym[str(route["okx_spot_id"])] = sym
                self._bybit_to_sym[str(route["bybit_symbol"])] = (
                    sym,
                    float(route.get("bybit_divisor", 1.0) or 1.0),
                )

    def sync_from_core_feed(self, now_ts: float | None = None) -> None:
        """Zero-network fast sync from `market_feed.quotes` for already-streaming pairs."""
        now = now_ts if now_ts is not None else time.time()
        for sym, q in list(market_feed.quotes.items()):
            if sym not in POOL_80_INSTRUMENTS or q is None:
                continue
            spec = POOL_80_INSTRUMENTS[sym]
            sched = evaluate_market_schedule(sym, now_ts=now)
            px = _safe_float(getattr(q, "price", 0.0))
            if px <= 0:
                continue
            bid = _safe_float(getattr(q, "bid", 0.0), px)
            ask = _safe_float(getattr(q, "ask", 0.0), px)
            chg = _safe_float(getattr(q, "change_pct", 0.0))
            vol = _safe_float(getattr(q, "volume_24h", 0.0))
            spr_bps = _compute_spread_bps(
                bid,
                ask,
                px,
                fallback_bps=1.8 if spec.asset_class == "CRYPTO" else 3.2,
            )
            snap = self.tickers.get(sym) or PoolTickerSnapshot(symbol=sym)
            snap.price = px
            snap.bid = bid
            snap.ask = ask
            if chg != 0.0 or snap.change_24h_pct == 0.0:
                snap.change_24h_pct = round(chg, 2)
            if vol > 0:
                snap.volume_24h_usd = round(vol, 2)
            snap.spread_bps = spr_bps
            snap.market_open = sched.market_open
            if spec.asset_class != "CRYPTO":
                snap.best_exchange = "TRADFI"
                if "TRADFI" not in snap.venues_online:
                    snap.venues_online.append("TRADFI")
            snap.updated_ts = now
            self.tickers[sym] = snap

    async def refresh_crypto_50_batch(self, force: bool = False) -> int:
        """
        Single multiplexed batch fetch across Binance + OKX + Bybit for all 50 cryptos.
        Updates best-venue routing (`best_exchange`) by lowest spread bps + liquidity.
        """
        now = time.time()
        if not force and (now - self._last_crypto_sync_ts) < self.CRYPTO_TTL_SEC:
            return sum(
                1
                for s in self.tickers.values()
                if s.price > 0 and POOL_80_INSTRUMENTS[s.symbol].asset_class == "CRYPTO"
            )

        async with self._lock:
            now = time.time()
            if not force and (now - self._last_crypto_sync_ts) < self.CRYPTO_TTL_SEC:
                return sum(
                    1
                    for s in self.tickers.values()
                    if s.price > 0 and POOL_80_INSTRUMENTS[s.symbol].asset_class == "CRYPTO"
                )

            venue_quotes: dict[str, dict[str, dict[str, float]]] = {}
            async with httpx.AsyncClient(timeout=6.5, headers=YAHOO_HEADERS) as client:
                b_task = asyncio.create_task(self._fetch_binance_batch(client))
                o_task = asyncio.create_task(self._fetch_okx_batch(client))
                y_task = asyncio.create_task(self._fetch_bybit_batch(client))
                b_res, o_res, y_res = await asyncio.gather(b_task, o_task, y_task, return_exceptions=True)

            if isinstance(b_res, dict) and b_res:
                self.exchanges_online.add("BINANCE")
                for sym, d in b_res.items():
                    venue_quotes.setdefault(sym, {})["BINANCE"] = d
            if isinstance(o_res, dict) and o_res:
                self.exchanges_online.add("OKX")
                for sym, d in o_res.items():
                    venue_quotes.setdefault(sym, {})["OKX"] = d
            if isinstance(y_res, dict) and y_res:
                self.exchanges_online.add("BYBIT")
                for sym, d in y_res.items():
                    venue_quotes.setdefault(sym, {})["BYBIT"] = d

            updated = 0
            ts_now = time.time()
            for sym, vmap in venue_quotes.items():
                if not vmap:
                    continue
                # Pick venue with tightest positive spread bps (tie-break by highest 24h USD volume)
                best_v, best_d = min(
                    vmap.items(),
                    key=lambda kv: (kv[1]["spread_bps"], -kv[1]["volume_usd"]),
                )
                total_vol = sum(d["volume_usd"] for d in vmap.values())
                snap = self.tickers.get(sym) or PoolTickerSnapshot(symbol=sym)
                snap.price = best_d["price"]
                snap.bid = best_d["bid"]
                snap.ask = best_d["ask"]
                snap.change_24h_pct = round(best_d["change_pct"], 2)
                snap.volume_24h_usd = round(total_vol, 2)
                snap.spread_bps = best_d["spread_bps"]
                snap.best_exchange = best_v
                snap.venues_online = sorted(vmap.keys())
                snap.venue_spreads_bps = {k: round(v["spread_bps"], 2) for k, v in vmap.items()}
                snap.market_open = True
                snap.updated_ts = ts_now
                self.tickers[sym] = snap
                updated += 1

                # Keep non-core crypto quote available in `market_feed.quotes` if user opens its chart
                if sym not in INSTRUMENTS and best_d["price"] > 0:
                    from app.market.providers.base import Quote

                    market_feed.owner.setdefault(sym, "binance")
                    market_feed.quotes[sym] = Quote(
                        symbol=sym,
                        price=best_d["price"],
                        bid=best_d["bid"],
                        ask=best_d["ask"],
                        change_pct=best_d["change_pct"],
                        volume_24h=total_vol,
                        quote_ts=ts_now,
                        received_ts=ts_now,
                        provider="binance",
                        provider_label=f"{best_v} Havuz",
                        provider_symbol=sym.replace("/", ""),
                        is_fallback=False,
                        is_spot=True,
                    )

            self._last_crypto_sync_ts = ts_now
            return updated

    async def _fetch_binance_batch(self, client: httpx.AsyncClient) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for url in BINANCE_TICKER_URLS:
            try:
                r = await client.get(url)
                if r.status_code != 200:
                    continue
                arr = r.json()
                if not isinstance(arr, list):
                    continue
                for item in arr:
                    bsym = str(item.get("symbol", ""))
                    sym = self._binance_to_sym.get(bsym)
                    if not sym:
                        continue
                    px = _safe_float(item.get("lastPrice"))
                    if px <= 0:
                        continue
                    bid = _safe_float(item.get("bidPrice"), px)
                    ask = _safe_float(item.get("askPrice"), px)
                    vol_usd = _safe_float(item.get("quoteVolume"))
                    chg = _safe_float(item.get("priceChangePercent"))
                    out[sym] = {
                        "price": px,
                        "bid": bid if bid > 0 else px,
                        "ask": ask if ask > 0 else px,
                        "change_pct": chg,
                        "volume_usd": vol_usd,
                        "spread_bps": _compute_spread_bps(bid, ask, px, 1.5),
                    }
                if out:
                    return out
            except Exception:
                continue
        return out

    async def _fetch_okx_batch(self, client: httpx.AsyncClient) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for url, mapping in ((OKX_TICKERS_URL, self._okx_swap_to_sym), (OKX_SPOT_TICKERS_URL, self._okx_spot_to_sym)):
            try:
                r = await client.get(url)
                if r.status_code != 200:
                    continue
                rows = (r.json() or {}).get("data") or []
                for item in rows:
                    inst_id = str(item.get("instId", ""))
                    sym = mapping.get(inst_id)
                    if not sym or sym in out:
                        continue
                    px = _safe_float(item.get("last"))
                    if px <= 0:
                        continue
                    bid = _safe_float(item.get("bidPx"), px)
                    ask = _safe_float(item.get("askPx"), px)
                    open24 = _safe_float(item.get("open24h"), px)
                    chg = ((px - open24) / open24 * 100.0) if open24 > 0 else 0.0
                    vol_ccy = _safe_float(item.get("volCcy24h"))
                    vol_usd = vol_ccy * px if "SWAP" in url and vol_ccy < 1e9 else vol_ccy
                    out[sym] = {
                        "price": px,
                        "bid": bid if bid > 0 else px,
                        "ask": ask if ask > 0 else px,
                        "change_pct": chg,
                        "volume_usd": max(0.0, vol_usd),
                        "spread_bps": _compute_spread_bps(bid, ask, px, 1.8),
                    }
            except Exception:
                continue
        return out

    async def _fetch_bybit_batch(self, client: httpx.AsyncClient) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        try:
            r = await client.get(BYBIT_TICKERS_URL)
            if r.status_code != 200:
                return out
            rows = ((r.json() or {}).get("result") or {}).get("list") or []
            for item in rows:
                bsym = str(item.get("symbol", ""))
                hit = self._bybit_to_sym.get(bsym)
                if not hit:
                    continue
                sym, divisor = hit
                div = divisor if divisor > 0 else 1.0
                px = _safe_float(item.get("lastPrice")) / div
                if px <= 0:
                    continue
                bid = _safe_float(item.get("bid1Price"), px * div) / div
                ask = _safe_float(item.get("ask1Price"), px * div) / div
                chg = _safe_float(item.get("price24hPcnt")) * 100.0
                vol_usd = _safe_float(item.get("turnover24h"))
                out[sym] = {
                    "price": px,
                    "bid": bid if bid > 0 else px,
                    "ask": ask if ask > 0 else px,
                    "change_pct": chg,
                    "volume_usd": vol_usd,
                    "spread_bps": _compute_spread_bps(bid, ask, px, 1.9),
                }
        except Exception:
            pass
        return out

    async def refresh_tradfi_30_batch(self, force: bool = False, now_ts: float | None = None) -> int:
        """
        Polls the 30 TradFi instruments strictly when `market_open == True` (with 45s rate-limit guard).
        Always syncs core `market_feed.quotes` first without network overhead.
        """
        now = now_ts if now_ts is not None else time.time()
        self.sync_from_core_feed(now_ts=now)

        tradfi_syms = [
            sym
            for sym, spec in POOL_80_INSTRUMENTS.items()
            if spec.asset_class != "CRYPTO"
        ]
        open_syms: list[str] = []
        for sym in tradfi_syms:
            sched = evaluate_market_schedule(sym, now_ts=now)
            snap = self.tickers.get(sym)
            if snap is not None:
                snap.market_open = sched.market_open
                # Seed last cached vault close price on weekends if price is still 0.0 (display-only, never writes fake bars)
                if snap.price <= 0:
                    v_bars = candle_vault.get_bars_sync(sym, "1h", limit=2) or candle_vault.get_bars_sync(sym, "15m", limit=2)
                    if v_bars:
                        snap.price = float(v_bars[-1]["close"])
                        snap.bid = snap.price
                        snap.ask = snap.price
            if sched.market_open:
                open_syms.append(sym)

        if not open_syms:
            return 0
        if not force and (now - self._last_tradfi_sync_ts) < self.TRADFI_TTL_SEC:
            return len(open_syms)

        # Only network-poll open non-core TradFi pairs (or core pairs missing quotes)
        need_poll = [s for s in open_syms if s not in INSTRUMENTS or self.tickers[s].price <= 0]
        if not need_poll:
            self._last_tradfi_sync_ts = now
            return len(open_syms)

        updated = 0
        yahoo_pairs = [(s, str(POOL_80_EXCHANGE_ROUTING[s].get("yahoo_symbol", s))) for s in need_poll]
        yahoo_csv = ",".join(y for _, y in yahoo_pairs)
        async with httpx.AsyncClient(timeout=6.5, headers=YAHOO_HEADERS) as client:
            try:
                r = await client.get(f"https://query1.finance.yahoo.com/v7/finance/quote?symbols={yahoo_csv}")
                if r.status_code == 200:
                    results = ((r.json() or {}).get("quoteResponse") or {}).get("result") or []
                    by_y = {str(it.get("symbol", "")): it for it in results}
                    for sym, ysym in yahoo_pairs:
                        it = by_y.get(ysym)
                        if not it:
                            continue
                        px = _safe_float(it.get("regularMarketPrice"))
                        if px <= 0:
                            continue
                        bid = _safe_float(it.get("bid"), px)
                        ask = _safe_float(it.get("ask"), px)
                        chg = _safe_float(it.get("regularMarketChangePercent"))
                        vol = _safe_float(it.get("regularMarketVolume")) * (1.0 if px < 10 else px * 0.05)
                        snap = self.tickers[sym]
                        snap.price = px
                        snap.bid = bid if bid > 0 else px
                        snap.ask = ask if ask > 0 else px
                        snap.change_24h_pct = round(chg, 2)
                        snap.volume_24h_usd = round(max(0.0, vol), 2)
                        snap.spread_bps = _compute_spread_bps(bid, ask, px, 3.2)
                        snap.best_exchange = "TRADFI"
                        snap.venues_online = ["TRADFI"]
                        snap.market_open = True
                        snap.updated_ts = now
                        self.exchanges_online.add("TRADFI")
                        updated += 1
            except Exception:
                pass

        self._last_tradfi_sync_ts = now
        return updated

    async def fetch_real_pool_candles(
        self,
        symbol: str,
        timeframe: str = "15m",
        limit: int = 500,
        allow_network: bool = True,
    ) -> tuple[list[dict[str, Any]], str]:
        """
        Returns `(bars, source)` for any of the 80 Pool symbols using ONLY real market bars:
          1. `candle_vault` if fresh (`<= 45 min` old or market closed with `>= 80` bars)
          2. `ring_store` if already populated
          3. Real Exchange / Provider REST (`Binance` -> `OKX` -> `Bybit` for Crypto; `Yahoo v8` for TradFi),
             persisting genuine bars into `candle_vault` (`store_bars_sync`)!
        NEVER generates or caches synthetic candles!
        """
        spec = get_instrument(symbol)
        sym = spec.symbol
        tf = normalize_timeframe(timeframe, default="15m")

        if tf == "10m":
            vault_10m = await asyncio.to_thread(candle_vault.get_bars_sync, sym, "10m", limit)
            sched_10m = evaluate_market_schedule(sym)
            now_10m = time.time()
            if len(vault_10m) >= 80:
                age_10m = now_10m - float(vault_10m[-1]["time"])
                if not allow_network or (not sched_10m.market_open) or age_10m <= 540:
                    return vault_10m[-limit:], "VAULT_REAL"
            bars_5m, src_5m = await self.fetch_real_pool_candles(
                sym, "5m", limit=min(1000, limit * 2 + 6), allow_network=allow_network
            )
            real_5m = [b for b in bars_5m if not b.get("synthetic")]
            bars_10m = resample_5m_to_10m(real_5m)
            if len(bars_10m) >= 25:
                await asyncio.to_thread(candle_vault.store_bars_sync, sym, "10m", bars_10m, f"{src_5m}_2X5M")
                return bars_10m[-limit:], f"{src_5m}_2X5M"
            return (vault_10m or bars_10m)[-limit:], "VAULT_REAL" if (vault_10m or bars_10m) else "UNAVAILABLE"

        vault_bars = await asyncio.to_thread(candle_vault.get_bars_sync, sym, tf, limit)
        sched = evaluate_market_schedule(sym)
        now = time.time()
        fresh_ttl = 180 if tf == "1m" else (480 if tf == "5m" else (1500 if tf == "30m" else 2700))
        if len(vault_bars) >= (30 if tf == "1m" else 80):
            age_sec = now - float(vault_bars[-1]["time"])
            if not allow_network or (not sched.market_open) or age_sec <= fresh_ttl:
                return vault_bars[-limit:], "VAULT_REAL"

        ring_bars = ring_store.get_candles(sym, tf)
        if len(ring_bars) >= (30 if tf == "1m" else 80) and not allow_network:
            return ring_bars[-limit:], "RING_REAL"

        if not allow_network:
            return (vault_bars or ring_bars)[-limit:], "CACHE_REAL" if (vault_bars or ring_bars) else "EMPTY"

        route = get_pool_routing(sym)
        fetched: list[dict[str, Any]] = []
        source_tag = "NONE"

        async with httpx.AsyncClient(timeout=7.5, headers=YAHOO_HEADERS) as client:
            if spec.asset_class == "CRYPTO":
                fetched, source_tag = await self._fetch_crypto_klines(client, sym, route, tf, limit)
            else:
                fetched, source_tag = await self._fetch_yahoo_klines(client, sym, route, tf, limit)

        if len(fetched) >= 25:
            await asyncio.to_thread(candle_vault.store_bars_sync, sym, tf, fetched, source_tag)
            # Update ticker last price from latest real candle if ticker had no quote yet
            snap = self.tickers.get(sym)
            if snap is not None and snap.price <= 0:
                snap.price = float(fetched[-1]["close"])
                snap.bid = snap.price
                snap.ask = snap.price
                snap.updated_ts = now
            return fetched[-limit:], source_tag

        fallback_real = vault_bars if len(vault_bars) >= len(ring_bars) else ring_bars
        return fallback_real[-limit:], "VAULT_REAL" if fallback_real else "UNAVAILABLE"

    async def _fetch_crypto_klines(
        self,
        client: httpx.AsyncClient,
        sym: str,
        route: dict[str, Any],
        tf: str,
        limit: int,
    ) -> tuple[list[dict[str, Any]], str]:
        bsym = str(route.get("binance_symbol") or sym.replace("/", ""))
        capped = min(1000, max(100, limit))
        # 1. Binance Vision / Global Spot Klines (`1m`, `5m`, `15m`, `30m`, `1h`, `4h`, `1d` native)
        for base_url in BINANCE_KLINES_URLS:
            try:
                r = await client.get(base_url, params={"symbol": bsym, "interval": tf, "limit": capped})
                if r.status_code == 200:
                    raw = r.json()
                    if isinstance(raw, list) and len(raw) >= 25:
                        now_ms = int(time.time() * 1000)
                        bars = [
                            {
                                "time": int(row[0]) // 1000,
                                "open": float(row[1]),
                                "high": float(row[2]),
                                "low": float(row[3]),
                                "close": float(row[4]),
                                "volume": float(row[5]),
                                "taker_buy_vol": float(row[9]) if len(row) > 9 and row[9] is not None else None,
                                "is_closed": int(row[6]) <= now_ms if len(row) > 6 else True,
                            }
                            for row in raw
                            if float(row[4]) > 0
                        ]
                        if len(bars) >= 25:
                            self.exchanges_online.add("BINANCE")
                            return bars, "BINANCE"
            except Exception:
                continue

        # 2. OKX Candles Fallback (`1m`, `5m`, `15m`, `30m`, `1H`, `4H`, `1Dutc` native)
        okx_bar_map = {
            "1m": "1m",
            "5m": "5m",
            "15m": "15m",
            "30m": "30m",
            "1h": "1H",
            "4h": "4H",
            "1d": "1Dutc",
        }
        okx_id = str(route.get("okx_inst_id") or f"{sym.split('/')[0]}-USDT-SWAP")
        try:
            r = await client.get(
                OKX_CANDLES_URL,
                params={"instId": okx_id, "bar": okx_bar_map.get(tf, "15m"), "limit": min(300, capped)},
            )
            if r.status_code == 200:
                rows = (r.json() or {}).get("data") or []
                if len(rows) >= 25:
                    bars = [
                        {
                            "time": int(row[0]) // 1000,
                            "open": float(row[1]),
                            "high": float(row[2]),
                            "low": float(row[3]),
                            "close": float(row[4]),
                            "volume": float(row[5]),
                        }
                        for row in reversed(rows)
                        if float(row[4]) > 0
                    ]
                    if len(bars) >= 25:
                        self.exchanges_online.add("OKX")
                        return bars, "OKX"
        except Exception:
            pass

        # 3. Bybit Linear Klines Fallback (`1`, `5`, `15`, `30`, `60`, `240`, `D` native)
        byb_tf_map = {
            "1m": "1",
            "5m": "5",
            "15m": "15",
            "30m": "30",
            "1h": "60",
            "4h": "240",
            "1d": "D",
        }
        byb_sym = str(route.get("bybit_symbol") or bsym)
        div = float(route.get("bybit_divisor", 1.0) or 1.0)
        try:
            r = await client.get(
                BYBIT_KLINE_URL,
                params={
                    "category": "linear",
                    "symbol": byb_sym,
                    "interval": byb_tf_map.get(tf, "15"),
                    "limit": min(500, capped),
                },
            )
            if r.status_code == 200:
                rows = (((r.json() or {}).get("result") or {}).get("list")) or []
                if len(rows) >= 25:
                    bars = [
                        {
                            "time": int(row[0]) // 1000,
                            "open": float(row[1]) / div,
                            "high": float(row[2]) / div,
                            "low": float(row[3]) / div,
                            "close": float(row[4]) / div,
                            "volume": float(row[5]),
                        }
                        for row in reversed(rows)
                        if float(row[4]) > 0
                    ]
                    if len(bars) >= 25:
                        self.exchanges_online.add("BYBIT")
                        return bars, "BYBIT"
        except Exception:
            pass

        return [], "NONE"

    async def _fetch_yahoo_klines(
        self,
        client: httpx.AsyncClient,
        sym: str,
        route: dict[str, Any],
        tf: str,
        limit: int,
    ) -> tuple[list[dict[str, Any]], str]:
        ysym = str(route.get("yahoo_symbol") or sym)
        if tf == "1m":
            interval, rng = "1m", "7d"
        elif tf == "5m":
            interval, rng = "5m", "1mo"
        elif tf == "15m":
            interval, rng = "15m", "1mo"
        elif tf == "30m":
            interval, rng = "30m", "1mo"
        elif tf in ("1h", "4h"):
            interval, rng = "60m", "3mo"
        else:
            interval, rng = "1d", "1y"
        try:
            url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ysym}"
            r = await client.get(url, params={"range": rng, "interval": interval, "includePrePost": "false"})
            if r.status_code != 200:
                return [], "NONE"
            res_list = ((r.json() or {}).get("chart") or {}).get("result") or []
            if not res_list:
                return [], "NONE"
            node = res_list[0]
            timestamps = node.get("timestamp") or []
            quote = ((node.get("indicators") or {}).get("quote") or [{}])[0]
            opens = quote.get("open") or []
            highs = quote.get("high") or []
            lows = quote.get("low") or []
            closes = quote.get("close") or []
            vols = quote.get("volume") or []
            bars: list[dict[str, Any]] = []
            seen_ts: set[int] = set()
            for idx, ts_raw in enumerate(timestamps):
                if idx >= len(closes) or closes[idx] is None or opens[idx] is None:
                    continue
                t_int = int(ts_raw)
                if t_int in seen_ts:
                    continue
                cl = float(closes[idx])
                op = float(opens[idx])
                hi = float(highs[idx] if highs[idx] is not None else max(op, cl))
                lo = float(lows[idx] if lows[idx] is not None else min(op, cl))
                vl = float(vols[idx] if idx < len(vols) and vols[idx] is not None else 0.0)
                if cl <= 0 or op <= 0:
                    continue
                seen_ts.add(t_int)
                bars.append({"time": t_int, "open": op, "high": hi, "low": lo, "close": cl, "volume": vl})
            bars.sort(key=lambda b: b["time"])
            if tf == "4h" and bars:
                bars = aggregate_bars(bars, 14400)
            if len(bars) >= 25:
                self.exchanges_online.add("TRADFI")
                return bars[-limit:], "TRADFI"
        except Exception:
            pass
        return [], "NONE"


multi_exchange_collector = MultiExchangePoolCollector()
