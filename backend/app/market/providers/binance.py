"""Binance real-time crypto feed: public WebSocket (ticker + kline streams) and REST kline history.

Venue order: Binance global first, then Binance.US (Binance global blocks US-region servers).
No API key required. Funding rate / open interest come from Binance USDⓈ-M futures when reachable;
when not reachable they are reported as unavailable (None), never invented.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import TYPE_CHECKING, Any

import httpx
import websockets

from app.market.instruments import INSTRUMENTS
from app.market.providers.base import MIN_HISTORY_BARS, TIMEFRAME_SECONDS, ProviderHealth, Quote

if TYPE_CHECKING:
    from app.market.feed import MarketDataFeed

VENUES: list[dict[str, Any]] = [
    {
        "key": "global",
        "label": "BINANCE WS",
        # Put geo-block-free `binance.vision` market-data CDN/WS FIRST so US/EU cloud hosts (Railway)
        # connect in <50ms with zero HTTP 451 timeout retries.
        "rest": ["https://data-api.binance.vision", "https://api.binance.com", "https://api1.binance.com"],
        "ws": ["wss://data-stream.binance.vision", "wss://stream.binance.com:9443"],
    },
    {
        "key": "us",
        "label": "BINANCE.US WS",
        "rest": ["https://api.binance.us"],
        "ws": ["wss://stream.binance.us:9443"],
    },
]
BYBIT_SPOT_REST = "https://api.bybit.com"
BYBIT_SPOT_WS = "wss://stream.bybit.com/v5/public/spot"
OKX_SPOT_REST = "https://www.okx.com"
OKX_SPOT_WS = "wss://ws.okx.com:8443/ws/v5/public"
FUTURES_REST = "https://fapi.binance.com"
TIMEFRAMES = list(TIMEFRAME_SECONDS.keys())


def _pair(symbol: str) -> str:
    return symbol.replace("/", "").upper()


def _okx_inst(symbol: str) -> str:
    return symbol.replace("/", "-").upper()


def _ws_label(host: str) -> str:
    if "bybit" in host:
        return "BYBIT SPOT WS"
    if "okx" in host:
        return "OKX SPOT WS"
    return "BINANCE.US WS" if "binance.us" in host else "BINANCE WS"


class BinanceProvider:
    def __init__(self, feed: "MarketDataFeed") -> None:
        self.feed = feed
        self.health = ProviderHealth(key="binance", label="BINANCE WS")
        self.symbols = [s for s, spec in INSTRUMENTS.items() if spec.asset_class == "CRYPTO"]
        self.pair_to_symbol = {_pair(s): s for s in self.symbols}
        self.rest_base: str | None = None
        self.venue: dict[str, Any] | None = None
        self.futures_ok: bool | None = None

    # ------------------------------------------------------------------ history
    async def _find_rest_venue(self, client: httpx.AsyncClient) -> None:
        for venue in VENUES:
            for base in venue["rest"]:
                try:
                    r = await client.get(f"{base}/api/v3/ping")
                    if r.status_code == 200:
                        self.rest_base = base
                        self.venue = venue
                        return
                    self.health.mark_error(f"{base} ping HTTP {r.status_code}")
                except Exception as exc:
                    self.health.mark_error(f"{base} ping {type(exc).__name__}")

    async def _load_klines(self, client: httpx.AsyncClient, symbol: str, tf: str) -> None:
        if self.rest_base:
            r = await client.get(
                f"{self.rest_base}/api/v3/klines", params={"symbol": _pair(symbol), "interval": tf, "limit": 500}
            )
            if r.status_code == 200:
                step = TIMEFRAME_SECONDS[tf]
                now_ms = int(time.time() * 1000)
                bars = [
                    {
                        "time": (int(k[0] // 1000) // step) * step,
                        "open": float(k[1]),
                        "high": float(k[2]),
                        "low": float(k[3]),
                        "close": float(k[4]),
                        "volume": float(k[5]),
                        "taker_buy_vol": float(k[9]) if len(k) > 9 and k[9] is not None else None,
                        "is_closed": int(k[6]) <= now_ms if len(k) > 6 else True,
                    }
                    for k in r.json()
                ]
                if len(bars) >= MIN_HISTORY_BARS or tf in ("1m", "1d"):
                    venue_name = "BINANCE.US" if self.venue and self.venue["key"] == "us" else "BINANCE"
                    self.feed.store_candles(symbol, tf, bars, f"{venue_name} REST")
                    if tf == "1d" and bars:
                        self.feed.set_daily_open(symbol, int(bars[-1]["time"]), float(bars[-1]["open"]), "UTC 00:00")
                return
            self.health.mark_error(f"klines {symbol} {tf}: HTTP {r.status_code}")

        # Bybit Spot REST failover
        bybit_iv = {"1m": "1", "5m": "5", "15m": "15", "1h": "60", "4h": "240", "1d": "D"}.get(tf)
        if bybit_iv:
            try:
                rb = await client.get(
                    f"{BYBIT_SPOT_REST}/v5/market/kline",
                    params={"category": "spot", "symbol": _pair(symbol), "interval": bybit_iv, "limit": 500},
                )
                if rb.status_code == 200:
                    raw_list = ((rb.json().get("result") or {}).get("list")) or []
                    step = TIMEFRAME_SECONDS[tf]
                    bars = [
                        {
                            "time": (int(int(k[0]) // 1000) // step) * step,
                            "open": float(k[1]),
                            "high": float(k[2]),
                            "low": float(k[3]),
                            "close": float(k[4]),
                            "volume": float(k[5]),
                        }
                        for k in reversed(raw_list)
                    ]
                    if bars:
                        self.feed.store_candles(symbol, tf, bars, "BYBIT SPOT REST")
                        if tf == "1d":
                            self.feed.set_daily_open(symbol, int(bars[-1]["time"]), float(bars[-1]["open"]), "UTC 00:00")
                        return
            except Exception:
                pass

    async def bootstrap(self) -> None:
        async with httpx.AsyncClient(timeout=6.0) as client:
            await self._find_rest_venue(client)
            await asyncio.gather(
                *(self._load_klines(client, s, tf) for s in self.symbols for tf in TIMEFRAMES),
                return_exceptions=True,
            )
            # Also seed initial live quote from Binance/Bybit ticker immediately
            if self.rest_base:
                try:
                    for s in self.symbols:
                        r = await client.get(f"{self.rest_base}/api/v3/ticker/bookTicker", params={"symbol": _pair(s)})
                        if r.status_code == 200:
                            d = r.json()
                            b, a = float(d["bidPrice"]), float(d["askPrice"])
                            now = time.time()
                            self.feed.update_quote(
                                Quote(
                                    symbol=s,
                                    price=(b + a) / 2.0,
                                    bid=b,
                                    ask=a,
                                    change_pct=None,
                                    volume_24h=None,
                                    quote_ts=now,
                                    received_ts=now,
                                    provider="binance",
                                    provider_label="BINANCE WS",
                                    provider_symbol=_pair(s),
                                    is_fallback=False,
                                    is_spot=True,
                                )
                            )
                except Exception:
                    pass
        self.health.detail = f"History via {self.rest_base or BYBIT_SPOT_REST}"

    # ------------------------------------------------------------------ derivatives
    async def refresh_derivatives(self) -> None:
        if self.futures_ok is False:
            return
        async with httpx.AsyncClient(timeout=4.0) as client:
            for symbol in self.symbols:
                pair = _pair(symbol)
                try:
                    r1 = await client.get(f"{FUTURES_REST}/fapi/v1/premiumIndex", params={"symbol": pair})
                    r2 = await client.get(
                        f"{FUTURES_REST}/futures/data/openInterestHist",
                        params={"symbol": pair, "period": "1h", "limit": 2},
                    )
                except Exception as exc:
                    self.futures_ok = False
                    self.health.mark_error(f"futures API unreachable ({type(exc).__name__}) — funding/OI unavailable")
                    return
                if r1.status_code in (403, 451) or r2.status_code in (403, 451):
                    self.futures_ok = False
                    self.health.mark_error("futures API geo-restricted — funding/OI unavailable")
                    return
                funding = float(r1.json().get("lastFundingRate")) if r1.status_code == 200 else None
                oi_delta = None
                if r2.status_code == 200:
                    rows = r2.json()
                    if len(rows) >= 2:
                        prev = float(rows[-2]["sumOpenInterest"])
                        last = float(rows[-1]["sumOpenInterest"])
                        oi_delta = round((last - prev) / prev * 100.0, 3) if prev else None
                now_d = time.time()
                self.feed.derivatives[symbol] = (funding, oi_delta, now_d)
                try:
                    from app.quant.crypto_orderflow import derivatives_store

                    await asyncio.to_thread(
                        derivatives_store.record_snapshot_sync,
                        symbol,
                        int(now_d),
                        funding,
                        oi_delta,
                        "BINANCE_LIVE",
                        True,
                    )
                except Exception:
                    pass
                self.futures_ok = True

    async def derivatives_loop(self) -> None:
        while True:
            try:
                await self.refresh_derivatives()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.health.mark_error(f"derivatives: {type(exc).__name__}")
            await asyncio.sleep(300.0)

    # ------------------------------------------------------------------ live websocket
    def _streams(self) -> list[str]:
        streams: list[str] = []
        for s in self.symbols:
            p = _pair(s).lower()
            streams.append(f"{p}@bookTicker")
            streams.append(f"{p}@ticker")
            streams.extend(f"{p}@kline_{tf}" for tf in TIMEFRAMES)
        return streams

    def _ws_hosts(self) -> list[str]:
        preferred = list(self.venue["ws"]) if self.venue else []
        others = [h for v in VENUES for h in v["ws"] if h not in preferred]
        return preferred + others

    def _handle(self, msg: dict[str, Any], label: str) -> None:
        data = msg.get("data") or {}
        symbol = self.pair_to_symbol.get(str(data.get("s", "")).upper())
        if not symbol:
            return
        event = data.get("e")
        now = time.time()
        # Sub-100ms real-time BBO stream (`@bookTicker` carries `u`, `s`, `b`, `a` without `e` or `e == "bookTicker"`)
        if (event is None and "b" in data and "a" in data and "u" in data) or event == "bookTicker":
            bid = float(data["b"]) if data.get("b") else None
            ask = float(data["a"]) if data.get("a") else None
            if bid and ask and ask >= bid:
                prev_q = self.feed.quotes.get(symbol)
                mid = (bid + ask) / 2.0
                # Skip duplicate BBO size-only ticks where mid/bid/ask did not move
                if (
                    prev_q is not None
                    and prev_q.bid == bid
                    and prev_q.ask == ask
                    and (now - prev_q.received_ts) < 0.20
                ):
                    return
                self.feed.update_quote(
                    Quote(
                        symbol=symbol,
                        price=mid,
                        bid=bid,
                        ask=ask,
                        change_pct=prev_q.change_pct if prev_q else None,
                        volume_24h=prev_q.volume_24h if prev_q else None,
                        quote_ts=float(data.get("E", now * 1000)) / 1000.0,
                        received_ts=now,
                        provider="binance",
                        provider_label=label,
                        provider_symbol=str(data["s"]),
                    )
                )
                self.health.mark_ok()
            return
        if event in ("24hrTicker", "24hrMiniTicker"):
            bid = float(data["b"]) if data.get("b") else None
            ask = float(data["a"]) if data.get("a") else None
            prev_q = self.feed.quotes.get(symbol)
            self.feed.update_quote(
                Quote(
                    symbol=symbol,
                    price=float(data["c"]),
                    bid=bid if bid else (prev_q.bid if prev_q else None),
                    ask=ask if ask else (prev_q.ask if prev_q else None),
                    change_pct=float(data["P"]) if data.get("P") is not None else (prev_q.change_pct if prev_q else None),
                    volume_24h=float(data["q"]) if data.get("q") is not None else (prev_q.volume_24h if prev_q else None),
                    quote_ts=float(data.get("E", now * 1000)) / 1000.0,
                    received_ts=now,
                    provider="binance",
                    provider_label=label,
                    provider_symbol=str(data["s"]),
                )
            )
            self.health.mark_ok()
        elif event == "kline":
            k = data.get("k") or {}
            tf = k.get("i")
            if tf in TIMEFRAME_SECONDS:
                step = TIMEFRAME_SECONDS[tf]
                t_sec = (int(k["t"] // 1000) // step) * step
                open_px = float(k["o"])
                if tf == "1d":
                    self.feed.set_daily_open(symbol, t_sec, open_px, "UTC 00:00")
                self.feed.upsert_candle(
                    symbol,
                    tf,
                    {
                        "time": t_sec,
                        "open": open_px,
                        "high": float(k["h"]),
                        "low": float(k["l"]),
                        "close": float(k["c"]),
                        "volume": float(k["v"]),
                        "taker_buy_vol": float(k["V"]) if k.get("V") is not None else None,
                        "is_closed": bool(k.get("x", False)),
                    },
                )

    async def _run_bybit_failover(self) -> None:
        args = [f"tickers.{_pair(s)}" for s in self.symbols]
        try:
            async with websockets.connect(BYBIT_SPOT_WS, open_timeout=6, ping_interval=20, ping_timeout=20) as ws:
                await ws.send(json.dumps({"op": "subscribe", "args": args}))
                self.health.label = "BYBIT SPOT WS"
                self.health.mark_ok(f"{BYBIT_SPOT_WS} · failover spot")
                async for raw in ws:
                    msg = json.loads(raw)
                    topic = str(msg.get("topic", ""))
                    if not topic.startswith("tickers."):
                        continue
                    d = msg.get("data") or {}
                    sym = self.pair_to_symbol.get(str(d.get("symbol", "")).upper())
                    if not sym or not d.get("lastPrice"):
                        continue
                    now = time.time()
                    px = float(d["lastPrice"])
                    bid = float(d["bid1Price"]) if d.get("bid1Price") else None
                    ask = float(d["ask1Price"]) if d.get("ask1Price") else None
                    self.feed.update_quote(
                        Quote(
                            symbol=sym,
                            price=px,
                            bid=bid,
                            ask=ask,
                            change_pct=None,
                            volume_24h=float(d["turnover24h"]) if d.get("turnover24h") else None,
                            quote_ts=float(msg.get("ts", now * 1000)) / 1000.0,
                            received_ts=now,
                            provider="binance",
                            provider_label="BYBIT SPOT WS",
                            provider_symbol=_pair(sym),
                            is_fallback=False,
                            is_spot=True,
                        )
                    )
                    self.health.mark_ok()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.health.mark_down(f"Bybit failover: {type(exc).__name__}")

    async def _run_okx_failover(self) -> None:
        args = [{"channel": "tickers", "instId": _okx_inst(s)} for s in self.symbols]
        okx_map = {_okx_inst(s): s for s in self.symbols}
        try:
            async with websockets.connect(OKX_SPOT_WS, open_timeout=6, ping_interval=20, ping_timeout=20) as ws:
                await ws.send(json.dumps({"op": "subscribe", "args": args}))
                self.health.label = "OKX SPOT WS"
                self.health.mark_ok(f"{OKX_SPOT_WS} · failover spot")
                async for raw in ws:
                    msg = json.loads(raw)
                    rows = msg.get("data") or []
                    if not rows:
                        continue
                    for d in rows:
                        sym = okx_map.get(str(d.get("instId", "")).upper())
                        if not sym or not d.get("last"):
                            continue
                        now = time.time()
                        sod = d.get("sodUtc0")
                        if sod:
                            day_epoch = (int(now) // 86400) * 86400
                            self.feed.set_daily_open(sym, day_epoch, float(sod), "UTC 00:00")
                        self.feed.update_quote(
                            Quote(
                                symbol=sym,
                                price=float(d["last"]),
                                bid=float(d["bidPx"]) if d.get("bidPx") else None,
                                ask=float(d["askPx"]) if d.get("askPx") else None,
                                change_pct=None,
                                volume_24h=float(d["volCcy24h"]) if d.get("volCcy24h") else None,
                                quote_ts=float(d.get("ts", now * 1000)) / 1000.0,
                                received_ts=now,
                                provider="binance",
                                provider_label="OKX SPOT WS",
                                provider_symbol=str(d.get("instId", sym)),
                                is_fallback=False,
                                is_spot=True,
                            )
                        )
                        self.health.mark_ok()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.health.mark_down(f"OKX failover: {type(exc).__name__}")

    async def run(self) -> None:
        streams = self._streams()
        backoff = 1.0
        while True:
            connected_any = False
            for host in self._ws_hosts():
                url = f"{host}/stream?streams={'/'.join(streams)}"
                label = _ws_label(host)
                try:
                    async with websockets.connect(
                        url, open_timeout=8, ping_interval=20, ping_timeout=20, max_size=2**22
                    ) as ws:
                        connected_any = True
                        self.health.label = label
                        self.health.mark_ok(f"{host} · {len(streams)} streams")
                        backoff = 1.0
                        async for raw in ws:
                            self._handle(json.loads(raw), label)
                    self.health.mark_down(f"{host}: stream closed by server")
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    self.health.mark_down(f"{host}: {type(exc).__name__} {str(exc)[:120]}")
            if not connected_any:
                await self._run_bybit_failover()
                await self._run_okx_failover()
            await asyncio.sleep(min(backoff, 30.0))
            backoff = min(backoff * 2.0, 30.0)
