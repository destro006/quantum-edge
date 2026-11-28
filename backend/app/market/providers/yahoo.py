"""Yahoo Finance real market data (no API key): live quotes + OHLCV candles for gold, silver, FX and indices.

Quotes are polled from the v8 chart endpoint (regularMarketPrice / regularMarketTime) every few seconds.
Yahoo publishes no bid/ask for these instruments, so spreads are flagged as *estimated* broker spreads.
CME futures (GC=F, SI=F, NQ=F, YM=F) are delayed by Yahoo — the feed reports them as DELAYED by measuring
the real quote age, never by pretending they are live.
"""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING, Any, Optional

import httpx

from app.market.providers.base import MIN_HISTORY_BARS, ProviderHealth, Quote, aggregate_bars
from app.utils.fast_json import create_shared_http_client

if TYPE_CHECKING:
    from app.market.feed import MarketDataFeed

YAHOO_SYMBOLS: dict[str, str] = {
    "EURUSD": "EURUSD=X",
    "GBPUSD": "GBPUSD=X",
    "USDJPY": "JPY=X",
    "GBPJPY": "GBPJPY=X",
    "AUDUSD": "AUDUSD=X",
    "USDCAD": "CAD=X",
    "EURJPY": "EURJPY=X",
    "NAS100": "^NDX",
    "US30": "^DJI",
    # Futures kept strictly out of primary routing (emergency history seed only):
    "XAUUSD": "GC=F",
    "XAGUSD": "SI=F",
}
# Used only to backfill crypto candle history when Binance REST is unreachable (live ticks stay on Binance WS)
YAHOO_CRYPTO_HISTORY: dict[str, str] = {
    "BTC/USDT": "BTC-USD",
    "ETH/USDT": "ETH-USD",
    "SOL/USDT": "SOL-USD",
    "BNB/USDT": "BNB-USD",
    "XRP/USDT": "XRP-USD",
    "DOGE/USDT": "DOGE-USD",
}
DXY_SYMBOL = "DX-Y.NYB"
BASES = ["https://query1.finance.yahoo.com", "https://query2.finance.yahoo.com"]
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept": "application/json",
}
QUOTE_INTERVAL_SEC = 4.0
CANDLE_REFRESH_SEC = 60.0
HOURLY_REFRESH_SEC = 900.0


class YahooProvider:
    def __init__(self, feed: "MarketDataFeed") -> None:
        self.feed = feed
        self.health = ProviderHealth(key="yahoo", label="YFINANCE")
        self._base_idx = 0
        self._backoff_until = 0.0
        self._sem = asyncio.Semaphore(6)
        self._last_candle_refresh = 0.0
        self._last_hourly_refresh = 0.0
        self._last_dxy = 0.0
        self._client: httpx.AsyncClient | None = None

    def _get_shared_client(self, timeout: float = 3.5) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = create_shared_http_client(
                timeout=timeout,
                max_keepalive_connections=20,
                max_connections=40,
                follow_redirects=True,
            )
        return self._client

    async def close(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    def owned_symbols(self) -> list[str]:
        return [s for s in YAHOO_SYMBOLS if self.feed.owner.get(s) == "yahoo"]

    async def _chart(
        self, client: httpx.AsyncClient, ysym: str, interval: str, rng: str
    ) -> Optional[dict[str, Any]]:
        if time.time() < self._backoff_until:
            return None
        async with self._sem:
            base = BASES[self._base_idx % len(BASES)]
            try:
                r = await client.get(
                    f"{base}/v8/finance/chart/{ysym}", params={"interval": interval, "range": rng}, headers=HEADERS
                )
            except Exception as exc:
                self._base_idx += 1
                self.health.mark_error(f"{ysym}: {type(exc).__name__}")
                return None
        if r.status_code == 429:
            self._backoff_until = time.time() + 30.0
            self.health.mark_error("Rate-limited by Yahoo (HTTP 429) — backing off 30s")
            return None
        if r.status_code != 200:
            self._base_idx += 1
            self.health.mark_error(f"{ysym}: HTTP {r.status_code}")
            return None
        try:
            result = r.json()["chart"]["result"][0]
        except Exception:
            self.health.mark_error(f"{ysym}: malformed chart payload")
            return None
        return result

    @staticmethod
    def _bars(result: dict[str, Any]) -> list[dict[str, Any]]:
        ts = result.get("timestamp") or []
        q = ((result.get("indicators") or {}).get("quote") or [{}])[0]
        opens, highs, lows, closes, vols = (q.get(k) or [] for k in ("open", "high", "low", "close", "volume"))
        bars: list[dict[str, Any]] = []
        for i, t in enumerate(ts):
            try:
                o, h, l, c = opens[i], highs[i], lows[i], closes[i]
            except IndexError:
                break
            if None in (o, h, l, c):
                continue
            v = vols[i] if i < len(vols) and vols[i] is not None else 0.0
            bars.append({"time": int(t), "open": float(o), "high": float(h), "low": float(l), "close": float(c), "volume": float(v)})
        return bars

    async def _load_history(self, client: httpx.AsyncClient, symbol: str, ysym: str, label: str) -> None:
        r1 = await self._chart(client, ysym, "1m", "5d")
        r5 = await self._chart(client, ysym, "5m", "5d")
        r15 = await self._chart(client, ysym, "15m", "15d")
        r60 = await self._chart(client, ysym, "60m", "60d")
        r1d = await self._chart(client, ysym, "1d", "2y")
        if r1:
            bars = self._bars(r1)
            if len(bars) >= 30:
                self.feed.store_candles(symbol, "1m", bars, label)
        if r5:
            bars = self._bars(r5)
            if len(bars) >= MIN_HISTORY_BARS:
                self.feed.store_candles(symbol, "5m", bars, label)
        if r15:
            bars = self._bars(r15)
            if len(bars) >= MIN_HISTORY_BARS:
                self.feed.store_candles(symbol, "15m", bars, label)
        if r60:
            hourly = self._bars(r60)
            if len(hourly) >= MIN_HISTORY_BARS:
                self.feed.store_candles(symbol, "1h", hourly, label)
                four_hour = aggregate_bars(hourly, 14400)
                if len(four_hour) >= MIN_HISTORY_BARS:
                    self.feed.store_candles(symbol, "4h", four_hour, label)
        if r1d:
            daily = self._bars(r1d)
            if len(daily) >= 5:
                self.feed.store_candles(symbol, "1d", daily, label)

    async def bootstrap(self) -> None:
        symbols = self.owned_symbols()
        if not symbols:
            return
        client = self._get_shared_client(timeout=5.0)
        await asyncio.gather(
            *(self._load_history(client, s, YAHOO_SYMBOLS[s], f"YFINANCE {YAHOO_SYMBOLS[s]}") for s in symbols),
            return_exceptions=True,
        )
        await self.poll_quotes_once(client)
        self._last_candle_refresh = self._last_hourly_refresh = time.time()

    async def bootstrap_crypto_history(self, symbols: list[str]) -> None:
        client = self._get_shared_client(timeout=5.0)
        await asyncio.gather(
            *(
                self._load_history(client, s, YAHOO_CRYPTO_HISTORY[s], f"YFINANCE {YAHOO_CRYPTO_HISTORY[s]} (history)")
                for s in symbols
                if s in YAHOO_CRYPTO_HISTORY
            ),
            return_exceptions=True,
        )

    async def _quote(self, client: httpx.AsyncClient, symbol: str) -> bool:
        ysym = YAHOO_SYMBOLS[symbol]
        result = await self._chart(client, ysym, "1d", "1d")
        if not result:
            return False
        meta = result.get("meta") or {}
        price = meta.get("regularMarketPrice")
        qts = meta.get("regularMarketTime")
        if price is None or qts is None:
            return False
        prev = meta.get("chartPreviousClose") or meta.get("previousClose")
        change = round((float(price) - float(prev)) / float(prev) * 100.0, 3) if prev else None
        from app.market.schedule import evaluate_market_schedule

        now_rx = time.time()
        sched = evaluate_market_schedule(symbol, now_ts=now_rx)
        clamped_qts = (
            min(float(qts), sched.closed_since_ts)
            if (not sched.market_open and sched.closed_since_ts > 0)
            else float(qts)
        )
        self.feed.update_quote(
            Quote(
                symbol=symbol,
                price=float(price),
                bid=None,
                ask=None,
                change_pct=change,
                volume_24h=float(meta.get("regularMarketVolume") or 0.0),
                quote_ts=clamped_qts,
                received_ts=now_rx,
                provider="yahoo",
                provider_label="YEDEK AKIŞ (YFINANCE)" if ysym.startswith("^") else "YFINANCE YEDEK",
                provider_symbol=ysym,
                spread_estimated=True,
                is_fallback=True,
                is_spot=False,
            )
        )
        return True

    async def poll_quotes_once(self, client: httpx.AsyncClient) -> None:
        symbols = self.owned_symbols()
        if not symbols:
            return
        results = await asyncio.gather(*(self._quote(client, s) for s in symbols), return_exceptions=True)
        ok = sum(1 for r in results if r is True)
        if ok:
            self.health.mark_ok(f"{ok}/{len(symbols)} quotes · polled every {QUOTE_INTERVAL_SEC:.0f}s")
        elif time.time() - self.health.last_ok_ts > 60.0:
            self.health.mark_down(self.health.last_error or "No Yahoo quotes received")

        if time.time() - self._last_dxy > 30.0:
            self._last_dxy = time.time()
            res = await self._chart(client, DXY_SYMBOL, "1d", "1d")
            meta = (res or {}).get("meta") or {}
            if meta.get("regularMarketPrice") is not None:
                px = float(meta["regularMarketPrice"])
                prev = meta.get("chartPreviousClose") or meta.get("previousClose")
                chg = round((px - float(prev)) / float(prev) * 100.0, 3) if prev else None
                self.feed.dxy = (px, float(meta.get("regularMarketTime") or time.time()), chg)

    async def _refresh_recent_candles(self, client: httpx.AsyncClient, hourly: bool) -> None:
        for symbol in self.owned_symbols():
            ysym = YAHOO_SYMBOLS[symbol]
            for tf, interval in (("5m", "5m"), ("15m", "15m")):
                res = await self._chart(client, ysym, interval, "1d")
                if res:
                    for bar in self._bars(res)[-12:]:
                        self.feed.upsert_candle(symbol, tf, bar)
            if hourly:
                res = await self._chart(client, ysym, "60m", "5d")
                if res:
                    hourly_bars = self._bars(res)
                    for bar in hourly_bars[-24:]:
                        self.feed.upsert_candle(symbol, "1h", bar)
                    for bar in aggregate_bars(hourly_bars, 14400)[-6:]:
                        self.feed.upsert_candle(symbol, "4h", bar)

    async def run(self) -> None:
        client = self._get_shared_client(timeout=3.5)
        while True:
            started = time.time()
            try:
                if client.is_closed:
                    client = self._get_shared_client(timeout=3.5)
                await self.poll_quotes_once(client)
                now = time.time()
                if now - self._last_candle_refresh >= CANDLE_REFRESH_SEC:
                    hourly = now - self._last_hourly_refresh >= HOURLY_REFRESH_SEC
                    await self._refresh_recent_candles(client, hourly)
                    self._last_candle_refresh = now
                    if hourly:
                        self._last_hourly_refresh = now
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.health.mark_error(f"poll loop: {type(exc).__name__}")
            await asyncio.sleep(max(0.5, QUOTE_INTERVAL_SEC - (time.time() - started)))
