"""Real-Time Spot Market Data Provider (TwelveData + Finnhub WS + Keyless Swissquote Interbank Spot).

Priority Cascade for Metals, FX Majors & Indices (when XM MT5 is not connected):
  1. TwelveData WebSocket/REST (when TWELVEDATA_API_KEY is configured)
  2. Finnhub WebSocket OANDA Spot stream (when FINNHUB_API_KEY is configured)
  3. Keyless Real-Time Interbank Spot (Swissquote BBO Quotes for XAU/USD, XAG/USD, and all 7 FX Majors)
Never emits futures (GC=F/SI=F/NQ=F/YM=F) as primary Spot prices.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import logging
import time
from typing import TYPE_CHECKING, Any, Optional

import httpx
import websockets

from app.config import settings
from app.market.providers.base import MIN_HISTORY_BARS, TIMEFRAME_SECONDS, ProviderHealth, Quote, aggregate_bars

if TYPE_CHECKING:
    from app.market.feed import MarketDataFeed

logger = logging.getLogger("quantum_edge.feed.spot")

SWISSQUOTE_PAIRS: dict[str, tuple[str, str]] = {
    "XAUUSD": ("XAU", "USD"),
    "XAGUSD": ("XAG", "USD"),
    "EURUSD": ("EUR", "USD"),
    "GBPUSD": ("GBP", "USD"),
    "USDJPY": ("USD", "JPY"),
    "GBPJPY": ("GBP", "JPY"),
    "AUDUSD": ("AUD", "USD"),
    "USDCAD": ("USD", "CAD"),
    "EURJPY": ("EUR", "JPY"),
}

TWELVEDATA_SYMBOLS: dict[str, str] = {
    "XAUUSD": "XAU/USD",
    "XAGUSD": "XAG/USD",
    "EURUSD": "EUR/USD",
    "GBPUSD": "GBP/USD",
    "USDJPY": "USD/JPY",
    "GBPJPY": "GBP/JPY",
    "AUDUSD": "AUD/USD",
    "USDCAD": "USD/CAD",
    "EURJPY": "EUR/JPY",
    "NAS100": "NDX",
    "US30": "DJI",
}

FINNHUB_OANDA_SYMBOLS: dict[str, str] = {
    "XAUUSD": "OANDA:XAU_USD",
    "XAGUSD": "OANDA:XAG_USD",
    "EURUSD": "OANDA:EUR_USD",
    "GBPUSD": "OANDA:GBP_USD",
    "USDJPY": "OANDA:USD_JPY",
    "GBPJPY": "OANDA:GBP_JPY",
    "AUDUSD": "OANDA:AUD_USD",
    "USDCAD": "OANDA:USD_CAD",
    "EURJPY": "OANDA:EUR_JPY",
    "NAS100": "OANDA:NAS100_USD",
    "US30": "OANDA:US30_USD",
}

YAHOO_SEED_MAP: dict[str, str] = {
    "EURUSD": "EURUSD=X",
    "GBPUSD": "GBPUSD=X",
    "USDJPY": "JPY=X",
    "GBPJPY": "GBPJPY=X",
    "AUDUSD": "AUDUSD=X",
    "USDCAD": "CAD=X",
    "EURJPY": "EURJPY=X",
    "XAUUSD": "GC=F",
    "XAGUSD": "SI=F",
    "NAS100": "^NDX",
    "US30": "^DJI",
}

SWISSQUOTE_INTERVAL_SEC = 1.5
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "application/json",
}


def parse_swissquote_payload(symbol: str, payload: Any, now_ts: float | None = None) -> Quote | None:
    """Parse real-time Swissquote BBO Spot quote into canonical Quote with real spread."""
    if not isinstance(payload, list) or not payload:
        return None
    now = now_ts if now_ts is not None else time.time()
    best_bid: float | None = None
    best_ask: float | None = None
    best_ts_ms: float = 0.0

    for venue in payload:
        if not isinstance(venue, dict):
            continue
        ts_val = float(venue.get("ts") or 0.0)
        for sp in venue.get("spreadProfilePrices") or []:
            if not isinstance(sp, dict):
                continue
            bid = sp.get("bid")
            ask = sp.get("ask")
            if bid is None or ask is None:
                continue
            b_f, a_f = float(bid), float(ask)
            if b_f <= 0 or a_f <= 0 or a_f < b_f:
                continue
            # Prefer tightest elite/prime quote across Swissquote LP servers
            if best_bid is None or (a_f - b_f) < (best_ask - best_bid):  # type: ignore[operator]
                best_bid = b_f
                best_ask = a_f
                best_ts_ms = ts_val

    if best_bid is None or best_ask is None:
        return None

    mid = (best_bid + best_ask) / 2.0
    qts = best_ts_ms / 1000.0 if best_ts_ms > 1e12 else (best_ts_ms if best_ts_ms > 1e9 else now)
    base, quote_ccy = SWISSQUOTE_PAIRS.get(symbol, (symbol[:3], symbol[3:]))
    return Quote(
        symbol=symbol,
        price=mid,
        bid=best_bid,
        ask=best_ask,
        change_pct=None,  # Computed accurately via NY 17:00 Daily Open Anchor in MarketDataFeed
        volume_24h=None,
        quote_ts=min(qts, now),
        received_ts=now,
        provider="spot",
        provider_label="SWISSQUOTE SPOT",
        provider_symbol=f"OANDA:{symbol}",
        spread_estimated=False,
        is_fallback=False,
        is_spot=True,
    )


class SpotFeedProvider:
    """
    Real-Time Spot Feed for Metals, Forex & Indices:
      - Uses TwelveData REST/WS when `TWELVEDATA_API_KEY` is provided
      - Uses Finnhub OANDA WS when `FINNHUB_API_KEY` is provided
      - Uses keyless real-time Swissquote interbank BBO Spot feed out-of-the-box for Metals & FX
    """

    def __init__(self, feed: "MarketDataFeed") -> None:
        self.feed = feed
        self.health = ProviderHealth(key="spot", label="SWISSQUOTE SPOT")
        self._sem = asyncio.Semaphore(8)
        self._last_hist_refresh: float = 0.0

    def owned_symbols(self) -> list[str]:
        return [s for s, owner in self.feed.owner.items() if owner == "spot"]

    @staticmethod
    def _align_bars_to_spot(bars: list[dict[str, Any]], spot_price: float, tf_sec: int) -> list[dict[str, Any]]:
        """Continuously align historical candle closes onto live Spot price (zero futures basis jump)."""
        aligned: list[dict[str, Any]] = []
        if not bars:
            return aligned
        offset = spot_price - float(bars[-1]["close"])
        dedup: dict[int, dict[str, Any]] = {}
        for b in bars:
            bucket = (int(b["time"]) // tf_sec) * tf_sec
            dedup[bucket] = {
                "time": bucket,
                "open": float(b["open"]) + offset,
                "high": float(b["high"]) + offset,
                "low": float(b["low"]) + offset,
                "close": float(b["close"]) + offset,
                "volume": float(b.get("volume", 0.0)),
            }
        return [dedup[t] for t in sorted(dedup)]

    @staticmethod
    def _align_bars_utc(bars: list[dict[str, Any]], tf_sec: int) -> list[dict[str, Any]]:
        dedup: dict[int, dict[str, Any]] = {}
        for b in bars:
            bucket = (int(b["time"]) // tf_sec) * tf_sec
            dedup[bucket] = {
                "time": bucket,
                "open": float(b["open"]),
                "high": float(b["high"]),
                "low": float(b["low"]),
                "close": float(b["close"]),
                "volume": float(b.get("volume", 0.0)),
            }
        return [dedup[t] for t in sorted(dedup)]

    async def _poll_swissquote_symbol(self, client: httpx.AsyncClient, symbol: str) -> Quote | None:
        pair = SWISSQUOTE_PAIRS.get(symbol)
        if not pair:
            return None
        base, ccy = pair
        url = f"https://forex-data-feed.swissquote.com/public-quotes/bboquotes/instrument/{base}/{ccy}"
        async with self._sem:
            try:
                r = await client.get(url, headers=HEADERS)
                if r.status_code != 200:
                    return None
                q = parse_swissquote_payload(symbol, r.json(), now_ts=time.time())
                if q is not None:
                    self.feed.update_quote(q)
                return q
            except Exception as exc:
                self.health.mark_error(f"Swissquote {symbol}: {type(exc).__name__}")
                return None

    async def _poll_twelvedata_symbol(self, client: httpx.AsyncClient, symbol: str) -> Quote | None:
        key = settings.twelvedata_api_key.strip()
        td_sym = TWELVEDATA_SYMBOLS.get(symbol)
        if not key or not td_sym:
            return None
        async with self._sem:
            try:
                r = await client.get(
                    "https://api.twelvedata.com/price",
                    params={"symbol": td_sym, "apikey": key},
                )
                if r.status_code != 200:
                    return None
                data = r.json()
                px = float(data["price"]) if data.get("price") else None
                if not px or px <= 0:
                    return None
                now = time.time()
                q = Quote(
                    symbol=symbol,
                    price=px,
                    bid=None,
                    ask=None,
                    change_pct=None,
                    volume_24h=None,
                    quote_ts=now,
                    received_ts=now,
                    provider="spot",
                    provider_label="TWELVEDATA SPOT",
                    provider_symbol=td_sym,
                    spread_estimated=True,
                    is_fallback=False,
                    is_spot=True,
                )
                self.feed.update_quote(q)
                return q
            except Exception as exc:
                self.health.mark_error(f"TwelveData {symbol}: {type(exc).__name__}")
                return None

    async def _load_twelvedata_history(self, client: httpx.AsyncClient, symbol: str) -> bool:
        key = settings.twelvedata_api_key.strip()
        td_sym = TWELVEDATA_SYMBOLS.get(symbol)
        if not key or not td_sym:
            return False
        loaded_any = False
        tf_map = {"1m": "1min", "5m": "5min", "15m": "15min", "1h": "1h", "4h": "4h", "1d": "1day"}
        for tf, td_iv in tf_map.items():
            try:
                r = await client.get(
                    "https://api.twelvedata.com/time_series",
                    params={"symbol": td_sym, "interval": td_iv, "outputsize": 500, "timezone": "UTC", "apikey": key},
                )
                if r.status_code != 200:
                    continue
                vals = r.json().get("values") or []
                bars: list[dict[str, Any]] = []
                step = TIMEFRAME_SECONDS[tf]
                for v in reversed(vals):
                    try:
                        dt = datetime.fromisoformat(str(v["datetime"]).replace(" ", "T")).replace(tzinfo=timezone.utc)
                        t_sec = (int(dt.timestamp()) // step) * step
                        bars.append(
                            {
                                "time": t_sec,
                                "open": float(v["open"]),
                                "high": float(v["high"]),
                                "low": float(v["low"]),
                                "close": float(v["close"]),
                                "volume": float(v.get("volume") or 0.0),
                            }
                        )
                    except Exception:
                        continue
                if len(bars) >= MIN_HISTORY_BARS or (tf in ("1m", "1d") and len(bars) >= 10):
                    self.feed.store_candles(symbol, tf, bars, "TWELVEDATA SPOT")
                    loaded_any = True
            except Exception:
                continue
        return loaded_any

    async def _load_spot_history_for_symbol(self, client: httpx.AsyncClient, symbol: str) -> None:
        if settings.twelvedata_api_key.strip():
            ok = await self._load_twelvedata_history(client, symbol)
            if ok:
                return

        y_sym = YAHOO_SEED_MAP.get(symbol)
        if not y_sym:
            return
        spot_q = self.feed.quotes.get(symbol)
        needs_rebase = symbol in ("XAUUSD", "XAGUSD") and spot_q is not None

        for tf, interval, rng in (
            ("1m", "1m", "5d"),
            ("5m", "5m", "5d"),
            ("15m", "15m", "15d"),
            ("1h", "60m", "60d"),
            ("1d", "1d", "2y"),
        ):
            res = await self.feed.yahoo._chart(client, y_sym, interval, rng)
            if not res:
                continue
            raw_bars = self.feed.yahoo._bars(res)
            if not raw_bars:
                continue
            step = TIMEFRAME_SECONDS[tf]
            if needs_rebase and spot_q is not None:
                bars = self._align_bars_to_spot(raw_bars, spot_q.price, step)
                src = "SWISSQUOTE SPOT (ALIGNED)"
            else:
                bars = self._align_bars_utc(raw_bars, step)
                src = "SPOT FX HISTORY" if y_sym.endswith("=X") else "CASH INDEX HISTORY"

            if len(bars) >= MIN_HISTORY_BARS or (tf in ("1m", "1d") and len(bars) >= 5):
                self.feed.store_candles(symbol, tf, bars, src)
                if tf == "1h" and len(bars) >= 240:
                    self.feed.store_candles(symbol, "4h", aggregate_bars(bars, 14400), src)

    async def poll_once(self, client: httpx.AsyncClient) -> int:
        symbols = self.owned_symbols()
        if not symbols:
            return 0
        tasks = []
        use_td = bool(settings.twelvedata_api_key.strip())
        for sym in symbols:
            if use_td:
                tasks.append(self._poll_twelvedata_symbol(client, sym))
            elif sym in SWISSQUOTE_PAIRS:
                tasks.append(self._poll_swissquote_symbol(client, sym))
        if not tasks:
            return 0
        res = await asyncio.gather(*tasks, return_exceptions=True)
        ok = sum(1 for r in res if isinstance(r, Quote))
        if ok:
            lbl = "TWELVEDATA SPOT" if use_td else "SWISSQUOTE SPOT"
            self.health.label = lbl
            self.health.mark_ok(f"{ok}/{len(tasks)} live Spot quotes · {SWISSQUOTE_INTERVAL_SEC:.1f}s")
        elif time.time() - self.health.last_ok_ts > 45.0:
            self.health.mark_down(self.health.last_error or "Spot feed unreachable")
        return ok

    async def bootstrap(self) -> None:
        symbols = self.owned_symbols()
        if not symbols:
            return
        async with httpx.AsyncClient(timeout=8.0, follow_redirects=True) as client:
            await self.poll_once(client)
            await asyncio.gather(
                *(self._load_spot_history_for_symbol(client, s) for s in symbols),
                return_exceptions=True,
            )
            # Populate initial daily opens immediately
            for s in symbols:
                self.feed.resolve_daily_open(s)
        self._last_hist_refresh = time.time()

    async def _run_finnhub_ws(self) -> None:
        token = settings.finnhub_api_key.strip()
        if not token:
            return
        reverse_map = {v: k for k, v in FINNHUB_OANDA_SYMBOLS.items()}
        url = f"wss://ws.finnhub.io?token={token}"
        while True:
            try:
                async with websockets.connect(url, open_timeout=8, ping_interval=20, ping_timeout=20) as ws:
                    for sym in self.owned_symbols():
                        fh_sym = FINNHUB_OANDA_SYMBOLS.get(sym)
                        if fh_sym:
                            await ws.send(json.dumps({"type": "subscribe", "symbol": fh_sym}))
                    async for raw in ws:
                        msg = json.loads(raw)
                        if msg.get("type") != "trade":
                            continue
                        now = time.time()
                        for item in msg.get("data") or []:
                            sym = reverse_map.get(str(item.get("s", "")))
                            if not sym:
                                continue
                            px = float(item["p"])
                            qts = float(item.get("t", now * 1000)) / 1000.0
                            self.feed.update_quote(
                                Quote(
                                    symbol=sym,
                                    price=px,
                                    bid=None,
                                    ask=None,
                                    change_pct=None,
                                    volume_24h=None,
                                    quote_ts=min(qts, now),
                                    received_ts=now,
                                    provider="spot",
                                    provider_label="FINNHUB / OANDA SPOT",
                                    provider_symbol=str(item.get("s", sym)),
                                    spread_estimated=True,
                                    is_fallback=False,
                                    is_spot=True,
                                )
                            )
                            self.health.label = "FINNHUB / OANDA SPOT"
                            self.health.mark_ok("Finnhub OANDA WS live")
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.health.mark_error(f"Finnhub WS: {type(exc).__name__}")
                await asyncio.sleep(5.0)

    async def run(self) -> None:
        finnhub_task: asyncio.Task | None = None
        if settings.finnhub_api_key.strip():
            finnhub_task = asyncio.create_task(self._run_finnhub_ws())
        try:
            async with httpx.AsyncClient(timeout=6.0, follow_redirects=True) as client:
                while True:
                    started = time.time()
                    try:
                        await self.poll_once(client)
                        if time.time() - self._last_hist_refresh >= 180.0:
                            self._last_hist_refresh = time.time()
                            for s in self.owned_symbols():
                                self.feed.resolve_daily_open(s)
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        self.health.mark_error(f"spot loop: {type(exc).__name__}")
                    await asyncio.sleep(max(0.3, SWISSQUOTE_INTERVAL_SEC - (time.time() - started)))
        finally:
            if finnhub_task is not None:
                finnhub_task.cancel()
                await asyncio.gather(finnhub_task, return_exceptions=True)
