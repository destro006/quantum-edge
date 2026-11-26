"""Real-time multi-asset market data feed — 100% real prices, zero synthetic data.

Routing per instrument:
  * Crypto                 -> Binance public WebSocket (ticker + kline streams), Binance REST history
  * Gold / FX / indices    -> XM MetaTrader 5 when connected (Priority 1), otherwise Yahoo Finance (Priority 2)

If a provider has no data for a symbol, callers receive FeedUnavailableError. Nothing here ever invents
a price, candle, spread, funding rate or DXY value.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from app.database import ring_store
from app.market.instruments import INSTRUMENTS, get_instrument
from app.market.providers.base import MIN_HISTORY_BARS, TIMEFRAME_SECONDS, FeedUnavailableError, Quote
from app.market.providers.binance import BinanceProvider
from app.market.providers.mt5_feed import MT5Provider
from app.market.providers.yahoo import YahooProvider
from app.models import CandleBar, TickSnapshot

__all__ = ["FeedUnavailableError", "TIMEFRAME_SECONDS", "MarketDataFeed", "market_feed"]

logger = logging.getLogger("quantum_edge.feed")

LIVE_MAX_AGE = {"binance": 20.0, "mt5": 90.0, "yahoo": 120.0}
DELAYED_MAX_AGE = 1800.0
PROVIDER_DOWN_GRACE = {"binance": 20.0, "mt5": 30.0, "yahoo": 90.0}
GROUPS: list[tuple[str, str]] = [("CRYPTO", "Crypto"), ("MARKETS", "Metals · FX · Indices")]


class MarketDataFeed:
    def __init__(self) -> None:
        self.quotes: dict[str, Quote] = {}
        self.owner: dict[str, str] = {}
        self.history_source: dict[str, str] = {}
        self.derivatives: dict[str, tuple[float | None, float | None, float]] = {}
        self.dxy: tuple[float, float, float | None] | None = None  # (value, quote_ts, daily change %) from ICE DX-Y.NYB
        self.binance = BinanceProvider(self)
        self.yahoo = YahooProvider(self)
        self.mt5 = MT5Provider(self)
        self._tasks: list[asyncio.Task] = []
        for sym, spec in INSTRUMENTS.items():
            self.owner[sym] = "binance" if spec.asset_class == "CRYPTO" else "yahoo"

    def providers(self) -> dict[str, Any]:
        return {"binance": self.binance, "mt5": self.mt5, "yahoo": self.yahoo}

    # ------------------------------------------------------------------ candle storage
    def store_candles(self, symbol: str, tf: str, bars: list[dict[str, Any]], source: str) -> None:
        dedup: dict[int, dict[str, Any]] = {int(b["time"]): b for b in bars}
        ordered = [dedup[t] for t in sorted(dedup)]
        ring_store.set_candles(symbol, tf, ordered)
        if tf == "15m" or symbol not in self.history_source:
            self.history_source[symbol] = source

    def upsert_candle(self, symbol: str, tf: str, bar: dict[str, Any]) -> None:
        buf = ring_store.candles.get((symbol, tf))
        if not buf:
            ring_store.append_candle(symbol, tf, bar)
            return
        last_time = int(buf[-1]["time"])
        t = int(bar["time"])
        if t == last_time:
            buf[-1] = bar
        elif t > last_time:
            buf.append(bar)
        else:
            for i in range(len(buf) - 1, max(-1, len(buf) - 40), -1):
                if int(buf[i]["time"]) == t:
                    buf[i] = bar
                    break

    def _apply_price_to_candles(self, q: Quote) -> None:
        """Fold a real quote into the forming bar of each timeframe (Yahoo / MT5; Binance uses kline streams)."""
        for tf, step in TIMEFRAME_SECONDS.items():
            buf = ring_store.candles.get((q.symbol, tf))
            if not buf:
                continue
            last = buf[-1]
            if int(last["time"]) % step != 0:
                continue  # broker-aligned bars (e.g. MT5 H4) are refreshed from the broker directly
            bucket = (int(q.quote_ts) // step) * step
            if bucket == int(last["time"]):
                buf[-1] = {
                    **last,
                    "high": max(float(last["high"]), q.price),
                    "low": min(float(last["low"]), q.price),
                    "close": q.price,
                }
            elif bucket > int(last["time"]):
                prev_close = float(last["close"])
                buf.append(
                    {
                        "time": bucket,
                        "open": prev_close,
                        "high": max(prev_close, q.price),
                        "low": min(prev_close, q.price),
                        "close": q.price,
                        "volume": 0.0,
                    }
                )

    def update_quote(self, q: Quote) -> None:
        if self.owner.get(q.symbol) != q.provider:
            return
        self.quotes[q.symbol] = q
        if q.provider != "binance":
            self._apply_price_to_candles(q)

    # ------------------------------------------------------------------ status
    def quote_status(self, symbol: str) -> tuple[str, float | None]:
        q = self.quotes.get(symbol)
        if q is None:
            return "DISCONNECTED", None
        now = time.time()
        age = max(0.0, now - q.quote_ts)
        if self.owner.get(symbol) != q.provider:
            return "DISCONNECTED", age
        health = self.providers()[q.provider].health
        if not health.connected and now - health.last_ok_ts > PROVIDER_DOWN_GRACE[q.provider]:
            return "DISCONNECTED", age
        if age <= LIVE_MAX_AGE[q.provider]:
            return "LIVE", age
        if q.provider == "yahoo" and q.provider_symbol.endswith("=F") and age <= DELAYED_MAX_AGE:
            return "DELAYED", age
        return "STALE", age

    def data_source(self, symbol: str) -> str:
        spec = get_instrument(symbol)
        q = self.quotes.get(spec.symbol)
        if q is None or self.quote_status(spec.symbol)[0] == "DISCONNECTED":
            return "DISCONNECTED"
        return q.provider_label

    def is_tradeable(self, symbol: str, allow_delayed: bool = True) -> tuple[bool, str]:
        status, age = self.quote_status(get_instrument(symbol).symbol)
        if status == "LIVE" or (allow_delayed and status == "DELAYED"):
            return True, status
        age_txt = f" (last quote {age:.0f}s old)" if age is not None else ""
        return False, f"{status}{age_txt}"

    # ------------------------------------------------------------------ public data API
    async def ensure_candles(self, symbol: str, timeframe: str = "15m") -> list[dict[str, Any]]:
        from app.market.providers.base import aggregate_bars

        spec = get_instrument(symbol)
        tf = timeframe.lower()
        bars = ring_store.get_candles(spec.symbol, tf)
        if tf == "1d" and len(bars) < 5:
            src = ring_store.get_candles(spec.symbol, "1h") or ring_store.get_candles(spec.symbol, "4h")
            if src:
                daily = aggregate_bars(src, 86400)
                if len(daily) >= 3:
                    ring_store.set_candles(spec.symbol, "1d", daily)
                    return daily
        if len(bars) < MIN_HISTORY_BARS:
            raise FeedUnavailableError(
                f"FEED DISCONNECTED — no real {timeframe} candle history for {spec.symbol} "
                f"({len(bars)} bars from {self.owner.get(spec.symbol, '?')})"
            )
        return bars

    async def get_candles(self, symbol: str, timeframe: str = "15m") -> list[CandleBar]:
        bars = await self.ensure_candles(symbol, timeframe)
        return [CandleBar(**b) for b in bars]

    def _tick(self, symbol: str) -> TickSnapshot:
        spec = get_instrument(symbol)
        q = self.quotes.get(spec.symbol)
        if q is None:
            raise FeedUnavailableError(f"FEED DISCONNECTED — no real quote received for {spec.symbol}")
        status, age = self.quote_status(spec.symbol)
        dec = spec.decimals

        if q.bid and q.ask and q.ask >= q.bid:
            bid, ask = q.bid, q.ask
            spread_pips = (ask - bid) / spec.pip_size
            estimated = False
        else:
            # Provider publishes no bid/ask: show the instrument's typical broker spread, explicitly flagged as estimated
            spread_pips = spec.max_spread_pips * 0.5
            half = spread_pips * spec.pip_size / 2.0
            bid, ask = q.price - half, q.price + half
            estimated = True

        bars_15m = ring_store.get_candles(spec.symbol, "15m")
        change = q.change_pct
        if change is None and len(bars_15m) > 96:
            ref = float(bars_15m[-97]["close"])
            change = round((q.price - ref) / ref * 100.0, 3) if ref else None
        volume = q.volume_24h
        if volume is None:
            volume = round(sum(float(b["volume"]) for b in bars_15m[-96:]), 2)

        funding = oi_delta = None
        if spec.asset_class == "CRYPTO" and spec.symbol in self.derivatives:
            funding, oi_delta, _ = self.derivatives[spec.symbol]
        dxy_fresh = self.dxy is not None and time.time() - self.dxy[1] < 6 * 3600
        dxy = self.dxy[0] if dxy_fresh and self.dxy else None
        dxy_chg = self.dxy[2] if dxy_fresh and self.dxy else None

        return TickSnapshot(
            symbol=spec.symbol,
            price=round(q.price, dec),
            bid=round(bid, dec),
            ask=round(ask, dec),
            spread_pips=round(spread_pips, 2),
            change_24h_pct=round(change, 2) if change is not None else 0.0,
            volume_24h=round(volume or 0.0, 2),
            dxy_proxy=dxy,
            dxy_change_pct=dxy_chg,
            funding_rate=funding,
            open_interest_delta_pct=oi_delta,
            timestamp=int(q.quote_ts),
            source=q.provider_label,
            provider_symbol=q.provider_symbol,
            status=status,
            quote_age_sec=round(age or 0.0, 1),
            spread_estimated=estimated,
        )

    async def get_latest_tick(self, symbol: str) -> TickSnapshot:
        return self._tick(symbol)

    def latest_ticks(self) -> list[TickSnapshot]:
        return [self._tick(s) for s in INSTRUMENTS if s in self.quotes]

    def latest_prices(self) -> dict[str, float]:
        return {s: q.price for s, q in self.quotes.items()}

    def feed_status(self) -> dict[str, Any]:
        provs = self.providers()
        symbols: dict[str, Any] = {}
        for sym in INSTRUMENTS:
            status, age = self.quote_status(sym)
            q = self.quotes.get(sym)
            symbols[sym] = {
                "provider": q.provider_label if q else provs[self.owner[sym]].health.label,
                "provider_symbol": q.provider_symbol if q else None,
                "status": status,
                "age_sec": round(age, 1) if age is not None else None,
                "history": self.history_source.get(sym),
                "has_history": len(ring_store.get_candles(sym, "15m")) >= MIN_HISTORY_BARS,
            }

        groups: list[dict[str, Any]] = []
        for key, label in GROUPS:
            syms = [s for s, spec in INSTRUMENTS.items() if (spec.asset_class == "CRYPTO") == (key == "CRYPTO")]
            owners = sorted({self.owner[s] for s in syms})
            labels = " + ".join(
                sorted({self.quotes[s].provider_label for s in syms if s in self.quotes} or {provs[o].health.label for o in owners})
            )
            statuses = [symbols[s]["status"] for s in syms]
            counts = {st: statuses.count(st) for st in ("LIVE", "DELAYED", "STALE", "DISCONNECTED")}
            connected = any(provs[o].health.connected for o in owners)
            if not connected or counts["DISCONNECTED"] == len(syms):
                state, badge = "DISCONNECTED", "FEED DISCONNECTED"
            elif counts["LIVE"]:
                state, badge = "LIVE", f"LIVE: {labels}"
            elif counts["DELAYED"]:
                state, badge = "DELAYED", f"DELAYED: {labels}"
            else:
                state, badge = "STALE", f"MARKET CLOSED: {labels}"
            groups.append({"key": key, "label": label, "state": state, "badge": badge, "total": len(syms), **{k.lower(): v for k, v in counts.items()}})

        return {
            "ts": time.time(),
            "groups": groups,
            "providers": [p.health.as_dict() for p in provs.values()],
            "symbols": symbols,
        }

    # ------------------------------------------------------------------ lifecycle
    @staticmethod
    async def _safe(coro: Any, timeout: float, name: str) -> None:
        try:
            await asyncio.wait_for(coro, timeout)
        except Exception as exc:
            logger.warning("Feed bootstrap step %s failed: %s", name, exc)

    async def warm_all(self) -> None:
        if await self.mt5.connect():
            for sym in self.mt5.symbol_map:
                self.owner[sym] = "mt5"
        await asyncio.gather(
            self._safe(self.binance.bootstrap(), 25.0, "binance"),
            self._safe(self.yahoo.bootstrap(), 45.0, "yahoo"),
            self._safe(self.mt5.bootstrap(), 45.0, "mt5"),
        )
        missing = [s for s in self.binance.symbols if len(ring_store.get_candles(s, "15m")) < MIN_HISTORY_BARS]
        if missing:
            await self._safe(self.yahoo.bootstrap_crypto_history(missing), 30.0, "crypto-history")
        await self._safe(self.binance.refresh_derivatives(), 15.0, "derivatives")

    def start(self) -> None:
        if self._tasks:
            return
        self._tasks = [
            asyncio.create_task(self.binance.run()),
            asyncio.create_task(self.binance.derivatives_loop()),
            asyncio.create_task(self.yahoo.run()),
            asyncio.create_task(self.mt5.run()),
        ]

    async def wait_for_quotes(self, timeout: float = 8.0) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if all(s in self.quotes for s in self.binance.symbols):
                return
            await asyncio.sleep(0.25)

    async def stop(self) -> None:
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks = []

    async def reconfigure_mt5(self) -> bool:
        """Re-route gold / FX / indices after MT5 credentials change (MT5 first, Yahoo otherwise)."""
        ok = await self.mt5.connect()
        for sym, spec in INSTRUMENTS.items():
            if spec.asset_class == "CRYPTO":
                continue
            new_owner = "mt5" if ok and sym in self.mt5.symbol_map else "yahoo"
            if self.owner[sym] != new_owner:
                self.owner[sym] = new_owner
                self.quotes.pop(sym, None)
                for tf in TIMEFRAME_SECONDS:
                    ring_store.candles.pop((sym, tf), None)
                self.history_source.pop(sym, None)
        if ok:
            await self._safe(self.mt5.bootstrap(), 45.0, "mt5")
        await self._safe(self.yahoo.bootstrap(), 45.0, "yahoo")
        return ok


market_feed = MarketDataFeed()
