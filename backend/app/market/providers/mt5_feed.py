"""XM MetaTrader 5 real-time feed (Priority 1 for gold, FX and indices).

Requires the Windows-only `MetaTrader5` package and a running, logged-in MT5 terminal.
Ticks and OHLCV come straight from the broker, so prices match XM exactly.
Broker server time is converted to UTC using the measured terminal offset.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from typing import TYPE_CHECKING, Any

from app.config import settings
from app.market.instruments import INSTRUMENTS
from app.market.providers.base import MIN_HISTORY_BARS, TIMEFRAME_SECONDS, ProviderHealth, Quote

if TYPE_CHECKING:
    from app.market.feed import MarketDataFeed

ALIASES: dict[str, list[str]] = {
    "XAUUSD": ["GOLD"],
    "XAGUSD": ["SILVER"],
    "NAS100": ["US100Cash", "USTEC", "NAS100Cash"],
    "US30": ["US30Cash", "DJ30", "US30"],
}


class MT5Provider:
    def __init__(self, feed: "MarketDataFeed") -> None:
        self.feed = feed
        self.health = ProviderHealth(key="mt5", label="XM MT5", enabled=False)
        self.symbol_map: dict[str, str] = {}
        self._mt5: Any = None
        self._utc_offset = 0
        self._last_rates_refresh = 0.0

    def _candidates(self, symbol: str) -> list[str]:
        suffix = os.getenv("MT5_SYMBOL_SUFFIX", "")
        custom: dict[str, str] = {}
        try:
            custom = json.loads(os.getenv("MT5_SYMBOL_MAP", "{}") or "{}")
        except Exception:
            custom = {}
        names = [custom[symbol]] if symbol in custom else []
        names += [f"{symbol}{suffix}", symbol] + [f"{a}{suffix}" for a in ALIASES.get(symbol, [])] + ALIASES.get(symbol, [])
        seen: list[str] = []
        for n in names:
            if n and n not in seen:
                seen.append(n)
        return seen

    def _connect_sync(self) -> tuple[bool, str]:
        try:
            import MetaTrader5 as mt5  # type: ignore
        except ImportError:
            return False, "MetaTrader5 package not installed (Windows + MT5 terminal required)"
        kwargs: dict[str, Any] = {"login": int(settings.mt5_login), "password": settings.mt5_password, "server": settings.mt5_server}
        if settings.mt5_path:
            kwargs["path"] = settings.mt5_path
        if not mt5.initialize(**kwargs):
            return False, f"MT5 initialize failed: {mt5.last_error()}"
        self._mt5 = mt5
        mapping: dict[str, str] = {}
        offset_samples: list[float] = []
        for symbol, spec in INSTRUMENTS.items():
            if spec.asset_class == "CRYPTO":
                continue
            for cand in self._candidates(symbol):
                if mt5.symbol_select(cand, True) and mt5.symbol_info(cand) is not None:
                    mapping[symbol] = cand
                    tick = mt5.symbol_info_tick(cand)
                    if tick and tick.time:
                        offset_samples.append(tick.time - time.time())
                    break
        if offset_samples:
            # Broker server time runs ahead of UTC by whole hours (XM: GMT+2/+3)
            self._utc_offset = int(round(max(offset_samples) / 3600.0)) * 3600
        self.symbol_map = mapping
        acct = mt5.account_info()
        server = getattr(acct, "server", settings.mt5_server)
        return bool(mapping), f"{server} · {len(mapping)} symbols mapped"

    async def connect(self) -> bool:
        if not settings.mt5_login or not settings.mt5_password:
            self.health.enabled = False
            self.health.detail = "Not configured — add XM MT5 login in Exec & Keys"
            return False
        self.health.enabled = True
        ok, detail = await asyncio.to_thread(self._connect_sync)
        if ok:
            self.health.mark_ok(detail)
        else:
            self.health.mark_down(detail)
            self.health.detail = detail
        return ok

    def _rates_sync(self, symbol: str, tf: str, count: int) -> list[dict[str, Any]]:
        mt5 = self._mt5
        tf_map = {"5m": mt5.TIMEFRAME_M5, "15m": mt5.TIMEFRAME_M15, "1h": mt5.TIMEFRAME_H1, "4h": mt5.TIMEFRAME_H4}
        rates = mt5.copy_rates_from_pos(self.symbol_map[symbol], tf_map[tf], 0, count)
        if rates is None:
            return []
        return [
            {
                "time": int(r["time"]) - self._utc_offset,
                "open": float(r["open"]),
                "high": float(r["high"]),
                "low": float(r["low"]),
                "close": float(r["close"]),
                "volume": float(r["tick_volume"]),
            }
            for r in rates
        ]

    async def bootstrap(self) -> None:
        if not self.symbol_map:
            return
        for symbol in self.symbol_map:
            for tf in TIMEFRAME_SECONDS:
                bars = await asyncio.to_thread(self._rates_sync, symbol, tf, 320)
                if len(bars) >= MIN_HISTORY_BARS:
                    self.feed.store_candles(symbol, tf, bars, f"XM MT5 {self.symbol_map[symbol]}")

    def _ticks_sync(self) -> list[Quote]:
        mt5 = self._mt5
        out: list[Quote] = []
        now = time.time()
        for symbol, name in self.symbol_map.items():
            tick = mt5.symbol_info_tick(name)
            if tick is None or not tick.bid:
                continue
            mid = (tick.bid + tick.ask) / 2.0 if tick.ask else tick.bid
            out.append(
                Quote(
                    symbol=symbol,
                    price=float(mid),
                    bid=float(tick.bid),
                    ask=float(tick.ask) if tick.ask else None,
                    change_pct=None,
                    volume_24h=None,
                    quote_ts=float(tick.time) - self._utc_offset,
                    received_ts=now,
                    provider="mt5",
                    provider_label="XM MT5",
                    provider_symbol=name,
                )
            )
        return out

    async def run(self) -> None:
        while True:
            try:
                if not self.symbol_map:
                    if self.health.enabled:
                        await asyncio.sleep(30.0)
                        if await self.connect():
                            await self.bootstrap()
                        continue
                    await asyncio.sleep(30.0)
                    continue
                quotes = await asyncio.to_thread(self._ticks_sync)
                for q in quotes:
                    self.feed.update_quote(q)
                if quotes:
                    self.health.mark_ok()
                elif time.time() - self.health.last_ok_ts > 30.0:
                    self.health.mark_down("No ticks from MT5 terminal")
                if time.time() - self._last_rates_refresh > 30.0:
                    self._last_rates_refresh = time.time()
                    for symbol in self.symbol_map:
                        for tf in TIMEFRAME_SECONDS:
                            for bar in await asyncio.to_thread(self._rates_sync, symbol, tf, 3):
                                self.feed.upsert_candle(symbol, tf, bar)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.health.mark_down(f"MT5 loop: {type(exc).__name__} {str(exc)[:100]}")
                self.symbol_map = {}
            await asyncio.sleep(1.0)
