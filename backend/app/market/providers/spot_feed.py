"""Real-Time Spot Market Data Provider (TwelveData + Finnhub WS + Swissquote Spot + TradingView/CNBC Live Indices).

Priority Cascade for Metals, FX Majors & Indices (when XM MT5 is not connected):
  1. TwelveData WebSocket/REST (when TWELVEDATA_API_KEY is configured)
  2. Finnhub WebSocket OANDA Spot stream (when FINNHUB_API_KEY is configured)
  3. Keyless Real-Time Interbank Spot (Swissquote BBO Quotes for XAU/USD, XAG/USD, and all 7 FX Majors)
  4. Keyless Real-Time Index CFD/Futures Cascade for NAS100 & US30:
     - Tier 2: TradingView Real-Time Scanner JSON API (`cfd/scan` + `global/scan`, <250ms)
     - Tier 3: CNBC Real-Time Quote Webservice JSON (`@ND.1|.NDX|@YM.1|.DJI`)
     - Tier 4: Yahoo Finance Final Fallback (`^NDX` / `^DJI`, marked `is_fallback=True` ONLY if Tiers 1-3 all fail)
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import logging
import time
from typing import TYPE_CHECKING, Any

import httpx
import websockets

from app.config import settings
from app.database import ring_store
from app.market.providers.base import MIN_HISTORY_BARS, TIMEFRAME_SECONDS, ProviderHealth, Quote, aggregate_bars
from app.market.schedule import evaluate_market_schedule, is_us_regular_equity_session
from app.utils.fast_json import create_shared_http_client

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

INDEX_SYMBOLS: tuple[str, ...] = ("NAS100", "US30")

TV_INDEX_TICKER_CANDIDATES: dict[str, list[str]] = {
    "NAS100": ["OANDA:NAS100USD", "FOREXCOM:NSXUSD", "CAPITALCOM:US100", "NASDAQ:NDX"],
    "US30": ["OANDA:US30USD", "FOREXCOM:DJI", "CAPITALCOM:US30", "DJ:DJI"],
}

TV_CASH_ONLY_TICKERS: set[str] = {"NASDAQ:NDX", "DJ:DJI"}

CNBC_INDEX_CANDIDATES: dict[str, list[str]] = {
    "NAS100": ["@ND.1", ".NDX"],
    "US30": ["@YM.1", ".DJI"],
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
WEEKEND_POLL_INTERVAL_SEC = 120.0
MAX_BASIS_REL_SHIFT = 0.05

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept": "application/json",
}

TV_HEADERS = {
    **HEADERS,
    "Origin": "https://www.tradingview.com",
    "Referer": "https://www.tradingview.com/",
    "Content-Type": "application/json",
}


def _clamp_weekend_quote_ts(symbol: str, raw_qts: float, now_ts: float) -> float:
    sched = evaluate_market_schedule(symbol, now_ts=now_ts)
    if not sched.market_open and sched.closed_since_ts > 0:
        return min(raw_qts, sched.closed_since_ts)
    return min(raw_qts, now_ts)


def align_bars_to_live_scale(
    bars: list[dict[str, Any]],
    live_price: float,
    tf_sec: int,
    max_rel_shift: float = MAX_BASIS_REL_SHIFT,
) -> list[dict[str, Any]]:
    """
    Align historical OHLCV bars onto the active live quote scale (e.g. NQ=F/^NDX <-> OANDA:NAS100USD)
    with a strict `< 5%` sanity guard so EMA, RSI, Supertrend, and ATR never see an artificial basis jump.
    """
    if not bars:
        return []
    last_close = float(bars[-1]["close"])
    offset = 0.0
    if live_price > 0 and last_close > 0:
        rel_diff = abs(live_price - last_close) / last_close
        if rel_diff < max_rel_shift:
            offset = live_price - last_close

    dedup: dict[int, dict[str, Any]] = {}
    for b in bars:
        bucket = (int(b["time"]) // tf_sec) * tf_sec
        dedup[bucket] = {
            "time": bucket,
            "open": round(float(b["open"]) + offset, 5),
            "high": round(float(b["high"]) + offset, 5),
            "low": round(float(b["low"]) + offset, 5),
            "close": round(float(b["close"]) + offset, 5),
            "volume": float(b.get("volume", 0.0)),
        }
    return [dedup[t] for t in sorted(dedup)]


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
            if best_bid is None or (a_f - b_f) < (best_ask - best_bid):  # type: ignore[operator]
                best_bid = b_f
                best_ask = a_f
                best_ts_ms = ts_val

    if best_bid is None or best_ask is None:
        return None

    mid = (best_bid + best_ask) / 2.0
    raw_qts = best_ts_ms / 1000.0 if best_ts_ms > 1e12 else (best_ts_ms if best_ts_ms > 1e9 else now)
    qts = _clamp_weekend_quote_ts(symbol, raw_qts, now)
    return Quote(
        symbol=symbol,
        price=mid,
        bid=best_bid,
        ask=best_ask,
        change_pct=None,
        volume_24h=None,
        quote_ts=qts,
        received_ts=now,
        provider="spot",
        provider_label="SWISSQUOTE SPOT",
        provider_symbol=f"OANDA:{symbol}",
        spread_estimated=False,
        is_fallback=False,
        is_spot=True,
    )


def parse_tradingview_scan_payload(payload: Any, now_ts: float | None = None) -> dict[str, Quote]:
    """
    Parse TradingView Scanner JSON (`{"data": [{"s": "OANDA:US30USD", "d": [close, bid, ask, high, low, change]}]}`)
    into live `Quote` objects for `NAS100` and `US30`.
    """
    if not isinstance(payload, dict):
        return {}
    rows = payload.get("data")
    if not isinstance(rows, list):
        return {}

    now = now_ts if now_ts is not None else time.time()
    by_ticker: dict[str, list[Any]] = {}
    for row in rows:
        if isinstance(row, dict) and isinstance(row.get("s"), str) and isinstance(row.get("d"), list):
            by_ticker[row["s"].upper()] = row["d"]

    out: dict[str, Quote] = {}
    us_cash_open = is_us_regular_equity_session(now)

    for sym, candidates in TV_INDEX_TICKER_CANDIDATES.items():
        for tk_name in candidates:
            # Outside US regular cash hours (09:30-16:15 ET) on weekdays, skip frozen cash-only index tickers
            # if we want CNBC 24/5 Globex futures (`@ND.1` / `@YM.1`) to take over; still allow cash ticker
            # during weekend closure (for Friday close) or during US regular hours!
            sched = evaluate_market_schedule(sym, now_ts=now)
            if sched.market_open and not us_cash_open and tk_name in TV_CASH_ONLY_TICKERS:
                continue

            d = by_ticker.get(tk_name.upper())
            if not d or len(d) < 1 or d[0] is None:
                continue
            try:
                close_px = float(d[0])
            except (TypeError, ValueError):
                continue
            if close_px <= 0:
                continue

            bid_px = float(d[1]) if len(d) > 1 and d[1] is not None and float(d[1]) > 0 else None
            ask_px = float(d[2]) if len(d) > 2 and d[2] is not None and float(d[2]) > 0 else None
            if bid_px is not None and ask_px is not None and ask_px >= bid_px:
                # Guard against wide stale off-session BBO spreads (>0.4% of index)
                if (ask_px - bid_px) / close_px > 0.004:
                    bid_px = ask_px = None
                else:
                    close_px = (bid_px + ask_px) / 2.0
            else:
                bid_px = ask_px = None

            chg_pct = float(d[5]) if len(d) > 5 and d[5] is not None else None
            qts = _clamp_weekend_quote_ts(sym, now, now)
            out[sym] = Quote(
                symbol=sym,
                price=close_px,
                bid=bid_px,
                ask=ask_px,
                change_pct=chg_pct,
                volume_24h=None,
                quote_ts=qts,
                received_ts=now,
                provider="spot",
                provider_label="TRADINGVIEW CANLI CFD",
                provider_symbol=tk_name,
                spread_estimated=(bid_px is None),
                is_fallback=False,
                is_spot=True,
            )
            break
    return out


def parse_cnbc_quote_payload(payload: Any, now_ts: float | None = None) -> dict[str, Quote]:
    """Parse CNBC Real-Time Quote Webservice JSON (`@ND.1|.NDX|@YM.1|.DJI`) into live `Quote` objects."""
    if not isinstance(payload, dict):
        return {}
    fq = (payload.get("FormattedQuoteResult") or {}).get("FormattedQuote")
    if isinstance(fq, dict):
        fq = [fq]
    if not isinstance(fq, list):
        return {}

    now = now_ts if now_ts is not None else time.time()
    by_sym: dict[str, dict[str, Any]] = {}
    for item in fq:
        if isinstance(item, dict) and item.get("symbol"):
            by_sym[str(item["symbol"]).upper()] = item

    out: dict[str, Quote] = {}
    for sym, cands in CNBC_INDEX_CANDIDATES.items():
        for c_tk in cands:
            raw_item = by_sym.get(c_tk.upper())
            if not raw_item:
                continue
            last_str = str(raw_item.get("last") or "").replace(",", "").strip()
            if not last_str or last_str.lower() == "none":
                continue
            try:
                px = float(last_str)
            except ValueError:
                continue
            if px <= 0:
                continue

            chg_pct: float | None = None
            chg_raw = str(raw_item.get("change_pct") or "").replace("%", "").replace("+", "").strip()
            if chg_raw and chg_raw.lower() != "none":
                try:
                    chg_pct = float(chg_raw)
                except ValueError:
                    chg_pct = None

            raw_qts = now
            lt_iso = str(raw_item.get("last_time") or "").strip()
            if lt_iso and lt_iso.lower() != "none":
                try:
                    raw_qts = datetime.fromisoformat(lt_iso).timestamp()
                except Exception:
                    raw_qts = now

            qts = _clamp_weekend_quote_ts(sym, raw_qts, now)
            out[sym] = Quote(
                symbol=sym,
                price=px,
                bid=None,
                ask=None,
                change_pct=chg_pct,
                volume_24h=None,
                quote_ts=qts,
                received_ts=now,
                provider="spot",
                provider_label="CNBC CANLI ENDEKS",
                provider_symbol=c_tk,
                spread_estimated=True,
                is_fallback=False,
                is_spot=True,
            )
            break
    return out


class SpotFeedProvider:
    """
    Real-Time Spot & Live Index Feed for Metals, Forex & Indices (`NAS100`, `US30`):
      - Uses TwelveData REST/WS when `TWELVEDATA_API_KEY` is provided
      - Uses Finnhub OANDA WS when `FINNHUB_API_KEY` is provided
      - Uses keyless real-time Swissquote interbank BBO Spot feed for Metals & FX
      - Uses keyless Multi-Tier Live Index Bridge (TradingView CFD Scanner -> CNBC Real-Time -> Yahoo Fallback) for `NAS100` & `US30`
    """

    def __init__(self, feed: "MarketDataFeed") -> None:
        self.feed = feed
        self.health = ProviderHealth(key="spot", label="SWISSQUOTE SPOT")
        self._sem = asyncio.Semaphore(10)
        self._last_hist_refresh: float = 0.0
        self._last_closed_poll_ts: dict[str, float] = {}
        self._active_index_scale_source: dict[str, str] = {}
        self._client: httpx.AsyncClient | None = None

    def _get_shared_client(self, timeout: float = 2.5) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = create_shared_http_client(
                timeout=timeout,
                max_keepalive_connections=30,
                max_connections=60,
                follow_redirects=True,
            )
        return self._client

    async def close(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    def owned_symbols(self) -> list[str]:
        return [s for s, owner in self.feed.owner.items() if owner == "spot"]

    @staticmethod
    def _align_bars_to_spot(bars: list[dict[str, Any]], spot_price: float, tf_sec: int) -> list[dict[str, Any]]:
        """Continuously align historical candle closes onto live Spot/CFD price (zero futures basis jump)."""
        return align_bars_to_live_scale(bars, spot_price, tf_sec, max_rel_shift=MAX_BASIS_REL_SHIFT)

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

    def _rebase_cached_index_candles_if_needed(self, q: Quote) -> None:
        """
        Keep cached OHLCV candles on the exact same price scale when an index switches between
        cash (`^NDX` / `NASDAQ:NDX`), CFD (`OANDA:NAS100USD`), or Globex (`@ND.1`), preventing basis spikes.
        """
        if q.symbol not in INDEX_SYMBOLS:
            return
        prev_src = self._active_index_scale_source.get(q.symbol)
        self._active_index_scale_source[q.symbol] = q.provider_symbol
        if prev_src == q.provider_symbol:
            return
        for tf, step in TIMEFRAME_SECONDS.items():
            buf = ring_store.get_candles(q.symbol, tf)
            if len(buf) >= 5:
                aligned = align_bars_to_live_scale(buf, q.price, step, max_rel_shift=MAX_BASIS_REL_SHIFT)
                ring_store.set_candles(q.symbol, tf, aligned)

    def _should_throttle_closed_symbol(self, symbol: str, now_ts: float) -> bool:
        sched = evaluate_market_schedule(symbol, now_ts=now_ts)
        if sched.market_open:
            return False
        if symbol not in self.feed.quotes:
            return False
        last_poll = self._last_closed_poll_ts.get(symbol, 0.0)
        return (now_ts - last_poll) < WEEKEND_POLL_INTERVAL_SEC

    async def _poll_swissquote_symbol(self, client: httpx.AsyncClient, symbol: str) -> Quote | None:
        pair = SWISSQUOTE_PAIRS.get(symbol)
        if not pair:
            return None
        now = time.time()
        if self._should_throttle_closed_symbol(symbol, now):
            return self.feed.quotes.get(symbol)
        base, ccy = pair
        url = f"https://forex-data-feed.swissquote.com/public-quotes/bboquotes/instrument/{base}/{ccy}"
        async with self._sem:
            try:
                r = await client.get(url, headers=HEADERS)
                if r.status_code != 200:
                    return None
                q = parse_swissquote_payload(symbol, r.json(), now_ts=time.time())
                if q is not None:
                    self._last_closed_poll_ts[symbol] = time.time()
                    self.feed.update_quote(q)
                return q
            except Exception as exc:
                self.health.mark_error(f"Swissquote {symbol}: {type(exc).__name__}")
                return None

    async def _poll_live_indices(self, client: httpx.AsyncClient, symbols: list[str]) -> list[Quote]:
        """
        Multi-Tier Zero-Key Live Index Bridge for `NAS100` & `US30`:
          - Tier 2: TradingView Real-Time Scanner JSON (`cfd/scan` + `global/scan`)
          - Tier 3: CNBC Real-Time Quote Webservice JSON (`@ND.1|.NDX|@YM.1|.DJI`)
          - Tier 4: Yahoo Finance Final Fallback (`^NDX` / `^DJI`, marked `is_fallback=True` ONLY if Tiers 2 & 3 fail)
        """
        now = time.time()
        due_symbols: list[str] = []
        cached_closed: list[Quote] = []
        for s in symbols:
            if self._should_throttle_closed_symbol(s, now):
                existing = self.feed.quotes.get(s)
                if existing is not None:
                    cached_closed.append(existing)
            else:
                due_symbols.append(s)

        if not due_symbols:
            return cached_closed

        resolved: dict[str, Quote] = {}

        # Tier 2: TradingView Real-Time Scanner (`cfd/scan` -> `global/scan`)
        all_tickers: list[str] = []
        for s in due_symbols:
            all_tickers.extend(TV_INDEX_TICKER_CANDIDATES.get(s, []))
        if all_tickers:
            tv_body = {
                "symbols": {"tickers": all_tickers},
                "columns": ["close", "bid", "ask", "high", "low", "change"],
            }
            for tv_url in (
                "https://scanner.tradingview.com/cfd/scan",
                "https://scanner.tradingview.com/global/scan",
            ):
                missing_before = [s for s in due_symbols if s not in resolved]
                if not missing_before:
                    break
                async with self._sem:
                    try:
                        r_tv = await client.post(tv_url, json=tv_body, headers=TV_HEADERS)
                        if r_tv.status_code == 200:
                            parsed_tv = parse_tradingview_scan_payload(r_tv.json(), now_ts=time.time())
                            for k_sym, q_tv in parsed_tv.items():
                                if k_sym in due_symbols and k_sym not in resolved:
                                    resolved[k_sym] = q_tv
                    except Exception as exc:
                        self.health.mark_error(f"TV Index: {type(exc).__name__}")

        # Tier 3: CNBC Real-Time Quote Webservice (`@ND.1|.NDX|@YM.1|.DJI`) for any remaining symbol
        still_missing = [s for s in due_symbols if s not in resolved]
        if still_missing:
            cnbc_url = (
                "https://quote.cnbc.com/quote-html-webservice/restQuote/symbolType/symbol"
                "?symbols=@ND.1|.NDX|@YM.1|.DJI&output=json"
            )
            async with self._sem:
                try:
                    r_cnbc = await client.get(cnbc_url, headers=HEADERS)
                    if r_cnbc.status_code == 200:
                        parsed_cnbc = parse_cnbc_quote_payload(r_cnbc.json(), now_ts=time.time())
                        for k_sym, q_cnbc in parsed_cnbc.items():
                            if k_sym in still_missing:
                                resolved[k_sym] = q_cnbc
                except Exception as exc:
                    self.health.mark_error(f"CNBC Index: {type(exc).__name__}")

        # Tier 4: Final Fallback to Yahoo Finance ONLY if Tiers 2 & 3 both failed!
        for s in due_symbols:
            if s in resolved:
                continue
            y_sym = YAHOO_SEED_MAP.get(s)
            if not y_sym:
                continue
            res_y = await self.feed.yahoo._chart(client, y_sym, "1d", "1d")
            meta = (res_y or {}).get("meta") or {}
            px = meta.get("regularMarketPrice")
            qts = meta.get("regularMarketTime")
            if px is not None and qts is not None and float(px) > 0:
                now_y = time.time()
                sched = evaluate_market_schedule(s, now_ts=now_y)
                prev = meta.get("chartPreviousClose") or meta.get("previousClose")
                chg = round((float(px) - float(prev)) / float(prev) * 100.0, 3) if prev else None
                resolved[s] = Quote(
                    symbol=s,
                    price=float(px),
                    bid=None,
                    ask=None,
                    change_pct=chg,
                    volume_24h=float(meta.get("regularMarketVolume") or 0.0),
                    quote_ts=_clamp_weekend_quote_ts(s, float(qts), now_y),
                    received_ts=now_y,
                    provider="spot",
                    provider_label="YEDEK AKIŞ (YFINANCE)" if sched.market_open else "CUMA KAPANIŞ (ENDEKS)",
                    provider_symbol=y_sym,
                    spread_estimated=True,
                    is_fallback=bool(sched.market_open),  # Never mark weekend close as delayed fallback!
                    is_spot=not sched.market_open,
                )

        emitted: list[Quote] = list(cached_closed)
        for s, q in resolved.items():
            self._last_closed_poll_ts[s] = time.time()
            self._rebase_cached_index_candles_if_needed(q)
            self.feed.update_quote(q)
            emitted.append(q)
        return emitted

    async def _poll_twelvedata_symbol(self, client: httpx.AsyncClient, symbol: str) -> Quote | None:
        key = settings.twelvedata_api_key.strip()
        td_sym = TWELVEDATA_SYMBOLS.get(symbol)
        if not key or not td_sym:
            return None
        now = time.time()
        if self._should_throttle_closed_symbol(symbol, now):
            return self.feed.quotes.get(symbol)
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
                now_rx = time.time()
                q = Quote(
                    symbol=symbol,
                    price=px,
                    bid=None,
                    ask=None,
                    change_pct=None,
                    volume_24h=None,
                    quote_ts=_clamp_weekend_quote_ts(symbol, now_rx, now_rx),
                    received_ts=now_rx,
                    provider="spot",
                    provider_label="TWELVEDATA SPOT",
                    provider_symbol=td_sym,
                    spread_estimated=True,
                    is_fallback=False,
                    is_spot=True,
                )
                self._last_closed_poll_ts[symbol] = now_rx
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
        needs_rebase = symbol in ("XAUUSD", "XAGUSD", "NAS100", "US30") and spot_q is not None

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
                src = "LIVE CFD/SPOT (ALIGNED)" if symbol in INDEX_SYMBOLS else "SWISSQUOTE SPOT (ALIGNED)"
            else:
                bars = self._align_bars_utc(raw_bars, step)
                src = "SPOT FX HISTORY" if y_sym.endswith("=X") else "CASH INDEX HISTORY"

            if len(bars) >= MIN_HISTORY_BARS or (tf in ("1m", "1d") and len(bars) >= 5):
                self.feed.store_candles(symbol, tf, bars, src)
                if tf == "1h" and len(bars) >= 240:
                    self.feed.store_candles(symbol, "4h", aggregate_bars(bars, 14400), src)

        # Ensure Friday closing quote is populated from clean history if market is closed and quote was missing
        if symbol not in self.feed.quotes:
            bars_15m = ring_store.get_candles(symbol, "15m") or ring_store.get_candles(symbol, "1h")
            if bars_15m:
                now_seed = time.time()
                sched = evaluate_market_schedule(symbol, now_ts=now_seed)
                last_b = bars_15m[-1]
                self.feed.update_quote(
                    Quote(
                        symbol=symbol,
                        price=float(last_b["close"]),
                        bid=None,
                        ask=None,
                        change_pct=None,
                        volume_24h=None,
                        quote_ts=_clamp_weekend_quote_ts(symbol, float(last_b["time"]), now_seed),
                        received_ts=now_seed,
                        provider="spot",
                        provider_label="CUMA KAPANIŞ" if not sched.market_open else "YEDEK AKIŞ",
                        provider_symbol=y_sym,
                        spread_estimated=True,
                        is_fallback=bool(sched.market_open),
                        is_spot=not sched.market_open,
                    )
                )

    async def poll_once(self, client: httpx.AsyncClient) -> int:
        symbols = self.owned_symbols()
        if not symbols:
            return 0
        tasks: list[Any] = []
        index_syms: list[str] = []
        use_td = bool(settings.twelvedata_api_key.strip())
        for sym in symbols:
            if use_td:
                tasks.append(self._poll_twelvedata_symbol(client, sym))
            elif sym in SWISSQUOTE_PAIRS:
                tasks.append(self._poll_swissquote_symbol(client, sym))
            elif sym in INDEX_SYMBOLS:
                index_syms.append(sym)

        ok = 0
        if tasks:
            res = await asyncio.gather(*tasks, return_exceptions=True)
            ok += sum(1 for r in res if isinstance(r, Quote))
        if index_syms:
            idx_quotes = await self._poll_live_indices(client, index_syms)
            ok += len(idx_quotes)

        if ok:
            lbl = "TWELVEDATA SPOT" if use_td else "SWISSQUOTE + TV/CNBC SPOT"
            self.health.label = lbl
            self.health.mark_ok(f"{ok}/{len(symbols)} live Spot/Index quotes · {SWISSQUOTE_INTERVAL_SEC:.1f}s")
        elif time.time() - self.health.last_ok_ts > 45.0:
            self.health.mark_down(self.health.last_error or "Spot feed unreachable")
        return ok

    async def bootstrap(self) -> None:
        symbols = self.owned_symbols()
        if not symbols:
            return
        client = self._get_shared_client(timeout=4.0)
        await self.poll_once(client)
        await asyncio.gather(
            *(self._load_spot_history_for_symbol(client, s) for s in symbols),
            return_exceptions=True,
        )
        for s in symbols:
            if s in INDEX_SYMBOLS and s in self.feed.quotes:
                self._active_index_scale_source[s] = self.feed.quotes[s].provider_symbol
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
                                    quote_ts=_clamp_weekend_quote_ts(sym, qts, now),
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
            client = self._get_shared_client(timeout=2.5)
            while True:
                started = time.time()
                try:
                    if client.is_closed:
                        client = self._get_shared_client(timeout=2.5)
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
