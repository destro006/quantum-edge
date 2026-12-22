"""Real-Time Breaking X (Twitter) Stream (`wss://news.treeofalpha.com/ws`), REST Seed, Optional xAI Grok & Multi-Asset RSS."""

from __future__ import annotations

import asyncio
from calendar import timegm
from datetime import datetime, timezone
import json
import logging
import re
import time
from typing import Any, Awaitable, Callable

import feedparser
import httpx

from app.config import settings

logger = logging.getLogger("quantum_edge.news.x_stream")

TREEOFALPHA_WS_URL = "wss://news.treeofalpha.com/ws"
TREEOFALPHA_REST_URL = "https://news.treeofalpha.com/api/news?limit=45"

CRYPTO_ALL = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT", "DOGE/USDT"]
FX_MAJORS = ["EURUSD", "GBPUSD", "USDJPY", "GBPJPY", "AUDUSD", "USDCAD", "EURJPY"]
METALS = ["XAUUSD", "XAGUSD"]
INDICES = ["NAS100", "US30"]

EXPANDED_RSS_FEEDS: list[tuple[str, str, list[str]]] = [
    ("ForexLive", "https://www.forexlive.com/feed/news", ["XAUUSD", "EURUSD", "GBPUSD", "USDJPY", "NAS100"]),
    ("FXStreet", "https://www.fxstreet.com/rss/news", ["XAUUSD", "EURUSD", "GBPUSD", "USDJPY", "GBPJPY"]),
    ("Investing Emtia", "https://www.investing.com/rss/news_11.rss", ["XAUUSD", "XAGUSD"]),
    ("Investing Forex", "https://www.investing.com/rss/news_1.rss", FX_MAJORS),
    ("Investing Makro", "https://www.investing.com/rss/news_14.rss", ["XAUUSD", "EURUSD", "NAS100", "US30"]),
    (
        "Yahoo Finance Metals",
        "https://feeds.finance.yahoo.com/rss/2.0/headline?s=GC=F,SI=F&region=US&lang=en-US",
        METALS,
    ),
    (
        "Yahoo Finance FX",
        "https://feeds.finance.yahoo.com/rss/2.0/headline?s=EURUSD=X,GBPUSD=X,JPY=X,AUDUSD=X,CAD=X&region=US&lang=en-US",
        ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD"],
    ),
    (
        "Yahoo Finance Indices",
        "https://feeds.finance.yahoo.com/rss/2.0/headline?s=NQ=F,YM=F&region=US&lang=en-US",
        INDICES,
    ),
    ("CoinDesk", "https://www.coindesk.com/arc/outboundfeeds/rss/", CRYPTO_ALL),
    ("Cointelegraph", "https://cointelegraph.com/rss", CRYPTO_ALL),
]

HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    )
}

COIN_TO_SYMBOL_MAP: dict[str, str] = {
    "BTC": "BTC/USDT",
    "ETH": "ETH/USDT",
    "SOL": "SOL/USDT",
    "BNB": "BNB/USDT",
    "XRP": "XRP/USDT",
    "DOGE": "DOGE/USDT",
    "XAU": "XAUUSD",
    "GOLD": "XAUUSD",
    "XAG": "XAGUSD",
    "SILVER": "XAGUSD",
}


def parse_treeofalpha_item(raw: dict[str, Any]) -> dict[str, Any] | None:
    """Normalize a TreeOfAlpha WebSocket or REST JSON payload into a clean raw event dict without fabricating timestamps."""
    if not isinstance(raw, dict):
        return None
    title = str(raw.get("title") or "").strip()
    body = str(raw.get("body") or "").strip()
    full_text = title if (not body or body in title) else f"{title} — {body}"
    full_text = re.sub(r"\s+", " ", full_text).strip()
    if len(full_text) < 8:
        return None

    source_raw = str(raw.get("source") or "TreeOfAlpha").strip()
    handle = ""
    info = raw.get("info")
    if isinstance(info, dict) and info.get("twitterId"):
        m_h = re.search(r"@([A-Za-z0-9_]{2,30})", title)
        if m_h:
            handle = f"@{m_h.group(1)}"
    if not handle:
        m_prefix = re.match(r"^([A-Za-z0-9_]{3,25})\s*\(@([A-Za-z0-9_]{2,30})\)", full_text)
        if m_prefix:
            handle = f"@{m_prefix.group(2)}"
            source_raw = f"𝕏 @{m_prefix.group(2)}"
        elif source_raw.lower() in ("twitter", "x", "blogs"):
            m_any = re.search(r"@([A-Za-z0-9_]{3,28})", full_text)
            if m_any:
                handle = f"@{m_any.group(1)}"
                source_raw = f"𝕏 @{m_any.group(1)}"
            else:
                source_raw = "𝕏 Canlı Akış"

    ts_raw = raw.get("time") or raw.get("timestamp")
    ingested_now = time.time()
    if isinstance(ts_raw, (int, float)) and ts_raw > 0:
        pub_ts: float | None = float(ts_raw) / 1000.0 if ts_raw > 1e11 else float(ts_raw)
        pub_ts = min(pub_ts, ingested_now + 5.0)
        pub_iso = datetime.fromtimestamp(pub_ts, tz=timezone.utc).isoformat()
        has_published_ts = True
    else:
        pub_ts = None
        pub_iso = ""
        has_published_ts = False

    hinted: list[str] = []
    coin = str(raw.get("coin") or "").upper().strip()
    if coin in COIN_TO_SYMBOL_MAP:
        hinted.append(COIN_TO_SYMBOL_MAP[coin])
    for s_tok in raw.get("symbols") or []:
        s_up = str(s_tok).upper().replace("_", "").replace("-", "")
        for k_coin, mapped in COIN_TO_SYMBOL_MAP.items():
            if s_up.startswith(k_coin) and mapped not in hinted:
                hinted.append(mapped)

    return {
        "id": str(raw.get("_id") or raw.get("id") or "")[:24],
        "title": full_text[:340],
        "source": source_raw[:48] or "TreeOfAlpha",
        "source_handle": handle,
        "published_at": pub_iso,
        "published_ts": pub_ts,
        "has_published_ts": has_published_ts,
        "available_ts": ingested_now,
        "hinted_symbols": hinted,
        "url": str(raw.get("url") or raw.get("link") or ""),
        "origin": "TREEOFALPHA",
    }


async def fetch_treeofalpha_rest_seed(limit: int = 35) -> list[dict[str, Any]]:
    """Seed real recent X tweets & terminal wires via TreeOfAlpha public REST API."""
    url = f"https://news.treeofalpha.com/api/news?limit={max(5, min(60, limit))}"
    try:
        async with httpx.AsyncClient(timeout=4.5, follow_redirects=True) as client:
            resp = await client.get(url, headers=HTTP_HEADERS)
            if resp.status_code != 200:
                return []
            payload = resp.json()
            if not isinstance(payload, list):
                return []
            out: list[dict[str, Any]] = []
            for row in payload:
                parsed = parse_treeofalpha_item(row)
                if parsed is not None:
                    out.append(parsed)
            return out
    except Exception:
        return []


async def _fetch_single_rss(
    client: httpx.AsyncClient,
    source: str,
    url: str,
    default_assets: list[str],
) -> list[dict[str, Any]]:
    resp = await client.get(url, headers=HTTP_HEADERS)
    if resp.status_code != 200:
        raise RuntimeError(f"{source}: HTTP {resp.status_code}")
    parsed = feedparser.parse(resp.text)
    out: list[dict[str, Any]] = []
    ingested_now = time.time()
    for entry in parsed.entries[:6]:
        title = str(entry.get("title") or "").strip()
        if not title:
            continue
        published = entry.get("published_parsed") or entry.get("updated_parsed")
        if published:
            pub_ts: float | None = min(float(timegm(published)), ingested_now + 5.0)
            pub_iso = datetime.fromtimestamp(pub_ts, tz=timezone.utc).isoformat()
            has_published_ts = True
        else:
            pub_ts = None
            pub_iso = ""
            has_published_ts = False
        out.append(
            {
                "id": "",
                "title": title[:320],
                "source": source,
                "source_handle": "",
                "published_at": pub_iso,
                "published_ts": pub_ts,
                "has_published_ts": has_published_ts,
                "available_ts": ingested_now,
                "hinted_symbols": list(default_assets[:3]),
                "url": str(entry.get("link") or ""),
                "origin": "RSS",
            }
        )
    return out


async def fetch_expanded_macro_rss(limit: int = 36) -> tuple[list[dict[str, Any]], int, str]:
    """Fetch multi-asset Gold, Silver, Forex, Indices & Crypto RSS feeds concurrently."""
    async with httpx.AsyncClient(timeout=4.5, follow_redirects=True) as client:
        results = await asyncio.gather(
            *(_fetch_single_rss(client, src, url, assets) for src, url, assets in EXPANDED_RSS_FEEDS),
            return_exceptions=True,
        )
    collected: list[dict[str, Any]] = []
    ok_count = 0
    errors: list[str] = []
    for res in results:
        if isinstance(res, BaseException):
            errors.append(str(res)[:70] or type(res).__name__)
            continue
        ok_count += 1
        collected.extend(res)
    collected.sort(key=lambda x: float(x.get("published_ts") or x.get("available_ts") or 0.0), reverse=True)
    return collected[:limit], ok_count, "; ".join(errors[:3])


async def fetch_optional_xai_grok_posts() -> list[dict[str, Any]]:
    """Optional power-user xAI Grok live X search layer when `settings.xai_api_key` is configured."""
    xai_key = (getattr(settings, "xai_api_key", "") or "").strip()
    watchlist = (getattr(settings, "custom_x_watchlist", "") or "").strip()
    if not xai_key:
        return []
    prompt = (
        f"Summarize up to 4 real breaking financial X posts from the last 60 minutes matching ({watchlist or 'Fed, Powell, XAUUSD, BTC'}). "
        'Return ONLY a JSON array: [{"handle":"@...", "text":"...", "symbols":["XAUUSD"]}].'
    )
    try:
        async with httpx.AsyncClient(timeout=5.5) as client:
            r = await client.post(
                "https://api.x.ai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {xai_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": "grok-2-latest",
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.1,
                },
            )
            if r.status_code != 200:
                return []
            content = r.json()["choices"][0]["message"]["content"]
            m = re.search(r"\[.*\]", content, re.DOTALL)
            if not m:
                return []
            rows = json.loads(m.group(0))
            ingested_now = time.time()
            out: list[dict[str, Any]] = []
            for row in rows[:4]:
                txt = str(row.get("text") or "").strip()
                if not txt:
                    continue
                h = str(row.get("handle") or "@x_grok").strip()
                if not h.startswith("@"):
                    h = f"@{h}"
                out.append(
                    {
                        "id": "",
                        "title": txt[:320],
                        "source": f"𝕏 {h}",
                        "source_handle": h,
                        "published_at": "",
                        "published_ts": None,
                        "has_published_ts": False,
                        "available_ts": ingested_now,
                        "hinted_symbols": [str(s) for s in (row.get("symbols") or [])][:3],
                        "url": "",
                        "origin": "XAI_GROK",
                    }
                )
            return out
    except Exception:
        return []


async def run_treeofalpha_ws_listener(
    on_raw_event: Callable[[dict[str, Any]], Awaitable[None]],
    ws_status_sink: dict[str, Any] | None = None,
) -> None:
    """
    Auto-reconnecting <2s real-time X / Breaking Wire WebSocket client (`wss://news.treeofalpha.com/ws`).
    Uses exponential backoff on network drops and never blocks the main event loop.
    """
    import websockets

    attempt = 0
    while True:
        try:
            async with websockets.connect(
                TREEOFALPHA_WS_URL,
                ping_interval=22,
                ping_timeout=20,
                close_timeout=5,
                max_size=524_288,
            ) as ws:
                attempt = 0
                if ws_status_sink is not None:
                    ws_status_sink["connected"] = True
                    ws_status_sink["last_connected_ts"] = time.time()
                    ws_status_sink["last_error"] = ""
                async for raw_msg in ws:
                    try:
                        data = json.loads(raw_msg)
                        parsed = parse_treeofalpha_item(data)
                        if parsed is not None:
                            if ws_status_sink is not None:
                                ws_status_sink["messages_received"] = int(ws_status_sink.get("messages_received", 0)) + 1
                                ws_status_sink["last_msg_ts"] = time.time()
                            await on_raw_event(parsed)
                    except Exception:
                        continue
        except asyncio.CancelledError:
            if ws_status_sink is not None:
                ws_status_sink["connected"] = False
            break
        except Exception as exc:
            if ws_status_sink is not None:
                ws_status_sink["connected"] = False
                ws_status_sink["last_error"] = f"{type(exc).__name__}: {str(exc)[:80]}"
            backoff = min(45.0, 2.5 * (1.7 ** min(attempt, 6)))
            attempt += 1
            await asyncio.sleep(backoff)
