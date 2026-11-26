"""Live RSS financial news aggregator and real economic calendar (ForexFactory weekly feed).

No fallback or placeholder headlines/events are ever produced: if a source is unreachable it is simply
absent and its status is reported.
"""

from __future__ import annotations

import asyncio
from calendar import timegm
from datetime import datetime, timezone
import hashlib
import time
from typing import Any

import feedparser
import httpx

from app.models import EconomicEvent

CRYPTO = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT", "DOGE/USDT"]
RSS_FEEDS: list[tuple[str, str, list[str]]] = [
    ("CoinDesk", "https://www.coindesk.com/arc/outboundfeeds/rss/", CRYPTO),
    ("Cointelegraph", "https://cointelegraph.com/rss", CRYPTO),
    ("FXStreet", "https://www.fxstreet.com/rss/news", ["XAUUSD", "EURUSD", "GBPUSD", "USDJPY", "GBPJPY"]),
    (
        "Yahoo Finance",
        "https://feeds.finance.yahoo.com/rss/2.0/headline?s=GC=F,SI=F&region=US&lang=en-US",
        ["XAUUSD", "XAGUSD"],
    ),
    (
        "Yahoo Finance",
        "https://feeds.finance.yahoo.com/rss/2.0/headline?s=EURUSD=X,GBPUSD=X,JPY=X,AUDUSD=X,CAD=X&region=US&lang=en-US",
        ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD"],
    ),
    (
        "Yahoo Finance",
        "https://feeds.finance.yahoo.com/rss/2.0/headline?s=NQ=F,YM=F&region=US&lang=en-US",
        ["NAS100", "US30"],
    ),
]
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124.0 Safari/537.36"}

CALENDAR_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
CALENDAR_REFRESH_SEC = 1800.0

feed_status: dict[str, Any] = {"news_sources_ok": 0, "news_sources_total": len(RSS_FEEDS), "news_last_error": ""}
_calendar_cache: list[dict[str, Any]] = []
_calendar_state: dict[str, Any] = {"fetched_ts": 0.0, "error": ""}


def _classify_assets(text: str, default_assets: list[str]) -> list[str]:
    low = text.lower()
    matched: list[str] = []
    if any(k in low for k in ("bitcoin", "btc", "crypto", "etf")):
        matched.append("BTC/USDT")
    if any(k in low for k in ("ethereum", "eth")):
        matched.append("ETH/USDT")
    if any(k in low for k in ("solana", "sol")):
        matched.append("SOL/USDT")
    if any(k in low for k in ("gold", "xau", "bullion", "silver", "treasury", "fed", "fomc", "cpi", "nfp", "dxy", "dollar")):
        matched.append("XAUUSD")
    if any(k in low for k in ("eur", "ecb", "eurozone")):
        matched.append("EURUSD")
    if any(k in low for k in ("gbp", "boe", "sterling", "uk ")):
        matched.append("GBPUSD")
    if any(k in low for k in ("jpy", "boj", "yen")):
        matched.extend(["USDJPY", "GBPJPY"])
    if any(k in low for k in ("nasdaq", "tech", "equities", "s&p", "dow", "yields", "treasury")):
        matched.extend(["NAS100", "US30"])
    if any(k in low for k in ("xrp", "ripple")):
        matched.append("XRP/USDT")
    if any(k in low for k in ("doge", "memecoin")):
        matched.append("DOGE/USDT")
    if any(k in low for k in ("aud", "rba", "aussie", "australia")):
        matched.append("AUDUSD")
    if any(k in low for k in ("cad", "boc", "loonie", "crude", "oil")):
        matched.append("USDCAD")
    if any(k in low for k in ("ecb", "boj")) or ("eur" in low and "yen" in low):
        matched.append("EURJPY")
    merged = list(dict.fromkeys(default_assets + matched)) if matched else default_assets
    return merged


async def _fetch_feed(client: httpx.AsyncClient, source: str, url: str, default_assets: list[str]) -> list[dict[str, Any]]:
    resp = await client.get(url, headers=HEADERS)
    if resp.status_code != 200:
        raise RuntimeError(f"{source}: HTTP {resp.status_code}")
    parsed = feedparser.parse(resp.text)
    items: list[dict[str, Any]] = []
    for entry in parsed.entries[:6]:
        title = str(entry.get("title", "")).strip()
        if not title:
            continue
        published = entry.get("published_parsed") or entry.get("updated_parsed")
        published_iso = (
            datetime.fromtimestamp(timegm(published), tz=timezone.utc).isoformat()
            if published
            else datetime.now(timezone.utc).isoformat()
        )
        low = title.lower()
        impact = "HIGH" if any(
            w in low for w in ("cpi", "fomc", "fed", "nfp", "rate", "etf", "gold", "bitcoin", "dxy", "inflation", "payrolls")
        ) else "MEDIUM"
        items.append(
            {
                "id": hashlib.md5(f"{source}:{title}".encode()).hexdigest()[:12],
                "title": title,
                "source": source,
                "published_at": published_iso,
                "assets": _classify_assets(title, default_assets),
                "impact": impact,
            }
        )
    return items


async def fetch_raw_headlines(limit: int = 24) -> list[dict[str, Any]]:
    """Fetch live RSS headlines concurrently. Returns an empty list when every source is down."""
    async with httpx.AsyncClient(timeout=4.0, follow_redirects=True) as client:
        results = await asyncio.gather(
            *(_fetch_feed(client, src, url, assets) for src, url, assets in RSS_FEEDS), return_exceptions=True
        )
    collected: list[dict[str, Any]] = []
    ok = 0
    errors: list[str] = []
    for res in results:
        if isinstance(res, BaseException):
            errors.append(str(res)[:80] or type(res).__name__)
            continue
        ok += 1
        collected.extend(res)
    feed_status.update({"news_sources_ok": ok, "news_last_error": "; ".join(errors[:3])})

    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for item in sorted(collected, key=lambda x: x["published_at"], reverse=True):
        if item["id"] not in seen:
            seen.add(item["id"])
            unique.append(item)
    return unique[:limit]


async def refresh_calendar(force: bool = False) -> None:
    if not force and _calendar_cache and time.time() - _calendar_state["fetched_ts"] < CALENDAR_REFRESH_SEC:
        return
    try:
        async with httpx.AsyncClient(timeout=6.0, follow_redirects=True) as client:
            resp = await client.get(CALENDAR_URL, headers=HEADERS)
        if resp.status_code != 200:
            _calendar_state["error"] = f"ForexFactory calendar HTTP {resp.status_code}"
            return
        data = resp.json()
        if isinstance(data, list):
            _calendar_cache[:] = data
            _calendar_state.update({"fetched_ts": time.time(), "error": ""})
    except Exception as exc:
        _calendar_state["error"] = f"ForexFactory calendar unreachable ({type(exc).__name__})"


def calendar_status() -> dict[str, Any]:
    fetched = _calendar_state["fetched_ts"]
    return {
        "ok": bool(_calendar_cache),
        "source": "ForexFactory weekly calendar",
        "fetched_age_sec": round(time.time() - fetched, 1) if fetched else None,
        "error": _calendar_state["error"],
    }


def get_economic_calendar() -> list[EconomicEvent]:
    """Real scheduled macro events (previous 60 min to next 24h). Empty when the calendar feed is unavailable."""
    now = datetime.now(timezone.utc)
    out: list[EconomicEvent] = []
    for idx, raw in enumerate(_calendar_cache):
        impact = str(raw.get("impact", "")).upper()
        if impact not in ("HIGH", "MEDIUM", "LOW"):
            continue
        try:
            sched = datetime.fromisoformat(str(raw["date"])).astimezone(timezone.utc)
        except Exception:
            continue
        minutes = int((sched - now).total_seconds() // 60)
        if minutes < -60 or minutes > 24 * 60:
            continue
        out.append(
            EconomicEvent(
                id=f"ff-{idx}",
                currency=str(raw.get("country", "")),
                title=str(raw.get("title", "")),
                impact=impact,  # type: ignore[arg-type]
                scheduled_utc=sched.isoformat(),
                minutes_until=minutes,
                forecast=str(raw.get("forecast") or "—"),
                previous=str(raw.get("previous") or "—"),
                guard_active=impact == "HIGH" and -5 <= minutes <= 15,
            )
        )
    out.sort(key=lambda e: e.scheduled_utc)
    return out
