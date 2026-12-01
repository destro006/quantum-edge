"""
News risk filter + news recording for Supertrend 4h entries.

News is used as a *risk filter*, not as a direction signal: there is no candle-aligned news archive to prove
that headline sentiment predicts direction, so it may only keep the trader out of the most dangerous moments.
Every entry records the news state, so "did trades with the news do better?" can be answered from real trades
later.

Block a new entry when
  * MACRO: a HIGH-impact USD calendar event (FOMC, CPI, NFP ...) is due within the next 60 minutes or happened
    in the last 30 minutes (crypto moves hard on US macro), or
  * SHOCK: a shockwave is active, or a verified, very urgent (>= 88), strongly directional (|sentiment| >= 0.6)
    headline is less than 2 hours old — on the pair itself or on BTC (BTC news moves all of crypto).
When the calendar feed is unavailable nothing is blocked for macro reasons; the record says so.
"""

from __future__ import annotations

import time
from typing import Any, Iterable, Optional

MACRO_AHEAD_MIN = 60
MACRO_AFTER_MIN = 30
SHOCK_URGENCY = 88
SHOCK_SENTIMENT = 0.6
SHOCK_MAX_AGE_SEC = 2 * 3600
ALIGN_MIN_SENTIMENT = 0.12
MACRO_CURRENCIES = ("USD",)


def _published_ts(cat: dict[str, Any]) -> Optional[float]:
    raw = cat.get("published_ts")
    if raw is not None:
        try:
            return float(raw)
        except (TypeError, ValueError):
            return None
    iso = cat.get("published_at")
    if not iso:
        return None
    try:
        from datetime import datetime

        return datetime.fromisoformat(str(iso).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _shock_reason(intel: Optional[dict[str, Any]], label: str, now_ts: float) -> Optional[str]:
    if not intel:
        return None
    if intel.get("shockwave_active"):
        note = str(intel.get("shockwave_note_tr") or "").strip()
        return f"{label} şok dalgası aktif" + (f" — {note[:80]}" if note else "")
    cat = intel.get("top_catalyst") or {}
    if not cat:
        return None
    urgency = int(cat.get("urgency_score") or 0)
    sent = float(cat.get("sentiment") or 0.0)
    pub = _published_ts(cat)
    if urgency >= SHOCK_URGENCY and abs(sent) >= SHOCK_SENTIMENT and pub is not None and 0 <= now_ts - pub <= SHOCK_MAX_AGE_SEC:
        return f"{label} sert son dakika haberi (aciliyet {urgency}): {str(cat.get('title_tr') or '')[:80]}"
    return None


def evaluate_news_risk(
    symbol: str,
    direction: str,
    *,
    calendar: Optional[Iterable[Any]],
    intel: Optional[dict[str, Any]],
    btc_intel: Optional[dict[str, Any]] = None,
    now_ts: Optional[float] = None,
) -> dict[str, Any]:
    """Decision + the news facts to store with the trade. `calendar` items need `currency`, `impact`,
    `minutes_until`, `title` (attributes or keys); None means the calendar feed is unavailable."""
    now = time.time() if now_ts is None else float(now_ts)
    reasons: list[str] = []

    macro_event: Optional[str] = None
    cal_list = None if calendar is None else list(calendar)
    for ev in cal_list or []:
        get = (lambda k, e=ev: e.get(k) if isinstance(e, dict) else getattr(e, k, None))
        if str(get("impact") or "").upper() != "HIGH" or str(get("currency") or "").upper() not in MACRO_CURRENCIES:
            continue
        mins = get("minutes_until")
        if mins is None:
            continue
        mins = int(mins)
        if -MACRO_AFTER_MIN <= mins <= MACRO_AHEAD_MIN:
            macro_event = f"{get('currency')} {get('title')} ({'+' if mins >= 0 else ''}{mins} dk)"
            reasons.append(
                f"Yüksek etkili makro veri: {get('title')} "
                + (f"{mins} dk sonra" if mins >= 0 else f"{-mins} dk önce açıklandı")
            )
            break

    for label, src in ((symbol, intel), ("BTC", btc_intel if symbol != "BTC/USDT" else None)):
        r = _shock_reason(src, label, now)
        if r:
            reasons.append(r)

    sent = float((intel or {}).get("sentiment") or 0.0)
    urgency = int((intel or {}).get("urgency_score") or 0)
    d = 1 if str(direction).upper() == "BUY" else -1
    if abs(sent) < ALIGN_MIN_SENTIMENT:
        alignment = "NEUTRAL"
    else:
        alignment = "WITH" if (sent > 0) == (d > 0) else "AGAINST"

    return {
        "block": bool(reasons),
        "reasons_tr": reasons,
        "record": {
            "news_sentiment": round(sent, 3),
            "news_urgency": urgency,
            "news_alignment": alignment,
            "news_has_data": bool((intel or {}).get("has_data")),
            "macro_calendar_available": cal_list is not None,
            "macro_event_near": macro_event,
        },
    }
