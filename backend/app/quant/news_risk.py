"""
Causal News Risk Gate & Source-Backed Context Recorder (`backend/app/quant/news_risk.py`).

News is used strictly as a *live risk filter* and *recorded provenance audit*, never as a fabricated directional
predictor or fake historical replay:
  * MACRO: a HIGH-impact calendar event in any currency relevant to the pair (`USD` + pair base/quote currencies such
    as `EUR`, `GBP`, `JPY`, `AUD`, `CAD`) is due within the next 60 minutes or occurred in the last 30 minutes.
  * SHOCK: a verified shockwave (`available_ts <= now_ts`) is active, or a verified urgent (`>= 88`), strongly
    directional (`|sentiment| >= 0.6`) headline with a real `published_ts` and `available_ts <= now_ts` is `< 2h` old
    on the pair itself or on BTC (for crypto pairs).
  * MISSING / STALE DATA: when feeds are unreachable or stale, nothing is fabricated (`sentiment = 0.0`,
    `news_has_data = False`, `macro_calendar_available = False`) and the exact availability state is recorded.
"""

from __future__ import annotations

from datetime import datetime
import time
from typing import Any, Iterable, Optional

MACRO_AHEAD_MIN = 60
MACRO_AFTER_MIN = 30
SHOCK_URGENCY = 88
SHOCK_SENTIMENT = 0.6
SHOCK_MAX_AGE_SEC = 2 * 3600
ALIGN_MIN_SENTIMENT = 0.12
BASE_MACRO_CURRENCIES = ("USD",)
KNOWN_FX_CODES = ("EUR", "GBP", "JPY", "AUD", "CAD", "CHF", "NZD")


def relevant_macro_currencies(symbol: str) -> tuple[str, ...]:
    """Returns `USD` plus any major FX currency code present in `symbol` (e.g. `EURUSD -> ('USD', 'EUR')`)."""
    sym_u = str(symbol or "").upper().replace("/", "")
    codes: list[str] = list(BASE_MACRO_CURRENCIES)
    for fx in KNOWN_FX_CODES:
        if fx in sym_u and fx not in codes:
            codes.append(fx)
    return tuple(codes)


def _published_ts(cat: dict[str, Any]) -> Optional[float]:
    if cat.get("has_published_ts") is False:
        return None
    raw = cat.get("published_ts")
    if raw is not None:
        try:
            v = float(raw)
            return v if v > 0 else None
        except (TypeError, ValueError):
            return None
    iso = cat.get("published_at")
    if not iso:
        return None
    try:
        return datetime.fromisoformat(str(iso).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _available_ts(cat: dict[str, Any], pub_ts: Optional[float]) -> Optional[float]:
    raw = cat.get("available_ts")
    if raw is not None:
        try:
            v = float(raw)
            if v > 0:
                return v
        except (TypeError, ValueError):
            pass
    return pub_ts


def _shock_reason(intel: Optional[dict[str, Any]], label: str, now_ts: float) -> Optional[str]:
    if not intel:
        return None
    cat = intel.get("top_catalyst") or {}
    pub = _published_ts(cat) if cat else None
    avail = _available_ts(cat, pub) if cat else None

    # Causal availability guard: never block using an item ingested AFTER `now_ts` or clock-skewed into the future
    if avail is not None and avail > now_ts + 1.0:
        return None
    if pub is not None and pub > now_ts + 60.0:
        return None
    if cat and cat.get("has_published_ts") is False:
        return None

    if intel.get("shockwave_active"):
        if pub is None or (0.0 <= now_ts - pub <= SHOCK_MAX_AGE_SEC):
            note = str(intel.get("shockwave_note_tr") or "").strip()
            return f"{label} şok dalgası aktif" + (f" — {note[:80]}" if note else "")

    if not cat:
        return None
    urgency = int(cat.get("urgency_score") or 0)
    sent = float(cat.get("sentiment") or 0.0)
    if (
        urgency >= SHOCK_URGENCY
        and abs(sent) >= SHOCK_SENTIMENT
        and pub is not None
        and 0.0 <= (now_ts - pub) <= SHOCK_MAX_AGE_SEC
    ):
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
    calendar_stale: bool = False,
    calendar_age_sec: Optional[float] = None,
) -> dict[str, Any]:
    """Decision + auditable news provenance record (`published_ts`, `available_ts`, freshness, and currency scope)."""
    now = time.time() if now_ts is None else float(now_ts)
    reasons: list[str] = []
    macro_ccys = relevant_macro_currencies(symbol)

    macro_event: Optional[str] = None
    cal_list = None if (calendar is None or calendar_stale) else list(calendar)
    for ev in cal_list or []:
        get = (lambda k, e=ev: e.get(k) if isinstance(e, dict) else getattr(e, k, None))
        if str(get("impact") or "").upper() != "HIGH" or str(get("currency") or "").upper() not in macro_ccys:
            continue
        mins = get("minutes_until")
        if mins is None:
            continue
        mins = int(mins)
        if -MACRO_AFTER_MIN <= mins <= MACRO_AHEAD_MIN:
            macro_event = f"{get('currency')} {get('title')} ({'+' if mins >= 0 else ''}{mins} dk)"
            reasons.append(
                f"Yüksek etkili makro veri ({get('currency')}): {get('title')} "
                + (f"{mins} dk sonra" if mins >= 0 else f"{-mins} dk önce açıklandı")
            )
            break

    is_crypto = "/" in str(symbol) or str(symbol).upper().endswith("USDT")
    btc_src = btc_intel if (is_crypto and str(symbol).upper() != "BTC/USDT") else None
    for label, src in ((symbol, intel), ("BTC", btc_src)):
        r = _shock_reason(src, label, now)
        if r:
            reasons.append(r)

    if intel is None:
        has_data = False
    elif "has_data" in intel:
        has_data = bool(intel.get("has_data"))
    else:
        has_data = bool(
            intel.get("top_catalyst")
            or intel.get("shockwave_active")
            or abs(float(intel.get("sentiment") or 0.0)) > 0.0
        )

    cat = (intel or {}).get("top_catalyst") or {}
    pub_ts = _published_ts(cat) if cat else None
    avail_ts = _available_ts(cat, pub_ts) if cat else None
    # Causal clamp: if the top catalyst was not yet available at `now` or lacks a valid timestamp, zero out sentiment
    if (avail_ts is not None and avail_ts > now + 1.0) or (pub_ts is not None and pub_ts > now + 60.0):
        has_data = False
        pub_ts = None
        avail_ts = None

    sent = float((intel or {}).get("sentiment") or 0.0) if has_data else 0.0
    urgency = int((intel or {}).get("urgency_score") or 0) if has_data else 0
    freshness_age_sec = round(now - pub_ts, 1) if (has_data and pub_ts is not None and now >= pub_ts) else None

    d = 1 if str(direction).upper() == "BUY" else -1
    if not has_data or abs(sent) < ALIGN_MIN_SENTIMENT:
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
            "news_has_data": has_data,
            "news_source": str(cat.get("source_name") or (intel or {}).get("provider") or "") if has_data else "",
            "news_published_ts": round(pub_ts, 3) if pub_ts is not None else None,
            "news_available_ts": round(avail_ts, 3) if avail_ts is not None else None,
            "news_freshness_age_sec": freshness_age_sec,
            "macro_calendar_available": cal_list is not None,
            "macro_calendar_stale": bool(calendar_stale),
            "macro_calendar_age_sec": calendar_age_sec,
            "macro_currencies_checked": list(macro_ccys),
            "macro_event_near": macro_event,
        },
    }
