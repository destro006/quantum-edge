"""Canonical DST-Aware Market Hours & Weekend Closure Schedule Engine (`America/New_York` & `Europe/Istanbul`)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import time
from typing import Literal
from zoneinfo import ZoneInfo

from app.market.instruments import get_instrument

NY_TZ = ZoneInfo("America/New_York")
ISTANBUL_TZ = ZoneInfo("Europe/Istanbul")

ClosureKind = Literal["OPEN", "WEEKEND", "DAILY_ROLLOVER"]

_DAY_NAMES_TR: dict[int, str] = {
    0: "Pazartesi",
    1: "Salı",
    2: "Çarşamba",
    3: "Perşembe",
    4: "Cuma",
    5: "Cumartesi",
    6: "Pazar",
}


@dataclass(frozen=True)
class MarketScheduleInfo:
    symbol: str
    asset_class: str
    market_open: bool
    closure_kind: ClosureKind
    closed_since_ts: float
    reopens_at_ts: float
    reopens_at_tr: str
    status_label_tr: str


def _format_istanbul_reopen_tr(reopen_ny: datetime) -> str:
    dt_ist = reopen_ny.astimezone(ISTANBUL_TZ)
    day_tr = _DAY_NAMES_TR.get(dt_ist.weekday(), "Pazartesi")
    return f"{day_tr} {dt_ist.strftime('%H:%M')} TSİ"


def is_us_regular_equity_session(now_ts: float | None = None) -> bool:
    """Return True during US cash index regular hours (Mon-Fri 09:30 - 16:15 America/New_York)."""
    ts = float(now_ts) if now_ts is not None else time.time()
    dt_ny = datetime.fromtimestamp(ts, tz=timezone.utc).astimezone(NY_TZ)
    if dt_ny.weekday() >= 5:
        return False
    mins = dt_ny.hour * 60 + dt_ny.minute
    return (9 * 60 + 30) <= mins <= (16 * 60 + 15)


def evaluate_market_schedule(symbol: str, now_ts: float | None = None) -> MarketScheduleInfo:
    """
    Evaluate exact DST-aware trading hours for any instrument:
      - CRYPTO: 24/7 always open (`market_open = True`)
      - FOREX & COMMODITIES:
          * Weekend closed: Friday 17:00 America/New_York -> Sunday 17:05 America/New_York
          * Daily NY rollover maintenance (COMMODITIES): Mon-Thu 17:00 -> 17:05 America/New_York
      - INDICES (NAS100, US30):
          * Weekend closed: Friday 17:00 America/New_York -> Sunday 18:00 America/New_York
    """
    try:
        spec = get_instrument(symbol)
        sym = spec.symbol
        ac = spec.asset_class
    except KeyError:
        sym = symbol.upper()
        ac = "CRYPTO" if "/" in sym or sym.endswith("USDT") else "FOREX"

    if ac == "CRYPTO":
        return MarketScheduleInfo(
            symbol=sym,
            asset_class=ac,
            market_open=True,
            closure_kind="OPEN",
            closed_since_ts=0.0,
            reopens_at_ts=0.0,
            reopens_at_tr="",
            status_label_tr="🟢 CANLI",
        )

    ts = float(now_ts) if now_ts is not None else time.time()
    dt_ny = datetime.fromtimestamp(ts, tz=timezone.utc).astimezone(NY_TZ)
    wd = dt_ny.weekday()  # Mon=0 .. Fri=4, Sat=5, Sun=6
    mins_of_day = dt_ny.hour * 60 + dt_ny.minute

    reopen_hour, reopen_min = (18, 0) if ac == "INDICES" else (17, 5)
    reopen_mins_total = reopen_hour * 60 + reopen_min

    # Check Weekend Closure: Friday >= 17:00 ET, all day Saturday, or Sunday < reopen_time ET
    in_weekend = (
        (wd == 4 and mins_of_day >= 17 * 60)
        or (wd == 5)
        or (wd == 6 and mins_of_day < reopen_mins_total)
    )
    if in_weekend:
        days_since_fri = (wd - 4) % 7
        fri_date = (dt_ny - timedelta(days=days_since_fri)).date()
        sun_date = fri_date + timedelta(days=2)
        fri_close_ny = datetime(fri_date.year, fri_date.month, fri_date.day, 17, 0, 0, tzinfo=NY_TZ)
        sun_reopen_ny = datetime(sun_date.year, sun_date.month, sun_date.day, reopen_hour, reopen_min, 0, tzinfo=NY_TZ)
        return MarketScheduleInfo(
            symbol=sym,
            asset_class=ac,
            market_open=False,
            closure_kind="WEEKEND",
            closed_since_ts=fri_close_ny.timestamp(),
            reopens_at_ts=sun_reopen_ny.timestamp(),
            reopens_at_tr=_format_istanbul_reopen_tr(sun_reopen_ny),
            status_label_tr="🌙 Piyasa Kapalı (Hafta Sonu)",
        )

    # Check Daily NY Rollover Maintenance for Metals (Mon-Thu 17:00 - 17:05 America/New_York)
    if ac == "COMMODITIES" and wd in (0, 1, 2, 3) and (17 * 60) <= mins_of_day < (17 * 60 + 5):
        roll_start_ny = dt_ny.replace(hour=17, minute=0, second=0, microsecond=0)
        roll_end_ny = dt_ny.replace(hour=17, minute=5, second=0, microsecond=0)
        return MarketScheduleInfo(
            symbol=sym,
            asset_class=ac,
            market_open=False,
            closure_kind="DAILY_ROLLOVER",
            closed_since_ts=roll_start_ny.timestamp(),
            reopens_at_ts=roll_end_ny.timestamp(),
            reopens_at_tr=_format_istanbul_reopen_tr(roll_end_ny),
            status_label_tr="🌙 Piyasa Kapalı (Takas Molası)",
        )

    return MarketScheduleInfo(
        symbol=sym,
        asset_class=ac,
        market_open=True,
        closure_kind="OPEN",
        closed_since_ts=0.0,
        reopens_at_ts=0.0,
        reopens_at_tr="",
        status_label_tr="🟢 CANLI",
    )
