"""Daily paper-trading accounting and Android notification payloads.

All amounts in this module are simulated USD values. Closed trade P/L is
already net of the fees charged by the test workspace execution engine.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any
import zlib


ISTANBUL = timezone(timedelta(hours=3), name="Europe/Istanbul")


def _parse_utc(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


def istanbul_day_bounds(now_ts: float) -> tuple[str, str, str]:
    local_now = datetime.fromtimestamp(now_ts, tz=ISTANBUL)
    local_start = local_now.replace(hour=0, minute=0, second=0, microsecond=0)
    utc_start = local_start.astimezone(timezone.utc)
    utc_end = (local_start + timedelta(days=1)).astimezone(timezone.utc)
    return local_start.date().isoformat(), utc_start.isoformat(), utc_end.isoformat()


def build_test_daily_report(
    closed_trades: list[dict[str, Any]],
    open_trades: list[dict[str, Any]],
    day: str,
    *,
    complete: bool = True,
) -> dict[str, Any]:
    closed = [t for t in closed_trades if t.get("status") == "CLOSED"]
    net = round(sum(float(t.get("realized_pnl") or 0.0) for t in closed), 2)
    fees = round(sum(float(t.get("fee_usd") or 0.0) for t in closed), 2)
    wins = sum(float(t.get("realized_pnl") or 0.0) > 0 for t in closed)
    losses = sum(float(t.get("realized_pnl") or 0.0) < 0 for t in closed)
    return {
        "date_tr": day,
        "timezone": "Europe/Istanbul",
        "closed_count": len(closed),
        "wins": wins,
        "losses": losses,
        "breakeven": len(closed) - wins - losses,
        "gross_pnl_usd": round(net + fees, 2),
        "fees_usd": fees,
        "net_pnl_usd": net,
        "open_count": len(open_trades),
        "open_unrealized_pnl_usd": round(sum(float(t.get("unrealized_pnl") or 0.0) for t in open_trades), 2),
        "complete": complete,
        "simulation": True,
    }


def build_test_trade_push_cards(
    trades: list[dict[str, Any]], now_ts: float, ack_set: set[str], *, max_cards: int = 4
) -> list[dict[str, Any]]:
    pending: list[tuple[float, dict[str, Any]]] = []
    for trade in trades:
        trade_id = str(trade.get("id") or "")
        symbol = str(trade.get("symbol") or "")
        direction = str(trade.get("direction") or "").upper()
        if not trade_id or not symbol or direction not in ("BUY", "SELL"):
            continue
        label = "AL" if direction == "BUY" else "SAT"
        for event, stamp_key in (("ENTRY", "opened_at"), ("EXIT", "closed_at")):
            if event == "EXIT" and trade.get("status") != "CLOSED":
                continue
            event_time = _parse_utc(trade.get(stamp_key))
            if event_time is None:
                continue
            event_ts = event_time.timestamp()
            if not 0 <= now_ts - event_ts <= 86400:
                continue
            uid = f"TEST-{event}-{trade_id}"
            if uid in ack_set:
                continue
            slot_id = 100000 + (zlib.crc32(uid.encode("utf-8")) % 1_000_000)
            if event == "ENTRY":
                title = f"🧪 TEST Giriş: {symbol} {label} (Simülasyon)"
                body = (
                    f"Giriş {float(trade.get('entry_price') or 0.0):g} · "
                    f"Teminat ${float(trade.get('margin_used') or 0.0):.2f} · "
                    f"SL {float(trade.get('stop_loss') or 0.0):g} · "
                    f"TP {float(trade.get('tp1') or 0.0):g}"
                )
            else:
                net = float(trade.get("realized_pnl") or 0.0)
                title = f"🧪 TEST Çıkış: {symbol} {label} (Simülasyon)"
                body = (
                    f"Net K/Z {net:+.2f}$ · Komisyon ${float(trade.get('fee_usd') or 0.0):.2f} · "
                    f"{float(trade.get('entry_price') or 0.0):g} → "
                    f"{float(trade.get('exit_price') or trade.get('current_price') or 0.0):g}"
                )
            pending.append((event_ts, {
                "event_uid": uid,
                "kind": f"TEST_{event}",
                "symbol": symbol,
                "direction": direction,
                "slot_id": slot_id,
                "group": "QUANTUM_TRADES",
                "importance": "HIGH",
                "only_alert_once": True,
                "vibrate": True,
                "title": title,
                "body": body,
                "deep_link": "/test?tab=live",
            }))
    pending.sort(key=lambda row: (row[0], row[1]["event_uid"]), reverse=True)
    return [card for _, card in pending[:max_cards]]


def build_test_daily_push_card(report: dict[str, Any], now_ts: float, ack_set: set[str]) -> dict[str, Any] | None:
    local_now = datetime.fromtimestamp(now_ts, tz=ISTANBUL)
    if local_now.hour != 23 or local_now.minute < 55 or not report.get("complete"):
        return None
    day = str(report.get("date_tr") or "")
    if day != local_now.date().isoformat():
        return None
    uid = f"TEST-DAILY-{day}"
    if uid in ack_set:
        return None
    net = float(report.get("net_pnl_usd") or 0.0)
    return {
        "event_uid": uid,
        "kind": "TEST_DAILY",
        "symbol": "",
        "direction": "",
        "slot_id": 1200000 + (zlib.crc32(uid.encode("utf-8")) % 100000),
        "group": "QUANTUM_TRADES",
        "importance": "DEFAULT",
        "only_alert_once": True,
        "vibrate": False,
        "title": f"🧪 Günlük Test K/Z · {day} (Simülasyon)",
        "body": (
            f"{int(report.get('closed_count') or 0)} kapanış · "
            f"{int(report.get('wins') or 0)} kazanç / {int(report.get('losses') or 0)} kayıp · "
            f"Net {net:+.2f}$ · Komisyon ${float(report.get('fees_usd') or 0.0):.2f}"
        ),
        "deep_link": "/test?tab=live",
    }
