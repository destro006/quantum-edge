"""Paper-trade reporting must remain net, timestamped, and visibly simulated."""

from __future__ import annotations

from datetime import datetime, timezone

from app.simulation.test_reporting import (
    build_test_daily_push_card,
    build_test_daily_report,
    build_test_trade_push_cards,
    istanbul_day_bounds,
)


def _trade(trade_id: str, opened: str, closed: str | None = None) -> dict:
    return {
        "id": trade_id,
        "symbol": "BTC/USDT",
        "direction": "BUY",
        "status": "CLOSED" if closed else "OPEN",
        "opened_at": opened,
        "closed_at": closed,
        "entry_price": 60000.0,
        "current_price": 60200.0,
        "exit_price": 60200.0 if closed else None,
        "stop_loss": 59500.0,
        "tp1": 60500.0,
        "margin_used": 25.0,
        "fee_usd": 0.35,
        "realized_pnl": 1.65,
        "unrealized_pnl": 0.75,
    }


def test_daily_report_counts_net_without_subtracting_fee_twice() -> None:
    report = build_test_daily_report(
        [_trade("win", "2026-12-01T12:00:00+00:00", "2026-12-01T12:20:00+00:00")],
        [_trade("open", "2026-12-01T12:30:00+00:00")],
        "2026-12-01",
    )
    assert report["gross_pnl_usd"] == 2.0
    assert report["fees_usd"] == 0.35
    assert report["net_pnl_usd"] == 1.65
    assert report["open_unrealized_pnl_usd"] == 0.75
    assert report["closed_count"] == report["wins"] == 1
    assert report["simulation"] is True


def test_quick_round_trip_emits_separate_entry_and_exit_with_stable_ids() -> None:
    now = datetime(2026, 12, 1, 12, 21, tzinfo=timezone.utc).timestamp()
    trade = _trade("test-42", "2026-12-01T12:00:00+00:00", "2026-12-01T12:20:00+00:00")
    cards = build_test_trade_push_cards([trade], now, set())
    assert {c["event_uid"] for c in cards} == {"TEST-ENTRY-test-42", "TEST-EXIT-test-42"}
    assert len({c["slot_id"] for c in cards}) == 2
    assert all("Simülasyon" in c["title"] and c["deep_link"].startswith("/test") for c in cards)
    assert any("Komisyon $0.35" in c["body"] and "Net K/Z +1.65$" in c["body"] for c in cards)
    assert [c["event_uid"] for c in build_test_trade_push_cards([trade], now, {"TEST-EXIT-test-42"})] == ["TEST-ENTRY-test-42"]


def test_old_and_future_trades_do_not_create_new_mobile_alerts() -> None:
    now = datetime(2026, 12, 1, 12, 21, tzinfo=timezone.utc).timestamp()
    stale = _trade("old", "2026-11-28T12:00:00+00:00", "2026-11-28T12:20:00+00:00")
    future = _trade("future", "2026-12-02T12:00:00+00:00")
    assert build_test_trade_push_cards([stale, future], now, set()) == []


def test_istanbul_day_boundary_and_daily_digest_gate() -> None:
    before = datetime(2026, 12, 1, 20, 54, tzinfo=timezone.utc).timestamp()
    after = datetime(2026, 12, 1, 20, 55, tzinfo=timezone.utc).timestamp()
    day, start, end = istanbul_day_bounds(after)
    assert (day, start, end) == (
        "2026-12-01", "2026-11-30T21:00:00+00:00", "2026-12-01T21:00:00+00:00"
    )
    report = build_test_daily_report([], [], day)
    assert build_test_daily_push_card(report, before, set()) is None
    card = build_test_daily_push_card(report, after, set())
    assert card is not None and card["event_uid"] == "TEST-DAILY-2026-12-01"
    assert build_test_daily_push_card(report, after, {card["event_uid"]}) is None
    report["complete"] = False
    assert build_test_daily_push_card(report, after, set()) is None
