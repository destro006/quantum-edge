"""Deterministic risk gate: every rule blocks exactly when it should, and nothing else does."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from app.simulation import risk_gate as RG

NOW = datetime(2026, 12, 5, 15, 0, tzinfo=timezone.utc).timestamp()


def _closed(pnl: float, when: str = "2026-12-05T10:00:00+00:00", src: str = "AI_TRADER", **kw: Any) -> dict[str, Any]:
    return {"realized_pnl": pnl, "closed_at": when, "strategy_source": src, "status": "CLOSED", **kw}


def _check(cfg: dict[str, Any], open_t: list[dict[str, Any]] | None = None, closed: list[dict[str, Any]] | None = None, **kw: Any) -> tuple[bool, str]:
    args = {"symbol": "BTC/USDT", "direction": "SELL", "asset_class": "CRYPTO", "signal_known_ts": 123, **kw}
    return RG.check({"starting_balance_usd": 100.0, **cfg}, open_trades=open_t or [], closed_trades=closed or [], now_ts=NOW, **args)


def test_clean_state_allows() -> None:
    assert _check({}) == (True, "")


def test_kill_switch() -> None:
    ok, why = _check({"risk_suspended": True})
    assert not ok and "askıya" in why


def test_daily_loss_limit_counts_only_today_and_only_automatic_trades() -> None:
    assert not _check({}, closed=[_closed(-3.0), _closed(-2.0)])[0]  # -5 = 5 % of 100
    assert _check({}, closed=[_closed(-3.0), _closed(-1.9)])[0]
    assert _check({}, closed=[_closed(-9.0, when="2026-12-04T23:00:00+00:00")])[0]  # yesterday
    assert _check({}, closed=[_closed(-9.0, src="MANUAL")])[0]  # the owner's manual trade


def test_drawdown_suspension_and_owner_reset() -> None:
    hist = [_closed(+20.0, when="2026-11-01T00:00:00+00:00"), _closed(-26.0, when="2026-11-20T00:00:00+00:00")]
    ok, why = _check({}, closed=hist)
    assert not ok and "düşüş" in why  # 26 from the +20 peak >= 25 % of 100
    assert _check({"risk_peak_reset_at": "2026-11-21T00:00:00+00:00"}, closed=hist)[0]  # owner reset after the streak


def test_correlated_crypto_exposure() -> None:
    open_t = [{"symbol": s, "direction": "SELL"} for s in ("ETH/USDT", "SOL/USDT", "XRP/USDT")]
    ok, why = _check({}, open_t=open_t)
    assert not ok and "aynı yönde" in why
    assert _check({}, open_t=open_t, direction="BUY")[0]  # the other side is fine
    assert _check({}, open_t=open_t, symbol="XAUUSD", asset_class="COMMODITY")[0]  # gold is not counted


def test_duplicate_signal_is_blocked_after_a_restart() -> None:
    prev = _closed(+1.0, symbol="BTC/USDT", entry_context={"signal_known_ts": 123})
    ok, why = _check({}, closed=[prev])
    assert not ok and "daha önce" in why
    assert _check({}, closed=[prev], signal_known_ts=456)[0]


def test_status_reports_every_limit() -> None:
    st = RG.status({"starting_balance_usd": 100.0}, [{"symbol": "ETH/USDT", "direction": "SELL"}], [_closed(-2.0)], NOW)
    assert st["daily_realised_usd"] == -2.0 and st["daily_limit_usd"] == -5.0 and st["open_short_crypto"] == 1
    assert st["drawdown_limit_usd"] == 25.0 and st["suspended"] is False
