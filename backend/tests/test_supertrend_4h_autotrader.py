"""Supertrend 4h engine of the /test autonomous trader: same signals as the research tool, the backtested
exit plan (half off at +0.7R, stop to entry, trail, time stop) and the entry wiring."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from app.brain.storage import BrainStorage
from app.quant import supertrend_4h as st4h
from app.simulation.test_workspace import TestSimulationWorkspaceService

REPO = Path(__file__).resolve().parents[2]


def _walk(seed: int, n: int = 420, start_ts: int = 1_700_000_000 - 1_700_000_000 % 14400) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    px = 100.0
    out = []
    for i in range(n):
        o = px
        px = max(1.0, px * (1.0 + rng.normal(0.0004, 0.018)))
        hi = max(o, px) * (1.0 + abs(rng.normal(0, 0.006)))
        lo = min(o, px) * (1.0 - abs(rng.normal(0, 0.006)))
        out.append({"time": start_ts + i * 14400, "open": o, "high": hi, "low": lo, "close": px, "volume": 1000.0})
    return out


def test_signals_match_the_research_tool() -> None:
    sys.path.insert(0, str(REPO / "tools"))
    import strategy_lab as lab

    for seed in (1, 2, 3):
        bars = _walk(seed)
        ours = st4h.compute_arrays(bars)["signal"]
        x = lab.indicators(bars)
        x["st"] = lab._supertrend(x["h"], x["lo"], x["c"], lab._atr_adx_di(x["h"], x["lo"], x["c"], 10)[0], st4h.SIGNAL_MULT)
        ref, sl_atr, _ = lab.f_supertrend(x)
        ref = ref.copy()
        ref[: st4h.MIN_BARS] = 0
        assert sl_atr == st4h.SL_ATR
        assert np.array_equal(ours, ref)
        assert np.count_nonzero(ours) > 0


def _bars_ending_on_signal() -> tuple[list[dict[str, Any]], int]:
    for seed in range(1, 60):
        bars = _walk(seed)
        sig = st4h.compute_arrays(bars)["signal"]
        idx = np.nonzero(sig)[0]
        if len(idx):
            i = int(idx[-1])
            return bars[: i + 1], int(sig[i])
    raise AssertionError("no signal in synthetic data")


def test_latest_signal_is_fresh_only_and_ignores_the_forming_bar() -> None:
    bars, d = _bars_ending_on_signal()
    close_ts = int(bars[-1]["time"]) + st4h.BAR_SEC
    sig = st4h.evaluate_latest(bars, close_ts + 120)
    assert sig is not None and sig["direction"] == ("BUY" if d == 1 else "SELL")
    assert sig["sl_dist"] == pytest.approx(st4h.SL_ATR * sig["atr"])
    # Too late: the next bar is more than an hour old
    assert st4h.evaluate_latest(bars, close_ts + st4h.MAX_ENTRY_DELAY_SEC + 60) is None
    # Before the signal bar closes it is still forming and must not count
    assert st4h.evaluate_latest(bars, close_ts - 60) is None


def _service(tmp_path: Path) -> TestSimulationWorkspaceService:
    svc = TestSimulationWorkspaceService(storage=BrainStorage(db_path=str(tmp_path / "b.db"), database_url=""))
    svc.closed: list[dict[str, Any]] = []  # type: ignore[attr-defined]

    async def _capture(pos: dict[str, Any], now_ts: float | None = None) -> dict[str, Any]:
        svc.closed.append(dict(pos))  # type: ignore[attr-defined]
        return pos

    svc._finalize_closed_test_trade = _capture  # type: ignore[method-assign]
    return svc


def _position(opened_ago_s: float = 60.0) -> dict[str, Any]:
    entry, atr = 100_000.0, 1_000.0
    lv = st4h.plan_levels(entry, "BUY", st4h.SL_ATR * atr)
    return {
        "id": "t1", "symbol": "BTC/USDT", "direction": "BUY", "entry_price": entry,
        "quantity": 0.001, "initial_quantity": 0.001, "lot_size": 0.001,
        "stop_loss": lv["stop_loss"], "initial_stop_loss": lv["stop_loss"], "tp1": lv["tp1"], "tp2": lv["tp2"],
        "leverage": 3, "notional_size": 100.0, "margin_used": 33.3,
        "opened_at": (datetime.now(timezone.utc) - timedelta(seconds=opened_ago_s)).isoformat(),
        "entry_context": {"exit_profile": st4h.EXIT_PROFILE, "atr_val": atr},
        "status": "OPEN", "realized_pnl": 0.0, "fee_usd": 0.0,
    }


@pytest.mark.asyncio
async def test_half_off_at_07r_then_stop_at_entry_makes_a_winner(tmp_path: Path) -> None:
    svc = _service(tmp_path)
    pos = _position()
    import time

    now = time.time()
    await svc._advance_test_position_mtm(pos, 101_500.0, now)  # +0.75R
    assert pos["tp1_hit"] is True
    assert pos["quantity"] == pytest.approx(0.0005)
    assert pos["stop_loss"] == pytest.approx(100_000.0)
    assert float(pos["realized_pnl"]) > 0

    await svc._advance_test_position_mtm(pos, 99_990.0, now + 5)  # back through entry
    assert svc.closed and svc.closed[-1]["close_reason"] == "TRAILING_STOP"  # type: ignore[attr-defined]
    assert float(svc.closed[-1]["realized_pnl"]) > 0  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_runner_is_trailed_three_atr_from_the_best_price(tmp_path: Path) -> None:
    svc = _service(tmp_path)
    pos = _position()
    import time

    now = time.time()
    await svc._advance_test_position_mtm(pos, 101_500.0, now)
    await svc._advance_test_position_mtm(pos, 106_000.0, now + 1)  # best price moves the trail
    assert pos["stop_loss"] == pytest.approx(106_000.0 - st4h.TRAIL_ATR * 1_000.0)
    await svc._advance_test_position_mtm(pos, 104_000.0, now + 2)  # pullback never lowers it
    assert pos["stop_loss"] == pytest.approx(103_000.0)


@pytest.mark.asyncio
async def test_time_stop_after_thirty_bars(tmp_path: Path) -> None:
    svc = _service(tmp_path)
    pos = _position(opened_ago_s=st4h.MAX_HOLD_BARS * st4h.BAR_SEC + 60)
    import time

    await svc._advance_test_position_mtm(pos, 100_200.0, time.time())
    assert svc.closed and svc.closed[-1]["close_reason"] == "TIME_STOP"  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_entry_loop_opens_with_the_backtested_levels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bars, d = _bars_ending_on_signal()
    now = float(int(bars[-1]["time"]) + st4h.BAR_SEC + 300)
    svc = _service(tmp_path)
    placed: list[dict[str, Any]] = []

    async def fake_history(symbol: str, timeframe: str = "4h", range_key: str = "3A", allow_network: bool = True, include_warmup_bars: int = 0) -> dict[str, Any]:
        assert timeframe == "4h"
        return {"effective_timeframe": "4h", "candles": bars, "_all_with_warmup": bars}

    async def fake_tick(symbol: str) -> Any:
        return SimpleNamespace(status="LIVE", price=100.0, bid=99.99, ask=100.01, market_open=True)

    async def fake_place(**kw: Any) -> dict[str, Any]:
        placed.append(kw)
        return {"margin_used": 10.0, **kw}

    import app.market.history as hist
    import app.simulation.test_workspace as tw

    monkeypatch.setattr(hist, "load_deep_chart_history", fake_history)
    monkeypatch.setattr(tw.market_feed, "get_latest_tick", fake_tick)
    monkeypatch.setattr(tw, "is_symbol_market_open", lambda s: True)
    monkeypatch.setattr(svc, "place_order", fake_place)

    cfg = svc._normalize_config({})
    assert "HARMAN" in tw.engine_tokens(cfg["autonomous_engine"]) and "NOVA" in tw.engine_tokens(cfg["autonomous_engine"])
    await svc._supertrend_entries(cfg, ["BTC/USDT", "XAUUSD"], set(), [], 3, 0.0, 100.0, 20.0, now)

    assert len(placed) == 1  # crypto only: XAUUSD is skipped
    kw = placed[0]
    sl_dist = st4h.SL_ATR * float(kw["entry_context_override"]["atr_val"])
    ref = 100.01 if d == 1 else 99.99
    sign = 1 if d == 1 else -1
    assert kw["direction"] == ("BUY" if d == 1 else "SELL")
    assert kw["stop_loss"] == pytest.approx(ref - sign * sl_dist, rel=1e-3)
    assert kw["tp1"] == pytest.approx(ref + sign * st4h.TP1_R * sl_dist, rel=1e-3)
    assert kw["entry_context_override"]["exit_profile"] == st4h.EXIT_PROFILE

    # Same closed bar again: no duplicate order
    await svc._supertrend_entries(cfg, ["BTC/USDT"], set(), [], 3, 0.0, 100.0, 20.0, now + 30)
    assert len(placed) == 1


def test_chart_outcomes_match_the_research_backtest() -> None:
    """The R shown on the chart for each Supertrend signal equals the research tool's result for that trade."""
    sys.path.insert(0, str(REPO / "tools"))
    import strategy_lab as lab

    tp1 = st4h.TP1_R
    plan = lab.Exit("YARI+BE", tp1_r=tp1, part=st4h.TP1_PART, lock_r=0.0, trail_atr=3.0, trail_from_r=tp1, cap_r=8.0)
    for seed in (4, 5, 6):
        bars = _walk(seed, n=700)
        now = int(bars[-1]["time"]) + st4h.BAR_SEC + 60
        x = lab.indicators(bars)
        x["st"] = lab._supertrend(x["h"], x["lo"], x["c"], lab._atr_adx_di(x["h"], x["lo"], x["c"], 10)[0], st4h.SIGNAL_MULT)
        sig, sl_atr, _ = lab.f_supertrend(x)
        ref = {tr["t"]: tr["net_r"] for tr in lab.simulate(x, sig, sl_atr, plan, st4h.ROUNDTRIP_COST_FRAC, st4h.MAX_HOLD_BARS)}
        ours = {s["signal_bar_ts"]: s for s in st4h.historical_signals(bars, now)}
        compared = 0
        for t, r in ref.items():
            s = ours[t]
            if s["outcome"] == "OPEN":
                continue
            assert s["net_r"] == pytest.approx(r, abs=1e-3)
            compared += 1
        assert compared > 0


def test_every_historical_signal_explains_why() -> None:
    """Chart hover needs a reason for each BUY / SELL: the flip direction and the 200-EMA side that allowed it."""
    bars = _walk(4, n=700)
    now = int(bars[-1]["time"]) + st4h.BAR_SEC + 60
    sigs = st4h.historical_signals(bars, now)
    assert sigs
    for s in sigs:
        want = ("yukarı", "üstünde") if s["direction"] == "BUY" else ("aşağı", "altında")
        assert s["reason_tr"].startswith(f"Supertrend 4s {want[0]} döndü")
        assert want[1] in s["reason_tr"]


@pytest.mark.asyncio
async def test_supertrend_signals_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    import app.market.signal_ledger as sl
    from app.main import app

    bars = _walk(7, n=600)

    async def fake_history(symbol: str, timeframe: str = "4h", range_key: str = "3A", allow_network: bool = True, include_warmup_bars: int = 0) -> dict[str, Any]:
        return {"effective_timeframe": "4h", "candles": bars, "_all_with_warmup": bars}

    monkeypatch.setattr(sl, "load_deep_chart_history", fake_history)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        r = await client.get("/api/signals/supertrend", params={"symbol": "BTC/USDT", "range": "3A"})
        gold = await client.get("/api/signals/supertrend", params={"symbol": "XAUUSD"})
    body = r.json()
    assert r.status_code == 200 and body["supported"] is True and body["signals"]
    assert {s["direction"] for s in body["signals"]} <= {"BUY", "SELL"}
    assert body["stats"]["count"] == sum(1 for s in body["signals"] if s["outcome"] != "OPEN")
    assert gold.json()["supported"] is False and gold.json()["signals"] == []


async def _run_entry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, risk: dict[str, Any]) -> tuple[Any, list[dict[str, Any]]]:
    bars, _ = _bars_ending_on_signal()
    now = float(int(bars[-1]["time"]) + st4h.BAR_SEC + 300)
    svc = _service(tmp_path)
    placed: list[dict[str, Any]] = []

    async def fake_history(symbol: str, timeframe: str = "4h", range_key: str = "3A", allow_network: bool = True, include_warmup_bars: int = 0) -> dict[str, Any]:
        return {"effective_timeframe": "4h", "candles": bars, "_all_with_warmup": bars}

    async def fake_tick(symbol: str) -> Any:
        return SimpleNamespace(status="LIVE", price=100.0, bid=99.99, ask=100.01, market_open=True)

    async def fake_place(**kw: Any) -> dict[str, Any]:
        placed.append(kw)
        return {"margin_used": 10.0, **kw}

    import app.market.history as hist
    import app.simulation.test_workspace as tw

    monkeypatch.setattr(hist, "load_deep_chart_history", fake_history)
    monkeypatch.setattr(tw.market_feed, "get_latest_tick", fake_tick)
    monkeypatch.setattr(tw, "is_symbol_market_open", lambda s: True)
    monkeypatch.setattr(svc, "place_order", fake_place)
    monkeypatch.setattr(svc, "_news_risk_for", lambda sym, d, now_ts: risk)
    await svc._supertrend_entries(svc._normalize_config({}), ["BTC/USDT"], set(), [], 3, 0.0, 100.0, 20.0, now)
    return svc, placed


@pytest.mark.asyncio
async def test_news_shield_skips_the_entry_and_says_why(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    risk = {"block": True, "reasons_tr": ["Yüksek etkili makro veri: CPI 30 dk sonra"], "record": {}}
    svc, placed = await _run_entry(tmp_path, monkeypatch, risk)
    assert placed == []
    assert any(e["kind"] == "SKIP" and "CPI" in e["message_tr"] for e in svc._trader_activity_log)


@pytest.mark.asyncio
async def test_news_state_is_recorded_with_the_trade(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rec = {"news_sentiment": 0.3, "news_urgency": 40, "news_alignment": "WITH", "news_has_data": True,
           "macro_calendar_available": True, "macro_event_near": None}
    _, placed = await _run_entry(tmp_path, monkeypatch, {"block": False, "reasons_tr": [], "record": rec})
    assert len(placed) == 1
    ctx = placed[0]["entry_context_override"]
    assert ctx["news_alignment"] == "WITH" and ctx["news_sentiment"] == 0.3 and ctx["macro_calendar_available"] is True


def test_trend_filter_hides_only_signals_against_the_4h_trend() -> None:
    bars = _walk(11, n=500)
    now = int(bars[-1]["time"]) + st4h.BAR_SEC + 60
    st = st4h.compute_arrays(bars)["st"]
    i = 450
    trend = int(st[i])
    t_close = int(bars[i]["time"]) + st4h.BAR_SEC  # 4h bar i is closed at this time
    with_trend = {"bar_ts": t_close, "direction": "BUY" if trend == 1 else "SELL"}
    against = {"bar_ts": t_close, "direction": "SELL" if trend == 1 else "BUY"}
    early = {"bar_ts": int(bars[50]["time"]), "direction": "SELL"}  # Supertrend still warming up: kept
    kept, hidden = st4h.filter_against_trend([with_trend, against, early], bars, 900, now)
    assert hidden == 1 and against not in kept and with_trend in kept and early in kept
    # no 4h history at all: nothing is hidden
    assert st4h.filter_against_trend([against], [], 900, now) == ([against], 0)
