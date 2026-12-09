"""HARMAN on the /test autonomous trader: engine setting, entries from fresh blend signals only, and each
position managed with the exit plan of the engine that triggered it."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any

import pytest

from app.brain.storage import BrainStorage
from app.quant import signal_engines as se
from app.simulation import test_workspace as tw
from app.simulation.test_workspace import TestSimulationWorkspaceService


def _service(tmp_path: Path) -> TestSimulationWorkspaceService:
    svc = TestSimulationWorkspaceService(storage=BrainStorage(db_path=str(tmp_path / "b.db"), database_url=""))
    svc.closed: list[dict[str, Any]] = []  # type: ignore[attr-defined]

    async def _capture(pos: dict[str, Any], now_ts: float | None = None) -> dict[str, Any]:
        svc.closed.append(dict(pos))  # type: ignore[attr-defined]
        return pos

    svc._finalize_closed_test_trade = _capture  # type: ignore[method-assign]
    return svc


def test_engine_setting_tokens() -> None:
    assert tw.normalize_engine_setting(None) == "HARMAN"  # new default
    assert tw.default_test_workspace_config()["fable_mode"] == "DECIDE"  # the final decision is Fable's
    assert tw.normalize_engine_setting("BOTH") == "BOTH"  # older setting kept
    assert tw.engine_tokens("BOTH") == {"SUPERTREND_4H", "NFI_V12"}
    assert tw.normalize_engine_setting("nfi_v12+harman") == "HARMAN+NFI_V12"
    assert tw.normalize_engine_setting("junk") == "HARMAN"


ENG = {"id": "KELTNER_P_4H", "family": "KELTNER_P", "label": "KC", "timeframe": "4h", "exit": "HALF_BE", "side": "BUY", "params": {}}


async def _run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, known_ago: float, blend_on: bool = True) -> tuple[Any, list[dict[str, Any]], float]:
    svc = _service(tmp_path)
    now = (time.time() // 7200) * 7200 + 900  # inside the window after a 2-hour close
    known = int(now - known_ago)
    sig = {"engine": "KELTNER_P_4H", "direction": "BUY", "entry_ts": known, "entry_price": 100.0, "stop_loss": 98.0,
           "target": 101.0, "atr": 1.0, "outcome": "OPEN", "net_r": None, "score": 2.4,
           "voters": [{"engine": "ST4H", "same_side": True}, {"engine": "QQE_4H", "same_side": False}]}
    placed: list[dict[str, Any]] = []
    calls: list[str] = []

    async def fake_all(symbol: str) -> dict[str, Any]:
        calls.append(symbol)
        return {"symbol": symbol, "engines": [], "blend": {"enabled": True, "signals": [sig]}}

    async def fake_tick(symbol: str) -> Any:
        return SimpleNamespace(status="LIVE", price=200.0, bid=199.9, ask=200.1, market_open=True)

    async def fake_place(**kw: Any) -> dict[str, Any]:
        placed.append(kw)
        return {"margin_used": 10.0, **kw}

    import app.market.signal_ledger as sl

    reg = {"engines": [ENG], "blend": {"design": "SCORE_1.5", "threshold": 1.5, "window_h": 48, "weights": {}} if blend_on else None}
    monkeypatch.setattr(se, "registry", lambda *a, **k: reg)
    monkeypatch.setattr(se, "GOLD_REGISTRY_PATH", tmp_path / "no_gold_registry.json")  # gold: no HARMAN of its own here
    monkeypatch.setattr(sl, "get_all_engine_signals", fake_all)
    # the agent desk's background analysis reads the engines too; these tests count the trader's own reads
    monkeypatch.setattr(tw.agent_desk, "schedule", lambda c: None)
    monkeypatch.setattr(tw.market_feed, "get_latest_tick", fake_tick)
    monkeypatch.setattr(tw, "is_symbol_market_open", lambda s: True)
    monkeypatch.setattr(svc, "place_order", fake_place)
    monkeypatch.setattr(svc, "_news_risk_for", lambda sym, d, now_ts: {"block": False, "reasons_tr": [], "record": {"news_alignment": "NONE"}})
    cfg = svc._normalize_config({"fable_mode": "OFF"})  # HARMAN's own path; Fable's is in test_fable_decider.py
    await svc._harman_entries(cfg, ["BTC/USDT", "XAUUSD"], set(), [], 3, 0.0, 100.0, 20.0, now)
    # a second pass in the same hour does not look again (and never re-opens the same signal)
    await svc._harman_entries(cfg, ["BTC/USDT"], set(), [], 3, 0.0, 100.0, 20.0, now + 5)
    svc.calls = calls  # type: ignore[attr-defined]
    return svc, placed, now


@pytest.mark.asyncio
async def test_fresh_blend_signal_opens_with_the_trigger_engines_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    svc, placed, _ = await _run(tmp_path, monkeypatch, known_ago=600)
    assert len(placed) == 1 and svc.calls == ["BTC/USDT"]  # gold is not a HARMAN market
    o = placed[0]
    assert o["direction"] == "BUY" and o["timeframe"] == "4h"
    # live reference 200.1 (ask), risk 2.0 from the signal: stop -1R, first target +0.5R, final +8R (HALF_BE)
    assert o["stop_loss"] == pytest.approx(198.1, abs=0.02)
    assert o["tp1"] == pytest.approx(201.1, abs=0.02)
    assert o["tp2"] == pytest.approx(216.1, abs=0.02)
    ctx = o["entry_context_override"]
    assert ctx["engine"] == "HARMAN" and ctx["trigger_engine"] == "KELTNER_P_4H" and ctx["exit_profile"] == "ENGINE_PLAN"
    assert ctx["exit_plan"]["tp1_r"] == 0.5 and ctx["exit_plan"]["max_hold_sec"] == 30 * 14400
    assert ctx["blend_score"] == 2.4 and ctx["news_alignment"] == "NONE"
    assert any(e["kind"] == "OPEN" and "HARMAN" in e["message_tr"] for e in svc._trader_activity_log)


@pytest.mark.asyncio
async def test_old_blend_signal_is_not_chased(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, placed, _ = await _run(tmp_path, monkeypatch, known_ago=3 * 3600)
    assert placed == []


@pytest.mark.asyncio
async def test_no_blend_in_the_registry_means_no_entries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, placed, _ = await _run(tmp_path, monkeypatch, known_ago=600, blend_on=False)
    assert placed == []


def _position(plan_name: str, tf: str = "4h", opened_ago_s: float = 60.0) -> dict[str, Any]:
    plan = se.exit_plan({"exit": plan_name, "timeframe": tf})
    return {
        "id": "h1", "symbol": "BTC/USDT", "direction": "SELL", "entry_price": 100_000.0,
        "quantity": 0.001, "initial_quantity": 0.001, "lot_size": 0.001,
        "stop_loss": 102_000.0, "initial_stop_loss": 102_000.0, "tp1": 99_000.0,
        "tp2": 100_000.0 - (plan["tp_r"] or plan["cap_r"] or 10.0) * 2_000.0,
        "leverage": 3, "notional_size": 100.0, "margin_used": 33.3,
        "opened_at": (datetime.now(timezone.utc) - timedelta(seconds=opened_ago_s)).isoformat(),
        "entry_context": {"exit_profile": "ENGINE_PLAN", "exit_plan": plan, "atr_val": 1_000.0, "signal_known_ts": 0},
        "status": "OPEN", "realized_pnl": 0.0, "fee_usd": 0.0,
    }


@pytest.mark.asyncio
async def test_half_be_plan_banks_half_then_trails(tmp_path: Path) -> None:
    svc = _service(tmp_path)
    pos = _position("HALF_BE")
    now = (time.time() // 7200) * 7200 + 900  # inside the window after a 2-hour close
    await svc._advance_test_position_mtm(pos, 98_900.0, now)  # +0.55R for a SELL
    assert pos["tp1_hit"] is True and pos["quantity"] == pytest.approx(0.0005)
    assert pos["stop_loss"] == pytest.approx(100_000.0)
    await svc._advance_test_position_mtm(pos, 94_000.0, now + 1)  # trail 3 ATR above the best price
    assert pos["stop_loss"] == pytest.approx(97_000.0)
    await svc._advance_test_position_mtm(pos, 97_100.0, now + 2)
    assert svc.closed and svc.closed[-1]["close_reason"] == "TRAILING_STOP" and float(svc.closed[-1]["realized_pnl"]) > 0  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_full_target_plan_exits_at_its_target(tmp_path: Path) -> None:
    svc = _service(tmp_path)
    pos = _position("TP0.5")  # Keltner / Ichimoku style: all out at +0.5R
    assert pos["tp2"] == pytest.approx(99_000.0)
    await svc._advance_test_position_mtm(pos, 98_990.0, time.time())
    assert svc.closed and svc.closed[-1]["close_reason"] == "TAKE_PROFIT_2"  # type: ignore[attr-defined]
    assert not pos.get("tp1_hit")  # no partial on a full-target plan


@pytest.mark.asyncio
async def test_time_stop_uses_the_engines_own_hold_limit(tmp_path: Path) -> None:
    svc = _service(tmp_path)
    pos = _position("TP0.8", tf="2h", opened_ago_s=60 * 7200 + 30)  # 2h engine: 60 bars
    await svc._advance_test_position_mtm(pos, 100_100.0, time.time())
    assert svc.closed and svc.closed[-1]["close_reason"] == "TIME_STOP"  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_ma5_plan_exits_when_the_close_is_back_across_the_sma(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    svc = _service(tmp_path)
    now = (time.time() // 7200) * 7200 + 900  # inside the window after a 2-hour close
    day = 86400
    last_closed = (int(now) // day) * day - day
    pos = _position("MA5", tf="1d")
    series = {"closes": [97_000, 98_000, 99_000, 100_000, 99_500]}  # SELL, close above the 5-SMA (98,700): stay in

    async def fake_history(symbol: str, timeframe: str = "1d", range_key: str = "6A", allow_network: bool = True, include_warmup_bars: int = 0) -> dict[str, Any]:
        bars = [{"time": last_closed - (4 - i) * day, "open": c, "high": c + 10, "low": c - 10, "close": c, "volume": 1.0}
                for i, c in enumerate(series["closes"])]
        return {"effective_timeframe": "1d", "candles": bars, "_all_with_warmup": bars}

    import app.market.history as hist

    monkeypatch.setattr(hist, "load_deep_chart_history", fake_history)
    await svc._advance_test_position_mtm(pos, 99_500.0, now)
    assert not svc.closed  # type: ignore[attr-defined]
    assert pos["entry_context"]["ma_checked_bar"] == last_closed  # checked once per closed bar
    # next closed bar: the close falls back below its 5-SMA -> the mean-reversion target is reached (as in the backtest)
    pos["entry_context"]["ma_checked_bar"] = last_closed - day
    series["closes"] = [97_000, 98_000, 99_000, 100_000, 98_000]  # SMA 98,400 > 98,000
    await svc._advance_test_position_mtm(pos, 98_000.0, now + 1)
    assert svc.closed and svc.closed[-1]["close_reason"] == "MA5_EXIT"  # type: ignore[attr-defined]



def test_harman_is_switched_on_once_for_existing_settings(tmp_path: Path) -> None:
    svc = _service(tmp_path)
    old = svc._normalize_config({"autonomous_engine": "BOTH"})  # a setting saved before HARMAN existed
    assert tw.engine_tokens(old["autonomous_engine"]) == {"HARMAN", "SUPERTREND_4H"}  # HARMAN on, NFI off (owner)
    assert old["harman_default_v1"] is True and old["nfi_off_v1"] is True
    # the owner turns NFI back on later: it stays on
    assert "NFI_V12" in tw.engine_tokens(svc._normalize_config({**old, "autonomous_engine": "HARMAN+NFI_V12"})["autonomous_engine"])
    # the owner turns it off later: it stays off
    later = svc._normalize_config({**old, "autonomous_engine": "SUPERTREND_4H"})
    assert later["autonomous_engine"] == "SUPERTREND_4H"



@pytest.mark.asyncio
async def test_pool_pairs_quote_from_the_pool_collector(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.market.multi_exchange_collector import PoolTickerSnapshot, multi_exchange_collector

    async def no_core(symbol: str) -> Any:
        raise RuntimeError("VERİ AKIŞI BAĞLI DEĞİL")

    monkeypatch.setattr(tw.market_feed, "get_latest_tick", no_core)
    monkeypatch.setitem(multi_exchange_collector.tickers, "SUI/USDT",
                        PoolTickerSnapshot(symbol="SUI/USDT", price=3.21, bid=3.2, ask=3.22, updated_ts=time.time()))
    q = await tw.live_quote("SUI/USDT")
    assert q.status == "LIVE" and q.ask == 3.22 and q.bid == 3.2
    monkeypatch.setitem(multi_exchange_collector.tickers, "SUI/USDT",
                        PoolTickerSnapshot(symbol="SUI/USDT", price=3.21, updated_ts=time.time() - 600))  # stale
    with pytest.raises(RuntimeError):
        await tw.live_quote("SUI/USDT")


@pytest.mark.asyncio
async def test_validated_pool_pairs_join_the_harman_scan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    svc = _service(tmp_path)
    seen: list[str] = []

    async def fake_all(symbol: str) -> dict[str, Any]:
        seen.append(symbol)
        return {"blend": {"signals": []}}

    import app.market.signal_ledger as sl

    reg = {"engines": [ENG], "blend": {"design": "SCORE_1.5", "threshold": 1.5, "window_h": 48, "weights": {}}, "extra_crypto_pairs": ["SUI/USDT"]}
    monkeypatch.setattr(se, "registry", lambda *a, **k: reg)
    monkeypatch.setattr(se, "GOLD_REGISTRY_PATH", tmp_path / "none.json")
    monkeypatch.setattr(sl, "get_all_engine_signals", fake_all)
    # the agent desk's background analysis reads the engines too; these tests count the trader's own reads
    monkeypatch.setattr(tw.agent_desk, "schedule", lambda c: None)
    monkeypatch.setattr(tw, "is_symbol_market_open", lambda s: True)
    await svc._harman_entries(svc._normalize_config({"fable_mode": "OFF"}), ["BTC/USDT"], set(), [], 3, 0.0, 100.0, 20.0, (time.time() // 7200) * 7200 + 900)
    assert seen == ["BTC/USDT", "SUI/USDT"]



@pytest.mark.asyncio
async def test_risk_gate_kill_switch_blocks_harman_entries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    svc, placed, _ = await _run(tmp_path, monkeypatch, known_ago=600)  # baseline: it opens
    assert len(placed) == 1
    svc2 = _service(tmp_path / "b")
    (tmp_path / "b").mkdir(exist_ok=True)
    cfg = svc2._normalize_config({"fable_mode": "OFF", "risk_suspended": True})
    sig = {"engine": "KELTNER_P_4H", "direction": "BUY", "entry_ts": int(time.time() - 600), "entry_price": 100.0, "stop_loss": 98.0, "score": 2.0, "voters": []}
    got: list[Any] = []

    async def fake_place(**kw: Any) -> dict[str, Any]:
        got.append(kw)
        return kw

    monkeypatch.setattr(svc2, "place_order", fake_place)
    tr = await svc2._harman_open(cfg, "BTC/USDT", sig, ENG, 20.0, {"record": {}}, {})
    assert tr is None and got == []
    assert any(e["kind"] == "SKIP" and "Risk kalkanı" in e["message_tr"] for e in svc2._trader_activity_log)



@pytest.mark.asyncio
async def test_signal_whose_data_arrives_late_is_still_taken(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: the bar closes at the 2-hour boundary, the first check (5 min later) has no data for it yet,
    the next check 10 minutes later finds the signal; it must still open (the old hourly check missed it)."""
    import app.market.signal_ledger as sl

    svc = _service(tmp_path)
    slot = (int(time.time()) // 7200) * 7200
    sig = {"engine": "KELTNER_P_4H", "direction": "BUY", "entry_ts": slot, "entry_price": 100.0, "stop_loss": 98.0,
           "atr": 1.0, "outcome": "OPEN", "net_r": None, "score": 2.4, "voters": []}
    state = {"ready": False}
    placed: list[dict[str, Any]] = []

    async def fake_all(symbol: str) -> dict[str, Any]:
        return {"blend": {"signals": [sig] if state["ready"] else []}}

    async def fake_tick(symbol: str) -> Any:
        return SimpleNamespace(status="LIVE", price=200.0, bid=199.9, ask=200.1, market_open=True)

    async def fake_place(**kw: Any) -> dict[str, Any]:
        placed.append(kw)
        return {"margin_used": 10.0, **kw}

    reg = {"engines": [ENG], "blend": {"design": "SCORE_1.5", "threshold": 1.5, "window_h": 48, "weights": {}}}
    monkeypatch.setattr(se, "registry", lambda *a, **k: reg)
    monkeypatch.setattr(se, "GOLD_REGISTRY_PATH", tmp_path / "none.json")
    monkeypatch.setattr(sl, "get_all_engine_signals", fake_all)
    # the agent desk's background analysis reads the engines too; these tests count the trader's own reads
    monkeypatch.setattr(tw.agent_desk, "schedule", lambda c: None)
    monkeypatch.setattr(tw.market_feed, "get_latest_tick", fake_tick)
    monkeypatch.setattr(tw, "is_symbol_market_open", lambda s: True)
    monkeypatch.setattr(svc, "place_order", fake_place)
    monkeypatch.setattr(svc, "_news_risk_for", lambda sym, d, now_ts: {"block": False, "reasons_tr": [], "record": {}})
    cfg = svc._normalize_config({"fable_mode": "OFF"})
    await svc._harman_entries(cfg, ["BTC/USDT"], set(), [], 3, 0.0, 100.0, 20.0, slot + 300)  # data not there yet
    assert placed == []
    await svc._harman_entries(cfg, ["BTC/USDT"], set(), [], 3, 0.0, 100.0, 20.0, slot + 420)  # too soon to recheck
    state["ready"] = True
    await svc._harman_entries(cfg, ["BTC/USDT"], set(), [], 3, 0.0, 100.0, 20.0, slot + 960)  # 10+ min later: found
    assert len(placed) == 1
    await svc._harman_entries(cfg, ["BTC/USDT"], set(), [], 3, 0.0, 100.0, 20.0, slot + 1600)  # never twice
    assert len(placed) == 1
    await svc._harman_entries(cfg, ["ETH/USDT"], set(), [], 3, 0.0, 100.0, 20.0, slot + 3600)  # outside the window
    assert len(placed) == 1
