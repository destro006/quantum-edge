"""Fable decision layer: answers are bounded, every failure falls back to HARMAN, the modes decide what opens,
and every candidate lands in the forward ledger with its outcome."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any

import pytest

from app.ai import fable_decider as fd
from app.brain.storage import BrainStorage
from app.quant import signal_engines as se
from app.simulation import test_workspace as tw
from app.simulation.test_workspace import TestSimulationWorkspaceService


def _resp(payload: Any, stop: str = "end_turn") -> Any:
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return SimpleNamespace(stop_reason=stop, model="claude-fable-5-2", content=[SimpleNamespace(type="text", text=text)],
                           usage=SimpleNamespace(input_tokens=1200, output_tokens=300))


class _FakeClient:
    def __init__(self, result: Any) -> None:
        self.calls: list[dict[str, Any]] = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))
        self._result = result

    async def _create(self, **kw: Any) -> Any:
        self.calls.append(kw)
        if isinstance(self._result, Exception):
            raise self._result
        return self._result


def test_answers_are_bounded() -> None:
    v = fd.clamp_verdict({"decision": "take", "confidence": 3, "size_multiplier": 9, "key_factors": ["a"] * 10, "reason_tr": "x"})
    assert v["decision"] == "TAKE" and v["confidence"] == 1.0 and v["size_multiplier"] == fd.SIZE_MAX and len(v["key_factors"]) == 6
    assert fd.clamp_verdict({"decision": "SKIP", "confidence": -1, "size_multiplier": 0.1, "key_factors": [], "reason_tr": ""})["size_multiplier"] == fd.SIZE_MIN
    with pytest.raises(ValueError):
        fd.clamp_verdict({"decision": "MAYBE"})
    assert fd.normalize_mode("shadow") == "SHADOW" and fd.normalize_mode(None) == "DECIDE" and fd.normalize_mode("x") == "DECIDE"


@pytest.mark.asyncio
async def test_fable_request_shape_and_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    client = _FakeClient(_resp({"decision": "SKIP", "confidence": 0.7, "size_multiplier": 1.0, "key_factors": ["news"], "reason_tr": "Haber riski yüksek."}))
    monkeypatch.setattr(fd, "_client", client)
    v = await fd.ask_fable({"candidate": {"symbol": "BTC/USDT"}})
    assert v["source"] == "FABLE" and v["decision"] == "SKIP" and v["input_tokens"] == 1200
    kw = client.calls[0]
    assert kw["model"] == "claude-fable-5-2" and "thinking" not in kw and "temperature" not in kw
    assert kw["output_config"]["format"]["schema"] == fd.DECISION_SCHEMA and kw["output_config"]["effort"] == "high"
    assert kw["fallbacks"] == "default" and kw["betas"] == ["server-side-fallback-2026-07-01"]
    assert '"symbol":"BTC/USDT"' in kw["messages"][0]["content"]


@pytest.mark.asyncio
async def test_every_failure_falls_back_to_harman(monkeypatch: pytest.MonkeyPatch) -> None:
    import anthropic

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    v = await fd.ask_fable({})
    assert v["source"] == "FALLBACK" and v["decision"] == "TAKE" and "ANTHROPIC_API_KEY" in v["reason_tr"]

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    for result in (
        _resp("", stop="refusal"),
        _resp("not json"),
        _resp({"decision": "PERHAPS"}),
        anthropic.APIConnectionError(request=SimpleNamespace(method="POST", url="https://api.anthropic.com")),  # type: ignore[arg-type]
    ):
        monkeypatch.setattr(fd, "_client", _FakeClient(result))
        v = await fd.ask_fable({})
        assert v["source"] == "FALLBACK" and v["decision"] == "TAKE" and v["size_multiplier"] == 1.0


def test_ledger_report_compares_all_candidates_with_fable_approved(tmp_path: Path) -> None:
    db = tmp_path / "f.db"
    rows = [("TAKE", 1.5, 0.5), ("TAKE", 1.0, -1.0), ("SKIP", 1.0, -1.0), ("SKIP", 1.0, 0.4)]
    for i, (dec, size, r) in enumerate(rows):
        cand = {"symbol": "BTC/USDT", "direction": "SELL", "known": 1000 + i, "trigger_engine": "QQE_4H", "score": 2.0}
        fd.record_sync(cand, {"source": "FABLE", "decision": dec, "confidence": 0.6, "size_multiplier": size, "reason_tr": "r"}, "DECIDE", dec == "TAKE", path=db)
    # the same candidate is never written twice
    fd.record_sync({"symbol": "BTC/USDT", "direction": "SELL", "known": 1000}, {"decision": "SKIP"}, "DECIDE", False, path=db)
    for i, row in enumerate(fd.unresolved_sync(path=db)):
        r = rows[i][2]
        fd.resolve_sync(row["id"], "WIN" if r > 0 else "LOSS", r, path=db)
    rep = fd.report_sync(path=db)
    assert rep["candidates"] == 4 and rep["resolved"] == 4
    assert rep["harman_all"]["count"] == 4 and rep["harman_all"]["net_r"] == pytest.approx(-1.1)
    assert rep["fable_take"]["count"] == 2 and rep["fable_take"]["net_r"] == pytest.approx(-0.5)
    assert rep["fable_skip"]["net_r"] == pytest.approx(-0.6)
    assert rep["fable_sized_r"] == pytest.approx(0.5 * 1.5 - 1.0)


# ----------------------------------------------------------------------------- trader integration
def _service(tmp_path: Path) -> TestSimulationWorkspaceService:
    return TestSimulationWorkspaceService(storage=BrainStorage(db_path=str(tmp_path / "b.db"), database_url=""))


ENG = {"id": "QQE_4H", "family": "QQE", "label": "QQE", "timeframe": "4h", "exit": "HALF_BE", "side": "BUY+SELL", "params": {}}


async def _run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, verdict: dict[str, Any]) -> tuple[list[dict[str, Any]], Path, Any]:
    svc = _service(tmp_path)
    now = (time.time() // 7200) * 7200 + 900  # inside the window after a 2-hour close
    sig = {"engine": "QQE_4H", "direction": "SELL", "entry_ts": int(now - 600), "entry_price": 100.0, "stop_loss": 102.0,
           "target": 99.0, "atr": 1.0, "outcome": "OPEN", "net_r": None, "score": 2.0, "voters": [{"engine": "ST4H", "same_side": True}]}
    placed: list[dict[str, Any]] = []
    asked: list[dict[str, Any]] = []
    db = tmp_path / "fable.db"

    async def fake_all(symbol: str) -> dict[str, Any]:
        return {"symbol": symbol, "engines": [], "blend": {"enabled": True, "signals": [sig], "threshold": 1.5}}

    async def fake_tick(symbol: str) -> Any:
        return SimpleNamespace(status="LIVE", price=200.0, bid=199.9, ask=200.1, market_open=True)

    async def fake_place(**kw: Any) -> dict[str, Any]:
        placed.append(kw)
        return {"margin_used": 10.0, **kw}

    async def fake_ask(ctx: dict[str, Any]) -> dict[str, Any]:
        asked.append(ctx)
        return dict(verdict)

    async def fake_ctx(*a: Any, **k: Any) -> dict[str, Any]:
        return {"candidate": {"symbol": "BTC/USDT"}}

    import app.market.signal_ledger as sl

    reg = {"engines": [ENG], "blend": {"design": "SCORE_1.5", "threshold": 1.5, "window_h": 48, "weights": {}}}
    monkeypatch.setattr(se, "registry", lambda *a, **k: reg)
    monkeypatch.setattr(se, "GOLD_REGISTRY_PATH", tmp_path / "none.json")
    monkeypatch.setattr(sl, "get_all_engine_signals", fake_all)
    monkeypatch.setattr(tw.market_feed, "get_latest_tick", fake_tick)
    monkeypatch.setattr(tw, "is_symbol_market_open", lambda s: True)
    monkeypatch.setattr(svc, "place_order", fake_place)
    monkeypatch.setattr(svc, "_news_risk_for", lambda sym, d, now_ts: {"block": False, "reasons_tr": [], "record": {}})
    monkeypatch.setattr(svc, "_fable_context", fake_ctx)
    monkeypatch.setattr(fd, "ask_fable", fake_ask)
    monkeypatch.setattr(fd, "_db_path", lambda: db)
    cfg = svc._normalize_config({"fable_mode": mode})
    await svc._harman_entries(cfg, ["BTC/USDT"], set(), [], 3, 0.0, 100.0, 20.0, now)
    await asyncio.gather(*list(svc._fable_tasks))
    svc.asked = asked  # type: ignore[attr-defined]
    return placed, db, svc


@pytest.mark.asyncio
async def test_decide_mode_fable_skip_blocks_the_trade(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    placed, db, svc = await _run(tmp_path, monkeypatch, "DECIDE", {"source": "FABLE", "decision": "SKIP", "confidence": 0.8, "size_multiplier": 1.0, "reason_tr": "Trend tersine."})
    assert placed == [] and len(svc.asked) == 1
    rep = fd.report_sync(path=db)
    assert rep["candidates"] == 1 and rep["recent"][0]["decision"] == "SKIP" and rep["recent"][0]["executed"] == 0
    assert any(e["kind"] == "SKIP" and "Fable" in e["message_tr"] for e in svc._trader_activity_log)


@pytest.mark.asyncio
async def test_decide_mode_fable_take_sizes_the_trade(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    placed, db, _ = await _run(tmp_path, monkeypatch, "DECIDE", {"source": "FABLE", "decision": "TAKE", "confidence": 0.8, "size_multiplier": 1.5, "reason_tr": "Güçlü teyit."})
    assert len(placed) == 1 and placed[0]["budget_usd"] == pytest.approx(30.0)  # 20 x 1.5
    ctx = placed[0]["entry_context_override"]
    assert ctx["fable_decision"] == "TAKE" and ctx["fable_size_multiplier"] == 1.5 and ctx["exit_profile"] == "ENGINE_PLAN"
    assert placed[0]["stop_loss"] == pytest.approx(201.9, abs=0.02)  # the engine's stop, untouched by Fable
    assert fd.report_sync(path=db)["recent"][0]["executed"] == 1


@pytest.mark.asyncio
async def test_shadow_mode_records_fable_but_harman_decides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    placed, db, _ = await _run(tmp_path, monkeypatch, "SHADOW", {"source": "FABLE", "decision": "SKIP", "confidence": 0.9, "size_multiplier": 0.5, "reason_tr": "x"})
    assert len(placed) == 1 and placed[0]["budget_usd"] == pytest.approx(20.0)  # normal size
    rec = fd.report_sync(path=db)["recent"][0]
    assert rec["mode"] == "SHADOW" and rec["decision"] == "SKIP" and rec["executed"] == 1


@pytest.mark.asyncio
async def test_off_mode_never_asks_fable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    placed, db, svc = await _run(tmp_path, monkeypatch, "OFF", {"source": "FABLE", "decision": "SKIP"})
    assert len(placed) == 1 and svc.asked == [] and not db.exists()


@pytest.mark.asyncio
async def test_outcomes_are_filled_from_the_blend_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db = tmp_path / "f.db"
    fd.record_sync({"symbol": "ETH/USDT", "direction": "BUY", "known": 5000}, {"source": "FABLE", "decision": "SKIP"}, "DECIDE", False, path=db)
    fd.record_sync({"symbol": "ETH/USDT", "direction": "BUY", "known": 6000}, {"source": "FABLE", "decision": "TAKE"}, "DECIDE", True, path=db)

    async def fake_all(symbol: str) -> dict[str, Any]:
        return {"blend": {"signals": [{"entry_ts": 5000, "outcome": "WIN", "net_r": 0.5}, {"entry_ts": 6000, "outcome": "OPEN", "net_r": None}]}}

    import app.market.signal_ledger as sl

    monkeypatch.setattr(sl, "get_all_engine_signals", fake_all)
    assert await fd.resolve_outcomes_once(now_ts=10_000, path=db) == 1
    rep = fd.report_sync(path=db)
    assert rep["resolved"] == 1 and rep["fable_skip"]["net_r"] == 0.5  # a skipped winner counts against Fable



@pytest.mark.asyncio
async def test_ping_and_last_status(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(fd, "_client", _FakeClient(_resp({"decision": "SKIP", "confidence": 0.5, "size_multiplier": 1.0, "key_factors": [], "reason_tr": "Bağlantı testi"})))
    r = await fd.ping()
    assert r["ok"] is True and fd.LAST_STATUS["ok"] is True
    monkeypatch.setattr(fd, "_client", _FakeClient(_resp("", stop="refusal")))
    r = await fd.ping()
    assert r["ok"] is False and fd.LAST_STATUS["ok"] is False and "yanıtlamadı" in fd.LAST_STATUS["detail_tr"]
