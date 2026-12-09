"""TradingAgents shadow trainer: never trades, parses its verdict, respects the cap, applies the pre-set rule."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from app.ai import tradingagents_shadow as ta

CAND = {"symbol": "ETH/USDT", "direction": "SELL", "known": 1796428800, "trigger_engine": "Donchian 1d", "score": 7.5,
        "voters": "KELTNER_4H, TURTLE55_1D", "entry_price": 1414.4, "stop_loss": 1648.8, "reason_tr": "20 mumun dibi kırıldı"}


@pytest.fixture
def ready(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setattr(ta, "binary_path", lambda: "/usr/local/bin/tradingagents")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    monkeypatch.setattr(ta, "_db_path", lambda: tmp_path / "ta.db")
    return tmp_path / "ta.db"


def test_question_is_self_contained_and_machine_readable():
    q = ta.build_question(CAND)
    assert "ETH-USD" in q and "SELL" in q and "Do not place any trade" in q
    assert q.strip().splitlines()[-2:] == ["VERDICT: AGREE or VERDICT: DISAGREE", "CONFIDENCE: a number from 0 to 100"]


@pytest.mark.parametrize("text,expected", [
    ("analysis...\nVERDICT: DISAGREE\nCONFIDENCE: 72", ("DISAGREE", 72)),
    ("verdict = agree, confidence=140", ("AGREE", 100)),
    ("no clear answer", (None, None)),
])
def test_parse_answer(text, expected):
    assert ta.parse_answer(text) == expected


def test_not_ready_without_key_or_binary(monkeypatch: pytest.MonkeyPatch):
    for k in ta.KEY_VARS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(ta, "binary_path", lambda: "/x/tradingagents")
    assert ta.status()["ready"] is False and "ANTHROPIC_API_KEY" in ta.status()["blocked_tr"]
    assert asyncio.run(ta.consult(CAND)) is None


def test_consult_records_once_and_respects_cap(ready, monkeypatch: pytest.MonkeyPatch):
    calls = []

    async def fake_cli(question):
        calls.append(question)
        return 0, "Momentum is weak.\nVERDICT: AGREE\nCONFIDENCE: 64", 1.2

    monkeypatch.setattr(ta, "_run_cli", fake_cli)
    monkeypatch.setenv("TRADINGAGENTS_DAILY_CAP", "2")
    r = asyncio.run(ta.consult(CAND))
    assert r == {"status": "ANSWERED", "verdict": "AGREE", "confidence": 64, "exit_code": 0}
    assert asyncio.run(ta.consult(CAND)) is None  # same candidate is never asked twice
    asyncio.run(ta.consult({**CAND, "known": CAND["known"] + 7200}))
    assert asyncio.run(ta.consult({**CAND, "known": CAND["known"] + 14400})) is None  # daily cap of 2
    assert len(calls) == 2
    rep = ta.report_sync()
    assert rep["asked"] == 2 and rep["answered"] == 2 and rep["verdict"] == "MEASURING"


def test_promotion_rule():
    def s(pf, n):
        return {"count": n, "pf": pf}

    assert ta.verdict_rule(s(1.3, 59), s(2.0, 30), s(0.8, 29)) == "MEASURING"
    assert ta.verdict_rule(s(1.3, 80), s(1.5, 40), s(1.0, 40)) == "PROMOTE"
    assert ta.verdict_rule(s(1.3, 80), s(1.4, 40), s(1.0, 40)) == "REJECT"  # edge below +0.15
    assert ta.verdict_rule(s(1.3, 80), s(1.6, 40), s(1.4, 40)) == "REJECT"  # disagreements did not do worse
