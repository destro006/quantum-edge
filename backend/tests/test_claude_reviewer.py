"""Claude reviewer: forward-only, token-guarded, never trades, pre-set rule."""

from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.ai import claude_reviewer as cr

T0 = cr.MEASURE_FROM + 10 * 86400
SIG = {"engine": "KELTNER_4H", "direction": "SELL", "entry_ts": T0, "entry_price": 100.0, "stop_loss": 103.0,
       "target": 98.5, "score": 2.1, "voters": [], "reason_tr": "test", "feat": {"volp": 0.4}, "outcome": "OPEN", "net_r": None}


@pytest.fixture
def ledger(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setattr(cr, "_db_path", lambda: tmp_path / "cr.db")

    async def fake_pack(symbol: str = "BTC/USDT"):
        return {"blend": {"signals": [SIG] if symbol == "BTC/USDT" else []}}

    import app.market.signal_ledger as sl

    monkeypatch.setattr(sl, "get_all_engine_signals", fake_pack)
    return tmp_path / "cr.db"


def test_submit_is_forward_only(ledger):
    ok = asyncio.run(cr.submit({"symbol": "BTC/USDT", "known": T0, "verdict": "agree", "confidence": 70, "reason_tr": "x"}, now_ts=T0 + 3600))
    assert ok == {"ok": True, "stored": True}
    again = asyncio.run(cr.submit({"symbol": "BTC/USDT", "known": T0, "verdict": "DISAGREE"}, now_ts=T0 + 3700))
    assert again == {"ok": True, "stored": False}  # one verdict per candidate, never overwritten
    stale = asyncio.run(cr.submit({"symbol": "BTC/USDT", "known": T0, "verdict": "AGREE"}, now_ts=T0 + cr.VERDICT_MAX_AGE_S + 1))
    assert stale["ok"] is False
    unknown = asyncio.run(cr.submit({"symbol": "BTC/USDT", "known": T0 + 7200, "verdict": "AGREE"}, now_ts=T0 + 7300))
    assert unknown["ok"] is False
    bad = asyncio.run(cr.submit({"symbol": "BTC/USDT", "known": T0, "verdict": "MAYBE"}, now_ts=T0 + 60))
    assert bad["ok"] is False


def test_compact_bars_never_include_the_entry_bar_or_later():
    bars = [{"time": T0 - 14400 * k, "open": 1, "high": 2, "low": 0.5, "close": 1.5} for k in range(5, -3, -1)]
    rows = cr._compact_bars(bars, T0, 30)
    assert rows and all(r[0] + 14400 <= T0 for r in rows)


def test_token_guard(monkeypatch: pytest.MonkeyPatch, ledger):
    from app.main import app

    monkeypatch.delenv("CLAUDE_REVIEW_TOKEN", raising=False)
    with TestClient(app) as client:
        assert client.post("/api/signals/claude-review", json={}).status_code == 503
        monkeypatch.setenv("CLAUDE_REVIEW_TOKEN", "s3cret-test")
        assert client.post("/api/signals/claude-review", json={}, headers={"X-Review-Token": "nope"}).status_code == 401
        r = client.get("/api/signals/claude-review")
        assert r.status_code == 200 and r.json()["verdict"] == "MEASURING"


def test_rule():
    s = lambda n, pf: {"count": n, "pf": pf}  # noqa: E731
    assert cr.verdict_rule(s(59, 1.3), s(30, 2.0), s(29, 0.8)) == "MEASURING"
    assert cr.verdict_rule(s(80, 1.3), s(40, 1.5), s(40, 1.0)) == "PROMOTE"
    assert cr.verdict_rule(s(80, 1.3), s(40, 1.4), s(40, 1.0)) == "REJECT"
