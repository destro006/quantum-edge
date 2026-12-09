"""In-app agent desk: deterministic agents on live data, causal replay, forward ledgers and pre-set rules."""

from __future__ import annotations

import asyncio
import math
from pathlib import Path
import random

import numpy as np
import pytest

from app.ai import agent_desk as ad
from app.quant import engine_lab as E

H4 = 4 * 3600


def _bars(n: int, drift: float, start: float = 100.0, t0: int = 1_700_000_000 - 1_700_000_000 % H4, seed: int = 1,
          step: int = H4) -> list[dict]:
    rnd = random.Random(seed)
    out, p = [], start
    for i in range(n):
        o = p
        p = max(1.0, p * (1.0 + drift + rnd.uniform(-0.004, 0.004)))
        out.append({"time": t0 + i * step, "open": o, "high": max(o, p) * 1.003, "low": min(o, p) * 0.997, "close": p, "volume": 1.0})
    return out


@pytest.fixture()
def db(tmp_path: Path) -> Path:
    return tmp_path / "desk.db"


def test_technical_agent_reads_trend_direction():
    up = E.indicators(_bars(400, 0.004))
    dn = E.indicators(_bars(400, -0.004))
    a_up = ad.technical_agent(up, 399, None, -1)
    a_dn = ad.technical_agent(dn, 399, None, -1)
    assert a_up["stance"] == "BUY" and a_up["score"] > 0.3
    assert a_dn["stance"] == "SELL" and a_dn["score"] < -0.3
    assert ad.technical_agent(None, -1, None, -1)["data_ok"] is False


def test_index_at_only_sees_closed_bars():
    x = E.indicators(_bars(300, 0.001))
    t = int(x["t"][250])
    assert ad.index_at(x, t + H4 - 1, H4) == 249  # bar 250 not closed yet
    assert ad.index_at(x, t + H4, H4) == 250


def test_council_counts_latest_vote_in_window_only():
    packs = [
        {"engine": "A", "supported": True, "signals": [{"entry_ts": 1000, "direction": "SELL"}, {"entry_ts": 90_000, "direction": "BUY"}]},
        {"engine": "B", "supported": True, "signals": [{"entry_ts": 50_000, "direction": "BUY"}]},
        {"engine": "C", "supported": False, "signals": [{"entry_ts": 95_000, "direction": "SELL"}]},
        {"engine": "D", "supported": True, "signals": [{"entry_ts": 200_000, "direction": "SELL"}]},  # future: ignored
    ]
    a = ad.council_agent(packs, 100_000, {"A": 1.0, "B": 1.0}, window_h=24)
    assert a["votes"] == 2 and a["score"] > 0.5  # A's latest (BUY) and B, not C (unsupported) or D (future)
    assert ad.council_agent(packs, 100_000, {}, window_h=1)["votes"] == 0  # A's BUY is 10_000 s old: outside 1h
    empty = ad.council_agent([], 100_000, {})
    assert empty["votes"] == 0 and empty["score"] == 0.0


def test_derivatives_agent_flags_crowding():
    assert ad.derivatives_agent(0.0006, None, None)["score"] < 0  # +0.06% funding: crowded longs
    assert ad.derivatives_agent(-0.0004, None, None)["score"] > 0
    assert ad.derivatives_agent(None, 2.0, 1.0)["data_ok"] is False
    assert ad.derivatives_agent(0.0001, 2.0, 1.5)["score"] > 0  # new money into a rise


def test_news_agent_vetoes_before_high_impact_event():
    ev = [{"impact": "HIGH", "minutes_until": 90, "currency": "USD", "title": "FOMC"}]
    a = ad.news_agent([], "BTC/USDT", ev, True)
    assert a["event_veto"]
    agents = [
        {**ad.technical_agent(E.indicators(_bars(400, 0.004)), 399, None, -1)},
        a,
    ]
    f = ad.risk_manager(agents, None, -1, "BUY")
    assert f["decision"] == "WAIT" and f["verdict"] == "DISAGREE"


def test_risk_manager_decision_plan_and_verdict():
    x = E.indicators(_bars(400, 0.004))
    agents = [ad.technical_agent(x, 399, None, -1), ad.regime_agent(x, 399, None, -1, True)]
    f = ad.risk_manager(agents, x, 399, "BUY")
    assert f["decision"] == "BUY" and f["verdict"] == "AGREE"
    assert f["plan"]["stop_loss"] < f["plan"]["entry"] < f["plan"]["target"]
    assert ad.risk_manager(agents, x, 399, "SELL")["verdict"] == "DISAGREE"
    deb = ad.debate(agents)
    assert deb["bull_tr"] and isinstance(deb["bear_tr"], list)


def test_new_signal_needs_a_new_confident_decision():
    assert ad.new_signal("BUY", 40, "WAIT") == "BUY"
    assert ad.new_signal("BUY", 40, "BUY") is None
    assert ad.new_signal("SELL", 10, "BUY") is None
    assert ad.new_signal("WAIT", 90, "BUY") is None


def test_simulate_exit_is_conservative_and_costed():
    bars = _bars(5, 0.0)
    for b in bars:
        b.update(open=100.0, high=100.5, low=99.5, close=100.0)
    bars[2].update(high=104.0, low=97.0)  # both levels in one bar -> stop first
    x = E.indicators(bars)
    res = ad.simulate_exit(x, 0, "BUY", 100.0, 98.0, 103.0, cost=0.001)
    assert res["exit_reason"] == "STOP" and res["outcome"] == "LOSS" and res["net_r"] == pytest.approx(-1.05)
    bars[2].update(high=103.5, low=99.0)
    x = E.indicators(bars)
    res = ad.simulate_exit(x, 0, "BUY", 100.0, 98.0, 103.0, cost=0.001)
    assert res["exit_reason"] == "TARGET" and res["net_r"] == pytest.approx(1.45)
    assert ad.simulate_exit(x, 4, "BUY", 100.0, 98.0, 103.0, cost=0.001) is None  # still open


def test_replay_never_uses_future_bars():
    bars = _bars(700, 0.002, seed=3)
    x_full = E.indicators(bars)
    sigs_full = ad.replay_desk_signals(x_full, None, None, [], {}, True, 0.001)
    assert sigs_full, "an up-trend should give at least one desk signal"
    first = sigs_full[0]
    cut = next(i for i, b in enumerate(bars) if b["time"] + H4 == first["known"])
    # the decision at that close is the same when nothing after it exists
    x_cut = E.indicators(bars[: cut + 1])
    agents = [ad.technical_agent(x_cut, cut, None, -1), ad.regime_agent(x_cut, cut, None, -1, True),
              ad.council_agent([], first["known"], {})]
    assert ad.risk_manager(agents, x_cut, cut)["decision"] == first["direction"]


def test_harman_candidate_ledger_and_rule(db: Path, monkeypatch: pytest.MonkeyPatch):
    async def fake_analyze(symbol, direction=None, trigger="BUTTON", path=None, known=None):
        return {"final": {"verdict": "AGREE" if direction == "BUY" else "DISAGREE", "score": 0.3, "confidence": 50},
                "summary_tr": "test"}

    monkeypatch.setattr(ad, "analyze", fake_analyze)
    c = {"symbol": "BTC/USDT", "direction": "BUY", "known": ad.MEASURE_FROM + 3600, "trigger_engine": "X"}
    assert asyncio.run(ad.consult(c, path=db))["verdict"] == "AGREE"
    assert asyncio.run(ad.consult(c, path=db)) is None  # once per candidate
    old = {**c, "known": ad.MEASURE_FROM - 10}
    assert asyncio.run(ad.consult(old, path=db)) is None  # forward only
    rows = [{"verdict": "AGREE", "outcome": "WIN", "net_r": 2.0}] * 40 + [{"verdict": "AGREE", "outcome": "LOSS", "net_r": -1.0}] * 10 \
        + [{"verdict": "DISAGREE", "outcome": "LOSS", "net_r": -1.0}] * 15
    assert ad.split_stats(rows)["verdict"] == "PROMOTE"
    assert ad.split_stats(rows[:30])["verdict"] == "MEASURING"
    rep = ad.report_sync(db)
    assert rep["forward"]["asked"] == 1 and rep["active"] is False


def test_auto_run_records_only_new_signals_once(db: Path):
    def run(bar: int, decision: str, conf: int = 50) -> dict:
        r = {"symbol": "ETH/USDT", "ran_at": "x", "trigger": "AUTO", "bar_close_ts": bar, "summary_tr": "s",
             "final": {"decision": decision, "score": 0.4, "confidence": conf,
                       "plan": {"entry": 100.0, "stop_loss": 97.0, "target": 106.0, "rr": 2.0}}}
        ad._save_run(r, db)
        return r

    assert ad.process_auto_run(run(H4, "WAIT"), db) is None
    assert ad.process_auto_run(run(2 * H4, "BUY"), db)["direction"] == "BUY"
    assert ad.process_auto_run(run(2 * H4, "BUY"), db) is None  # second run on the same close
    assert ad.process_auto_run(run(3 * H4, "SELL"), db) is None  # a signal is still open on this pair
    assert len(ad.signals_sync(path=db)) == 1
    rep = ad.desk_signals_report(db)
    assert rep["verdict"] == "MEASURING" and len(rep["open"]) == 1


def test_signal_verdict_rule():
    win = [{"outcome": "WIN", "net_r": 2.0}] * 20 + [{"outcome": "LOSS", "net_r": -1.0}] * 20
    st = ad.signal_stats(win)
    assert st["pf"] == 2.0 and ad.signal_verdict(st) == "PROMOTE"
    assert ad.signal_verdict(ad.signal_stats(win[:30])) == "MEASURING"
    bad = [{"outcome": "WIN", "net_r": 1.0}] * 20 + [{"outcome": "LOSS", "net_r": -1.0}] * 20
    assert ad.signal_verdict(ad.signal_stats(bad)) == "REJECT"


def test_auto_due_hourly_and_after_4h_close():
    ad._auto_state.update(last_pass=0.0, last_bar=0)
    now = 10 * H4 + 400
    assert ad.auto_due(now)
    ad._auto_state.update(last_pass=now, last_bar=10 * H4)
    assert not ad.auto_due(now + 600)
    assert ad.auto_due(now + 3600)
    assert ad.auto_due(11 * H4 + 300)
    ad._auto_state.update(last_pass=0.0, last_bar=0)


def test_run_endpoint_rejects_unknown_symbol():
    from fastapi import HTTPException

    from app.market import signal_ledger as sl

    with pytest.raises(HTTPException) as e:
        asyncio.run(sl.run_agent_desk({"symbol": "NOPE/XYZ"}))
    assert e.value.status_code == 400


def test_weights_sum_to_one():
    assert math.isclose(sum(ad.WEIGHTS.values()), 1.0)
    assert np.isfinite(ad.DECIDE_AT)


def test_event_veto_only_counts_relevant_currencies():
    nz = [{"impact": "HIGH", "minutes_until": 30, "currency": "NZD", "title": "Official Cash Rate"}]
    us = [{"impact": "HIGH", "minutes_until": -20, "currency": "USD", "title": "CPI"}]
    assert ad.news_agent([], "BTC/USDT", nz, True)["event_veto"] is None
    v = ad.news_agent([], "BTC/USDT", us, True)["event_veto"]
    assert v and "20 dk önce" in v
    assert ad.event_currencies("XAUUSD", False) == {"XAU", "USD"}


def test_bybit_derivatives_parsing():
    t = {"result": {"list": [{"fundingRate": "0.0006"}]}}
    oi = {"result": {"list": [{"openInterest": "102"}, {"openInterest": "100"}]}}
    f, d = ad.parse_bybit(t, oi)
    assert f == pytest.approx(0.0006) and d == pytest.approx(2.0)
    assert ad.parse_bybit({}, {}) == (None, None)
    a = ad.derivatives_agent(f, d, -1.0, source="Bybit")
    assert a["score"] < 0 and a["source"] == "Bybit"


def test_release_notice_card_once_per_release(tmp_path: Path):
    from app.notifications import release_notice as rn

    notes = tmp_path / "n.json"
    notes.write_text('{"title_tr": "Deneme", "body_tr": "Gövde"}', encoding="utf-8")
    c = rn.push_card(1000.0, set(), rid="abc", started_ts=900.0, path=notes)
    assert c["event_uid"] == "release-abc" and "Deneme" in c["title"] and c["body"] == "Gövde"
    assert rn.push_card(1000.0, {"release-abc"}, rid="abc", started_ts=900.0, path=notes) is None  # already shown
    assert rn.push_card(900.0 + rn.RELEASE_CARD_TTL_S + 1, set(), rid="abc", started_ts=900.0, path=notes) is None
    assert rn.push_card(1000.0, set(), rid="", started_ts=900.0, path=notes) is None  # no release id: local run


def test_release_notice_ntfy_sent_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from app.notifications import release_notice as rn

    marker = tmp_path / "m.txt"
    monkeypatch.setattr(rn, "release_id", lambda: "r1")
    marker.write_text("r1", encoding="utf-8")
    assert asyncio.run(rn.announce_once(marker)) is False  # this release was already announced


def test_okx_derivatives_parsing():
    f, d = ad.parse_okx({"data": [{"fundingRate": "-0.0004"}]}, {"data": [["2", "99", "1"], ["1", "100", "1"]]})
    assert f == pytest.approx(-0.0004) and d == pytest.approx(-1.0)
    assert ad.parse_okx({}, {}) == (None, None)


def test_gold_news_needs_gold_or_dollar_words_and_xauusd_comes_first():
    heads = [{"title": "Canadian dollar steadies as oil weighs", "assets": ["XAUUSD", "USDCAD"]},
             {"title": "Gold rallies to record as safe-haven demand surges", "assets": ["XAUUSD"]},
             {"title": "Oil prices slip on supply news", "assets": ["XAUUSD"]}]
    a = ad.news_agent(heads, "XAUUSD", [], False)
    assert a["headlines"] == 1  # only the gold headline: the Canadian dollar and oil are not gold drivers
    assert ad.auto_pairs()[0] == "XAUUSD"


def test_gold_replay_runs_on_registry_engines():
    from app.quant import signal_engines as se

    engines_ = se.engines(include_blend_only=True, market="GOLD")
    if not engines_:
        pytest.skip("no gold registry")
    step = {"2h": 7200, "4h": H4, "1d": 86400}
    bars = {tf: _bars(900 if tf != "1d" else 400, 0.0015, start=2000.0, seed=5, step=sec) for tf, sec in step.items()}
    res = ad.gold_replay(bars, engines_, se.blend_config("GOLD") or {}, se.GOLD_COST)
    assert set(res) >= {"harman", "harman_verdicts", "desk_signals", "span_days"}
    assert res["desk_signals"]["count"] >= 0
