"""HARMAN-FIX challenger: same fixes as the research, forward-only ledger, pre-set switch rule."""

from __future__ import annotations

import asyncio
from pathlib import Path
import random
import sys

import pytest

from app.market import harman_shadow as hs
from app.quant import harman_fixes as hf
from app.quant import signal_engines as se

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _off():
    hs.set_active(False)
    yield
    hs.set_active(False)


def test_fix_predicates_match_the_research_tool():
    sys.path.insert(0, str(REPO / "tools"))
    import engine_failure_analysis as research

    rnd = random.Random(7)
    for _ in range(500):
        f = {"trend": rnd.choice([-1.0, 0.0, 1.0]), "st4h": rnd.choice([-1.0, 1.0]), "btc": rnd.choice([-1.0, 1.0]),
             "adx": rnd.uniform(5, 60), "volp": rnd.random(), "stretch": rnd.uniform(-4, 4), "rsi_ext": rnd.uniform(-40, 40)}
        for k, fn in research.FIXES.items():
            assert hf.FIXES[k](f) == fn(f), k
    accepted = __import__("json").loads((REPO / "tools" / "engine_failure_result.json").read_text(encoding="utf-8"))["accepted_fixes"]
    assert hf.ENGINE_FIXES == accepted


def test_dropped_by_needs_the_feature_and_only_touches_fixed_engines():
    assert hf.dropped_by("ICHIMOKU_4H", {"volp": 0.9}) == "F_VOL80"
    assert hf.dropped_by("ICHIMOKU_4H", {"volp": 0.5}) is None
    assert hf.dropped_by("ICHIMOKU_4H", {}) is None  # unknown condition never drops
    assert hf.dropped_by("KELTNER_4H", {"volp": 0.99}) is None  # no accepted fix for this engine
    assert hf.dropped_by("DONCHIAN_1D", {"btc": -1.0}) == "F_BTC"


def test_blend_drop_hook_removes_only_flagged_candidates():
    sig = lambda eng, ts, d="SELL", vol=0.5: {"direction": d, "entry_ts": ts, "exit_ts": ts + 3600, "engine": eng, "feat": {"volp": vol}}  # noqa: E731
    packs = [
        {"engine": "ICHIMOKU_4H", "supported": True, "signals": [sig("ICHIMOKU_4H", 100_000, vol=0.95)]},
        {"engine": "KELTNER_4H", "supported": True, "signals": [sig("KELTNER_4H", 200_000)]},
    ]
    cfg = {"weights": {"ICHIMOKU_4H": 2.0, "KELTNER_4H": 2.0}, "window_h": 48, "threshold": 1.5}
    champ = se.blend_from_packs(packs, cfg)
    fix = se.blend_from_packs(packs, cfg, drop=lambda e, s: hf.dropped_by(e, s.get("feat")) is not None)
    assert {s["engine"] for s in champ} == {"ICHIMOKU_4H", "KELTNER_4H"}
    assert {s["engine"] for s in fix} == {"KELTNER_4H"}


def test_ledger_counts_only_signals_after_measure_from(tmp_path: Path):
    db = tmp_path / "hs.db"
    t0 = hs.MEASURE_FROM
    sigs = [
        {"entry_ts": t0 - 7200, "direction": "BUY", "engine": "A", "outcome": "WIN", "net_r": 2.0},  # before: ignored
        {"entry_ts": t0 + 7200, "direction": "SELL", "engine": "B", "outcome": "OPEN", "net_r": None},
    ]
    assert hs.store_sync("HARMAN", "BTC/USDT", sigs, db) == 1
    # the open trade finishes: its outcome is filled in, a finished one is never rewritten
    hs.store_sync("HARMAN", "BTC/USDT", [{**sigs[1], "outcome": "LOSS", "net_r": -1.0}], db)
    hs.store_sync("HARMAN", "BTC/USDT", [{**sigs[1], "outcome": "WIN", "net_r": 3.0}], db)
    rep = hs.report_sync(db)
    assert rep["harman"]["count"] == 1 and rep["harman"]["net_r"] == -1.0 and rep["verdict"] == "MEASURING"


def test_verdict_rule():
    c = lambda n, pf, net: {"count": n, "pf": pf, "net_r": net}  # noqa: E731
    assert hs.verdict_rule(c(59, 1.2, 10), c(50, 1.5, 12)) == "MEASURING"
    assert hs.verdict_rule(c(60, 1.2, 10), c(55, 1.25, 10)) == "PROMOTE"
    assert hs.verdict_rule(c(60, 1.2, 10), c(55, 1.3, 9.9)) == "REJECT"  # less net R
    assert hs.verdict_rule(c(60, 1.2, 10), c(55, 1.1, 12)) == "REJECT"  # lower PF


@pytest.mark.parametrize("verdict,on", [("PROMOTE", True), ("REJECT", False), ("MEASURING", False)])
def test_switch_follows_verdict(monkeypatch: pytest.MonkeyPatch, verdict: str, on: bool):
    hs.set_active(not on)
    monkeypatch.setattr(hs, "report_sync", lambda *a, **k: {"verdict": verdict})
    assert asyncio.run(hs.refresh_switch()) == verdict
    assert hs.is_active() is on


def test_engine_signals_carry_their_market_condition():
    from tests.nfi_fixtures import nfi_candles

    bars = nfi_candles(92000.0, seed=0)
    eng = next(e for e in se.engines(include_blend_only=True) if e["timeframe"] == "4h")
    sigs = se.engine_signals(eng, bars, 0.001)
    assert sigs
    for s in sigs:
        assert set(s["feat"]) == {"adx", "volp", "stretch", "rsi_ext"}
