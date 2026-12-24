"""
Self-healing parity brain (`app/nova/self_healing.py`):
  - XAUUSD is isolated from every crypto cluster; crypto is clustered (BTC leader / major L1 / high beta);
  - 1m / 5m / 10m never gate each other (no parent HTF for the fast timeframes);
  - post-mortem root causes come from the candles themselves (sweep, shock, premature, chop, volatility);
  - the blind validator excludes derivation signals and overlapping trades, never lets signal count / BUY-SELL
    coverage drop, and needs a real net R gain;
  - weights never mute a sub-engine; rotation only changes entry timing;
  - state + checkpoints survive a restart; ERRATIC -> NORMAL resumes from the last NORMAL checkpoint.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from app.nova import self_healing as SH


def _bars(closes: list[float], t0: int = 1_700_000_000, sec: int = 300, wick: float = 0.2) -> list[dict[str, Any]]:
    out = []
    prev = closes[0]
    for k, c in enumerate(closes):
        o = prev
        out.append({"time": t0 + k * sec, "open": o, "high": max(o, c) + wick, "low": min(o, c) - wick, "close": c})
        prev = c
    return out


def _sig(bars: list[dict[str, Any]], e: int, x: int, d: int, entry: float, sl: float, tp: float, outcome: str, r: float,
         fam: str = "SESSION_MACRO_BREAKOUT", sid: str = "") -> dict[str, Any]:
    return {
        "id": sid or f"s{e}", "symbol": "XAUUSD", "timeframe": "5m", "bar_ts": bars[e - 1]["time"], "entry_ts": bars[e]["time"],
        "direction": "BUY" if d == 1 else "SELL", "entry_price": entry, "sl_price": sl, "tp1_price": tp, "outcome": outcome,
        "realized_r": r, "resolved_ts": bars[x]["time"], "specialist": fam, "cost_r": 0.0, "exit_reason": "SL" if r < 0 else "TP",
    }


def test_parity_isolation_and_clusters() -> None:
    assert SH.brain_key_for("XAUUSD", "METAL") == "XAUUSD"
    assert SH.brain_key_for("BTC/USDT", "CRYPTO") == "CRYPTO_BTC_LEADER"
    assert SH.brain_key_for("ETH/USDT", "CRYPTO") == SH.brain_key_for("SOL/USDT", "CRYPTO") == "CRYPTO_MAJOR_L1"
    assert SH.brain_key_for("DOGE/USDT", "CRYPTO") == "CRYPTO_HIGH_BETA"
    assert SH.brain_key_for("EURUSD", "FX") == "PARITY:EURUSD"
    assert all("XAUUSD" not in m for m in SH.CRYPTO_CLUSTERS.values())


def test_fast_timeframes_are_never_gated_by_a_higher_timeframe() -> None:
    from app.nova.engine import PARENT_HTF_MAP

    for tf in ("1m", "5m", "10m"):
        assert PARENT_HTF_MAP[tf] == tf


def test_sub_engine_mapping_covers_the_four_archetypes() -> None:
    assert SH.sub_engine_for("GOLD_STOP_HUNT_WICK") == "LIQUIDITY_SWEEP_REVERSAL"
    assert SH.sub_engine_for("SESSION_MACRO_BREAKOUT") == "MICRO_BREAKOUT"
    assert SH.sub_engine_for("WAVE_PULLBACK") == "MEAN_REVERSION_PULLBACK"
    assert SH.sub_engine_for("HALFTREND") == "MOMENTUM_IMPULSE"


def test_wick_sweep_is_classified_from_the_stop_candle() -> None:
    closes = [100.0 + 0.05 * np.sin(k / 3.0) for k in range(80)]
    bars = _bars(closes, wick=0.1)
    # BUY at bar 60 (entry 100, SL 99.5); bar 63 wicks to 99.2 and closes back at 100.1
    bars[63] = {**bars[63], "low": 99.2, "close": 100.1, "open": 100.0, "high": 100.2}
    s = _sig(bars, 60, 63, 1, 100.0, 99.5, 101.0, "SL_HIT", -1.0, fam="WAVE_PULLBACK")
    a = SH._arrays(bars)
    pm = SH.InstantPostMortemAnalyzer.analyze(s, a, {int(t): i for i, t in enumerate(a["t"])})
    assert pm is not None and "WICK_LIQUIDITY_SWEEP" in pm["all_matched"]
    assert pm["stage"] == "FINAL" and pm["evidence"]["stop_bar_closed_back_inside"] is True


def test_premature_entry_needs_follow_through_after_the_stop_and_is_provisional_without_it() -> None:
    closes = [100.0] * 60 + [99.9, 99.7, 99.5, 99.4] + [100.0, 100.6, 101.2, 101.6, 101.8, 102.0]
    bars = _bars(closes, wick=0.05)
    s = _sig(bars, 60, 63, 1, 100.0, 99.5, 101.0, "SL_HIT", -1.0, fam="WAVE_PULLBACK")
    a = SH._arrays(bars)
    pm = SH.InstantPostMortemAnalyzer.analyze(s, a, {int(t): i for i, t in enumerate(a["t"])})
    assert pm is not None and "PREMATURE_ENTRY_TIMING" in pm["all_matched"]
    # same failure seen right at the stop (no candles after it yet): provisional, no fix derived
    cut = bars[:64]
    a2 = SH._arrays(cut)
    pm2 = SH.InstantPostMortemAnalyzer.analyze(s, a2, {int(t): i for i, t in enumerate(a2["t"])})
    assert pm2 is not None and pm2["stage"] == "PROVISIONAL" and "PREMATURE_ENTRY_TIMING" not in pm2["all_matched"]


def test_counter_impulse_shock_and_no_invented_cause() -> None:
    closes = [100.0 + 0.3 * k for k in range(60)] + [117.9, 118.0, 116.0]
    bars = _bars(closes, wick=0.05)
    bars[62] = {**bars[62], "open": 118.0, "close": 116.0, "high": 118.05, "low": 115.9}
    s = _sig(bars, 60, 62, 1, 117.9, 116.4, 120.0, "SL_HIT", -1.0, fam="HALFTREND")
    a = SH._arrays(bars)
    pm = SH.InstantPostMortemAnalyzer.analyze(s, a, {int(t): i for i, t in enumerate(a["t"])})
    assert pm is not None and "COUNTER_IMPULSE_SHOCK" in pm["all_matched"]
    assert SH.InstantPostMortemAnalyzer.remediations({**pm, "root_cause": "NORMAL_STRUCTURE_LOSS"}) == []


def test_weight_rotation_never_mutes_and_switches_to_confirmation() -> None:
    pol = SH.default_tf_state()["policy"]
    mut = {"kind": "WEIGHT_ROTATION", "regime": "RANGE_CHOP", "from": "MICRO_BREAKOUT", "to": "LIQUIDITY_SWEEP_REVERSAL", "step": 0.08}
    p = pol
    for _ in range(10):
        p = SH.apply_mutation(p, mut)
    row = p["RANGE_CHOP"]
    assert abs(sum(row[e]["w"] for e in SH.SUB_ENGINES) - 1.0) < 1e-6
    assert row["MICRO_BREAKOUT"]["w"] >= SH.WEIGHT_FLOOR - 1e-9
    assert SH.effective_entry(row["MICRO_BREAKOUT"])[0] == "BODY_CLOSE_CONFIRM"
    assert pol["RANGE_CHOP"]["MICRO_BREAKOUT"]["w"] == SH.DEFAULT_WEIGHT  # original untouched


def _trend_series(n: int = 900, seed: int = 3) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    closes = list(100.0 + np.cumsum(rng.normal(0.0, 0.4, n)))
    bars = _bars(closes, wick=0.25)
    sigs = []
    for k, e in enumerate(range(80, n - 40, 9)):
        d = 1 if k % 2 == 0 else -1
        entry = bars[e]["open"]
        sl = entry - d * 0.8
        tp = entry + d * 0.9
        x = None
        for j in range(e, min(n, e + 30)):
            if (d == 1 and bars[j]["low"] <= sl) or (d == -1 and bars[j]["high"] >= sl):
                x, out, r = j, "SL_HIT", -1.0
                break
            if (d == 1 and bars[j]["high"] >= tp) or (d == -1 and bars[j]["low"] <= tp):
                x, out, r = j, "TP_HIT", 0.9
                break
        if x is None:
            continue
        fam = ("SESSION_MACRO_BREAKOUT", "GOLD_STOP_HUNT_WICK", "WAVE_PULLBACK", "HALFTREND")[k % 4]
        sigs.append(_sig(bars, e, x, d, entry, sl, tp, out, r, fam=fam, sid=f"sig{e}"))
    return bars, sigs


def test_blind_validator_excludes_derivation_and_overlap_and_never_drops_count() -> None:
    bars, sigs = _trend_series()
    a = SH._arrays(bars)
    idx_of = {int(t): i for i, t in enumerate(a["t"])}
    fail = next(s for s in reversed(sigs) if s["outcome"] == "SL_HIT")
    hold = SH.BlindShadowValidator.holdout(sigs, {fail["id"], sigs[0]["id"]}, (fail["entry_ts"], fail["resolved_ts"] + 6 * 300))
    ids = {s["id"] for s in hold}
    assert fail["id"] not in ids and sigs[0]["id"] not in ids
    assert all(not (s["entry_ts"] <= fail["resolved_ts"] + 1800 and s["resolved_ts"] >= fail["entry_ts"]) for s in hold)
    base = SH.default_tf_state()["policy"]
    for mut in (
        {"kind": "CELL_PARAM", "regime": r, "engine": e, "set": {"entry_mode": "WICK_RETEST", "retest_frac": 0.4}}
        for r in SH.REGIMES for e in SH.SUB_ENGINES
    ):
        base = SH.apply_mutation(base, mut)
    res = SH.BlindShadowValidator.evaluate(hold, a, idx_of, SH.default_tf_state()["policy"], base)
    assert res["candidate"]["count"] == res["baseline"]["count"] >= SH.HOLDOUT_MIN
    assert res["candidate"]["buys"] > 0 and res["candidate"]["sells"] > 0
    if res["passed"]:
        assert res["candidate"]["net_r"] >= res["baseline"]["net_r"] + SH.MIN_GAIN_R


def test_identical_policy_is_never_promoted() -> None:
    bars, sigs = _trend_series()
    a = SH._arrays(bars)
    idx_of = {int(t): i for i, t in enumerate(a["t"])}
    pol = SH.default_tf_state()["policy"]
    res = SH.BlindShadowValidator.evaluate(sigs, a, idx_of, pol, copy.deepcopy(pol))
    assert res["passed"] is False


def test_observe_persists_state_checkpoints_and_recovers_from_erratic(tmp_path: Path) -> None:
    db = tmp_path / "sh.db"
    bars, sigs = _trend_series()
    r = SH.DynamicEnsembleRouter(SH.ParityBrainStore(db))
    out = r.observe_series_sync("XAUUSD", "METAL", "5m", bars, sigs)
    assert out["status"] == "ok" and out["brain_key"] == "XAUUSD"
    st = r.store.load("XAUUSD", "5m")
    assert st["counters"]["analyzed"] + st["counters"]["no_fix"] >= 1
    assert "XAUUSD" in st["series"]
    # a fresh process (restart) reads the same learned state
    r2 = SH.DynamicEnsembleRouter(SH.ParityBrainStore(db))
    assert r2.store.load("XAUUSD", "5m") == st
    # crypto never writes into the gold brain
    r2.observe_series_sync("BTC/USDT", "CRYPTO", "5m", bars, [dict(s, symbol="BTC/USDT", id="b" + s["id"]) for s in sigs])
    assert r2.store.load("XAUUSD", "5m") == st
    # ERRATIC -> NORMAL: normal regimes come back from the last verified NORMAL checkpoint, HIGH_VOL deltas stay
    good = copy.deepcopy(st)
    good["policy"]["TREND"]["MOMENTUM_IMPULSE"]["entry_mode"] = "WICK_RETEST"
    good["phase"] = "NORMAL"
    r2.store.checkpoint("XAUUSD", "5m", good, {"test": True}, {"passed": True})
    drift = copy.deepcopy(good)
    drift["phase"] = "ERRATIC"
    drift["series"] = {"XAUUSD": {"phase": "ERRATIC"}}
    drift["policy"]["TREND"]["MOMENTUM_IMPULSE"]["entry_mode"] = "MARKET"
    drift["policy"]["HIGH_VOL"]["MICRO_BREAKOUT"]["sl_buffer_atr"] = 0.3
    r2.store.save("XAUUSD", "5m", drift)
    calm = list(bars)  # the trend series itself is NORMAL on its last candle
    r2.observe_series_sync("XAUUSD", "METAL", "5m", calm, [])
    after = r2.store.load("XAUUSD", "5m")
    assert after["phase"] == "NORMAL"
    assert after["policy"]["TREND"]["MOMENTUM_IMPULSE"]["entry_mode"] == "WICK_RETEST"
    assert after["policy"]["HIGH_VOL"]["MICRO_BREAKOUT"]["sl_buffer_atr"] == 0.3
    snap = r2.snapshot()
    keys = {b["brain_key"] for b in snap["brains"]}
    assert {"XAUUSD", "CRYPTO_BTC_LEADER"} <= keys
    xb = next(b for b in snap["brains"] if b["brain_key"] == "XAUUSD")
    w = xb["timeframes"]["5m"]["active_weights"]
    assert set(w) == set(SH.SUB_ENGINES) and abs(sum(w.values()) - 1.0) < 1e-6


def test_candle_anatomy_is_measured_per_session() -> None:
    bars, _ = _trend_series(1200)
    prof = SH.compute_candle_anatomy(bars)
    assert prof["bars"] == 1200 and prof["sessions"]
    for v in prof["sessions"].values():
        assert v["bars"] >= 10 and 0.0 <= v["sweep_rate_pct"] <= 100.0


def test_entry_plan_annotates_open_signals_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    r = SH.DynamicEnsembleRouter(SH.ParityBrainStore(tmp_path / "x.db"))
    monkeypatch.setattr(SH, "_ROUTER", r)
    bars, sigs = _trend_series()
    open_sig = dict(sigs[-1], outcome="OPEN", id="open1")
    closed = dict(sigs[-2])
    lst = [closed, open_sig]
    SH.annotate_signals("XAUUSD", "METAL", "5m", lst)
    assert "self_heal_plan" in open_sig and "self_heal_plan" not in closed
    assert open_sig["self_heal_plan"]["entry_mode"] in SH.ENTRY_MODE_TR
    tel = SH.series_telemetry_sync("XAUUSD", "METAL", "5m")
    assert tel["brain_key"] == "XAUUSD" and set(tel["weights"]) == set(SH.SUB_ENGINES)


def test_self_healing_api_endpoints_return_structured_telemetry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    from app.nova import router as R

    r = SH.DynamicEnsembleRouter(SH.ParityBrainStore(tmp_path / "api.db"))
    monkeypatch.setattr(SH, "_ROUTER", r)
    bars, sigs = _trend_series()
    r.observe_series_sync("XAUUSD", "METAL", "5m", bars, sigs)
    snap = asyncio.run(R.get_nova_self_healing())
    assert snap["version"] == SH.SELF_HEALING_VERSION and snap["brains"][0]["brain_key"] == "XAUUSD"
    assert "never_mute" in snap["rules_tr"]
    ser = asyncio.run(R.get_nova_self_healing_series(symbol="XAUUSD", timeframe="5m"))
    assert ser["brain_key"] == "XAUUSD" and ser["regime"] in SH.REGIMES
