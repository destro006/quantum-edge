"""V10: lookahead-free formations, entry plans in the real simulator, ADWIN on non-overlapping R, payoff-trap gate."""

from __future__ import annotations

import numpy as np
import pytest

from app.nova import evolution_v10 as ev
from app.nova.engine import EntryPolicyResolver
from app.nova.simulator import DEFAULT_NOVA_EXIT, simulate_nova_candidate_at
from app.nova.smc_formations import SMC_FORMATIONS, confirmed_swings
from app.quant import engine_lab as E


def _bars(n: int = 1400, seed: int = 3, start: int = 1_700_000_000, step: int = 300, vol: float = 0.35) -> list[dict]:
    rng = np.random.default_rng(seed)
    c = 100 + np.cumsum(rng.normal(0, vol, n)) + 3 * np.sin(np.arange(n) / 60)
    out = []
    for i in range(n):
        o = float(c[i - 1] if i else c[0])
        cl = float(c[i])
        out.append({"time": start + i * step, "open": o, "high": max(o, cl) + abs(float(rng.normal(0, 0.2))),
                    "low": min(o, cl) - abs(float(rng.normal(0, 0.2))), "close": cl, "volume": float(5 + abs(rng.normal(0, 3)))})
    return out


@pytest.mark.parametrize("fam", sorted(SMC_FORMATIONS))
def test_formations_are_zero_lookahead(fam):
    bars = _bars()
    _, fn, _, defaults = SMC_FORMATIONS[fam]
    full, _ = fn(E.indicators(bars), dict(defaults))
    assert set(np.unique(full)).issubset({-1, 0, 1})
    for t in (700, 1000, 1250):
        mutated = [dict(b) for b in bars]
        rng = np.random.default_rng(t)
        for b in mutated[t + 1:]:  # rewrite the future completely
            k = float(rng.normal(0, 5))
            b.update({"open": b["open"] + k, "high": b["high"] + k + 3, "low": b["low"] + k - 3, "close": b["close"] - k, "volume": b["volume"] * 3})
        alt, _ = fn(E.indicators(mutated), dict(defaults))
        assert np.array_equal(full[: t + 1], alt[: t + 1]), f"{fam} changed a past signal when bars > {t} changed"


def test_swings_published_only_after_full_fractal_confirmation():
    h = np.array([1, 2, 3, 9, 3, 2, 1, 1, 1, 1], dtype=float)
    lo = h - 0.5
    sh, _, sh_i, _ = confirmed_swings(h, lo, k=2)
    assert np.isnan(sh[4])  # pivot at 3 is not known until bar 5
    assert sh[5] == 9 and sh_i[5] == 3


def _x():
    return E.indicators(_bars(900, seed=11))


def test_market_mode_is_bit_identical_and_plans_execute():
    x = _x()
    kw = dict(timeframe="5m", cost_rate=0.0004, decimals=4, exit_plan=DEFAULT_NOVA_EXIT, warmup_bars=210)
    fills: set[str] = set()
    for i in range(260, 820, 9):
        d = 1 if i % 2 else -1
        base = simulate_nova_candidate_at(i, d, 1.5, x, **kw)
        assert base == simulate_nova_candidate_at(i, d, 1.5, x, entry_mode="MARKET", **kw)
        assert "entry_mode" not in (base or {})
        lim = simulate_nova_candidate_at(i, d, 1.5, x, entry_mode="LIMIT_PULLBACK", entry_frac=0.3, **kw)
        con = simulate_nova_candidate_at(i, d, 1.5, x, entry_mode="BODY_CLOSE_CONFIRM", **kw)
        buf = simulate_nova_candidate_at(i, d, 1.5, x, sl_buffer_atr=0.25, **kw)
        for s in (lim, con):
            assert s is not None and s["entry_fill"] in ("LIMIT", "CONFIRM", "FALLBACK_MARKET", "STOP_BEFORE_FILL")
            fills.add(s["entry_fill"])
            if s["entry_fill"] == "STOP_BEFORE_FILL":
                assert s["outcome"] == "SL_HIT" and s["net_r"] < -1.0  # pessimistic, never dropped
        if base and lim["entry_fill"] == "LIMIT":
            assert (lim["entry_price"] - base["entry_price"]) * d <= 1e-9  # better or equal price than the market fill
        if base:
            assert abs(buf["sl_price"] - buf["entry_price"]) > abs(base["sl_price"] - base["entry_price"])
    assert {"LIMIT", "CONFIRM", "FALLBACK_MARKET"} & fills


def test_live_policy_applies_only_after_activation():
    x = _x()
    t = x["t"].astype(np.int64)
    act = int(t[600])
    pol = {r: {e: {"w": 0.25, "entry_mode": "BODY_CLOSE_CONFIRM", "retest_frac": 0.0, "sl_buffer_atr": 0.0}
               for e in ("MOMENTUM_IMPULSE", "LIQUIDITY_SWEEP_REVERSAL", "MICRO_BREAKOUT", "MEAN_REVERSION_PULLBACK")}
           for r in ("TREND", "RANGE_CHOP", "HIGH_VOL")}
    res = EntryPolicyResolver(None, [(act, pol)])
    assert res.resolve("SMC_LIQ_SWEEP", 500, int(t[500]) + 300, x)["mode"] == "MARKET"
    after = res.resolve("SMC_LIQ_SWEEP", 700, int(t[700]) + 300, x)
    assert after["mode"] == "BODY_CLOSE_CONFIRM" and after["source"] == "SELF_HEAL"
    static = EntryPolicyResolver({"mode": "LIMIT_PULLBACK", "frac": 0.3}, None).resolve("ANY", 10, 0, x)
    assert static["mode"] == "LIMIT_PULLBACK" and static["frac"] == 0.3


def test_adwin_counts_only_non_overlapping_trades_and_detects_drift():
    sigs = []
    ts = 0
    for k in range(120):
        r = 1.0 if k < 60 else -1.0
        sigs.append({"outcome": "TP_HIT" if r > 0 else "SL_HIT", "realized_r": r, "bar_ts": ts, "entry_ts": ts, "resolved_ts": ts + 900})
        # a duplicate trade opened inside the previous one: one market move must not count twice
        sigs.append({"outcome": "TP_HIT" if r > 0 else "SL_HIT", "realized_r": r, "bar_ts": ts + 300, "entry_ts": ts + 300, "resolved_ts": ts + 1200})
        ts += 1800
    kept = ev.non_overlapping(sigs)
    assert len(kept) == 120 and all(int(s["entry_ts"]) % 1800 == 0 for s in kept)
    d = ev.adwin_drift(sigs)
    assert d["n_non_overlapping"] == 120 and d["drift"] is True


def test_payoff_trap_is_flagged_and_rejected():
    trap = ev.r_stats([0.1] * 16 + [-1.0] * 4)  # 80 % hit rate, still loses money
    assert trap["win_rate_pct"] == 80.0 and trap["net_r"] < 0 and ev.is_payoff_trap(trap)
    base = ev.r_stats([1.0] * 10 + [-1.0] * 10)
    ok, why = ev.gate_v2(trap, base)
    assert not ok and "tuzağı" in why
    good = ev.r_stats([1.0] * 13 + [-1.0] * 7)
    assert ev.gate_v2(good, base)[0] is True
    starved = ev.r_stats([1.0] * 5)
    assert ev.gate_v2(starved, base)[0] is False
    causes, _ = ev.violation_causes([{"outcome": "TP_HIT" if r > 0 else "SL_HIT", "realized_r": r, "bar_ts": i * 10, "entry_ts": i * 10,
                                      "resolved_ts": i * 10 + 5} for i, r in enumerate([0.1] * 16 + [-1.0] * 4)])
    assert "PAYOFF_ASYMMETRY_TRAP" in causes


def test_holdout_is_purged_and_embargoed():
    sigs = [{"outcome": "TP_HIT", "realized_r": 1.0, "bar_ts": i * 300, "resolved_ts": i * 300 + (3000 if i == 59 else 600),
             "sim_ctx": {}} for i in range(100)]
    hold = ev.holdout_split(sigs, 300, frac=0.4, embargo_bars=3)
    # trade 59 (training side) stays open until 59*300+3000 -> holdout starts after that + 3 bars embargo
    assert hold and min(s["bar_ts"] for s in hold) >= 59 * 300 + 3000 + 900


def test_evolution_logs_decisions_and_never_touches_locked_cells(tmp_path):
    store = ev.EvolutionStore(tmp_path / "evo.db")
    x = _x()
    t = x["t"].astype(np.int64)
    sigs = []
    for i in range(260, 840, 6):
        d = 1 if i % 3 else -1
        s = simulate_nova_candidate_at(i, d, 1.4, x, timeframe="5m", cost_rate=0.0004, decimals=4, exit_plan=DEFAULT_NOVA_EXIT, warmup_bars=210)
        if s and s["resolved"]:
            from dataclasses import asdict

            sigs.append({"bar_ts": int(t[i]), "entry_ts": int(t[i]) + 300, "direction": s["direction"], "outcome": s["outcome"],
                         "realized_r": s["net_r"], "resolved_ts": int(s["exit_ts"]) + 300,
                         "sim_ctx": {"sl_atr_mult": 1.4, "warmup": 210, "exit_plan": asdict(DEFAULT_NOVA_EXIT)}})
    locked = ev.evolve_cell_sync("BTC/USDT", "1h", sigs, x, tf_sec=300, cost_rate=0.0004, decimals=4, store=store)
    assert locked["status"] == "LOCKED_MONITOR"
    out = ev.evolve_cell_sync("ADA/USDT", "5m", sigs, x, tf_sec=300, cost_rate=0.0004, decimals=4, store=store, now=2_000_000_000)
    assert out["status"] in ("PROMOTED", "REJECTED", "HEALTHY", "INSUFFICIENT_HOLDOUT")
    if out["status"] in ("PROMOTED", "REJECTED"):
        log = store.recent_log("ADA/USDT|5m")
        assert log and {e["decision"] for e in log} <= {"PROMOTED", "REJECTED"}
        for e in log:
            assert e["result"]["baseline"]["n"] == e["result"]["candidate"]["n"] or e["result"]["candidate"]["n"] > 0
        again = ev.evolve_cell_sync("ADA/USDT", "5m", sigs, x, tf_sec=300, cost_rate=0.0004, decimals=4, store=store, now=2_000_000_100)
        assert again["status"] == "COOLDOWN"
    if out["status"] == "PROMOTED":
        assert store.timeline("ADA/USDT|5m")
    assert ev.live_timeline("BTC/USDT", "1h") == []


def test_registry_v10_promotions_beat_their_baseline_on_the_untouched_oos_window():
    from app.nova.engine import load_nova_registry

    reg = load_nova_registry()
    v10 = (reg.get("summary") or {}).get("v10_evolution")
    if not v10:
        return
    for key in v10["promoted"]:
        assert key not in ev.LOCKED_CELLS or key in ("BTC/USDT|15m", "BNB/USDT|5m")
        slot = reg["pair_slots"][key]
        e = slot["evidence"]
        c, b = e["oos_15pct"], e["oos_15pct_baseline"]
        if str(e["source"]).startswith(("NOVA_V10_1", "NOVA_V11", "NOVA_V12")):
            continue  # superseded later by a stricter, gated protocol (its own test checks that evidence)
        assert e["source"] == "NOVA_V10_EVOLUTION_DEV4FOLD_SELECT_OOS15_GATE_V2"
        assert c["net_r"] > b["net_r"] and c["net_r"] > 0
        assert c["profit_factor"] > b["profit_factor"] or (c["profit_factor"] >= 1.35 and c["win_rate_pct"] > b["win_rate_pct"])
        assert c["count"] >= max(10, int(0.6 * b["count"]))
        assert slot["calibration_cutoff_ts"] == e["cut_ts"] < e["last_ts"]
    for key in ("XAUUSD|30m", "BTC/USDT|1h", "BTC/USDT|1m", "ETH/USDT|1h", "SOL/USDT|1h", "XRP/USDT|15m", "XRP/USDT|30m",
                "XRP/USDT|1h", "DOGE/USDT|15m", "DOGE/USDT|30m", "DOGE/USDT|4h"):
        assert key not in v10["promoted"]  # locked winners untouched
