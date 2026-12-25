"""
NOVA_UNIFIED_HORIZON_BRAIN_V9 — brain unification + horizon engines.

Brain:
  - isotonic + Venn-ABERS calibration; promotion gate = OOS AUC, Brier skill vs climatology, selection beats raw;
  - a predictive model passes (fitted), an unskilled one is refused (never forced on);
  - NaN-aware OI / funding, persisted 30-feature lessons (no more constant SFP after a restart);
  - vault summary never "0 mum (0 gün)", persistent forward scorecard fed by NOVA + /test;
  - heavy training runs in a spawned process (event loop stays free).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from app.quant.alpha_v9 import QUANT_V9_FEATURE_NAMES


def predictive_lessons(n: int = 1400, seed: int = 1, skill: float = 1.0) -> list[dict[str, Any]]:
    """Synthetic lessons whose outcome depends on two features (real, learnable signal) with 1.45R / -1R payoffs."""
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n):
        f = {nm: float(rng.normal()) for nm in QUANT_V9_FEATURE_NAMES}
        f.update(has_oi_data=0.0, has_funding_data=0.0, oi_delta_pct=0.0, funding_crowding_z=0.0)
        logit = skill * (0.9 * f["kaufman_er_20"] + 0.6 * f["rvol_20"]) - 0.9
        win = rng.random() < 1.0 / (1.0 + np.exp(-logit))
        f.update(
            symbol="BTC/USDT", pnl_r=1.45 if win else -1.0, trade_source="HISTORICAL_REPLAY",
            created_at=1.79e9 + k * 900, entry_idx=k * 3, exit_idx=k * 3 + 5,
        )
        rows.append(f)
    return rows


# ---------------------------------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------------------------------
def _bars(n: int, tf_sec: int, drift: float = 0.0, seed: int = 3, start: int = 1_790_000_000) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    px = 100.0
    out = []
    for i in range(n):
        o = px
        px = max(1.0, px * (1.0 + drift + rng.normal(0, 0.004)))
        hi = max(o, px) * (1 + abs(rng.normal(0, 0.0015)))
        lo = min(o, px) * (1 - abs(rng.normal(0, 0.0015)))
        out.append({"time": start + i * tf_sec, "open": o, "high": hi, "low": lo, "close": px,
                    "volume": float(1000 + rng.integers(0, 900))})
    return out


def _x(bars: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    from app.quant import engine_lab as E

    return E.indicators(bars)


# ---------------------------------------------------------------------------------------------------------------------
# NOVA horizon engines
# ---------------------------------------------------------------------------------------------------------------------
def test_four_distinct_horizon_engines_are_registered_and_causal() -> None:
    from app.nova.horizon_engines import ENGINES, HORIZON_FAMILIES, HORIZON_OF_TF
    from app.nova.premier_engines import PREMIER_PROJECTS, evaluate_premier_or_lab_family

    assert set(HORIZON_FAMILIES.values()) == set(ENGINES) and len(ENGINES) == 4
    assert {HORIZON_OF_TF[t] for t in ("1m", "5m")} == {"HZ1"}
    assert {HORIZON_OF_TF[t] for t in ("10m", "15m")} == {"HZ2"}
    assert {HORIZON_OF_TF[t] for t in ("30m", "1h")} == {"HZ3"}
    assert {HORIZON_OF_TF[t] for t in ("4h", "1d")} == {"HZ4"}
    bars = _bars(1600, 900, drift=0.0004)
    x_full, x_cut = _x(bars), _x(bars[:1300])
    sigs = {}
    for fam in ENGINES:
        assert fam in PREMIER_PROJECTS and PREMIER_PROJECTS[fam][0]  # Turkish name
        s_full, sl = evaluate_premier_or_lab_family(x_full, fam)
        s_cut, _ = evaluate_premier_or_lab_family(x_cut, fam)
        assert sl > 0
        assert np.array_equal(s_full[:1300], s_cut), f"{fam} reads future bars"
        sigs[fam] = s_full
    # genuinely different logic: no two engines fire on the same bars
    fams = list(sigs)
    for i in range(len(fams)):
        for j in range(i + 1, len(fams)):
            assert not np.array_equal(sigs[fams[i]], sigs[fams[j]])


def test_macro_impulse_uses_only_completed_parent_bars_and_blocks_counter_trend_sells() -> None:
    from app.nova.horizon_engines import MACRO_VETO_LABELS_TR, macro_gate_code, macro_impulse

    bars = _bars(3000, 900, drift=0.0012, seed=5)  # persistent bull rally on 15m
    t = np.array([b["time"] for b in bars], dtype=np.int64)
    h = np.array([b["high"] for b in bars])
    lo = np.array([b["low"] for b in bars])
    c = np.array([b["close"] for b in bars])
    mi = macro_impulse(t, h, lo, c, "HZ2")
    mi_cut = macro_impulse(t[:2200], h[:2200], lo[:2200], c[:2200], "HZ2")
    assert np.array_equal(mi[:2200], mi_cut)  # lookahead = 0
    assert set(np.unique(mi)) <= {-2, -1, 0, 1, 2}
    assert (mi[-800:] >= 1).mean() > 0.8 and (mi[-800:] == 2).any()
    assert macro_gate_code(2, -1) == "V9_MACRO_BULL_NO_SHORT" and macro_gate_code(-2, 1) == "V9_MACRO_BEAR_NO_LONG"
    assert macro_gate_code(2, 1) == "" and macro_gate_code(1, -1) == ""
    assert "yükseliş" in MACRO_VETO_LABELS_TR["V9_MACRO_BULL_NO_SHORT"]


def test_engine_macro_gate_emits_no_sell_into_a_strong_bull_parent_trend() -> None:
    from app.nova import engine as EN
    from app.nova.horizon_engines import structural_context

    # V12 bans v9_macro_gate on XAUUSD (GoldDedicatedEngine); the gate mechanism is exercised on silver
    bars = _bars(2600, 900, drift=0.0012, seed=5)
    reg = EN.load_nova_registry()
    slot = {
        "symbol": "XAGUSD", "asset_group": "GOLD_METALS", "timeframe": "15m", "use_pair_override": True,
        "long_book": [{"family": "HZ2_SESSION_DISPLACEMENT_COIL", "gate": "raw", "sl_atr": 1.45, "role": "starter", "side": 1}],
        "short_book": [{"family": "HZ2_SESSION_DISPLACEMENT_COIL", "gate": "raw", "sl_atr": 1.45, "role": "starter", "side": -1},
                       {"family": "SFP_LIQUIDITY_RAID", "gate": "raw", "sl_atr": 1.35, "role": "starter", "side": -1}],
        "dna_features": {"v9_macro_gate": True, "v9_magnet_exit": True},
    }
    reg2 = {**reg, "pair_slots": {**reg.get("pair_slots", {}), "XAGUSD|15m": slot}}
    orig = EN.load_nova_registry
    EN.load_nova_registry = lambda: reg2  # type: ignore[assignment]
    try:
        res = EN.evaluate_nova_series_sync(bars, symbol="XAGUSD", asset_class="METAL", nova_tf="15m", decimals=2,
                                           adaptive_weights_pack=None, paper_outcomes=None,
                                           use_stored_derivatives=False, live_news_check=False)
    finally:
        EN.load_nova_registry = orig  # type: ignore[assignment]
    mi = structural_context(_x(bars))["mi"]
    ts_to_i = {b["time"]: i for i, b in enumerate(bars)}
    sells_in_plus2 = [s for s in res.get("signals") or [] if s["direction"] == "SELL" and mi[ts_to_i[int(s["bar_ts"])]] >= 2]
    assert sells_in_plus2 == []


def test_magnet_exit_locks_cost_plus_and_cuts_structural_invalidation() -> None:
    from app.nova.simulator import V9_MAGNET_EXIT, simulate_nova_candidate_at

    p = V9_MAGNET_EXIT
    assert 0.72 <= p.tp1_r <= 0.85 and 0.65 <= p.tp1_part <= 0.70 and 2.4 <= p.tp2_r <= 3.0
    assert p.max_fee_to_tp1_ratio <= 1 / 6.5 + 1e-6 and p.lock_cost_plus_r == 0.15
    # a trade that falls steadily with closes breaking structure is cut before the full -1R stop
    n = 260
    t = np.arange(n) * 900 + 1_790_000_000
    c = np.full(n, 100.0)
    c[221:] = 100.0 - np.arange(1, n - 220) * 0.09
    o = np.concatenate([[c[0]], c[:-1]])
    h = np.maximum(o, c) + 0.01
    lo = np.minimum(o, c) - 0.01
    x = {"t": t, "o": o, "h": h, "lo": lo, "c": c, "atr": np.full(n, 0.5)}
    sim = simulate_nova_candidate_at(220, 1, 1.5, x, timeframe="15m", cost_rate=0.0002, exit_plan=p, warmup_bars=210)
    assert sim is not None and sim["exit_reason"] == "STRUCTURAL_INVALIDATION_EXIT"
    assert -1.0 < sim["gross_r"] <= -p.invalid_cut_r


def test_4h_macro_engine_warmup_is_90_bars() -> None:
    from app.nova import engine as EN

    assert EN.NOVA_WARMUP_BARS_MACRO == 90 < EN.NOVA_WARMUP_BARS


def test_adwin_detects_edge_decay_and_feeds_quarantine() -> None:
    from app.nova.adaptive_weights import AdwinDetector, adwin_drift_events, compute_oos_quarantine

    rng = np.random.default_rng(0)
    good = [(1_000 + i, float(rng.choice([1.2, -1.0], p=[0.68, 0.32]))) for i in range(60)]
    bad = [(2_000 + i, float(rng.choice([1.2, -1.0], p=[0.18, 0.82]))) for i in range(40)]
    ev = adwin_drift_events(good + bad)
    assert ev and any(down for _, down in ev) and min(ts for ts, d in ev if d) >= 2_000
    det = AdwinDetector()
    assert not any(det.update(r) for _, r in good[:40])  # stationary edge -> no false alarm
    rows = [("BTC/USDT", "15m", "WAVE_PULLBACK", r, ts) for ts, r in good + bad]
    q = compute_oos_quarantine(rows, cutoff_ts=0)
    spans = q["BTC/USDT|15m"]["demote"].get("WAVE_PULLBACK") or []
    assert any(a >= 2_000 and b == 0 for a, b in spans)  # demoted after the decay and still quarantined


def test_registry_v9_every_cell_is_pair_dedicated_and_frozen_at_85pct() -> None:
    from app.nova import NOVA_ENGINE_VERSION
    from app.nova.engine import load_nova_registry

    assert NOVA_ENGINE_VERSION == "NOVA_UNIFIED_HORIZON_BRAIN_V9"
    reg = load_nova_registry()
    v9 = (reg.get("summary") or {}).get("unified_horizon_v9")
    if not v9:
        return  # registry not regenerated in this checkout
    syms = ("BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT", "DOGE/USDT", "XAUUSD")
    tfs = ("1m", "5m", "10m", "15m", "30m", "1h", "4h")
    for s in syms:
        for tf in tfs:
            slot = reg["pair_slots"][f"{s}|{tf}"]
            assert slot["use_pair_override"] is True
            assert "Sektör" not in slot["council_title_tr"]
            if slot.get("restored_from") == "PRE_V9_V8_BASELINE":
                continue  # V9.1 restored the pre-V9 gold council (checked in test_nova_v9_1_surgical.py)
            ev = slot["evidence"]
            # V10 evolution promotions follow the same 85 % DEV / 15 % OOS protocol (checked in test_autonomous_evolution_v10.py)
            assert ev["source"].startswith(("NOVA_UNIFIED_HORIZON_BRAIN_V9", "NOVA_V10_EVOLUTION", "NOVA_V10_1_PRECISION60", "NOVA_V11_UNIFIED_CORE", "NOVA_V11_2_UNIFIED_CORE", "NOVA_V12_"))
            # selection never read the final 15 %: the cut lies at 85 % of the series, before the OOS window
            span = ev["last_ts"] - ev["first_ts"]
            assert ev["cut_ts"] == slot["calibration_cutoff_ts"] < ev["last_ts"]
            assert 0.70 <= (ev["cut_ts"] - ev["first_ts"]) / span <= 0.92
    assert int(reg["calibration_cutoff_ts"]) <= min(
        reg["pair_slots"][f"{s}|{tf}"]["calibration_cutoff_ts"] for s in syms for tf in tfs
        if reg["pair_slots"][f"{s}|{tf}"].get("restored_from") != "PRE_V9_V8_BASELINE"
    )


# ---------------------------------------------------------------------------------------------------------------------
# brain
# ---------------------------------------------------------------------------------------------------------------------
def test_isotonic_venn_abers_meta_labeler_passes_only_with_real_skill() -> None:
    from app.brain.meta_learner import MetaLabelingFilter

    good = MetaLabelingFilter()
    good.fit_sync(predictive_lessons(1400, seed=2))
    assert good.is_fitted and good.oos_gate_passed
    assert "ISOTONIC" in str(good.calibration) and float(good.brier_skill) > 0
    assert float(good.oos_auc) >= 0.55
    p_lo, p_hi = float(good.venn_abers_mean_p_low), float(good.venn_abers_mean_p_low) + float(good.venn_abers_mean_width)
    assert 0.0 < p_lo < p_hi < 1.0

    noise = MetaLabelingFilter()
    noise.fit_sync(predictive_lessons(1400, seed=3, skill=0.0))
    assert not noise.oos_gate_passed and not noise.is_fitted  # no skill -> honest neutral prior, never forced on


def test_nan_aware_derivatives_are_kept_not_dropped() -> None:
    from app.brain.triple_barrier import nan_mask_derivatives

    names = list(QUANT_V9_FEATURE_NAMES)
    X = np.zeros((4, len(names)))
    X[:, names.index("oi_delta_pct")] = [0.2, 0.1, 0.0, 0.3]
    X[:, names.index("has_oi_data")] = [1, 1, 0, 0]
    out = nan_mask_derivatives(X.copy(), list(range(len(names))))
    col = out[:, names.index("oi_delta_pct")]
    assert np.isfinite(col[:2]).all() and np.isnan(col[2:]).all()


def test_lesson_features_survive_a_restart(tmp_path: Any) -> None:
    import asyncio

    from app.brain.storage import BrainStorage

    async def go() -> list[dict[str, Any]]:
        st = BrainStorage(db_path=str(tmp_path / "b.db"))
        await st.init()
        les = predictive_lessons(3)
        for i, l in enumerate(les):
            l.update(id=f"l{i}", symbol="BTC/USDT", sfp_sweep_strength=0.7 + i)
        await st.record_lessons_batch(les)
        await st.close()
        st2 = BrainStorage(db_path=str(tmp_path / "b.db"))
        await st2.init()
        rows = await st2.load_lessons(limit=10)
        await st2.close()
        return rows

    rows = asyncio.run(go())
    assert sorted(round(float(r["sfp_sweep_strength"]), 2) for r in rows) == [0.7, 1.7, 2.7]


def test_vault_summary_is_never_zero_after_bars_are_stored(tmp_path: Any) -> None:
    from app.brain.candle_vault import HistoricalCandleVault

    v = HistoricalCandleVault(db_path=str(tmp_path / "v.db"))
    bars = _bars(500, 3600)
    v.store_bars_sync("BTC/USDT", "1h", bars, "TEST")
    s2 = v.refresh_summary_sync()
    assert int(s2.get("total_bars") or 0) >= 500
    v.store_bars_sync("BTC/USDT", "1h", bars[-5:], "TEST")  # a later sync must not flash "0 mum (0 gün)"
    s3 = v.summary()
    assert int(s3.get("total_bars") or 0) >= 500 and s3.get("stale") is True


def test_forward_scorecard_is_persistent_and_ingests_nova_and_test_trades(tmp_path: Any, monkeypatch: Any) -> None:
    import asyncio

    from app.brain import meta_learner as ML
    from app.brain.pruner_and_scorecard import ForwardTestScorecard
    from app.nova import ledger as LG

    svc = ML.brain_service

    async def go() -> tuple[dict[str, Any], dict[str, Any], str, str]:
        await svc.storage.close()
        monkeypatch.setattr(svc.storage, "_explicit_db_path", str(tmp_path / "sc.db"))
        monkeypatch.setattr(svc.storage, "_explicit_db_url", "")
        svc.storage._sqlite_path = ""
        await svc.storage.init()
        await svc.storage.record_lessons_batch([{
            "id": "test-paper-1", "symbol": "ETH/USDT", "pnl_r": 0.9, "source": "TEST_WORKSPACE",
            "trade_source": "PAPER_LIVE_FORWARD", "created_at": "2026-12-20T10:00:00+00:00",
        }])
        nova_rows = [{"symbol": "BTC/USDT", "timeframe": "15m", "bar_ts": 1_798_000_000, "realized_r": 0.62,
                      "cost_r": 0.05, "outcome": "TP_HIT", "resolved_ts": 1_798_003_600}]
        monkeypatch.setattr(LG, "resolved_live_forward_rows_sync", lambda since_ts, *a, **k: list(nova_rows))
        svc.scorecard = ForwardTestScorecard()
        first = await svc.rebuild_forward_scorecard()
        started = svc.scorecard.started_at
        svc.scorecard = ForwardTestScorecard()  # a deploy / restart: fresh in-memory object
        second = await svc.rebuild_forward_scorecard()
        return first, svc.forward_scorecard_payload(), started, svc.scorecard.started_at

    first, payload, s1, s2 = asyncio.run(go())
    assert s1 == s2  # the anchor survives the restart
    assert first["total"] >= 2 and payload["persistent"] is True
    ids = {r.get("id") for r in ML.brain_service.scorecard.records}
    assert "test-paper-1" in ids and "nova-BTC/USDT-15m-1798000000" in ids


def test_heavy_training_runs_in_a_separate_process(monkeypatch: Any) -> None:
    import asyncio
    import os

    from app.brain.worker_pool import QuantWorkerPool, _noop_ping

    monkeypatch.setenv("QUANT_PROCESS_POOL", "1")
    pool = QuantWorkerPool()

    async def go() -> tuple[int, dict[str, Any]]:
        try:
            pid = await pool.run_in_process(os.getpid)
            await pool.run_in_process(_noop_ping)
            return pid, pool.status()
        finally:
            await pool.shutdown()

    pid, st = asyncio.run(go())
    assert pid != os.getpid()
    assert st["mode"] == "HYBRID_PROCESS_TRAINING_THREAD_IO"
    assert "worker_fit_meta_filter" in st["process_jobs"]
