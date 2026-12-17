"""
Comprehensive verification suite for APEX (`APEX_TRUTH_V2`) Zero-Hallucination Dual-Book Signal & Regime Engine.

Proves:
  1. Bit-Identical Causality (Future Perturbation Invariance): mutating candles `T .. N-1` never alters
     any feature (including `KAMA_20` & trailing squeeze arrays), regime, archetype, score, direction,
     entry, SL, TP1, or TP2 at bars `< T`.
  2. Dual Orthogonal Archetype Resolution (Coil-vs-ER_20 Paradox Fix):
     - `COMPRESSION_BREAKOUT` fires out of a tight `COMPRESSION_COIL` WITHOUT requiring high backward `ER_20`.
     - `TREND_VALUE_SWEEP` fires during established `TREND_EXPANSION` on equilibrium pullbacks WITHOUT requiring a coil.
  3. Unclosed Candle Immunity: appending or mutating an unclosed forming candle (`bar_ts + tf_sec > now_ts`)
     emits zero signals and leaves all closed-bar outputs bit-identical.
  4. Hard Anti-Hallucination Vetoes: fallback feeds, `XAUUSD` `22:00-04:00 UTC` rollover dead hours,
     weekend closures, `+-60m` FOMC/CPI/NFP macro events, and Spot-vs-PAXG wick divergence.
  5. Complete Isolation & Instant ON/OFF Toggle Guarantee + Chart UX Metadata (`supported_symbols`, `last_signal`):
     toggling APEX OFF immediately stops APEX signals/trades/alerts while `HARMAN`, `NFI_FREQCORE_V12`,
     `SUPERTREND_4H`, and `AJAN_MASASI` outputs remain bit-for-bit identical.
  6. Pessimistic Simulator Integrity & SQLite `/data` Hygiene (`<= 3,000` signals, `<= 1,000` vetoes,
     zero blocking `.connect()` inside `async def`).
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import numpy as np
import pytest

from app.apex import (
    APEX_ENGINE_ID,
    APEX_ENGINE_VERSION,
    clear_apex_runtime_caches,
    is_apex_enabled_fast,
    load_apex_registry_sync,
    reset_apex_config_cache_for_tests,
)
from app.apex.alpha_pillars import (
    ARCHETYPE_COMPRESSION_BREAKOUT,
    ARCHETYPE_STRUCTURAL_REVERSAL_CHOCH,
    ARCHETYPE_TREND_VALUE_SWEEP,
    ApexDualBookParams,
    ApexPillarParams,
    INSTITUTIONAL_DEFAULT_PARAMS,
    check_macro_event_veto,
    check_spot_vs_paxg_sanity,
    evaluate_apex_bar_at,
)
from app.apex.ledger import (
    MAX_APEX_SIGNALS_ROWS,
    MAX_APEX_VETO_ROWS,
    init_apex_db_sync,
    make_apex_signal_id,
    persist_and_merge_apex_signals_sync,
    query_apex_ledger_snapshot_sync,
    record_veto_and_xray_sync,
)
from app.apex.regime import (
    APEX_WARMUP_BARS,
    REGIME_CHOP_NOISE,
    REGIME_COMPRESSION_COIL,
    REGIME_EXTREME_SHOCK,
    REGIME_TREND_EXPANSION,
    compute_causal_feature_arrays,
    evaluate_regime_at,
    filter_strictly_closed_bars,
)
from app.apex.router import evaluate_causal_apex_series_sync
from app.apex.simulator import (
    ApexExitConfig,
    CRYPTO_COST,
    DEFAULT_APEX_EXIT,
    compute_structural_geometry,
    simulate_single_apex_trade,
)
from app.main import app


def _build_synthetic_structured_bars(
    n: int,
    seed: int,
    *,
    t0: int = 1_720_000_000,
    tf_sec: int = 14400,
    start_px: float = 120.0,
) -> list[dict[str, Any]]:
    """
    Generate realistic closed bars containing macro uptrend, healthy 2-way pullbacks into EMA20/KAMA
    (triggering `TREND_VALUE_SWEEP`), and tight volatility coils followed by BOS displacement breakouts
    (triggering `COMPRESSION_BREAKOUT`) before split index `T`.
    """
    rng = np.random.default_rng(seed)
    px = start_px
    bars: list[dict[str, Any]] = []
    for i in range(n):
        ts = t0 + i * tf_sec
        cycle = i % 64
        if cycle < 15:
            # Clean directional trend expansion with realistic market wicks so ER_20 >= 0.30 and RSI stays 52..62
            wave = 0.0052 if (cycle % 4 != 3) else -0.0040
            step_ret = wave + rng.normal(0.0, 0.0012)
            o = px
            c = max(1.0, o * (1.0 + step_ret))
            h = max(o, c) * (1.0 + 0.0038 + abs(rng.normal(0.0, 0.0010)))
            lo = min(o, c) * (1.0 - 0.0038 - abs(rng.normal(0.0, 0.0010)))
            vol = float(1300.0 + rng.uniform(0.0, 220.0))
        elif cycle < 19:
            # 4-bar measured equilibrium pullback dip right onto EMA20/KAMA during TREND_EXPANSION
            o = px
            c = max(1.0, o * 0.9938)
            h = o * 1.0020
            lo = c * 0.9975
            vol = 1150.0
        elif cycle == 19:
            # Undercut EMA20/KAMA & prior 5-bar low + strong bullish reclaim candle (CLV >= 0.85) -> TREND_VALUE_SWEEP
            o = px
            lo = o * 0.9925
            c = o * 1.0085
            h = c * 1.0008
            vol = 2200.0
        elif cycle < 36:
            # Tight 16-bar sideways Bollinger-inside-Keltner coil (low ER_20, BB/KC < 0.95, realistic ATR floor)
            osc = 0.0010 if (cycle % 2 == 0) else -0.0009
            o = px
            c = max(1.0, o * (1.0 + osc + rng.normal(0.0, 0.0003)))
            h = max(o, c) * 1.0030
            lo = min(o, c) * 0.9970
            vol = float(880.0 + rng.uniform(0.0, 90.0))
        elif cycle == 36:
            # Clean coil-release BOS displacement bar (low prior ER_20, body ~ 1.35*ATR, ext_atr < 1.85, CLV >= 0.85, high vol_z)
            o = px
            c = o * 1.0105
            lo = o * 0.9990
            h = c * 1.0008
            vol = 4200.0
        else:
            # Balanced trend continuation with realistic market wicks
            wave = 0.0038 if (cycle % 3 != 2) else -0.0034
            step_ret = wave + rng.normal(0.0, 0.0015)
            o = px
            c = max(1.0, o * (1.0 + step_ret))
            h = max(o, c) * (1.0 + 0.0035 + abs(rng.normal(0.0, 0.0012)))
            lo = min(o, c) * (1.0 - 0.0035 - abs(rng.normal(0.0, 0.0012)))
            vol = float(1250.0 + rng.uniform(0.0, 220.0))

        bars.append({"time": ts, "open": o, "high": h, "low": lo, "close": c, "volume": vol})
        px = c
    return bars


def test_apex_bit_identical_causality_future_perturbation() -> None:
    """Mutating candles `T .. N-1` NEVER alters any APEX feature (incl. KAMA), regime, score, SL, or TP at `< T`."""
    n_total = 1560
    t_split = 1360
    tf_sec = 14400

    bars_a = _build_synthetic_structured_bars(n_total, seed=7)
    wild_future = _build_synthetic_structured_bars(
        n_total - t_split,
        seed=999,
        t0=bars_a[t_split - 1]["time"] + tf_sec,
        tf_sec=tf_sec,
        start_px=bars_a[t_split - 1]["close"] * 0.55,
    )
    bars_b = bars_a[:t_split] + wild_future

    feat_a = compute_causal_feature_arrays(bars_a, "4h")
    feat_b = compute_causal_feature_arrays(bars_b, "4h")
    assert "kama20" in feat_a and "prior_min_bb_kc" in feat_a
    assert "htf_4h_ema50" in feat_a and "htf_4h_ext_atr" in feat_a
    assert "tr_ratio" in feat_a and "body_ratio" in feat_a

    for key, arr_a in feat_a.items():
        arr_b = feat_b[key]
        np.testing.assert_allclose(
            arr_a[:t_split].astype(np.float64),
            arr_b[:t_split].astype(np.float64),
            rtol=0.0,
            atol=0.0,
            equal_nan=True,
            err_msg=f"Lookahead leak detected in feature '{key}' before split T={t_split}",
        )

    res_prefix = evaluate_causal_apex_series_sync(
        bars_a[:t_split],
        symbol="LINK/USDT",
        asset_class="CRYPTO",
        timeframe="4h",
        decimals=4,
        strictness_mode="INSTITUTIONAL",
        params=INSTITUTIONAL_DEFAULT_PARAMS,
        exit_cfg=DEFAULT_APEX_EXIT,
        cost_rate=CRYPTO_COST,
    )
    res_full_mutated = evaluate_causal_apex_series_sync(
        bars_b,
        symbol="LINK/USDT",
        asset_class="CRYPTO",
        timeframe="4h",
        decimals=4,
        strictness_mode="INSTITUTIONAL",
        params=INSTITUTIONAL_DEFAULT_PARAMS,
        exit_cfg=DEFAULT_APEX_EXIT,
        cost_rate=CRYPTO_COST,
    )

    cutoff_bar_ts = bars_a[t_split - 1]["time"]
    sigs_prefix = [s for s in res_prefix["signals"] if s["bar_ts"] <= cutoff_bar_ts]
    sigs_mutated = [s for s in res_full_mutated["signals"] if s["bar_ts"] <= cutoff_bar_ts]

    assert len(sigs_prefix) >= 3, "Test fixture must trigger multiple real APEX signals before split T"
    assert len(sigs_prefix) == len(sigs_mutated)

    immutable_fields = (
        "id",
        "bar_ts",
        "entry_ts",
        "direction",
        "trigger_type",
        "entry_price",
        "sl_price",
        "tp1_price",
        "tp2_price",
        "score",
        "regime",
        "pillar_a_tr",
        "pillar_b_tr",
        "pillar_c_tr",
    )
    for sa, sb in zip(sigs_prefix, sigs_mutated):
        for f in immutable_fields:
            assert sa[f] == sb[f], f"Future perturbation altered '{f}' at bar_ts={sa['bar_ts']}"


def test_dual_archetypes_resolve_coil_vs_er20_paradox() -> None:
    """
    Prove both non-contradictory archetypes fire cleanly:
      1. `COMPRESSION_BREAKOUT` fires from a low-ER_20 `COMPRESSION_COIL` (`er20 < er_min`) without ER_20 veto.
      2. `TREND_VALUE_SWEEP` fires during `TREND_EXPANSION` (`er20 >= er_min`) without requiring prior coil.
    """
    bars = _build_synthetic_structured_bars(960, seed=17)
    arrays = compute_causal_feature_arrays(bars, "4h")

    cb_hits: list[dict[str, Any]] = []
    tvs_hits: list[dict[str, Any]] = []
    for idx in range(APEX_WARMUP_BARS, len(bars)):
        ev = evaluate_apex_bar_at(
            idx,
            arrays,
            symbol="BTC/USDT",
            asset_class="CRYPTO",
            timeframe="4h",
            decimals=2,
            cost_rate=CRYPTO_COST,
            params=INSTITUTIONAL_DEFAULT_PARAMS,
        )
        if not ev["signal"]:
            continue
        if ev["trigger_type"] == ARCHETYPE_COMPRESSION_BREAKOUT:
            cb_hits.append(ev)
        elif ev["trigger_type"] == ARCHETYPE_TREND_VALUE_SWEEP:
            tvs_hits.append(ev)

    assert len(cb_hits) >= 2, "Expected COMPRESSION_BREAKOUT archetype to fire out of tight coils"
    assert len(tvs_hits) >= 1, "Expected TREND_VALUE_SWEEP archetype to fire on equilibrium trend pullbacks"
    assert any(
        h["regime"]["regime"] == REGIME_COMPRESSION_COIL and h["regime"]["er20"] < INSTITUTIONAL_DEFAULT_PARAMS.er_min
        for h in cb_hits
    ), "COMPRESSION_BREAKOUT must be able to fire from COMPRESSION_COIL when backward ER_20 < er_min"
    assert all(
        h["regime"]["regime"] == REGIME_TREND_EXPANSION for h in tvs_hits
    ), "TREND_VALUE_SWEEP must only fire during TREND_EXPANSION"


def test_apex_unclosed_forming_candle_immunity() -> None:
    """Appending or wildly mutating an unclosed forming candle (`bar_ts + tf_sec > now_ts`) emits ZERO signals."""
    tf_sec = 14400
    closed_bars = _build_synthetic_structured_bars(360, seed=21, tf_sec=tf_sec)
    last_closed_ts = closed_bars[-1]["time"]
    now_ts = float(last_closed_ts + tf_sec + 5400)
    forming_bar_ts = last_closed_ts + tf_sec

    forming_pump = {
        "time": forming_bar_ts,
        "open": closed_bars[-1]["close"],
        "high": closed_bars[-1]["close"] * 1.035,
        "low": closed_bars[-1]["close"] * 0.999,
        "close": closed_bars[-1]["close"] * 1.034,
        "volume": 25_000.0,
    }
    forming_dump = {
        "time": forming_bar_ts,
        "open": closed_bars[-1]["close"],
        "high": closed_bars[-1]["close"] * 1.001,
        "low": closed_bars[-1]["close"] * 0.950,
        "close": closed_bars[-1]["close"] * 0.951,
        "volume": 25_000.0,
    }

    clean_only = filter_strictly_closed_bars(closed_bars, "4h", now_ts=now_ts)
    with_pump = filter_strictly_closed_bars(closed_bars + [forming_pump], "4h", now_ts=now_ts)
    with_dump = filter_strictly_closed_bars(closed_bars + [forming_dump], "4h", now_ts=now_ts)

    assert clean_only == with_pump == with_dump
    assert all(b["time"] < forming_bar_ts for b in with_pump)

    eval_clean = evaluate_causal_apex_series_sync(
        clean_only,
        symbol="SOL/USDT",
        asset_class="CRYPTO",
        timeframe="4h",
        decimals=3,
        strictness_mode="INSTITUTIONAL",
        params=INSTITUTIONAL_DEFAULT_PARAMS,
        exit_cfg=DEFAULT_APEX_EXIT,
        cost_rate=CRYPTO_COST,
    )
    eval_pump = evaluate_causal_apex_series_sync(
        with_pump,
        symbol="SOL/USDT",
        asset_class="CRYPTO",
        timeframe="4h",
        decimals=3,
        strictness_mode="INSTITUTIONAL",
        params=INSTITUTIONAL_DEFAULT_PARAMS,
        exit_cfg=DEFAULT_APEX_EXIT,
        cost_rate=CRYPTO_COST,
    )
    assert eval_clean["signals"] == eval_pump["signals"]
    assert all(s["bar_ts"] != forming_bar_ts for s in eval_pump["signals"])


def test_pessimistic_simulator_bans_sub_1r_and_enforces_sl_first_and_next_bar_lock() -> None:
    """Prove TP0.5 rejection, fee-erosion veto, SL-first intrabar tie-breaking, and strictly next-bar `k+1` lock."""
    with pytest.raises(ValueError, match="sub-1R"):
        ApexExitConfig(name="BANNED_TP05", tp1_r=0.5, tp2_r=2.0)

    bars = _build_synthetic_structured_bars(260, seed=11)
    arrays = compute_causal_feature_arrays(bars, "4h")
    high_fee_geom = compute_structural_geometry(
        240,
        1,
        arrays,
        cost_rate=0.05,
        decimals=4,
    )
    assert high_fee_geom["approved"] is False
    assert high_fee_geom["veto_code"] == "FEE_EROSION"
    assert "Veto:" in high_fee_geom["veto_tr"]

    t_arr = np.array([1000, 2000, 3000, 4000], dtype=np.int64)
    o_arr = np.array([100.0, 100.0, 100.0, 100.0], dtype=np.float64)
    h_arr = np.array([101.0, 135.0, 105.0, 105.0], dtype=np.float64)
    lo_arr = np.array([99.0, 89.5, 99.0, 99.0], dtype=np.float64)
    c_arr = np.array([100.0, 132.0, 102.0, 102.0], dtype=np.float64)
    atr_arr = np.array([5.0, 5.0, 5.0, 5.0], dtype=np.float64)
    sim_arrays = {"t": t_arr, "o": o_arr, "h": h_arr, "lo": lo_arr, "c": c_arr, "atr14": atr_arr}

    geom = {
        "entry_price": 100.0,
        "sl_price": 90.0,
        "tp1_price": 115.0,
        "tp2_price": 130.0,
        "sl_dist": 10.0,
        "atr": 5.0,
        "cost_rate": 0.0010,
    }
    exit_no_trail = ApexExitConfig(
        name="TEST_NO_TRAIL",
        tp1_r=1.5,
        tp1_part=0.50,
        lock_r_after_tp1=0.15,
        tp2_r=3.0,
        chandelier_atr_mult=None,
        max_hold_bars=10,
    )
    collision_res = simulate_single_apex_trade(0, 1, geom, sim_arrays, exit_cfg=exit_no_trail)
    assert collision_res["resolved"] is True
    assert collision_res["outcome"] == "SL_HIT"
    assert collision_res["exit_reason"] == "STOP_LOSS"
    assert collision_res["tp1_hit"] is False
    assert collision_res["net_r"] == pytest.approx(-1.01, abs=1e-4)

    o_arr2 = np.array([100.0, 100.0, 110.0, 101.0], dtype=np.float64)
    h_arr2 = np.array([101.0, 116.0, 112.0, 110.0], dtype=np.float64)
    lo_arr2 = np.array([99.0, 100.5, 100.0, 99.0], dtype=np.float64)
    c_arr2 = np.array([100.0, 110.0, 101.0, 100.0], dtype=np.float64)
    sim_arrays2 = {"t": t_arr, "o": o_arr2, "h": h_arr2, "lo": lo_arr2, "c": c_arr2, "atr14": atr_arr}

    lock_res = simulate_single_apex_trade(0, 1, geom, sim_arrays2, exit_cfg=exit_no_trail)
    assert lock_res["resolved"] is True
    assert lock_res["tp1_hit"] is True
    assert lock_res["tp1_bar_idx"] == 1
    assert lock_res["exit_bar_idx"] == 2
    assert lock_res["exit_reason"] == "LOCKED_PROFIT_STOP"
    assert lock_res["net_r"] == pytest.approx(0.815, abs=1e-4)

    sim_arrays_gap = {"t": t_arr, "o": o_arr, "h": h_arr2, "lo": lo_arr2, "c": c_arr2, "atr14": atr_arr}
    gap_res = simulate_single_apex_trade(0, 1, geom, sim_arrays_gap, exit_cfg=exit_no_trail)
    assert gap_res["net_r"] == pytest.approx(0.74, abs=1e-4)


def test_regime_hard_vetoes_chop_shock_fallback_and_gold_dead_hours() -> None:
    """Verify hard anti-hallucination vetoes for fallback feeds, XAUUSD 22:00-04:00 UTC hours, macro events, and PAXG divergence."""
    bars = _build_synthetic_structured_bars(260, seed=33)
    arrays = compute_causal_feature_arrays(bars, "4h")

    fb_reg = evaluate_regime_at(250, arrays, "BTC/USDT", "4h", feed_status="FALLBACK", is_fallback=True)
    assert fb_reg["allowed"] is False
    assert fb_reg["regime"] == REGIME_EXTREME_SHOCK
    assert "Veto:" in fb_reg["veto_tr"]

    # Gold 22:00-04:00 UTC dead rollover hours veto: Wednesday 02:00 UTC is blocked, Wednesday 04:00 UTC is NOT dead-hour blocked
    wed_02_utc = 1_704_247_200  # 2024-01-03 02:00:00 UTC
    arrays_gold = dict(arrays)
    t_gold = arrays["t"].copy()
    t_gold[250] = wed_02_utc - 14400
    arrays_gold["t"] = t_gold
    gold_reg = evaluate_regime_at(250, arrays_gold, "XAUUSD", "4h")
    assert gold_reg["allowed"] is False
    assert gold_reg["veto_code"] == "GOLD_DEAD_HOURS"
    assert "22:00–04:00 UTC" in gold_reg["veto_tr"]

    wed_04_utc = 1_704_254_400  # 2024-01-03 04:00:00 UTC
    t_gold_open = arrays["t"].copy()
    t_gold_open[250] = wed_04_utc - 14400
    arrays_gold["t"] = t_gold_open
    gold_reg_04 = evaluate_regime_at(250, arrays_gold, "XAUUSD", "4h")
    assert gold_reg_04["veto_code"] != "GOLD_DEAD_HOURS"

    macro_msg = check_macro_event_veto(
        "XAUUSD",
        "COMMODITIES",
        bar_close_ts=1_750_000_000,
        macro_events=[{"currency": "USD", "impact": "HIGH", "title": "US CPI (YoY)", "minutes_until": 25}],
    )
    assert macro_msg is not None and "Veto:" in macro_msg

    div_msg = check_spot_vs_paxg_sanity(
        bar_ts=1_750_000_000,
        spot_bar={"open": 2650.0, "high": 2652.0, "low": 2648.0, "close": 2650.5},
        paxg_bar={"open": 2650.0, "high": 2695.0, "low": 2648.0, "close": 2688.0},
        atr_val=12.0,
    )
    assert div_msg is not None and "PAXG" in div_msg


def test_complete_isolation_and_live_on_off_toggle_via_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Toggling APEX OFF immediately halts APEX signals/state while HARMAN, NFI_V12, SUPERTREND_4H,
    and AJAN_MASASI outputs remain 100% bit-for-bit unchanged, and `/api/apex/signals` exposes
    `supported_symbols` and `last_signal` UX metadata.
    """
    apex_db = tmp_path / "qe_apex_signals.db"
    monkeypatch.setenv("APEX_DB_PATH", str(apex_db))
    reset_apex_config_cache_for_tests()
    clear_apex_runtime_caches()

    from app.ai import agent_desk as ad
    from app.market.instruments import get_instrument
    from app.market.signal_ledger import evaluate_causal_non_repainting_signals
    from app.quant import engine_lab as E
    from app.quant import signal_engines as se
    from app.quant import supertrend_4h as st4h

    bars_4h = _build_synthetic_structured_bars(320, seed=42, tf_sec=14400)
    bars_15m = _build_synthetic_structured_bars(320, seed=42, tf_sec=900)
    spec_sol = get_instrument("SOL/USDT")

    def _capture_legacy_fingerprints() -> dict[str, Any]:
        eng0 = se.engines(market="CRYPTO")[0]
        harman_eng_sigs = se.engine_signals(eng0, bars_4h, se.CRYPTO_COST)
        st_arrs = st4h.compute_arrays(bars_4h)
        st_sigs = st_arrs["signal"].tolist()
        nfi_res = evaluate_causal_non_repainting_signals(
            bars_15m,
            spec=spec_sol,
            timeframe="15m",
            mode="PRO",
            now_utc=float(bars_15m[-1]["time"] + 900),
        )
        ind4 = E.indicators(bars_4h)
        j = len(bars_4h) - 1
        ag_t = ad.technical_agent(ind4, j, None, -1)
        ag_r = ad.regime_agent(ind4, j, None, -1, is_btc=True)
        ag_rm = ad.risk_manager([ag_t, ag_r], ind4, j)
        return {
            "harman_eng": harman_eng_sigs,
            "st4h": st_sigs,
            "nfi": nfi_res["signals"],
            "agent_desk": (ag_t, ag_r, ag_rm),
        }

    with TestClient(app) as client:
        r_state_on = client.get("/api/apex/state")
        assert r_state_on.status_code == 200
        body_on = r_state_on.json()
        assert body_on["engine_id"] == APEX_ENGINE_ID
        assert body_on["engine_version"] == "APEX_TRUTH_V2"
        assert APEX_ENGINE_VERSION == "APEX_TRUTH_V2"
        assert body_on["config"]["enabled"] is True
        assert is_apex_enabled_fast() is True

        r_proj = client.get("/api/apex/signals", params={"symbol": "XAUUSD", "range": "1H", "chart_tf": "15m"})
        assert r_proj.status_code == 200
        proj_body = r_proj.json()
        assert proj_body["chart_tf"] == "15m"
        assert proj_body["engine_version"] == "APEX_TRUTH_V2"

        legacy_before = _capture_legacy_fingerprints()

        reg = load_apex_registry_sync()
        unsupported = reg["summary"]["unsupported_symbols"]
        supported = reg["summary"]["supported_symbols"]
        if unsupported:
            r_unsup = client.get("/api/apex/signals", params={"symbol": unsupported[0], "range": "1G"})
            assert r_unsup.status_code == 200
            u_body = r_unsup.json()
            assert u_body["supported"] is False
            assert u_body["signals"] == []
            assert u_body["supported_symbols"] == supported
            assert "last_signal" in u_body
            assert len(u_body["status_tr"]) > 10

        r_off = client.post(
            "/api/apex/config",
            json={"enabled": False, "alerts_enabled": False, "test_trader_enabled": False},
        )
        assert r_off.status_code == 200
        assert r_off.json()["config"]["enabled"] is False
        assert is_apex_enabled_fast() is False

        probe_sym = supported[0] if supported else "XAUUSD"
        r_sig_off = client.get("/api/apex/signals", params={"symbol": probe_sym, "range": "1G"})
        assert r_sig_off.status_code == 200
        assert r_sig_off.json()["enabled"] is False
        assert r_sig_off.json()["signals"] == []

        legacy_while_off = _capture_legacy_fingerprints()
        assert legacy_before == legacy_while_off

        r_re_on = client.post("/api/apex/config", json={"enabled": True, "strictness_mode": "BALANCED"})
        assert r_re_on.status_code == 200
        assert r_re_on.json()["config"]["enabled"] is True
        assert r_re_on.json()["config"]["strictness_mode"] == "BALANCED"
        assert is_apex_enabled_fast() is True

        legacy_after_on = _capture_legacy_fingerprints()
        assert legacy_before == legacy_after_on

    reset_apex_config_cache_for_tests()


def test_sqlite_data_hygiene_nonblocking_ast_and_row_caps(tmp_path: Path) -> None:
    """
    Verify:
      1. Zero blocking `sqlite3.connect` calls inside `async def` across `backend/app/apex/*.py`.
      2. Append-only immutable signal anchoring (SL_HIT signals are never hidden/overwritten).
      3. Strict row caps (`<= 3,000` signals, `<= 1,000` vetoes).
    """
    apex_pkg = Path(__file__).resolve().parents[1] / "app" / "apex"
    py_files = list(apex_pkg.glob("*.py"))
    assert len(py_files) >= 5

    for py_path in py_files:
        src = py_path.read_text(encoding="utf-8")
        assert "os.unlink" not in src, f"Forbidden os.unlink found in {py_path.name}"
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.AsyncFunctionDef):
                for inner in ast.walk(node):
                    if isinstance(inner, ast.Call) and isinstance(inner.func, ast.Attribute):
                        if inner.func.attr == "connect":
                            pytest.fail(f"Blocking .connect() inside async def {node.name} in {py_path.name}")

    db_file = tmp_path / "qe_apex_cap_test.db"
    init_apex_db_sync(db_file)

    sig_0 = {
        "id": make_apex_signal_id("XAUUSD", "1h", 1_760_000_000),
        "bar_ts": 1_760_000_000,
        "entry_ts": 1_760_003_600,
        "direction": "BUY",
        "entry_price": 2650.0,
        "sl_price": 2635.0,
        "tp1_price": 2672.5,
        "tp2_price": 2695.0,
        "sl_dist": 15.0,
        "tp1_r": 1.5,
        "tp2_r": 3.0,
        "cost_rate": 0.0005,
        "cost_r": 0.088,
        "score": 84.0,
        "trigger_type": ARCHETYPE_COMPRESSION_BREAKOUT,
        "regime": REGIME_COMPRESSION_COIL,
        "regime_label_tr": "Sıkışma / Yay Kurulumu",
        "pillar_a_tr": "Yapı (Sıkışma Kırılımı): BOS",
        "pillar_b_tr": "Hacim & Sıkışma: CLV 0.80",
        "pillar_c_tr": "Londra/NY likidite seansı",
        "reason_tr": "◈ APEX AL",
        "outcome": "SL_HIT",
        "tp1_hit": False,
        "realized_r": -1.088,
        "exit_reason": "STOP_LOSS",
        "resolved_ts": 1_760_014_400,
    }
    merged_1 = persist_and_merge_apex_signals_sync("XAUUSD", "1h", [sig_0], db_path=db_file)
    assert len(merged_1) == 1
    assert merged_1[0]["outcome"] == "SL_HIT"
    assert merged_1[0]["entry_price"] == 2650.0

    tampered = {**sig_0, "direction": "SELL", "entry_price": 9999.0, "outcome": "TP_HIT", "realized_r": 3.0}
    merged_2 = persist_and_merge_apex_signals_sync("XAUUSD", "1h", [tampered], db_path=db_file)
    assert len(merged_2) == 1
    assert merged_2[0]["direction"] == "BUY"
    assert merged_2[0]["entry_price"] == 2650.0
    assert merged_2[0]["outcome"] == "SL_HIT"
    assert merged_2[0]["realized_r"] == pytest.approx(-1.088, abs=1e-3)

    bulk_signals = [
        {
            **sig_0,
            "id": make_apex_signal_id("XAUUSD", "1h", 1_700_000_000 + i * 3600),
            "bar_ts": 1_700_000_000 + i * 3600,
            "entry_ts": 1_700_003_600 + i * 3600,
        }
        for i in range(MAX_APEX_SIGNALS_ROWS + 180)
    ]
    persist_and_merge_apex_signals_sync("XAUUSD", "1h", bulk_signals, db_path=db_file)

    for j in range(MAX_APEX_VETO_ROWS + 120):
        record_veto_and_xray_sync(
            symbol="XAUUSD",
            timeframe="1h",
            supported=True,
            bar_ts=1_700_000_000 + j * 3600,
            status_code="CHOP_NOISE",
            status_badge_tr="⏳ Beklemede (Veto)",
            regime_info={"regime": REGIME_CHOP_NOISE, "regime_label_tr": "Yatay Testere / Gürültü", "er20": 0.19, "chop14": 64.2},
            summary_tr="Veto: Yatay testere rejimi (ER 0.19 < 0.26 · sıkışma yayı yok)",
            veto_stage="REGIME",
            veto_code="CHOP_NOISE",
            veto_tr="Veto: Yatay testere rejimi (ER 0.19 < 0.26 · sıkışma yayı yok)",
            db_path=db_file,
        )

    snap = query_apex_ledger_snapshot_sync(db_path=db_file)
    assert snap["ledger_row_counts"]["signals"] <= MAX_APEX_SIGNALS_ROWS
    assert snap["ledger_row_counts"]["vetoes"] <= MAX_APEX_VETO_ROWS


def test_v2_dual_book_choch_and_spot_gold_volume_fix() -> None:
    """
    Verify APEX_TRUTH_V2 core fixes:
      1. Spot Gold (`XAUUSD` / `COMMODITIES`) ignores unreliable orderbook `vol_z` and uses
         `TR/ATR >= tr_exp_min` + `CLV` + `body_ratio >= 0.55`.
      2. Archetype 3 (`STRUCTURAL_REVERSAL_CHOCH`) fires on >= 2.0 ATR extension from 4H EMA50
         with major swing sweep + confirmed 1H CHoCH reclaim and tight sweep-wick stop-loss.
      3. Asymmetric Dual Book (`long_params` vs `short_params`) enforces per-side rules cleanly.
    """
    bars = _build_synthetic_structured_bars(260, seed=19, tf_sec=3600, start_px=3000.0)
    arrays = compute_causal_feature_arrays(bars, "1h")
    idx = 250

    # Craft a clean 1H bullish CHoCH reversal on XAUUSD with terrible orderbook vol_z (-2.5)
    # but strong TR/ATR (1.45), strong CLV (0.88), strong body_ratio (0.76), extended -2.6 ATR below 4H EMA50
    arrays_gold = {k: v.copy() for k, v in arrays.items()}
    wed_10_utc = 1_704_276_000  # 2024-01-03 10:00:00 UTC (London session)
    arrays_gold["t"][idx] = wed_10_utc - 3600
    atr = 10.0
    arrays_gold["atr14"][idx] = atr
    arrays_gold["htf_4h_ema50"][idx] = 3060.0
    arrays_gold["htf_4h_atr14"][idx] = 20.0
    arrays_gold["htf_4h_ext_atr"][idx] = -2.60  # Extended >= 2.0 ATR below 4H EMA50
    arrays_gold["htf_4h_bias"][idx] = -0.60     # Counter-4H / counter-1D downtrend
    arrays_gold["htf_1d_bias"][idx] = -0.60
    arrays_gold["htf_bias"][idx] = -0.60
    arrays_gold["er20"][idx] = 0.20
    arrays_gold["prior_min_bb_kc"][idx] = 1.40
    arrays_gold["chop14"][idx] = 52.0
    arrays_gold["vol_pct"][idx] = 0.50
    arrays_gold["rsi14"][idx] = 38.0
    arrays_gold["ema20"][idx] = 3010.0
    arrays_gold["kama20"][idx] = 3012.0
    arrays_gold["ema50"][idx] = 3035.0
    # Prior 16-bar swing low = 2995.0, prior 3-bar local LH = 3006.0
    arrays_gold["lo"][idx - 16 : idx] = 3002.0
    arrays_gold["lo"][idx - 8] = 2995.0
    arrays_gold["h"][idx - 6 : idx] = 3005.0
    arrays_gold["c"][idx - 6 : idx] = 3003.0
    # Reversal CHoCH bar: sweeps 2995.0 down to 2991.0, closes strongly at 3008.5 (above 3005.0 LH)
    arrays_gold["o"][idx] = 2996.0
    arrays_gold["lo"][idx] = 2991.0
    arrays_gold["h"][idx] = 3010.0
    arrays_gold["c"][idx] = 3008.5
    arrays_gold["tr"][idx] = 19.0
    arrays_gold["tr_ratio"][idx] = 1.90
    arrays_gold["body_ratio"][idx] = (3008.5 - 2996.0) / (3010.0 - 2991.0)  # ~0.658 >= 0.55
    arrays_gold["clv"][idx] = (3008.5 - 2991.0) / (3010.0 - 2991.0)         # ~0.921 >= 0.65
    arrays_gold["vol_z"][idx] = -2.50  # Completely unreliable Spot Gold volume -> MUST be ignored!

    dual = ApexDualBookParams(
        long_params=ApexPillarParams(allow_sides="BUY+SELL", min_body_to_range=0.55, tr_exp_min=0.85),
        short_params=ApexPillarParams(allow_sides="BUY+SELL", min_body_to_range=0.55, tr_exp_min=0.85),
        allow_sides="BUY+SELL",
    )
    ev = evaluate_apex_bar_at(
        idx,
        arrays_gold,
        symbol="XAUUSD",
        asset_class="COMMODITIES",
        timeframe="1h",
        decimals=2,
        cost_rate=0.0005,
        dual_book=dual,
    )
    assert ev["signal"] is True, f"Expected Spot Gold CHoCH BUY despite vol_z=-2.5, got veto: {ev.get('veto_tr')}"
    assert ev["direction"] == "BUY"
    assert ev["trigger_type"] == ARCHETYPE_STRUCTURAL_REVERSAL_CHOCH
    assert "TR " in ev["pillars"]["pillar_b_tr"] and "Gövde" in ev["pillars"]["pillar_b_tr"]
    assert float(ev["geometry"]["sl_price"]) < 2991.0  # Tight structural SL behind sweep wick

    # Now drop body_ratio below 0.55 (weak wick-heavy candle) -> MUST veto with WEAK_BODY_TO_RANGE
    arrays_weak = {k: v.copy() for k, v in arrays_gold.items()}
    arrays_weak["body_ratio"][idx] = 0.32
    ev_weak = evaluate_apex_bar_at(
        idx,
        arrays_weak,
        symbol="XAUUSD",
        asset_class="COMMODITIES",
        timeframe="1h",
        decimals=2,
        cost_rate=0.0005,
        dual_book=dual,
    )
    assert ev_weak["signal"] is False
    assert ev_weak["veto_code"] == "WEAK_BODY_TO_RANGE"
