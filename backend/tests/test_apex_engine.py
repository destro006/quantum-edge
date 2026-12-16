"""
Comprehensive verification suite for APEX (`APEX_TRUTH_V1`) Zero-Hallucination Signal & Regime Engine.

Proves:
  1. Bit-Identical Causality (Future Perturbation Invariance): mutating candles `T .. N-1` never alters
     any feature, regime, score, direction, entry, SL, TP1, or TP2 at bars `< T`.
  2. Unclosed Candle Immunity: appending or mutating an unclosed forming candle (`bar_ts + tf_sec > now_ts`)
     emits zero signals and leaves all closed-bar outputs bit-identical.
  3. Complete Isolation & Instant ON/OFF Toggle Guarantee: toggling APEX OFF immediately stops APEX
     signals/trades/alerts while `HARMAN`, `NFI_FREQCORE_V12`, `SUPERTREND_4H`, and `AJAN_MASASI`
     outputs remain bit-for-bit identical.
  4. Pessimistic Simulator Integrity: `TP0.5` / sub-1R exits are banned, fee-erosion > 12% of TP1 is vetoed,
     same-bar SL+TP hits resolve pessimistically to SL (`-1R` minus cost), and `+0.15R` locks never
     activate on the entry bar `t` or on the TP1 hit bar `k` itself (strictly `k + 1` onward).
  5. SQLite `/data` Hygiene & Immutable Ledger: zero `sqlite3.connect` inside `async def`, append-only
     immutability (SL_HIT signals are never hidden/deleted), and strict `<= 3,000` / `<= 1,000` row caps.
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
    ApexPillarParams,
    INSTITUTIONAL_DEFAULT_PARAMS,
    check_macro_event_veto,
    check_spot_vs_paxg_sanity,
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
    REGIME_EXTREME_SHOCK,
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
    Generate realistic closed bars containing macro uptrend + healthy 2-way pullbacks (so RSI stays
    in 45..66), tight volatility coils, and clean BOS displacement breakouts so APEX triggers real
    signals before split index `T`.
    """
    rng = np.random.default_rng(seed)
    px = start_px
    bars: list[dict[str, Any]] = []
    for i in range(n):
        ts = t0 + i * tf_sec
        cycle = i % 60
        if cycle < 22:
            # Directional advance with natural two-way wave so RSI(14) stays unexhausted
            wave = 0.0055 if (cycle % 4 != 3) else -0.0065
            step_ret = wave + rng.normal(0.0, 0.0020)
            o = px
            c = max(1.0, o * (1.0 + step_ret))
            h = max(o, c) * (1.0 + abs(rng.normal(0.0, 0.0022)))
            lo = min(o, c) * (1.0 - abs(rng.normal(0.0, 0.0022)))
            vol = float(1200.0 + rng.uniform(0.0, 250.0))
        elif cycle < 32:
            # Mild pullback & 10-bar tight volatility compression coil right onto EMA20
            pull = -0.0025 if cycle < 25 else rng.normal(0.0, 0.0007)
            o = px
            c = max(1.0, o * (1.0 + pull))
            h = max(o, c) * 1.0014
            lo = min(o, c) * 0.9986
            vol = float(900.0 + rng.uniform(0.0, 120.0))
        elif cycle == 32:
            # Clean coil-release BOS displacement bar with strong CLV >= 0.85 and high volume Z-score
            o = px
            c = o * 1.0135
            lo = o * 0.9990
            h = c * 1.0008
            vol = 3800.0
        else:
            # Balanced two-way trend continuation
            wave = 0.0038 if (cycle % 3 != 2) else -0.0042
            step_ret = wave + rng.normal(0.0, 0.0020)
            o = px
            c = max(1.0, o * (1.0 + step_ret))
            h = max(o, c) * (1.0 + abs(rng.normal(0.0, 0.0020)))
            lo = min(o, c) * (1.0 - abs(rng.normal(0.0, 0.0020)))
            vol = float(1250.0 + rng.uniform(0.0, 220.0))

        bars.append({"time": ts, "open": o, "high": h, "low": lo, "close": c, "volume": vol})
        px = c
    return bars


def test_apex_bit_identical_causality_future_perturbation() -> None:
    """Mutating candles `T .. N-1` NEVER alters any APEX feature, regime, score, direction, SL, or TP at `< T`."""
    # 1,560 4h bars = 260 full resampled 1d bars (> 200 daily EMA warmup)
    n_total = 1560
    t_split = 1360
    tf_sec = 14400

    bars_a = _build_synthetic_structured_bars(n_total, seed=7)
    wild_future = _build_synthetic_structured_bars(
        n_total - t_split,
        seed=999,
        t0=bars_a[t_split - 1]["time"] + tf_sec,
        tf_sec=tf_sec,
        start_px=bars_a[t_split - 1]["close"] * 0.55,  # extreme -45% future shock!
    )
    bars_b = bars_a[:t_split] + wild_future

    feat_a = compute_causal_feature_arrays(bars_a, "4h")
    feat_b = compute_causal_feature_arrays(bars_b, "4h")

    for key, arr_a in feat_a.items():
        arr_b = feat_b[key]
        slice_a = arr_a[:t_split]
        slice_b = arr_b[:t_split]
        np.testing.assert_allclose(
            slice_a.astype(np.float64),
            slice_b.astype(np.float64),
            rtol=0.0,
            atol=0.0,
            equal_nan=True,
            err_msg=f"Lookahead leak detected in feature '{key}' before split T={t_split}",
        )

    # Check bar-by-bar regime and signal plans strictly up to `t_split - 1`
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

    assert len(sigs_prefix) >= 2, "Test fixture must trigger multiple real APEX signals before split T"
    assert len(sigs_prefix) == len(sigs_mutated)

    immutable_fields = (
        "id",
        "bar_ts",
        "entry_ts",
        "direction",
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


def test_apex_unclosed_forming_candle_immunity() -> None:
    """Appending or wildly mutating an unclosed forming candle (`bar_ts + tf_sec > now_ts`) emits ZERO signals."""
    tf_sec = 14400
    closed_bars = _build_synthetic_structured_bars(360, seed=21, tf_sec=tf_sec)
    last_closed_ts = closed_bars[-1]["time"]
    # Current wall-clock time is 90 minutes into the forming bar (unclosed!)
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
    # 1. Sub-1R (`TP0.5`) is banned
    with pytest.raises(ValueError, match="sub-1R"):
        ApexExitConfig(name="BANNED_TP05", tp1_r=0.5, tp2_r=2.0)

    # 2. Fee-Erosion Gate (> 12% of TP1 distance is vetoed)
    bars = _build_synthetic_structured_bars(260, seed=11)
    arrays = compute_causal_feature_arrays(bars, "4h")
    high_fee_geom = compute_structural_geometry(
        240,
        1,
        arrays,
        cost_rate=0.05,  # 5% round-trip cost -> >> 12% of TP1
        decimals=4,
    )
    assert high_fee_geom["approved"] is False
    assert high_fee_geom["veto_code"] == "FEE_EROSION"
    assert "Veto:" in high_fee_geom["veto_tr"]

    # 3. Same-bar SL + TP2 collision MUST resolve pessimistically to STOP_LOSS (-1.0R - cost_r)
    t_arr = np.array([1000, 2000, 3000, 4000], dtype=np.int64)
    o_arr = np.array([100.0, 100.0, 100.0, 100.0], dtype=np.float64)
    h_arr = np.array([101.0, 135.0, 105.0, 105.0], dtype=np.float64)  # Bar 1 touches TP2 (130) AND SL (90)!
    lo_arr = np.array([99.0, 89.5, 99.0, 99.0], dtype=np.float64)
    c_arr = np.array([100.0, 132.0, 102.0, 102.0], dtype=np.float64)
    atr_arr = np.array([5.0, 5.0, 5.0, 5.0], dtype=np.float64)
    sim_arrays = {"t": t_arr, "o": o_arr, "h": h_arr, "lo": lo_arr, "c": c_arr, "atr14": atr_arr}

    geom = {
        "entry_price": 100.0,
        "sl_price": 90.0,      # 1R = 10.0
        "tp1_price": 115.0,    # +1.5R
        "tp2_price": 130.0,    # +3.0R
        "sl_dist": 10.0,
        "atr": 5.0,
        "cost_rate": 0.0010,   # cost_r = 0.10 / 10.0 = 0.01R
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

    # 4. Next-bar (`k + 1`) lock rule:
    # Bar 1 (`k = 1`) reaches TP1 (116.0 >= 115.0) AND dips to 100.5 (below +0.15R lock=101.5, above initial SL=90.0).
    # Because +0.15R lock ONLY activates starting on Bar 2 (`k + 1`), Bar 1 MUST NOT stop out at +0.15R!
    # Then Bar 2 (`k = 2`) opens continuously at 110.0 (`c[1]`) and dips to 100.0 (<= 101.5), triggering +0.15R lock on Bar 2!
    o_arr2 = np.array([100.0, 100.0, 110.0, 101.0], dtype=np.float64)
    h_arr2 = np.array([101.0, 116.0, 112.0, 110.0], dtype=np.float64)
    lo_arr2 = np.array([99.0, 100.5, 100.0, 99.0], dtype=np.float64)
    c_arr2 = np.array([100.0, 110.0, 101.0, 100.0], dtype=np.float64)
    sim_arrays2 = {"t": t_arr, "o": o_arr2, "h": h_arr2, "lo": lo_arr2, "c": c_arr2, "atr14": atr_arr}

    lock_res = simulate_single_apex_trade(0, 1, geom, sim_arrays2, exit_cfg=exit_no_trail)
    assert lock_res["resolved"] is True
    assert lock_res["tp1_hit"] is True
    assert lock_res["tp1_bar_idx"] == 1
    assert lock_res["exit_bar_idx"] == 2  # Stopped on k+1 (Bar 2), NOT on Bar 1!
    assert lock_res["exit_reason"] == "LOCKED_PROFIT_STOP"
    # Gross = 0.5 * 1.5R + 0.5 * 0.15R = +0.825R; Net = 0.825 - 0.01 = +0.815R
    assert lock_res["net_r"] == pytest.approx(0.815, abs=1e-4)

    # Also verify gap-pessimistic fill when Bar 2 gaps below +0.15R lock at open (open=100.0 < 101.5 -> fills at 100.0 = +0.74R)
    sim_arrays_gap = {"t": t_arr, "o": o_arr, "h": h_arr2, "lo": lo_arr2, "c": c_arr2, "atr14": atr_arr}
    gap_res = simulate_single_apex_trade(0, 1, geom, sim_arrays_gap, exit_cfg=exit_no_trail)
    assert gap_res["net_r"] == pytest.approx(0.74, abs=1e-4)


def test_regime_hard_vetoes_chop_shock_fallback_and_gold_dead_hours() -> None:
    """Verify hard anti-hallucination vetoes for fallback feeds, XAUUSD Asian hours, macro events, and PAXG divergence."""
    bars = _build_synthetic_structured_bars(260, seed=33)
    arrays = compute_causal_feature_arrays(bars, "4h")

    # Fallback feed veto
    fb_reg = evaluate_regime_at(250, arrays, "BTC/USDT", "4h", feed_status="FALLBACK", is_fallback=True)
    assert fb_reg["allowed"] is False
    assert fb_reg["regime"] == REGIME_EXTREME_SHOCK
    assert "Veto:" in fb_reg["veto_tr"]

    # Gold 22:00-05:00 UTC Asian dead hours veto: force bar close timestamp to Wednesday 02:00 UTC
    wed_02_utc = 1_704_247_200  # 2024-01-03 02:00:00 UTC
    arrays_gold = dict(arrays)
    t_gold = arrays["t"].copy()
    t_gold[250] = wed_02_utc - 14400
    arrays_gold["t"] = t_gold
    gold_reg = evaluate_regime_at(250, arrays_gold, "XAUUSD", "4h")
    assert gold_reg["allowed"] is False
    assert gold_reg["veto_code"] == "GOLD_DEAD_HOURS"
    assert "22:00–05:00 UTC" in gold_reg["veto_tr"]

    # Macro FOMC/CPI/NFP +-60m veto
    macro_msg = check_macro_event_veto(
        "XAUUSD",
        "COMMODITIES",
        bar_close_ts=1_750_000_000,
        macro_events=[{"currency": "USD", "impact": "HIGH", "title": "US CPI (YoY)", "minutes_until": 25}],
    )
    assert macro_msg is not None and "Veto:" in macro_msg

    # Spot XAUUSD vs PAXG wick divergence veto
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
    and AJAN_MASASI outputs remain 100% bit-for-bit unchanged.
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
        # 1. HARMAN / registry engine signals
        eng0 = se.engines(market="CRYPTO")[0]
        harman_eng_sigs = se.engine_signals(eng0, bars_4h, se.CRYPTO_COST)
        # 2. SUPERTREND_4H
        st_arrs = st4h.compute_arrays(bars_4h)
        st_sigs = st_arrs["signal"].tolist()
        # 3. NFI_FREQCORE_V12
        nfi_res = evaluate_causal_non_repainting_signals(
            bars_15m,
            spec=spec_sol,
            timeframe="15m",
            mode="PRO",
            now_utc=float(bars_15m[-1]["time"] + 900),
        )
        # 4. AJAN_MASASI pure technical + regime + risk manager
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
        # Initial state: APEX ON by default
        r_state_on = client.get("/api/apex/state")
        assert r_state_on.status_code == 200
        body_on = r_state_on.json()
        assert body_on["engine_id"] == APEX_ENGINE_ID
        assert body_on["engine_version"] == APEX_ENGINE_VERSION
        assert body_on["config"]["enabled"] is True
        assert is_apex_enabled_fast() is True

        legacy_before = _capture_legacy_fingerprints()

        # Unsupported pair returns zero forced signals with clear Turkish explanation
        reg = load_apex_registry_sync()
        unsupported = reg["summary"]["unsupported_symbols"]
        if unsupported:
            r_unsup = client.get("/api/apex/signals", params={"symbol": unsupported[0], "range": "3A"})
            assert r_unsup.status_code == 200
            u_body = r_unsup.json()
            assert u_body["supported"] is False
            assert u_body["signals"] == []
            assert "Örneklem dışı testte" in u_body["status_tr"]

        # Toggle APEX completely OFF
        r_off = client.post(
            "/api/apex/config",
            json={"enabled": False, "alerts_enabled": False, "test_trader_enabled": False},
        )
        assert r_off.status_code == 200
        assert r_off.json()["config"]["enabled"] is False
        assert is_apex_enabled_fast() is False

        # Signals endpoint immediately returns zero signals when OFF (even on supported pairs)
        supported = reg["summary"]["supported_symbols"]
        probe_sym = supported[0] if supported else "SOL/USDT"
        r_sig_off = client.get("/api/apex/signals", params={"symbol": probe_sym, "range": "3A"})
        assert r_sig_off.status_code == 200
        assert r_sig_off.json()["enabled"] is False
        assert r_sig_off.json()["signals"] == []

        # Legacy outputs remain bit-for-bit identical while APEX is OFF
        legacy_while_off = _capture_legacy_fingerprints()
        assert legacy_before == legacy_while_off

        # Toggle APEX back ON with BALANCED mode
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
      3. Strict row caps (`<= 3,000` signals, `<= 1,000` veto logs).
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

    # 1. Immutable anchoring test: insert an SL_HIT signal, then attempt to overwrite its entry/SL/direction
    sig_0 = {
        "id": make_apex_signal_id("SOL/USDT", "2h", 1_760_000_000),
        "bar_ts": 1_760_000_000,
        "entry_ts": 1_760_007_200,
        "direction": "BUY",
        "entry_price": 150.0,
        "sl_price": 145.0,
        "tp1_price": 157.5,
        "tp2_price": 165.0,
        "sl_dist": 5.0,
        "tp1_r": 1.5,
        "tp2_r": 3.0,
        "cost_rate": 0.0010,
        "cost_r": 0.03,
        "score": 84.0,
        "trigger_type": "BOS_DISPLACEMENT",
        "regime": "TREND_EXPANSION",
        "regime_label_tr": "Trend Genişlemesi",
        "pillar_a_tr": "Yapı: BOS",
        "pillar_b_tr": "Hacim: CLV 0.80",
        "pillar_c_tr": "BTC uyumlu",
        "reason_tr": "◈ APEX AL",
        "outcome": "SL_HIT",
        "tp1_hit": False,
        "realized_r": -1.03,
        "exit_reason": "STOP_LOSS",
        "resolved_ts": 1_760_014_400,
    }
    merged_1 = persist_and_merge_apex_signals_sync("SOL/USDT", "2h", [sig_0], db_path=db_file)
    assert len(merged_1) == 1
    assert merged_1[0]["outcome"] == "SL_HIT"
    assert merged_1[0]["entry_price"] == 150.0

    # Attempt to mutate the anchored SL_HIT signal into a fake TP_HIT at a different entry price
    tampered = {**sig_0, "direction": "SELL", "entry_price": 999.0, "outcome": "TP_HIT", "realized_r": 3.0}
    merged_2 = persist_and_merge_apex_signals_sync("SOL/USDT", "2h", [tampered], db_path=db_file)
    assert len(merged_2) == 1
    assert merged_2[0]["direction"] == "BUY"
    assert merged_2[0]["entry_price"] == 150.0
    assert merged_2[0]["outcome"] == "SL_HIT"
    assert merged_2[0]["realized_r"] == pytest.approx(-1.03, abs=1e-3)

    # 2. Row cap enforcement (`<= 3,000` signals and `<= 1,000` vetoes)
    bulk_signals = [
        {
            **sig_0,
            "id": make_apex_signal_id("SOL/USDT", "2h", 1_700_000_000 + i * 7200),
            "bar_ts": 1_700_000_000 + i * 7200,
            "entry_ts": 1_700_007_200 + i * 7200,
        }
        for i in range(MAX_APEX_SIGNALS_ROWS + 180)
    ]
    persist_and_merge_apex_signals_sync("SOL/USDT", "2h", bulk_signals, db_path=db_file)

    for j in range(MAX_APEX_VETO_ROWS + 120):
        record_veto_and_xray_sync(
            symbol="LINK/USDT",
            timeframe="4h",
            supported=True,
            bar_ts=1_700_000_000 + j * 14400,
            status_code="CHOP_NOISE",
            status_badge_tr="⏳ Beklemede (Veto)",
            regime_info={"regime": REGIME_CHOP_NOISE, "regime_label_tr": "Yatay Testere / Gürültü", "er20": 0.19, "chop14": 64.2},
            summary_tr="Veto: Yatay testere rejimi (ER 0.19 < 0.28)",
            veto_stage="REGIME",
            veto_code="CHOP_NOISE",
            veto_tr="Veto: Yatay testere rejimi (ER 0.19 < 0.28)",
            db_path=db_file,
        )

    snap = query_apex_ledger_snapshot_sync(db_path=db_file)
    assert snap["ledger_row_counts"]["signals"] <= MAX_APEX_SIGNALS_ROWS
    assert snap["ledger_row_counts"]["vetoes"] <= MAX_APEX_VETO_ROWS
