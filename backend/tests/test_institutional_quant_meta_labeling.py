"""
Institutional Quant Alpha v9 & De Prado Meta-Labeling Verification Suite:
1. Hurst Exponent + Kaufman ER accurately separates trending series (`H > 0.55`) from mean-reverting chop (`H < 0.45`),
   strictly blocks breakouts in chop, and preserves 0-bar zero-lookahead invariance.
2. Qlib 20-Feature Scale-Free Stationarity + Legacy 13-Feature Migration + Triple-Barrier (`net_r >= +0.35R`) +
   Concurrency Uniqueness (`1/c_bar`) + 21d Decay + Purged 10-Bar Embargo Meta-Labeling lifts OOS expectancy & PF.
3. Quarter-Kelly + `EV >= +0.18R` gate rejects negative/low-EV setups (`PASS`, `0` size) and scales positive edge (`0.6x..1.4x`).
"""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.backtest.blind_engine import BlindBacktestConfig, run_blind_backtest_pair
from app.brain.meta_learner import brain_service
from app.brain.triple_barrier import (
    compute_concurrency_uniqueness,
    compute_exponential_time_decay,
    fit_purged_embargo_meta_labeler,
    label_candles_triple_barrier_events,
)
from app.config import settings
from app.main import app
from app.market.instruments import get_instrument
from app.quant.alpha_v9 import (
    QUANT_V9_FEATURE_NAMES,
    compute_causal_quant_v9_arrays,
    compute_hurst_and_er_scalar,
    compute_qlib20_vector_at,
    evaluate_ev_and_quarter_kelly,
    evaluate_primary_alpha_v9_at,
    row_to_qlib20_vector,
)


def _build_trending_candles(n: int = 240, base_px: float = 60000.0) -> list[dict[str, Any]]:
    now_aligned = (int(time.time()) // 900) * 900
    out: list[dict[str, Any]] = []
    px = base_px
    for i in range(n):
        drift = base_px * 0.0028 + (base_px * 0.0005 if i % 4 != 0 else -base_px * 0.0004)
        o = px
        c = px + drift
        h = max(o, c) + base_px * 0.0008
        l = min(o, c) - base_px * 0.0006
        out.append(
            {
                "time": now_aligned - (n - i) * 900,
                "open": round(o, 4),
                "high": round(h, 4),
                "low": round(l, 4),
                "close": round(c, 4),
                "volume": 1500.0 + (450.0 if i % 5 == 0 else 0.0),
            }
        )
        px = c
    return out


def _build_mean_reverting_chop_candles(n: int = 240, base_px: float = 2650.0) -> list[dict[str, Any]]:
    now_aligned = (int(time.time()) // 900) * 900
    out: list[dict[str, Any]] = []
    px = base_px
    for i in range(n):
        # Alternating mean-reverting oscillation around `base_px` (`H < 0.45`) with periodic liquidity sweeps
        Revert = -0.78 * (px - base_px) + (1.0 if i % 2 == 0 else -1.0) * (base_px * 0.0032)
        o = px
        c = px + Revert
        if i % 24 == 18:
            # Liquidity sweep below range with >= 0.45 lower wick rejection back inside!
            sweep_lo = base_px * 0.9905
            c = base_px * 0.9975
            h = max(o, c) + base_px * 0.0006
            l = sweep_lo
            vol = 2400.0
        else:
            h = max(o, c) + base_px * 0.0010
            l = min(o, c) - base_px * 0.0010
            vol = 1050.0
        out.append(
            {
                "time": now_aligned - (n - i) * 900,
                "open": round(o, 4),
                "high": round(h, 4),
                "low": round(l, 4),
                "close": round(c, 4),
                "volume": vol,
            }
        )
        px = c
    return out


def test_hurst_and_kaufman_er_regime_router_separates_trend_from_chop_with_zero_leakage() -> None:
    """Hurst + ER must yield `H > 0.55` on trend, `H < 0.45` on mean-reverting chop, block breakouts in chop, and leak 0 future bars."""
    trend_bars = _build_trending_candles(180, base_px=60000.0)
    chop_bars = _build_mean_reverting_chop_candles(180, base_px=2650.0)

    trend_closes = np.array([b["close"] for b in trend_bars], dtype=np.float64)
    chop_closes = np.array([b["close"] for b in chop_bars], dtype=np.float64)

    h_trend, er_trend = compute_hurst_and_er_scalar(trend_closes)
    h_chop, er_chop = compute_hurst_and_er_scalar(chop_closes)

    assert h_trend > 0.55, f"Expected trending Hurst > 0.55, got {h_trend}"
    assert er_trend > 0.32, f"Expected trending Kaufman ER > 0.32, got {er_trend}"
    assert h_chop < 0.45, f"Expected mean-reverting chop Hurst < 0.45, got {h_chop}"
    assert er_chop < 0.25

    # Verify zero breakout trades are allowed on mean-reverting chop (`H < 0.45`), only LIQ_SWEEP_VWAP_REV or SKIP
    t_arr = np.array([b["time"] for b in chop_bars], dtype=np.int64)
    o_arr = np.array([b["open"] for b in chop_bars], dtype=np.float64)
    h_arr = np.array([b["high"] for b in chop_bars], dtype=np.float64)
    l_arr = np.array([b["low"] for b in chop_bars], dtype=np.float64)
    c_arr = chop_closes
    v_arr = np.array([b["volume"] for b in chop_bars], dtype=np.float64)
    cost_arr = np.full(len(chop_bars), 0.35, dtype=np.float64)

    q9_chop = compute_causal_quant_v9_arrays(
        t_arr, o_arr, h_arr, l_arr, c_arr, v_arr, roundtrip_cost_px_arr=cost_arr, asset_class="COMMODITIES", block_dead_hours=False
    )
    engines_triggered: list[str] = []
    for idx in range(40, len(chop_bars)):
        sig = evaluate_primary_alpha_v9_at(idx, o_arr, h_arr, l_arr, c_arr, q9_chop, roundtrip_cost_px=0.35)
        if sig is not None:
            engines_triggered.append(str(sig["engine"]))
            assert "BREAKOUT" not in str(sig["engine"]), f"Breakout forbidden in low-Hurst chop! Got {sig}"

    # v12: the retired VWAP mean-reversion engine is gone; any signal in chop must be an NFI-X8 / MultiMa tag
    from app.quant.nfi_freqcore_v12 import NFI_TAG_NAMES

    assert all(e in NFI_TAG_NAMES.values() for e in engines_triggered)

    # Zero-Lookahead Invariance Proof: mutating `candles[cutoff+1:]` cannot change Hurst, ER, or decisions for `t <= cutoff`
    cutoff = 110
    mutated = [dict(b) for b in trend_bars]
    for j in range(cutoff + 1, len(mutated)):
        mutated[j]["open"] *= 0.45
        mutated[j]["high"] *= 0.50
        mutated[j]["low"] *= 0.35
        mutated[j]["close"] *= 0.40

    spec = get_instrument("BTC/USDT")
    cfg = BlindBacktestConfig(selected_symbol="BTC/USDT", timeframe="15m")
    res_orig = run_blind_backtest_pair(trend_bars, spec, cfg, blind_start_idx=60)
    res_mut = run_blind_backtest_pair(mutated, spec, cfg, blind_start_idx=60)

    dec_orig = {k: v for k, v in res_orig["step_decisions"].items() if k <= cutoff}
    dec_mut = {k: v for k, v in res_mut["step_decisions"].items() if k <= cutoff}
    assert dec_orig == dec_mut


def test_qlib20_scale_free_triple_barrier_and_purged_embargo_lifts_oos_expectancy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Qlib 20-feature scale invariance + Concurrency Uniqueness + Purged 10-bar Embargo Meta-Labeling must lift OOS EV & PF."""
    monkeypatch.setattr(settings, "data_dir", str(tmp_path))

    # 1. Scale-free stationarity proof: BTC @ 60,000 vs EURUSD-scale @ 1.08 (exact 1/55555.55x scaling)
    bars_btc = _build_trending_candles(90, base_px=60000.0)
    scale_factor = 1.08 / 60000.0
    bars_fx = [
        {
            "time": b["time"],
            "open": b["open"] * scale_factor,
            "high": b["high"] * scale_factor,
            "low": b["low"] * scale_factor,
            "close": b["close"] * scale_factor,
            "volume": b["volume"],
        }
        for b in bars_btc
    ]

    def _vec_for(bars: list[dict[str, Any]], cost_px: float) -> np.ndarray:
        t_a = np.array([b["time"] for b in bars], dtype=np.int64)
        o_a = np.array([b["open"] for b in bars], dtype=np.float64)
        h_a = np.array([b["high"] for b in bars], dtype=np.float64)
        l_a = np.array([b["low"] for b in bars], dtype=np.float64)
        c_a = np.array([b["close"] for b in bars], dtype=np.float64)
        v_a = np.array([b["volume"] for b in bars], dtype=np.float64)
        q9 = compute_causal_quant_v9_arrays(
            t_a, o_a, h_a, l_a, c_a, v_a, roundtrip_cost_px_arr=np.full(len(bars), cost_px), block_dead_hours=False
        )
        return compute_qlib20_vector_at(len(bars) - 1, o_a, c_a, q9, dir_int=1, roundtrip_cost_px=cost_px, planned_net_rr=2.4, utc_hour=14)

    v_btc = _vec_for(bars_btc, cost_px=60.0)
    v_fx = _vec_for(bars_fx, cost_px=60.0 * scale_factor)
    assert len(v_btc) == len(QUANT_V9_FEATURE_NAMES)  # 20 Qlib + 10 orderflow/SMC features since v10
    np.testing.assert_allclose(v_btc, v_fx, atol=1e-2)

    # Legacy 13-feature row backward-compatibility check
    legacy_vec = row_to_qlib20_vector({"symbol": "XAUUSD", "adx": 28.0, "chop": 42.0, "rsi4": 64.0, "utc_hour": 13})
    assert len(legacy_vec) == len(QUANT_V9_FEATURE_NAMES) and all(np.isfinite(legacy_vec))

    # 2. Sample Concurrency Uniqueness & 21-Day Exponential Time-Decay proof
    u_w = compute_concurrency_uniqueness([(10, 20), (11, 20), (12, 20), (50, 58)])
    assert u_w[0] < 0.50 and u_w[1] < 0.50 and u_w[3] == pytest.approx(1.0)
    now_s = time.time()
    t_w = compute_exponential_time_decay([now_s - 21 * 86400.0, now_s], now_ts=now_s, half_life_days=21.0)
    assert t_w[0] == pytest.approx(0.50, abs=0.02) and t_w[1] == pytest.approx(1.0, abs=1e-4)

    # 3. Triple-Barrier + Purged 10-Bar Embargo Meta-Labeler lifts OOS Expectancy & PF on mixed Trend + Chop regimes!
    # Construct alternating Chop -> Clean Impulse Trend blocks across both Train (75%) and Embargoed OOS (25%)
    mixed_bars: list[dict[str, Any]] = []
    t0 = (int(time.time()) // 900) * 900 - 520 * 900
    px = 50000.0
    for b_idx in range(8):
        is_trend_block = b_idx % 2 == 1
        for k in range(65):
            idx_global = b_idx * 65 + k
            o = px
            if is_trend_block:
                step = px * (0.0032 if k % 6 != 4 else -0.0008)
                c = o + step
                h = max(o, c) + px * 0.0007
                l = min(o, c) - px * 0.0006
                vol = 1900.0
            else:
                # High-cost tight whipsaw chop that bleeds raw unfiltered signals (`net_r < 0`)
                step = px * (0.0016 if k % 2 == 0 else -0.0017)
                c = o + step
                h = max(o, c) + px * 0.0022
                l = min(o, c) - px * 0.0022
                vol = 680.0
            mixed_bars.append(
                {
                    "time": t0 + idx_global * 900,
                    "open": round(o, 2),
                    "high": round(h, 2),
                    "low": round(l, 2),
                    "close": round(c, 2),
                    "volume": vol,
                }
            )
            px = c

    tb_events = label_candles_triple_barrier_events(
        mixed_bars, symbol="BTC/USDT", asset_class="CRYPTO", max_hold_bars=36, include_naive_breakout_mistakes=True
    )
    # v12 NFI-X8 candidates are rarer than the retired multi-engine ones; enough events to validate labels
    assert len(tb_events) >= 20
    # Verify `meta_target = 1` strictly iff `pnl_r >= +0.35R`
    for ev in tb_events:
        assert ev["meta_target"] == (1 if ev["pnl_r"] >= 0.35 else 0)

    fit_res = fit_purged_embargo_meta_labeler(tb_events, embargo_bars=10)
    assert fit_res["oos_gate_passed"] is True, f"Expected Purged Embargo gate pass: {fit_res}"
    assert fit_res["oos_meta_expectancy_r"] > fit_res["oos_raw_expectancy_r"]
    assert fit_res["oos_meta_expectancy_r"] > 0.0
    assert fit_res["oos_meta_pf"] > fit_res["oos_raw_pf"]

    # Also verify 1-Click `/api/backtest/retrain-quant-v9?wait=true` persists to `settings.brain_db_path`
    import app.backtest.blind_engine as be_mod

    async def _mock_loader(symbol: str, timeframe: str, lookback_days: int, allow_network: bool = False, **_kw: Any) -> tuple[list[dict[str, Any]], str]:
        return mixed_bars, "TEST_MULTI_REGIME"

    monkeypatch.setattr(be_mod, "load_historical_candles_for_backtest", _mock_loader)
    with TestClient(app) as client:
        # Read the version after app startup: the lifespan reloads it from the brain DB, so a value read
        # before the client started could already be stale (order-dependent failure in the full suite).
        ver_before = int(brain_service.brain_version)
        resp = client.post(
            "/api/backtest/retrain-quant-v9?wait=true",
            json={"scope_preset": "CUSTOM", "symbols": ["BTC/USDT", "ETH/USDT"], "timeframe": "15m", "lookback_days": 14},
        )
        assert resp.status_code == 200
        payload = resp.json()["result"]
        assert payload["quant_v9_meta_report"]["feature_count"] == 20
        assert payload["quant_v9_meta_report"]["embargo_bars"] == 10
        assert Path(settings.brain_db_path).exists()
        assert int(brain_service.brain_version) >= ver_before + 1


def test_quarter_kelly_and_ev_gate_blocks_negative_ev_and_scales_positive_edge() -> None:
    """Quarter-Kelly + `EV >= +0.18R` must return `PASS` (`0` size) on negative/low EV and `0.6x..1.4x` on positive edge."""
    # Negative EV (`p = 38%`, `b = 1.6R`, `cost = 0.08R` -> `EV = -0.092R`)
    neg = evaluate_ev_and_quarter_kelly(meta_prob_pct=38.0, expected_net_win_r=1.60, cost_r=0.08, base_stake_usd=25.0, max_stake_usd=50.0)
    assert neg["ev_r"] < 0.0
    assert neg["approved"] is False
    assert neg["action"] == "PASS"
    assert neg["recommended_stake_usd"] == 0.0
    assert neg["kelly_mult"] == 0.0

    # Marginal positive EV below `+0.18R` (`p = 44%`, `b = 1.65R`, `cost = 0.05R` -> `EV = +0.116R < +0.18R`)
    sub_gate = evaluate_ev_and_quarter_kelly(
        meta_prob_pct=44.0, expected_net_win_r=1.65, cost_r=0.05, base_stake_usd=25.0, max_stake_usd=50.0, expected_net_loss_r=1.0
    )
    assert 0.0 < sub_gate["ev_r"] < 0.18
    assert sub_gate["approved"] is False
    assert sub_gate["recommended_stake_usd"] == 0.0

    # Modest institutional edge (`p = 42%`, `b = 1.95R`, `cost = 0.035R` -> `EV = +0.204R`) -> ~0.60x..0.72x stake
    modest = evaluate_ev_and_quarter_kelly(
        meta_prob_pct=42.0, expected_net_win_r=1.95, cost_r=0.035, base_stake_usd=25.0, max_stake_usd=50.0, expected_net_loss_r=1.0
    )
    assert modest["approved"] is True
    assert 0.18 <= modest["ev_r"] <= 0.24
    assert 0.60 <= modest["kelly_mult"] <= 0.75
    assert 15.0 <= modest["recommended_stake_usd"] <= 19.0

    # High-conviction A+ institutional edge (`EV >= +0.55R`) -> ~1.25x..1.40x stake (capped at max_stake_usd)
    aplus = evaluate_ev_and_quarter_kelly(meta_prob_pct=64.0, expected_net_win_r=2.35, cost_r=0.04, base_stake_usd=25.0, max_stake_usd=50.0)
    assert aplus["approved"] is True
    assert aplus["ev_r"] >= 0.55
    assert 1.25 <= aplus["kelly_mult"] <= 1.40
    assert 31.0 <= aplus["recommended_stake_usd"] <= 35.0
