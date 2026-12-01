"""
Targeted Mathematical & Architectural Proof Suite for Institutional Quant v10.2 (`PF > 1.35`):
  1. Asymmetric 18-Bar Stagnation Barrier & Post-TP1 (`+1.45R`) `3.0x ATR` Runner Physics:
     - Developing winners (`current_r >= +0.20R` or `tp1_hit == True`) are NEVER closed at bar 18+,
     - Dead stagnant losers (`bars_held >= 18`, `mfe_r < +0.45R`, `current_r <= +0.10R`) are cut early,
     - Trailing stop stays strictly dormant below `+1.45R`, then takes `25%` partial, locks `Entry + 0.25R`,
       and trails `75%` runner with `3.0x ATR`, delivering realized winner/loser `R:R >= 1.45`.
  2. `Beat-The-Raw-Baseline` Validation Gate & Positive Momentum Feature Polarity:
     - High-displacement / high-RVOL / high-ER breakout winners (`+2.5R..+3.2R`) are NEVER pruned,
     - `SURGICAL_TAIL_ONLY` vetoes ONLY explicit structural traps (`cost_to_atr > 0.22`, crowded opposing
       `Funding + OI`, or `0.45 <= hurst <= 0.53` & `er < 0.20`),
     - `Beyin v10.2` never degrades raw `Quant v10` validation `Net_R` or `PF`.
  3. Correlation Cluster Concurrency Cap (`max_per_cluster = 1`), Fast `2-Loss` (`64-bar`) Pair Breaker,
     True `1.0%` (`1R = $1.00`) Stop-Distance Sizing (`Max DD < 8.0%`), `bt-qv10-...` Run Tag,
     Zero-Lookahead Prefix Invariance, and `TOP_12_PROFITABLE_REGIME` UI Universe Pill.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest


def test_asymmetric_18bar_stagnation_and_post_tp1_runner_rr_above_145() -> None:
    from app.brain.triple_barrier import simulate_triple_barrier_outcome
    from app.quant.alpha_v10 import QUANT_V10_EXIT_PARAMS, manage_quant_v10_open_position

    assert QUANT_V10_EXIT_PARAMS["tp1_trigger_r"] == 1.45
    assert QUANT_V10_EXIT_PARAMS["tp1_partial_pct"] == 25
    assert QUANT_V10_EXIT_PARAMS["runner_pct"] == 75
    assert QUANT_V10_EXIT_PARAMS["be_lock_r"] == 0.25
    assert QUANT_V10_EXIT_PARAMS["atr_trail_mult"] == 3.0
    assert QUANT_V10_EXIT_PARAMS["stagnation_bars"] == 18

    # 1A. Live position manager: dormant SL below +1.45R (at +0.85R & +1.30R -> SL MUST remain at initial SL!)
    r_mid = manage_quant_v10_open_position(
        direction="BUY",
        entry_price=100.0,
        current_price=101.30,  # +1.30R (risk = 1.0)
        initial_stop_loss=99.0,
        current_stop_loss=99.0,
        tp1_price=101.45,
        tp2_price=103.20,
        mfe_r=1.30,
        atr_val=0.70,
        hold_bars=22.0,  # >= 18 bars, but cur_r = +1.30R >= +0.20R -> MUST NOT CLOSE!
    )
    assert r_mid["action"] == "HOLD"
    assert r_mid["stop_loss"] == pytest.approx(99.0), "SL must stay dormant below +1.45R!"
    assert r_mid["tp1_hit"] is False

    # 1B. At +0.35R on bar 20 (developing winner `cur_r >= +0.20R`, even with `mfe_r = 0.38 < 0.45`) -> MUST NOT CLOSE!
    r_dev_win = manage_quant_v10_open_position(
        direction="BUY",
        entry_price=100.0,
        current_price=100.35,  # +0.35R >= +0.20R
        initial_stop_loss=99.0,
        current_stop_loss=99.0,
        tp1_price=101.45,
        tp2_price=103.20,
        mfe_r=0.38,
        atr_val=0.70,
        hold_bars=20.0,
    )
    assert r_dev_win["action"] == "HOLD", "Profitable developing trade (cur_r >= +0.20R) must NEVER be cut at bar 18+!"

    # 1C. Dead stagnant loser on bar 18 (`mfe_r = 0.25 < 0.45` and `cur_r = -0.35 <= +0.10R`) -> CUT IMMEDIATELY!
    r_dead_loser = manage_quant_v10_open_position(
        direction="BUY",
        entry_price=100.0,
        current_price=99.65,  # -0.35R
        initial_stop_loss=99.0,
        current_stop_loss=99.0,
        tp1_price=101.45,
        tp2_price=103.20,
        mfe_r=0.25,
        atr_val=0.70,
        hold_bars=18.0,
    )
    assert r_dead_loser["action"] == "CLOSE"
    assert r_dead_loser["exit_reason"] == "VERTICAL_STAGNATION"

    # 1D. At +1.46R -> 25% partial profit, SL locked at Entry + 0.25R (100.25), and 3.0x ATR Chandelier armed!
    r_tp1 = manage_quant_v10_open_position(
        direction="BUY",
        entry_price=100.0,
        current_price=101.48,
        initial_stop_loss=99.0,
        current_stop_loss=99.0,
        tp1_price=101.45,
        tp2_price=103.20,
        mfe_r=1.48,
        atr_val=0.35,
        hold_bars=10.0,
    )
    assert r_tp1["scale_tp1"] is True
    assert r_tp1["scale_tp1_fraction"] == pytest.approx(0.25)
    assert r_tp1["stop_loss"] >= 100.25
    assert r_tp1["trailing_active"] is True

    # 1E. Simulate Triple-Barrier Outcome: developing slow swing winner (`+0.35R` at bar 18, reaching `TP2 = +3.2R` at bar 28)
    # vs dead stagnant loser (`-0.38R` at bar 18) -> realized R:R >= 1.45!
    n = 45
    opens_w = np.full(n, 100.0)
    closes_w = np.linspace(100.0, 103.5, n)  # steady climb: ~+0.78R by bar 10, +1.48R by bar 19, +3.20R by bar 39
    highs_w = closes_w + 0.12
    lows_w = closes_w - 0.15
    lows_w[0] = 99.8
    atr_arr = np.full(n, 0.55)
    er_arr = np.full(n, 0.42)

    out_win = simulate_triple_barrier_outcome(
        entry_idx=0,
        side=1,
        opens=opens_w,
        highs=highs_w,
        lows=lows_w,
        closes=closes_w,
        atr14=atr_arr,
        er20=er_arr,
        sl_dist=1.0,
        tp1_dist=1.45,
        tp2_dist=3.20,
        max_hold_bars=16,  # even with nominal 16-bar cap, profitable winner MUST keep breathing to TP2!
        roundtrip_fee_rate=0.0001,
    )
    assert out_win["barrier_hit"] == "UPPER_TP2"
    assert out_win["net_realized_r"] >= 2.60  # 0.25 * 1.45 + 0.75 * 3.20 = +2.76R!

    opens_l = np.full(n, 100.0)
    closes_l = np.full(n, 99.62)  # stagnant at -0.38R, never reaches -1.00R SL or +0.45R MFE
    highs_l = np.full(n, 100.20)
    lows_l = np.full(n, 99.45)
    out_stag = simulate_triple_barrier_outcome(
        entry_idx=0,
        side=1,
        opens=opens_l,
        highs=highs_l,
        lows=lows_l,
        closes=closes_l,
        atr14=atr_arr,
        er20=er_arr,
        sl_dist=1.0,
        tp1_dist=1.45,
        tp2_dist=3.20,
        max_hold_bars=36,
        roundtrip_fee_rate=0.0001,
    )
    assert out_stag["barrier_hit"] == "VERTICAL_STAGNATION"
    assert -0.55 <= out_stag["net_realized_r"] <= -0.25

    realized_rr = out_win["net_realized_r"] / abs(out_stag["net_realized_r"])
    assert realized_rr >= 1.55


def test_beat_the_raw_baseline_gate_and_momentum_winner_preservation() -> None:
    from app.brain.meta_learner import MetaLabelingFilter
    from app.brain.triple_barrier import apply_v10_meta_label_filter_batch, fit_purged_embargo_meta_labeler
    from app.quant.alpha_v10 import QUANT_V10_FEATURE_NAMES

    # 2A. Verify high-momentum breakout winners (`signed_body_to_atr=1.8`, `rvol_20=2.3`, `kaufman_er_20=0.55`)
    # are NEVER dropped in `SURGICAL_TAIL_ONLY`, while explicit structural traps ARE dropped!
    breakout_winners = [
        {
            "id": f"mom-win-{k}",
            "symbol": "BTC/USDT",
            "confluence_score": 71.0,
            "hurst_proxy": 0.54,
            "kaufman_er_20": 0.52,
            "rvol_20": 2.25,
            "signed_body_to_atr": 1.85,
            "taker_cvd_zscore": 1.40,
            "cost_to_atr_ratio": 0.04,
            "pnl_r": 2.85,
        }
        for k in range(11)
    ]
    structural_traps = [
        {
            "id": "fee-trap",
            "symbol": "DOGE/USDT",
            "confluence_score": 64.0,
            "hurst_proxy": 0.56,
            "kaufman_er_20": 0.34,
            "cost_to_atr_ratio": 0.29,  # (a) > 0.22 fee trap
            "pnl_r": -0.95,
        },
        {
            "id": "funding-oi-trap",
            "symbol": "SOL/USDT",
            "confluence_score": 65.0,
            "hurst_proxy": 0.55,
            "kaufman_er_20": 0.33,
            "cost_to_atr_ratio": 0.05,
            "funding_crowding_z": 2.35,  # (b) crowded opposing Funding + OI trap
            "oi_delta_pct": 2.10,
            "pnl_r": -1.00,
        },
        {
            "id": "dead-chop-trap",
            "symbol": "EURUSD",
            "confluence_score": 63.0,
            "hurst_proxy": 0.49,  # (c) 0.45 <= hurst <= 0.53 & er < 0.20
            "kaufman_er_20": 0.14,
            "cost_to_atr_ratio": 0.04,
            "pnl_r": -0.88,
        },
    ]

    mf_uncalibrated = MetaLabelingFilter()
    mf_uncalibrated.trained_samples = 45  # < 150 -> SURGICAL_TAIL_ONLY (`ml_veto_enabled == False`)
    res = apply_v10_meta_label_filter_batch([*breakout_winners, *structural_traps], mf_uncalibrated)
    kept_ids = {r["id"] for r in res["kept_setups"]}
    blocked_ids = {r["id"] for r in res["blocked_setups"]}

    for k in range(11):
        assert f"mom-win-{k}" in kept_ids, "High-momentum breakout winner must NEVER be pruned!"
    assert {"fee-trap", "funding-oi-trap", "dead-chop-trap"}.issubset(blocked_ids)
    for r in res["kept_setups"]:
        assert 0.85 <= float(r["ml_stake_tilt"]) <= 1.20

    # 2B. Verify `Beat-The-Raw-Baseline` OOS Gate on noisy ML data:
    # When noisy features cannot beat Raw Net_R & PF+0.05 on Purged Validation, `ml_veto_enabled` MUST stay False
    # and validation `oos_meta_pf >= oos_raw_pf` & `val_ml_net_r >= val_raw_net_r` (Do-No-Harm)!
    rng = np.random.default_rng(102)
    events = []
    for idx in range(180):
        won = idx % 2 == 0
        feats = {name: float(rng.normal(0.0, 0.5)) for name in QUANT_V10_FEATURE_NAMES}
        feats["hurst_proxy"] = 0.57
        feats["kaufman_er_20"] = 0.36
        feats["cost_to_atr_ratio"] = 0.04
        events.append(
            {
                "symbol": "XAUUSD",
                "signal_idx": idx * 4,
                "entry_idx": idx * 4 + 1,
                "exit_idx": idx * 4 + 3,
                "entry_time": 1_730_000_000 + idx * 3600,
                "exit_time": 1_730_000_000 + idx * 3600 + 1800,
                "pnl_r": 1.95 if won else -0.80,
                "outcome": 1 if won else 0,
                "source": "BOOTCAMP_V10",
                "features": feats,
            }
        )
    fit_out = fit_purged_embargo_meta_labeler(events, embargo_bars=10)
    assert float(fit_out["val_ml_net_r"]) >= float(fit_out["val_raw_net_r"]) - 1e-6
    assert float(fit_out["oos_meta_pf"]) >= float(fit_out["oos_raw_pf"]) - 1e-6


def test_cluster_cap_2loss_pair_breaker_1pct_sizing_and_zero_lookahead() -> None:
    from app.backtest.blind_engine import (
        BlindBacktestConfig,
        _aggregate_portfolio_ledger,
        evaluate_blind_bar_step,
        resolve_target_symbols,
        run_blind_backtest_pair,
    )
    from app.market.instruments import get_instrument
    from app.quant.alpha_v10 import get_correlation_cluster

    assert get_correlation_cluster("BTC/USDT") == "CRYPTO_MAJOR_ALT"
    assert get_correlation_cluster("SOL/USDT") == "CRYPTO_MAJOR_ALT"
    assert get_correlation_cluster("XAUUSD") == "METALS"
    assert get_correlation_cluster("EURUSD") == "FX_USD"
    assert get_correlation_cluster("NAS100") == "INDICES_TECH"

    # 3A. Correlation Cluster Cap (`max_per_cluster = 1`, `max_total_open = 3`) + 1.0% ($1.00) Stop-Distance Sizing!
    # 4 trades trigger on the exact same bar `entry_time = 1000`: 3 correlated cryptos + 1 Gold + 1 FX
    same_bar_outputs = [
        {
            "symbol": sym,
            "display_name": sym,
            "asset_class": get_instrument(sym).asset_class,
            "bars_blind": 200,
            "blind_start_time": 900,
            "trades": [
                {
                    "symbol": sym,
                    "display_name": sym,
                    "asset_class": get_instrument(sym).asset_class,
                    "decimals": 2,
                    "direction": "BUY",
                    "engine": "SMC_ICT",
                    "confluence_score": sc,
                    "ml_prob_pct": 62.0,
                    "expected_value_r": 0.35,
                    "kelly_mult": 1.0,
                    "entry_time": 1000,
                    "exit_time": 2800,
                    "entry_price": ep,
                    "exit_price": ep * 0.98,
                    "stop_loss": ep * 0.98,
                    "final_stop_loss": ep * 0.98,
                    "tp1": ep * 1.03,
                    "tp2": ep * 1.06,
                    "risk_px": ep * 0.02,  # 2% stop width -> without 1% normalization this would lose -$1.50..-$9.00!
                    "fee_rate": 0.0004,
                    "friction_r": 0.03,
                    "gross_r": -0.98,
                    "fee_r": 0.02,
                    "pnl_r": -1.00,
                    "mfe_r": 0.2,
                    "mae_r": 1.0,
                    "tp1_hit": False,
                    "close_reason": "STOP_LOSS",
                    "close_reason_tr": "Zarar Kes",
                    "regime": "TREND",
                    "regime_tr": "Trend",
                    "session": "NY",
                    "session_tr": "NY",
                    "utc_hour": 14,
                }
            ],
        }
        for sym, sc, ep in [
            ("BTC/USDT", 78.0, 90000.0),  # Highest-score crypto -> MUST win the single CRYPTO_MAJOR_ALT slot!
            ("ETH/USDT", 72.0, 3100.0),   # Blocked by cluster cap!
            ("SOL/USDT", 69.0, 190.0),    # Blocked by cluster cap!
            ("XAUUSD", 75.0, 2650.0),     # Wins METALS slot!
            ("EURUSD", 71.0, 1.0800),     # Wins FX_USD slot!
            ("NAS100", 66.0, 20500.0),    # Blocked by `max_total_open = 3`!
        ]
    ]
    cfg = BlindBacktestConfig(starting_capital_usd=100.0, max_concurrent_trades=3)
    agg = _aggregate_portfolio_ledger(same_bar_outputs, cfg)
    exec_syms = [t["symbol"] for t in agg["trades"]]
    assert len(exec_syms) == 3
    assert "BTC/USDT" in exec_syms
    assert "ETH/USDT" not in exec_syms
    assert "SOL/USDT" not in exec_syms
    assert "XAUUSD" in exec_syms
    assert "EURUSD" in exec_syms

    # Verify exact 1.0% ($1.00 per $100 equity) stop-distance sizing & Max DD < 8.0% even when all 3 stop out!
    first_risk = float(agg["trades"][0]["risk_usd"])
    assert 0.85 <= first_risk <= 1.20
    assert float(agg["summary"]["max_drawdown_pct"]) < 8.0

    # 3B. Verify `TOP_12_PROFITABLE_REGIME` resolves 12 high-efficiency pairs + UI & router `bt-qv10-` tags!
    top12 = resolve_target_symbols(BlindBacktestConfig(scope_preset="TOP_12_PROFITABLE_REGIME"))
    assert len(top12) == 12
    assert "XAUUSD" in top12 and "BTC/USDT" in top12

    repo_root = Path(__file__).resolve().parents[2]
    router_py = (repo_root / "backend" / "app" / "backtest" / "router.py").read_text(encoding="utf-8")
    bt_tsx = (repo_root / "frontend" / "src" / "components" / "test" / "BacktestLabView.tsx").read_text(encoding="utf-8")
    assert "make_backtest_job_id(" in router_py  # SSOT version-tagged job ids (`bt-v12_0-...`)
    assert "bt-qv9-" not in router_py
    assert "🏆 En Güçlü Kârlı Rejim Havuzu (Dinamik Top 12/80)" in bt_tsx

    # 3C. Fast `2-Loss` (`64-bar`) Pair Breaker & Strict `0-Lookahead` Prefix Invariance
    spec_xau = get_instrument("XAUUSD")
    from app.backtest.blind_engine import build_deterministic_fallback_candles

    det_bars = build_deterministic_fallback_candles(spec_xau, "15m", count=340)
    chop_cfg = BlindBacktestConfig(
        min_confluence_score=45.0,
        min_adx=12.0,
        max_chop=70.0,
        require_mtf_alignment=False,
        supertrend_enabled=False,
        use_vwap_filter=False,
        block_dead_hours=False,
        tp1_rr=3.5,
        tp2_rr=4.0,
        sl_atr_mult=0.55,  # Tight SL forces 2 consecutive losses quickly to test the 64-bar breaker!
        cooldown_bars=1,
        enable_pair_circuit_breaker=True,
    )
    chop_res = run_blind_backtest_pair(det_bars, spec_xau, chop_cfg, blind_start_idx=40)
    tr_list = chop_res["trades"]
    consec = 0
    for idx_t, tr in enumerate(tr_list):
        if float(tr["pnl_r"]) < 0.0:
            consec += 1
        else:
            consec = 0
        if consec == 2 and idx_t + 1 < len(tr_list):
            gap_bars = int(tr_list[idx_t + 1]["entry_bar_idx"]) - int(tr["exit_bar_idx"])
            assert gap_bars >= 64, f"Expected >= 64-bar bench after 2 consecutive losses, got {gap_bars}"
            consec = 0

    pair_res = run_blind_backtest_pair(det_bars[:260], spec_xau, BlindBacktestConfig(ml_blind_mode="STRICT_FROZEN_PRIOR"), blind_start_idx=90)
    step_150 = evaluate_blind_bar_step(det_bars[:151], spec_xau, BlindBacktestConfig(ml_blind_mode="STRICT_FROZEN_PRIOR"), blind_start_idx=90)
    in_full = pair_res["step_decisions"].get(150)
    if in_full is not None:
        assert step_150["has_signal"] is True
        assert step_150["direction"] == in_full["direction"]
        assert step_150["confluence_score"] == pytest.approx(in_full["confluence_score"], abs=1e-4)
    else:
        assert step_150["has_signal"] is False
