"""
Mathematical Zero-Lookahead Invariance, Conservative Intra-Bar Physics,
and End-to-End `/api/backtest/*` Studio v3 Tests.
"""

from __future__ import annotations

import copy
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.backtest.blind_engine import (
    BlindBacktestConfig,
    _resolve_intrabar_hit,
    build_deterministic_fallback_candles,
    compute_causal_features_matrix,
    evaluate_blind_bar_step,
    run_blind_backtest_pair,
)
from app.backtest.router import router as backtest_router
from app.market.instruments import get_instrument


def test_mathematical_zero_lookahead_invariance_500_bars() -> None:
    """
    MATHEMATICAL ZERO-LOOKAHEAD PROOF:
    At steps `t = 150, 250, 350` on a 500-bar OHLCV series:
    1. Evaluate `evaluate_blind_bar_step(candles[: t + 1], ...)` where `candles[t + 1:]`
       is completely deleted from RAM.
    2. Mutate `candles[t + 1:]` into extreme 10x fake pumps and 90% flash crashes,
       and run `compute_causal_features_matrix` + `run_blind_backtest_pair` on all 500 bars.
    3. Assert 100% bit-for-bit equality across ALL causal features, ML probability,
       confluence score, direction, SL, TP1, and TP2 at step `t`!
    """
    spec = get_instrument("XAUUSD")
    base_candles = build_deterministic_fallback_candles(spec, timeframe="15m", count=500)
    cfg = BlindBacktestConfig(
        mode_ui="ADVANCED",
        selected_symbol="XAUUSD",
        timeframe="15m",
        ml_blind_mode="STRICT_FROZEN_PRIOR",
        min_confluence_score=45.0,
        min_ml_prob_pct=40.0,
    )
    blind_start = 110

    for t in (150, 250, 350):
        # 1. Pure truncated slice (future deleted from RAM)
        truncated_slice = copy.deepcopy(base_candles[: t + 1])
        step_truncated = evaluate_blind_bar_step(
            candles_slice=truncated_slice,
            spec=spec,
            cfg=cfg,
            blind_start_idx=blind_start,
        )

        # 2. Mutate EVERY future candle `t + 1 .. 499` with extreme 10x pumps & 90% crashes
        mutated_full = copy.deepcopy(base_candles)
        for fut_idx in range(t + 1, 500):
            if fut_idx % 2 == 0:
                mutated_full[fut_idx]["open"] = 25000.0
                mutated_full[fut_idx]["high"] = 32000.0
                mutated_full[fut_idx]["low"] = 24000.0
                mutated_full[fut_idx]["close"] = 30000.0
                mutated_full[fut_idx]["volume"] = 9999999.0
            else:
                mutated_full[fut_idx]["open"] = 250.0
                mutated_full[fut_idx]["high"] = 290.0
                mutated_full[fut_idx]["low"] = 180.0
                mutated_full[fut_idx]["close"] = 200.0
                mutated_full[fut_idx]["volume"] = 1.0

        feat_mutated = compute_causal_features_matrix(mutated_full, spec, cfg)
        pair_mutated = run_blind_backtest_pair(
            candles=mutated_full,
            spec=spec,
            cfg=cfg,
            blind_start_idx=blind_start,
        )

        # Bit-for-bit causal indicator & closed-HTF equality at index `t`
        assert step_truncated["ema_fast"] == float(feat_mutated["ema_fast"][t])
        assert step_truncated["ema_slow"] == float(feat_mutated["ema_slow"][t])
        assert step_truncated["atr14"] == float(feat_mutated["atr14"][t])
        assert step_truncated["adx14"] == float(feat_mutated["adx14"][t])
        assert step_truncated["chop14"] == float(feat_mutated["chop14"][t])
        assert step_truncated["rsi14"] == float(feat_mutated["rsi14"][t])
        assert step_truncated["htf_trend"] == float(feat_mutated["htf_trend"][t])

        # Signal & ML decision bit-for-bit equality at index `t`
        decision_in_full = pair_mutated["step_decisions"].get(t)
        if step_truncated["has_signal"]:
            assert decision_in_full is not None
            assert step_truncated["direction"] == decision_in_full["direction"]
            assert step_truncated["confluence_score"] == decision_in_full["confluence_score"]
            assert step_truncated["ml_prob_pct"] == decision_in_full["ml_prob_pct"]
            assert step_truncated["entry_ref"] == decision_in_full["entry_ref"]
            assert step_truncated["stop_loss_ref"] == decision_in_full["stop_loss_ref"]
            assert step_truncated["tp1_ref"] == decision_in_full["tp1_ref"]
            assert step_truncated["tp2_ref"] == decision_in_full["tp2_ref"]
        else:
            assert decision_in_full is None


def test_conservative_sl_first_vs_ohlc_proximity_tie_breaker() -> None:
    """
    Verifies that when a volatile candle's `[low, high]` touches BOTH `SL` and `TP`:
    - `CONSERVATIVE_SL_FIRST` strictly resolves to `"SL"` (zero Win-Rate inflation).
    - `OHLC_PROXIMITY` resolves to whichever level is closer to `bar_open`.
    """
    # BUY trade: open=104 (closer to TP=105 than SL=98), candle spans [97, 106] touching both!
    hit_conservative = _resolve_intrabar_hit(
        direction=1,
        bar_open=104.0,
        bar_high=106.0,
        bar_low=97.0,
        sl_px=98.0,
        tp_px=105.0,
        tie_breaker="CONSERVATIVE_SL_FIRST",
    )
    assert hit_conservative == "SL"

    hit_proximity = _resolve_intrabar_hit(
        direction=1,
        bar_open=104.0,
        bar_high=106.0,
        bar_low=97.0,
        sl_px=98.0,
        tp_px=105.0,
        tie_breaker="OHLC_PROXIMITY",
    )
    assert hit_proximity == "TP"


def test_backtest_router_latest_ab_compare_replay_and_exports() -> None:
    """
    End-to-end verification of `/api/backtest/latest`, `/api/backtest/run?wait=true`,
    A/B AI-On vs AI-Off comparison, Replay candles endpoint, and CSV/TXT downloads.
    """
    test_app = FastAPI()
    test_app.include_router(backtest_router)
    client = TestClient(test_app)

    # 1. Cold-load `/api/backtest/latest` must NEVER return `pairs_evaluated == 0`
    r_latest = client.get("/api/backtest/latest?symbol=XAUUSD")
    assert r_latest.status_code == 200
    latest_body = r_latest.json()
    assert latest_body["status"] == "COMPLETED"
    latest_res = latest_body["result"]
    assert latest_res["summary"]["pairs_evaluated"] >= 6
    assert latest_res["summary"]["bars_scanned_total"] > 200
    assert latest_res["audit_seal"]["zero_lookahead_verified"] is True
    assert len(latest_res["equity_curve"]) >= 1
    assert len(latest_res["replay"]["candles"]) >= 50

    # 2. Custom Advanced Rule Builder run with A/B AI Comparison & 2x Stress Cost Profile
    r_run = client.post(
        "/api/backtest/run?wait=true",
        json={
            "mode_ui": "ADVANCED",
            "scope_preset": "CUSTOM",
            "selected_symbol": "BTC/USDT",
            "symbols": ["BTC/USDT", "XAUUSD"],
            "strategy_source": "AB_COMPARE",
            "compare_ab": True,
            "timeframe": "15m",
            "lookback_days": 30,
            "ml_blind_mode": "EXPANDING_WALK_FORWARD",
            "starting_capital_usd": 100.0,
            "sizing_mode": "FIXED_USD",
            "stake_usd": 25.0,
            "leverage": 3,
            "min_confluence_score": 52.0,
            "min_ml_prob_pct": 48.0,
            "cost_profile": "STRESS_2X",
            "intrabar_tie_breaker": "CONSERVATIVE_SL_FIRST",
        },
    )
    assert r_run.status_code == 200
    run_env = r_run.json()
    job_id = run_env["job_id"]
    res = run_env["result"]
    assert res["summary"]["pairs_evaluated"] == 2
    assert res["ab_comparison"] is not None
    assert res["ab_comparison"]["enabled"] is True
    assert "net_profit_usd_delta" in res["ab_comparison"]["deltas"]

    # 3. Replay candles switch endpoint
    r_rep = client.get(f"/api/backtest/replay-candles?job_id={job_id}&symbol=XAUUSD")
    assert r_rep.status_code == 200
    assert r_rep.json()["symbol"] == "XAUUSD"
    assert len(r_rep.json()["candles"]) >= 50

    # 4. CSV & TXT Export downloads
    r_csv = client.get(f"/api/backtest/export/{job_id}.csv")
    assert r_csv.status_code == 200
    assert "attachment" in r_csv.headers.get("content-disposition", "")
    assert "Parite" in r_csv.text

    r_txt = client.get(f"/api/backtest/export/{job_id}.txt")
    assert r_txt.status_code == 200
    assert "ZERO-LOOKAHEAD" in r_txt.text
