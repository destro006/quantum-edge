"""
Targeted Regression Suite:
1. Universal `NaN` / `Inf` Immunity across `SGDClassifier`, `StandardScaler`, `OnlineMetaLearner`,
   `HistGradientBoostingClassifier`, and `blind_engine` Walk-Forward runs (`0` `ValueError: Input X contains NaN`),
   plus Bootcamp `pairs_scanned` / `bars_scanned` persistence across container restarts.
2. Closed-candle structural click direction inference (`BUY` on 4 bullish green candles breaking above `EMA21/EMA50`,
   strict `SL < clicked_entry < TP1 < TP2`, counter-trend flip warning, and strict UI separation between
   `draftClickPlan` and confirmed live signals).
"""

from __future__ import annotations

import math
import pathlib
import time

import numpy as np
import pytest

from app.backtest.blind_engine import (
    BlindBacktestConfig,
    SandboxBlindMLState as CausalOnlineMetaLearner,
    run_blind_portfolio_backtest,
)
from app.brain.deep_bootcamp import DeepHistoricalBootcampService
from app.brain.meta_learner import OnlineMetaLearner, brain_service
from app.brain.worker_pool import _fit_base_model, _raw_proba
from app.personal.click_trade_ai import compute_clicked_chart_ai_levels
from app.quant.alpha_v9 import (
    QUANT_V9_FEATURE_NAMES,
    compute_causal_quant_v9_arrays,
    compute_qlib20_vector_at,
    ensure_finite_matrix,
    row_to_qlib20_vector,
)


def _make_trending_candles(n: int = 180, start_px: float = 2600.0, tf_sec: int = 900) -> list[dict]:
    now_bucket = (int(time.time()) // tf_sec) * tf_sec
    t0 = now_bucket - n * tf_sec
    bars = []
    px = start_px
    for i in range(n):
        wave = math.sin(i / 9.0) * 4.5 + (0.85 if (i % 45) < 28 else -0.65)
        o = px
        c = max(50.0, o + wave)
        h = max(o, c) + 1.8
        l = min(o, c) - 1.6
        bars.append(
            {
                "time": t0 + i * tf_sec,
                "open": round(o, 2),
                "high": round(h, 2),
                "low": round(l, 2),
                "close": round(c, 2),
                "volume": 1200.0 + (i % 11) * 140.0,
            }
        )
        px = c
    return bars


@pytest.mark.asyncio
async def test_nan_and_inf_immunity_across_sgd_online_meta_learner_and_blind_backtest() -> None:
    # 1. Verify Qlib vector extraction encodes missing vs present derivatives without ANY NaN/Inf
    bars = _make_trending_candles(90)
    times = np.array([b["time"] for b in bars], dtype=np.int64)
    opens = np.array([b["open"] for b in bars], dtype=np.float64)
    highs = np.array([b["high"] for b in bars], dtype=np.float64)
    lows = np.array([b["low"] for b in bars], dtype=np.float64)
    closes = np.array([b["close"] for b in bars], dtype=np.float64)
    vols = np.array([b["volume"] for b in bars], dtype=np.float64)

    q9_missing_deriv = compute_causal_quant_v9_arrays(times, opens, highs, lows, closes, vols)
    vec_missing = compute_qlib20_vector_at(70, opens, closes, q9_missing_deriv, 1, 0.5, 2.4, 14)
    assert len(vec_missing) == len(QUANT_V9_FEATURE_NAMES) == 30
    assert np.all(np.isfinite(vec_missing)), "No NaN or Inf may ever leave compute_qlib20_vector_at!"

    idx_has_oi = QUANT_V9_FEATURE_NAMES.index("has_oi_data")
    idx_oi = QUANT_V9_FEATURE_NAMES.index("oi_delta_pct")
    assert vec_missing[idx_has_oi] == 0.0 and vec_missing[idx_oi] == 0.0

    row_with_nan = {
        "symbol": "BTCUSDT",
        "hurst_proxy": float("nan"),
        "kaufman_er_20": float("inf"),
        "oi_delta_pct": float("nan"),
        "funding_crowding_z": float("-inf"),
    }
    vec_from_nan_row = row_to_qlib20_vector(row_with_nan)
    assert len(vec_from_nan_row) == 30
    assert all(math.isfinite(v) for v in vec_from_nan_row)

    row_live_flat_oi = {"symbol": "BTCUSDT", "oi_delta_pct": 0.0, "funding_crowding_z": 0.0}
    vec_live_flat = row_to_qlib20_vector(row_live_flat_oi)
    assert vec_live_flat[idx_has_oi] == 1.0 and vec_live_flat[idx_oi] == 0.0

    # 2. Direct NaN & Inf injection into `CausalOnlineMetaLearner` (`SGDClassifier.partial_fit` + `predict_proba`)
    causal_sgd = CausalOnlineMetaLearner(mode="EVOLVING_WALK_FORWARD_WITH_OOS_PROOF", symbol="BTCUSDT")
    rng = np.random.default_rng(42)
    dirty_batch = []
    for i in range(10):
        v = rng.normal(0.0, 1.0, size=30)
        v[0] = np.nan
        v[26] = np.nan
        v[27] = np.inf if i % 2 == 0 else -np.inf
        dirty_batch.append(v)
    causal_sgd.fit_batch(dirty_batch, [i % 2 for i in range(10)], [1] * 10)

    dirty_single = rng.normal(0.0, 1.0, size=30)
    dirty_single[[3, 15, 26, 27]] = [np.nan, np.inf, np.nan, -np.inf]
    causal_sgd.record_closed_trade(dirty_single, won=1, reg_code=1, utc_hour=13, net_r=float("nan"))
    prob_pct, cal_score = causal_sgd.predict_prob_pct(dirty_single, base_score=72.0, reg_code=1, utc_hour=13)
    assert math.isfinite(prob_pct) and 5.0 <= prob_pct <= 95.0
    assert math.isfinite(cal_score)

    # 3. Direct NaN & Inf injection into `worker_pool` SGDClassifier + StandardScaler AND HistGradientBoosting
    X_dirty = rng.normal(0.0, 1.0, size=(36, 30))
    X_dirty[:, 26] = np.nan
    X_dirty[0, 5] = np.inf
    X_dirty[1, 8] = -np.inf
    y_bin = np.array([i % 2 for i in range(36)], dtype=int)
    w_dirty = np.ones(36, dtype=np.float64)
    w_dirty[0] = np.nan

    clf_sgd, sc_sgd = _fit_base_model("SGDClassifier", X_dirty, y_bin, w_dirty)
    preds_sgd = _raw_proba(clf_sgd, sc_sgd, X_dirty)
    assert np.all(np.isfinite(preds_sgd))

    clf_hgb, sc_hgb = _fit_base_model("HistGradientBoosting", X_dirty, y_bin, w_dirty)
    preds_hgb = _raw_proba(clf_hgb, sc_hgb, X_dirty)
    assert np.all(np.isfinite(preds_hgb))

    # 4. `OnlineMetaLearner` (`MetaLabelingFilter`) fit & batch inference with NaN/Inf lessons
    ml = OnlineMetaLearner()
    lessons_nan = [
        {
            "symbol": "ETHUSDT",
            "entry_time": 1_700_000_000 + i * 900,
            "exit_time": 1_700_000_000 + i * 900 + 1800,
            "entry_idx": i * 2,
            "exit_idx": i * 2 + 2,
            "pnl_r": 1.8 if i % 2 == 0 else -1.0,
            "outcome": 1 if i % 2 == 0 else 0,
            "hurst_proxy": float("nan") if i % 5 == 0 else (0.62 if i % 2 == 0 else 0.41),
            "kaufman_er_20": float("inf") if i % 7 == 0 else (0.48 if i % 2 == 0 else 0.16),
            "oi_delta_pct": float("nan"),
            "funding_crowding_z": float("nan"),
        }
        for i in range(40)
    ]
    fit_res = ml.fit_sync(lessons_nan)
    assert fit_res["samples"] == 40
    out_probs = ml.predict_prob_batch([row_with_nan, row_live_flat_oi])
    assert len(out_probs) == 2 and all(math.isfinite(p) for p in out_probs)

    # 5. End-to-end `run_blind_portfolio_backtest` (`EVOLVING_WALK_FORWARD_WITH_OOS_PROOF`) without OI/Funding -> 0 NaN crash!
    cfg = BlindBacktestConfig(
        scope_preset="SELECTED_PAIR",
        selected_symbol="XAUUSD",
        timeframe="15m",
        persist_lessons_to_brain=False,
    )
    bt_res = await run_blind_portfolio_backtest(
        cfg=cfg,
        allow_network=False,
        candles_override={"XAUUSD": _make_trending_candles(240)},
    )
    assert "summary" in bt_res
    assert int(bt_res["summary"]["bars_scanned_total"]) > 0


def test_bootcamp_telemetry_persists_pairs_and_bars_scanned_after_restart() -> None:
    svc = DeepHistoricalBootcampService()
    prev_completed = brain_service.v9_bootcamp_completed
    prev_samples = brain_service.v9_bootcamp_samples
    prev_exam = dict(getattr(brain_service, "bootcamp_last_exam", {}) or {})
    try:
        brain_service.v9_bootcamp_completed = True
        brain_service.v9_bootcamp_samples = 2350
        brain_service.bootcamp_last_exam = {
            "pairs_scanned": 80,
            "bars_scanned": 148_500,
            "pairs_examined": 80,
        }
        # Simulate fresh container state (`IDLE` with `0` counters in RAM)
        assert svc._state["pairs_scanned"] == 0
        st = svc.get_status()
        assert st["status"] == "COMPLETED"
        assert st["pairs_scanned"] == 80
        assert st["scanned_pairs"] == 80
        assert st["bars_scanned"] == 148_500
        assert st["scanned_candles"] == 148_500
    finally:
        brain_service.v9_bootcamp_completed = prev_completed
        brain_service.v9_bootcamp_samples = prev_samples
        brain_service.bootcamp_last_exam = prev_exam


@pytest.mark.asyncio
async def test_click_trade_ai_bullish_candles_recommend_buy_and_overlay_separates_draft_plan() -> None:
    # Build 30 downtrend/flat bars followed by 4 strong green bullish closed candles breaking above EMA21 & EMA50,
    # PLUS a live unclosed forming candle with a red dip to prove closed-bar anti-repaint stability!
    tf_sec = 900
    now_bucket = (int(time.time()) // tf_sec) * tf_sec
    candles = []
    px = 2660.0
    for i in range(32):
        t_bar = now_bucket - (36 - i) * tf_sec
        o = px
        c = px - 0.8 if i < 20 else px + 0.15
        candles.append(
            {
                "time": t_bar,
                "open": round(o, 2),
                "high": round(max(o, c) + 1.1, 2),
                "low": round(min(o, c) - 1.1, 2),
                "close": round(c, 2),
                "volume": 950.0,
            }
        )
        px = c

    # 4 consecutive bullish green closed candles surging above EMA21 & EMA50
    for j in range(4):
        t_bar = now_bucket - (4 - j) * tf_sec
        o = px
        c = o + 6.5
        candles.append(
            {
                "time": t_bar,
                "open": round(o, 2),
                "high": round(c + 1.0, 2),
                "low": round(o - 0.6, 2),
                "close": round(c, 2),
                "volume": 2400.0,
            }
        )
        px = c

    # Unclosed forming candle (`time == now_bucket`) pulling back slightly
    candles.append(
        {
            "time": now_bucket,
            "open": round(px, 2),
            "high": round(px + 0.5, 2),
            "low": round(px - 3.0, 2),
            "close": round(px - 2.2, 2),
            "volume": 400.0,
        }
    )

    clicked_entry = round(px - 1.0, 2)
    res = await compute_clicked_chart_ai_levels(
        symbol="XAUUSD",
        clicked_entry_price=clicked_entry,
        timeframe="15m",
        stake_usd=25.0,
        leverage=3,
        candles=candles,
    )

    assert res["ai_recommended_direction"] == "BUY", f"Expected BUY on 4 green breakout candles, got {res}"
    act = res["active"]
    assert act["direction"] == "BUY"
    assert act["sl_price"] < clicked_entry < act["tp1_price"] < act["tp2_price"]
    assert not (res["ai_confidence_pct"] == 62.0 and act["net_rr"] == 1.22)
    assert res["is_counter_trend"] is False

    # Verify manual direction flip (`AL <-> SAT`) mirrors TP/SL and flags counter-trend honestly
    flipped = await compute_clicked_chart_ai_levels(
        symbol="XAUUSD",
        clicked_entry_price=clicked_entry,
        timeframe="15m",
        preferred_direction="SELL",
        stake_usd=25.0,
        leverage=3,
        candles=candles,
    )
    assert flipped["ai_recommended_direction"] == "BUY"
    assert flipped["active"]["direction"] == "SELL"
    assert flipped["active"]["tp2_price"] < flipped["active"]["tp1_price"] < clicked_entry < flipped["active"]["sl_price"]
    assert flipped["is_counter_trend"] is True
    assert "Trend Tersi Seçim" in flipped["rationale_tr"]

    # Verify frontend source contract: `draftClickPlan` never routes into live `activeOverlaySetup`
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    overlay_src = (repo_root / "frontend" / "src" / "components" / "ChartSignalOverlay.tsx").read_text(encoding="utf-8")
    pchart_src = (repo_root / "frontend" / "src" / "components" / "personal" / "PersonalChart.tsx").read_text(encoding="utf-8")
    assert "SEÇİLEN GİRİŞ PLANI" in overlay_src
    assert "Yönü Çevir: AL ↔ SAT" in overlay_src
    assert "draftClickPlan={draftClickPlan}" in pchart_src
    assert "dist >= 4 || durationMs >= 250" in pchart_src
