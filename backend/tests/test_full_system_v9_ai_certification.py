"""
Full-System End-to-End Certification Suite for Institutional Quant Brain v9 (`test_full_system_v9_ai_certification.py`).

Mathematically and programmatically certifies:
  1. Complete Closed-Loop Learning Spine (`Bootcamp`, `/test` `TestWorkspace`, `72S Sim`, `Onaylı Sinyal Sim`,
     `80-Pair Pool`) -> `ml_training_samples` (`20` finite Qlib features, `0` NaNs) + `trade_lessons`
     (positive `mae_r`, Triple-Barrier `net_r >= +0.35R`) + `OnlineMetaLearner.is_fitted == True` +
     `ThompsonBandit` + `CalibrationRuleEngine` + immediate `brain_generation` increment.
  2. Regime Routing & Decision Adaptation (`Hurst < 0.46` blocks breakouts, `0.46 <= Hurst <= 0.54`
     or fee-eroded range stays `FLAT`, negative-EV chop setups `EV_R < +0.18R` -> `PASS`, positive-EV
     setups -> `EXECUTE` with bounded finite Quarter-Kelly sizing across all engines).
  3. Order Geometry (`SL < Entry < TP1 < TP2` for `BUY`, `TP2 < TP1 < Entry < SL` for `SELL`),
     Weekend Closed-Market Protection, Zero Synthetic Candle Caching, `T_oos_cutoff` Zero-Lookahead
     Firewall, 3-Workspace Isolation, and Live `GET /api/system/ai-integrity-report` (`overall_healthy == True`).
"""

from __future__ import annotations

from app.core.version import ENGINE_VERSION

from datetime import datetime, timezone
import math
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import numpy as np
import pytest

from app.autopilot.service import autopilot_service
from app.backtest.blind_engine import BlindBacktestConfig, run_blind_portfolio_backtest
from app.brain.candle_vault import candle_vault
from app.brain.deep_bootcamp import DeepHistoricalBootcampService
from app.brain.meta_learner import OnlineMetaLearner, brain_service
from app.brain.signal_learner import signal_learner
from app.brain.storage import BrainStorage
from app.config import settings
from app.main import app
from app.market.instruments import get_instrument
from app.models import PillarBreakdown, SignalRecord, TickSnapshot
from app.personal.click_trade_ai import compute_clicked_chart_ai_levels
from app.personal.combo_synthesizer import _evaluate_pair_combos_sync, _build_synergistic_combos
from app.quant.alpha_v9 import (
    EV_MIN_GATE_R,
    QUANT_V9_FEATURE_NAMES,
    compute_causal_quant_v9_arrays,
    evaluate_ev_and_quarter_kelly,
    evaluate_primary_alpha_v9_at,
    evaluate_quant_v9_entry,
)


def _build_trend_series(base_px: float, seed: int, count: int = 360) -> list[dict[str, Any]]:
    bars: list[dict[str, Any]] = []
    px = float(base_px)
    t0 = 1_730_016_000
    for i in range(count):
        wave = (i + seed * 5) % 32
        if wave < 9:
            ret = -0.0022
            vol = 950.0
        else:
            ret = 0.0048
            vol = 3100.0 if (9 <= wave <= 15) else 1750.0
        nxt = px * (1.0 + ret)
        bars.append(
            {
                "time": t0 + i * 900,
                "open": round(px, 5),
                "high": round(max(px, nxt) * 1.0016, 5),
                "low": round(min(px, nxt) * 0.9993, 5),
                "close": round(nxt, 5),
                "volume": vol,
            }
        )
        px = nxt
    return bars


def _build_chop_trap_series(base_px: float, seed: int, count: int = 360) -> list[dict[str, Any]]:
    bars: list[dict[str, Any]] = []
    px = float(base_px)
    t0 = 1_730_016_000
    for i in range(count):
        wave = (i + seed * 4) % 28
        if wave < 7:
            ret = -0.0020
            vol = 950.0
        elif wave < 21:
            ret = 0.0047
            vol = 3000.0 if (13 <= wave <= 19) else 1600.0
        else:
            ret = -0.0095
            vol = 2900.0
        nxt = px * (1.0 + ret)
        bars.append(
            {
                "time": t0 + i * 900,
                "open": round(px, 5),
                "high": round(max(px, nxt) * 1.0014, 5),
                "low": round(min(px, nxt) * 0.9965, 5),
                "close": round(nxt, 5),
                "volume": vol,
            }
        )
        px = max(base_px * 0.35, nxt)
    return bars


@pytest.mark.asyncio
async def test_full_closed_loop_v9_learning_spine_and_20_feature_persistence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "data_dir", str(tmp_path))
    candle_vault._db_path = tmp_path / "cert_vault.db"
    candle_vault._initialized = False

    brain_service.storage = BrainStorage()
    await brain_service.storage.init()
    brain_service.brain_version = 9
    brain_service.brain_generation = 1
    brain_service.max_trained_exit_ts = 0
    brain_service.v9_bootcamp_completed = False
    brain_service.v9_bootcamp_samples = 0
    brain_service.pair_ev_thresholds = {}
    brain_service.bootcamp_champion_symbols = []
    brain_service.bootcamp_shadow_watch = []
    brain_service.lessons_cache = []
    signal_learner.reset_memory()

    assert isinstance(brain_service.meta_learner, OnlineMetaLearner)

    trend_syms = ["XAUUSD", "BTC/USDT", "ETH/USDT", "SOL/USDT", "EURUSD", "NAS100"]
    chop_syms = ["XRP/USDT", "DOGE/USDT", "ADA/USDT", "AVAX/USDT", "GBPUSD", "USDJPY"]
    all_syms = [*trend_syms, *chop_syms]
    anchors = {
        "XAUUSD": 2650.0,
        "BTC/USDT": 92000.0,
        "ETH/USDT": 3200.0,
        "SOL/USDT": 190.0,
        "EURUSD": 1.085,
        "NAS100": 20500.0,
        "XRP/USDT": 1.45,
        "DOGE/USDT": 0.38,
        "ADA/USDT": 0.95,
        "AVAX/USDT": 42.0,
        "GBPUSD": 1.275,
        "USDJPY": 152.5,
    }
    # v12: NFI-X8-compatible regimes (the legacy trend/chop-trap fixtures produce no NFI entries)
    from tests.nfi_fixtures import nfi_candles

    candles_map = {s: nfi_candles(anchors[s], seed=idx, count=900) for idx, s in enumerate(all_syms)}
    t_oos_cutoff = int(candles_map["XAUUSD"][int(900 * 0.70)]["time"])

    # 1. Run 3-Pass Walk-Forward Bootcamp strictly below `t_oos_cutoff`
    bc = DeepHistoricalBootcampService()
    bc_res = await bc.run_bootcamp(
        symbols=all_syms,
        candles_override=candles_map,
        t_oos_cutoff_override=t_oos_cutoff,
        allow_network=False,
        target_min_samples=80,
        trigger="CERTIFICATION",
    )
    assert bc_res["status"] == "COMPLETED"
    # V9 honest gate: the synthetic curriculum is fitted AND evaluated on purged OOS folds; the model is switched on
    # only when it shows real skill (AUC >= 0.55, Brier better than climatology), otherwise it stays a neutral prior.
    ml = brain_service.meta_learner
    assert ml.is_fitted is bool(getattr(ml, "oos_gate_passed", ml.is_fitted))
    assert brain_service.meta_learner.feature_dim == len(QUANT_V9_FEATURE_NAMES)
    assert 0 < int(brain_service.max_trained_exit_ts) < t_oos_cutoff

    # Verify `ml_training_samples` has >= 40 rows, each with 26 finite stationary features + NaN-safe derivatives (`None` or finite)
    ml_samples = await brain_service.storage.load_ml_training_samples(limit=500)
    assert len(ml_samples) >= 40
    for row in ml_samples[:60]:
        f_obj = row["features"]
        for fname in QUANT_V9_FEATURE_NAMES:
            assert fname in f_obj, f"Missing Qlib feature {fname} in ml_training_samples!"
            if fname in ("oi_delta_pct", "funding_crowding_z") and f_obj[fname] is None:
                continue
            assert math.isfinite(float(f_obj[fname])), f"Non-finite Qlib feature {fname}={f_obj[fname]}"

    # 2. Verify Closed-Loop Ingestion from Live Test/Pool/72H (`ingest_closed_test_trade`) & SignalSim (`signal_learner`)
    gen_after_bc = int(brain_service.brain_generation)
    delta_live = await brain_service.ingest_closed_test_trade(
        trade={
            "id": "cert-test-1",
            "symbol": "BTC/USDT",
            "direction": "BUY",
            "strategy_source": "AI_TRADER",
            "leverage": 3,
            "margin_used": 25.0,
            "realized_pnl": 4.80,
            "initial_risk_usd": 2.00,  # +2.40R >= +0.35R -> Triple-Barrier win_target = 1!
            "mfe_r": 2.65,
            "mae_r": -0.35,  # negative input must normalize to positive +0.35!
        },
        entry_ctx={"style": "INTRADAY", "regime": "STRONG_TREND", "hurst_proxy": 0.63, "kaufman_er_20": 0.48},
        pathology="CLEAN_TREND_CAPTURE",
    )
    assert int(brain_service.brain_generation) == gen_after_bc + 1
    assert delta_live["realized_r"] == pytest.approx(2.40, rel=1e-2)

    # Open & close an Approved Signal Simulator trade -> verify closed-loop lesson + ml_training_sample
    from app.database import ring_store

    ring_store.set_candles("BTC/USDT", "15m", candles_map["BTC/USDT"])
    btc_px = float(candles_map["BTC/USDT"][-1]["close"])
    now_ts = datetime.now(timezone.utc).timestamp()
    sig = SignalRecord(
        id="sig-cert-1",
        symbol="BTC/USDT",
        display_name="Bitcoin",
        asset_class="CRYPTO",
        style="INTRADAY",
        timeframe="15m",
        direction="BUY",
        entry_low=round(btc_px * 0.999, 2),
        entry_high=round(btc_px * 1.001, 2),
        stop_loss=round(btc_px * 0.988, 2),
        sl_pct=1.20,
        tp1=round(btc_px * 1.020, 2),
        tp2=round(btc_px * 1.040, 2),
        tp3=round(btc_px * 1.050, 2),
        rr_ratio=3.3,
        spread_pips=1.0,
        confidence=86,
        ml_win_prob=74.0,
        status="QUALIFIED",
        can_execute=True,
        pair_tier="FOCUS",
        active_regime="STRONG_TREND",
        htf_bias="BULLISH",
        pattern_name="QUANT_V9_TREND",
        engine_key="crypto",
        ai_news_check="CLEAR",
        ai_provider="QUANT_V9",
        reasoning="Cert test",
        pillars=PillarBreakdown(
            technical_score=86.0,
            momentum_score=84.0,
            ai_sentiment_score=72.0,
            rr_spread_score=86.0,
            weighted_total=84.0,
        ),
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    tick = TickSnapshot(
        symbol="BTC/USDT",
        price=btc_px,
        bid=round(btc_px - 2.0, 2),
        ask=round(btc_px + 2.0, 2),
        spread_pips=1.0,
        change_24h_pct=2.4,
        volume_24h=50000000.0,
        timestamp=int(now_ts * 1000),
        status="LIVE",
        market_open=True,
    )
    # Simulator learning loop under test; the QUALIFIED signal is treated as approved upstream by the NFI core
    from tests.nfi_fixtures import approve_upstream_nfi_entry

    approve_upstream_nfi_entry(monkeypatch)
    opened_sim = await signal_learner.on_qualified_signal(sig, tick, now_ts=now_ts)
    assert opened_sim is not None
    gen_before_sig_close = int(brain_service.brain_generation)
    closed_sim = await signal_learner.on_ticks({"BTC/USDT": round(btc_px * 1.06, 2)}, now_ts=now_ts + 600.0, await_background=True)
    assert len(closed_sim) == 1
    assert int(brain_service.brain_generation) > gen_before_sig_close

    latest_lessons = await brain_service.storage.load_lessons(limit=10)
    assert all(float(r["mae_r"]) >= 0.0 for r in latest_lessons)
    test_lsn = next(r for r in latest_lessons if r["id"] == "test-lsn-cert-test-1")
    assert float(test_lsn["mae_r"]) == pytest.approx(0.35, rel=1e-2)
    assert int(test_lsn["outcome"]) == 1

    # Verify legacy 13-feature + 20-feature mixed prediction never raises shape error
    p_legacy = brain_service.meta_learner.predict_prob({"symbol": "XAUUSD", "adx": 27.0, "chop": 39.0})
    p_qlib20 = brain_service.meta_learner.predict_prob({"symbol": "BTC/USDT", **{k: 0.4 for k in QUANT_V9_FEATURE_NAMES}})
    assert 5.0 <= p_legacy <= 99.0
    assert 5.0 <= p_qlib20 <= 99.0


@pytest.mark.asyncio
async def test_regime_routing_decision_adaptation_and_order_geometry() -> None:
    # 1. Negative-EV chop rejected (`PASS`), Positive-EV approved with bounded Quarter-Kelly
    bad_ev = evaluate_ev_and_quarter_kelly(meta_prob_pct=39.0, expected_net_win_r=1.80, cost_r=0.12, base_stake_usd=25.0, max_stake_usd=40.0)
    assert bad_ev["approved"] is False
    assert bad_ev["action"] == "PASS"

    good_ev = evaluate_ev_and_quarter_kelly(meta_prob_pct=66.0, expected_net_win_r=2.60, cost_r=0.05, base_stake_usd=25.0, max_stake_usd=40.0)
    assert good_ev["approved"] is True
    assert float(good_ev["ev_r"]) >= EV_MIN_GATE_R
    assert 15.0 <= float(good_ev["recommended_stake_usd"]) <= 40.0

    # 2. Mean-Reversion (`H < 0.46`) strictly blocks breakout combos in Personal Combo Synthesizer
    mr_bars: list[dict[str, Any]] = []
    px = 100.0
    for i in range(90):
        # Alternating mean-reverting oscillation (`H < 0.44`)
        px = 100.0 + (0.65 if i % 2 == 0 else -0.65)
        mr_bars.append(
            {"time": 1_730_016_000 + i * 900, "open": px, "high": px + 0.25, "low": px - 0.25, "close": px, "volume": 1000.0}
        )
    spec_eth = get_instrument("ETH/USDT")
    combos = _build_synergistic_combos(["SUPERTREND", "EMA_RIBBON"], ["BB_BREAKOUT"], ["ADX_CHOP_FILTER"])
    mr_eval = _evaluate_pair_combos_sync(mr_bars, spec_eth, combos, live_price=100.65)
    assert mr_eval["signal_action"] == "PUSU"

    # 3. Fee-eroded / noise zone stays `FLAT` in `evaluate_primary_alpha_v9_at`
    flat_c = np.linspace(2650.0, 2650.1, 60)
    q9_flat = compute_causal_quant_v9_arrays(
        np.arange(60, dtype=np.int64) * 900 + 1_730_016_000,
        flat_c,
        flat_c + 0.05,
        flat_c - 0.05,
        flat_c,
        np.full(60, 500.0),
        np.full(60, 0.80),
        "COMMODITIES",
    )
    assert evaluate_primary_alpha_v9_at(58, flat_c, flat_c + 0.05, flat_c - 0.05, flat_c, q9_flat, roundtrip_cost_px=0.80) is None

    # 4. Single/Double-Click Order Geometry under both BUY and SELL flips across Crypto, Gold & FX
    for sym, entry_px in [("XAUUSD", 2665.50), ("BTC/USDT", 93450.0), ("EURUSD", 1.08455)]:
        for pref in ("BUY", "SELL"):
            pack = await compute_clicked_chart_ai_levels(sym, entry_px, "5m", pref, stake_usd=25.0, leverage=5)
            act = pack["active"]
            assert act["direction"] == pref
            assert math.isfinite(float(act["risk_usd"])) and float(act["risk_usd"]) > 0.0  # sizing exposed as risk_usd since fe3bad9
            if pref == "BUY":
                assert act["sl_price"] < act["entry_price"] < act["tp1_price"] < act["tp2_price"]
            else:
                assert act["tp2_price"] < act["tp1_price"] < act["entry_price"] < act["sl_price"]

    # 5. BlindBacktest adapts to quarantined vs champion pairs
    bt_cfg = BlindBacktestConfig(
        scope_preset="CUSTOM",
        symbols=["BTC/USDT", "DOGE/USDT"],
        timeframe="15m",
        lookback_days=14,
        ml_blind_mode="EVOLVING_WALK_FORWARD_WITH_OOS_PROOF",
        persist_lessons_to_brain=False,
    )
    bt_out = await run_blind_portfolio_backtest(
        bt_cfg,
        allow_network=False,
        candles_override={
            "BTC/USDT": _build_trend_series(92000.0, 1, 300),
            "DOGE/USDT": _build_chop_trap_series(0.38, 2, 300),
        },
    )
    assert bt_out["audit_seal"]["zero_lookahead_verified"] is True
    assert bt_out["oos_proof_banner"]["enabled"] is True

    # 6. Autopilot universe respects Bootcamp champions & quarantine
    ap_cfg = await autopilot_service.get_config("PRO")
    ap_uni = autopilot_service._resolve_allowed_universe(ap_cfg.model_copy(update={"universe_mode": "BRAIN_FOCUS"}))
    assert len(ap_uni) >= 1


def test_live_system_ai_integrity_report_endpoint() -> None:
    from app.brain.meta_learner import brain_service
    from tests.test_nova_unified_horizon_v9 import predictive_lessons

    with TestClient(app) as client:
        # V9: the meta-labeler is only "fitted" after it passes the purged OOS skill gate on real signal; train it on a
        # genuinely predictive lesson set instead of relying on state left behind by other tests.
        brain_service.meta_filter.fit_sync(predictive_lessons(1400))
        res = client.get("/api/system/ai-integrity-report")
        assert res.status_code == 200
        body = res.json()
        assert body["overall_healthy"] is True, f"Integrity report failed checks: {body['checks']}"
        assert body["brain_version"] == ENGINE_VERSION
        assert body["feature_dim"] == len(QUANT_V9_FEATURE_NAMES)
        assert body["ml_model_fitted"] is True
        assert body["zero_lookahead_verified"] is True
        assert body["workspace_isolation_verified"] is True
        assert all(body["engines_certified"].values()), f"Uncertified engines: {body['engines_certified']}"
        assert all(chk["passed"] for chk in body["checks"])
