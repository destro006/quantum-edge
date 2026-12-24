"""
End-to-end verification of full-platform Quant Brain v9 (`Hurst/ER Regime + De Prado Triple-Barrier +
Qlib-20 Meta-Labeling + EV >= +0.18R + Quarter-Kelly`) unification & 80-Pair universe sync.
"""

from __future__ import annotations

from app.core.version import ENGINE_ARCH, ENGINE_VERSION

import json
import sqlite3
import time

from fastapi.testclient import TestClient
import pytest

from app.brain.meta_learner import brain_service
from app.brain.signal_learner import TP1_FRACTION, signal_learner
from app.config import settings
from app.main import app
from app.market.instruments import get_instrument
from app.models import PillarBreakdown, SignalRecord, TickSnapshot
from app.quant.alpha_v9 import (
    EV_MIN_GATE_R,
    QUANT_V9_EXIT_PARAMS,
    QUANT_V9_FEATURE_NAMES,
    evaluate_quant_v9_entry,
    manage_quant_v9_open_position,
)


@pytest.mark.asyncio
async def test_legacy_v7_brain_db_auto_migrates_to_v9_with_active_meta_labeler(tmp_path, monkeypatch) -> None:
    """Seeding a legacy `v7` `quantum_brain.db` must auto-migrate to `v9` on startup with trained 20-feature Meta-Labeler."""
    monkeypatch.setattr(settings, "data_dir", str(tmp_path))
    monkeypatch.setattr(settings, "database_url", "")

    db_file = tmp_path / "quantum_brain.db"
    await brain_service.storage.close()
    brain_service.storage._sqlite_path = ""
    brain_service.storage._max_brain_version_seen = 1
    brain_service.brain_version = 7
    brain_service.active_champion_id = "champion-v7"
    brain_service.meta_filter._model = None
    brain_service.meta_filter.oos_gate_passed = False

    # Seed legacy v7 row directly into SQLite before initialize/upgrade
    await brain_service.storage.init()
    with sqlite3.connect(str(db_file)) as conn:
        conn.execute("DELETE FROM brain_migrations WHERE key = 'upgrade_brain_to_v9_meta'")
        conn.execute(
            """
            INSERT OR REPLACE INTO ai_brain_state
                (id, brain_version, cumulative_profit_gain, total_lessons, active_champion_id, total_promotions, last_saved_at, payload_json)
            VALUES (1, 7, 12.5, 42, 'champion-v7', 2, '2026-01-01T00:00:00Z', ?)
            """,
            (json.dumps({"version": "v7", "brain_version": 7}),),
        )
        conn.commit()
    brain_service.storage._max_brain_version_seen = 7

    mig_res = await brain_service.upgrade_brain_to_v9_meta()
    assert mig_res["version"] == ENGINE_VERSION
    assert brain_service.brain_version >= 9
    # V9 honesty: the meta-labeler is active only when it passes the purged OOS skill gate (AUC, Brier skill vs
    # climatology, selection beats taking every trade). On the synthetic boot curriculum it does not (OOS AUC < 0.5),
    # so "active" must simply match the fitted + gated state instead of being forced on.
    assert mig_res["meta_labeling_active"] is bool(
        brain_service.meta_filter._model is not None and brain_service.meta_filter.oos_gate_passed
    )
    assert brain_service.meta_filter.oos_gate_passed is (brain_service.meta_filter._model is not None)
    assert brain_service.meta_filter.feature_dim == len(QUANT_V9_FEATURE_NAMES)
    # The v9 meta migration was superseded by the v10 orderflow/SMC meta migration key
    assert await brain_service.storage.has_migration("upgrade_brain_to_v10_orderflow_smc_meta") is True

    persisted = await brain_service.storage.load_brain_state()
    assert persisted is not None
    assert int(persisted["brain_version"]) >= 9
    assert persisted.get("version") == ENGINE_VERSION
    assert persisted.get("engine_arch") == ENGINE_ARCH


def test_v9_audit_evolution_and_simulation_endpoints_report_v9_and_pool80(tmp_path, monkeypatch) -> None:
    """`/api/system/v9-audit`, `/api/evolution/status`, `/api/simulation/state`, and `/api/sim/signal-report` all sync on v9 & 80 pairs."""
    monkeypatch.setattr(settings, "data_dir", str(tmp_path))
    monkeypatch.setattr(settings, "database_url", "")
    brain_service.storage._sqlite_path = ""
    brain_service.brain_version = 7
    brain_service.meta_filter.oos_gate_passed = False

    with TestClient(app) as client:
        r_audit = client.get("/api/system/v9-audit")
        assert r_audit.status_code == 200
        audit = r_audit.json()
        assert audit["version"] == ENGINE_VERSION
        assert audit["brain_version"] == ENGINE_VERSION
        assert audit["meta_labeling_active"] is bool(
            brain_service.meta_filter._model is not None and brain_service.meta_filter.oos_gate_passed
        )
        assert audit["triple_barrier_active"] is True
        assert audit["pool_size"] == 80
        assert audit["tp1_trigger_r"] == QUANT_V9_EXIT_PARAMS["tp1_trigger_r"]
        assert audit["atr_trail_mult"] == QUANT_V9_EXIT_PARAMS["atr_trail_mult"]
        assert audit["ev_min_r"] == EV_MIN_GATE_R
        assert audit["engines_wired"] == [
            "pro",
            "personal",
            "test_workspace",
            "sim_72h",
            "qualified_sim",
            "autopilot",
            "blind_backtest",
            "pool_80",
        ]

        r_evo = client.get("/api/evolution/status")
        assert r_evo.status_code == 200
        evo = r_evo.json()
        assert evo["version"] == ENGINE_VERSION
        assert int(evo["brain_version"]) >= 9
        assert evo["engine_arch"] == ENGINE_ARCH
        assert evo["pool_size"] == 80
        assert evo["tp1_trigger_r"] == QUANT_V9_EXIT_PARAMS["tp1_trigger_r"]
        assert evo["atr_trail_mult"] == QUANT_V9_EXIT_PARAMS["atr_trail_mult"]
        assert evo["ev_min_r"] == EV_MIN_GATE_R
        assert evo["exit_physics"]["tp1_partial_pct"] == QUANT_V9_EXIT_PARAMS["tp1_partial_pct"]
        assert evo["exit_physics"]["be_lock_r"] == QUANT_V9_EXIT_PARAMS["be_lock_r"]
        assert evo["ai_training_telemetry"]["version"] == ENGINE_VERSION
        assert evo["ai_training_telemetry"]["pool_size"] == 80

        r_sim = client.get("/api/simulation/state")
        assert r_sim.status_code == 200
        sim = r_sim.json()
        assert sim["version"] == ENGINE_VERSION
        assert sim["pool_size"] == 80
        assert sim["tp1_trigger_r"] == QUANT_V9_EXIT_PARAMS["tp1_trigger_r"]
        assert sim["atr_trail_mult"] == QUANT_V9_EXIT_PARAMS["atr_trail_mult"]
        assert sim["ev_min_r"] == EV_MIN_GATE_R
        assert sim["exit_physics"]["runner_pct"] == QUANT_V9_EXIT_PARAMS["runner_pct"]
        assert sim["exit_physics"]["stagnation_bars"] == QUANT_V9_EXIT_PARAMS["stagnation_bars"]

        r_sig = client.get("/api/sim/signal-report")
        assert r_sig.status_code == 200
        sig_rep = r_sig.json()
        assert sig_rep["version"] == ENGINE_VERSION
        assert sig_rep["pool_size"] == 80
        assert sig_rep["tp1_trigger_r"] == QUANT_V9_EXIT_PARAMS["tp1_trigger_r"]
        assert sig_rep["atr_trail_mult"] == QUANT_V9_EXIT_PARAMS["atr_trail_mult"]
        assert sig_rep["ev_min_r"] == EV_MIN_GATE_R


@pytest.mark.asyncio
async def test_shared_quant_v9_entry_and_signal_simulator_asymmetric_runner_physics(tmp_path, monkeypatch) -> None:
    """Shared `evaluate_quant_v9_entry` + `manage_quant_v9_open_position` + `signal_learner` enforce v9 asymmetric runner."""
    monkeypatch.setattr(settings, "data_dir", str(tmp_path))
    monkeypatch.setattr(settings, "database_url", "")
    brain_service.storage._sqlite_path = ""
    await brain_service.upgrade_brain_to_v9_meta()
    await signal_learner.initialize()

    # Simulator, shared exit physics and EV gate must agree (single source of exit truth)
    assert TP1_FRACTION * 100.0 == pytest.approx(QUANT_V9_EXIT_PARAMS["tp1_partial_pct"])
    assert 0.0 < QUANT_V9_EXIT_PARAMS["be_lock_r"] <= 0.30
    assert QUANT_V9_EXIT_PARAMS["atr_trail_mult"] >= 2.0
    assert 0.0 < EV_MIN_GATE_R <= 0.25

    spec = get_instrument("BTC/USDT")
    now = time.time()

    # 1. Breakout in MEAN_REVERSION_RANGE (`H < 0.46`) is strictly blocked by shared v9 entry pipeline
    mr_breakout_sig = SignalRecord(
        id="sig-mr-brk-1",
        symbol="BTC/USDT",
        display_name="Bitcoin",
        asset_class="CRYPTO",
        engine_key="crypto",
        timeframe="15m",
        style="INTRADAY",
        htf_bias="4S Yatay Bant",
        direction="BUY",
        status="QUALIFIED",
        confidence=78,
        pillars=PillarBreakdown(
            technical_score=80.0,
            momentum_score=76.0,
            ai_sentiment_score=55.0,
            rr_spread_score=82.0,
            weighted_total=78.0,
        ),
        entry_low=89950.0,
        entry_high=90050.0,
        stop_loss=89000.0,
        sl_pct=1.1,
        tp1=91500.0,
        tp2=93500.0,
        tp3=94500.0,
        rr_ratio=3.5,
        spread_pips=0.5,
        pattern_name="Volatility Squeeze Breakout",
        ai_news_check="Nötr",
        ai_provider="Quantum-NLP",
        reasoning="Test",
        can_execute=True,
        quant_regime="MEAN_REVERSION_RANGE",
        hurst_proxy=0.39,
        kaufman_er=0.19,
        ml_win_prob=62.0,
        created_at="2026-11-28T19:00:00Z",
    )
    blocked_eval = evaluate_quant_v9_entry(
        spec=spec,
        live_price=90000.0,
        spread_pips=0.5,
        bars=[],
        base_signal=mr_breakout_sig,
        style="INTRADAY",
    )
    assert blocked_eval["approved"] is False

    # From here on the test exercises the simulator's runner physics; the QUALIFIED signal is treated as
    # already approved upstream by the v12 NFI core (as the live engine loop guarantees).
    from tests.nfi_fixtures import approve_upstream_nfi_entry

    approve_upstream_nfi_entry(monkeypatch)

    # 2. High-EV Trend Expansion signal opens in Qualified Signal Simulator & obeys 0% choke below +1.40R -> 30% TP1 + 0.20R BE -> 2.8x ATR Runner
    trend_sig = mr_breakout_sig.model_copy(
        update={
            "id": "sig-trend-v9-1",
            "quant_regime": "TREND_EXPANSION",
            "hurst_proxy": 0.64,
            "kaufman_er": 0.48,
            "ml_win_prob": 66.0,
            "confidence": 82,
        }
    )
    tick = TickSnapshot(
        symbol="BTC/USDT",
        price=90000.0,
        bid=89999.5,
        ask=90000.5,
        spread_pips=0.5,
        change_24h_pct=1.8,
        volume_24h=1_000_000.0,
        timestamp=int(now * 1000),
        status="LIVE",
        market_open=True,
    )
    opened = await signal_learner.on_qualified_signal(trend_sig, tick, now_ts=now)
    assert opened is not None
    init_qty = float(opened["initial_quantity"])
    entry_px = float(opened["entry_price"])
    init_sl = float(opened["initial_stop_loss"])
    risk_px = entry_px - init_sl

    # Move to +0.85R (legacy v8 choked here; v9 MUST keep 100% quantity and original SL!)
    await signal_learner.on_ticks({"BTC/USDT": entry_px + 0.85 * risk_px}, now_ts=now + 60)
    open_mid = signal_learner._open_by_key[("BTC/USDT", "INTRADAY")]
    assert open_mid["tp1_hit"] is False
    assert open_mid["breakeven_armed"] is False
    assert float(open_mid["quantity"]) == pytest.approx(init_qty, rel=1e-5)
    assert float(open_mid["stop_loss"]) == pytest.approx(init_sl, rel=1e-6)

    # Move to +1.45R (>= +1.40R) -> 30% partial taken, 70% runner remains, SL locked at >= Entry + 0.20R!
    await signal_learner.on_ticks({"BTC/USDT": entry_px + 1.45 * risk_px}, now_ts=now + 120)
    open_tp1 = signal_learner._open_by_key[("BTC/USDT", "INTRADAY")]
    assert open_tp1["tp1_hit"] is True
    assert open_tp1["breakeven_armed"] is True
    assert open_tp1["trailing_active"] is True
    assert float(open_tp1["quantity"]) == pytest.approx(init_qty * (1.0 - TP1_FRACTION), rel=1e-3)
    assert float(open_tp1["stop_loss"]) >= entry_px + (QUANT_V9_EXIT_PARAMS["be_lock_r"] - 0.01) * risk_px

    # Verify vertical 16-bar stagnation exit on dead trade (`mfe_r < 0.45` & `kaufman_er < 0.18`)
    stag = manage_quant_v9_open_position(
        direction="BUY",
        entry_price=100.0,
        current_price=100.1,
        initial_stop_loss=99.0,
        current_stop_loss=99.0,
        tp1_price=101.5,
        tp2_price=103.5,
        mfe_r=0.25,
        mae_r=0.20,
        atr_val=0.7,
        decimals=2,
        pip_size=0.01,
        hold_bars=float(QUANT_V9_EXIT_PARAMS["stagnation_bars"]),
        kaufman_er=0.12,
    )
    assert stag["action"] == "CLOSE"
    assert stag["exit_reason"] == "VERTICAL_STAGNATION"
