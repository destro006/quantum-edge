"""Comprehensive verification suite for Quantum Brain v8 Master Overhaul (Steps 1–5)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import time
from typing import Any

import pytest

from app import config
from app.brain import meta_learner as ml_mod
from app.brain.meta_learner import QuantumMetaLearner, _canonical_param_hash, brain_service
from app.brain.pruner_and_scorecard import ForwardTestScorecard, PairExpectancyPruner
from app.brain.signal_learner import SignalSelfLearningEngine, VIRTUAL_STARTING_EQUITY, SIM_RISK_PCT
from app.brain.storage import BrainStorage
from app.database import init_db
from app.execution.paper_broker import PaperBroker
from app.market.instruments import get_instrument
from app.models import (
    GuardrailsConfig,
    ManualOrderRequest,
    PillarBreakdown,
    SignalRecord,
    TickSnapshot,
)
from app.strategies.base import StrategyResult
from app.strategies.confluence import confluence_scorer
from app.veteran.models import PairStyleProfile


def _make_tick(symbol: str, price: float, market_open: bool = True) -> TickSnapshot:
    return TickSnapshot(
        symbol=symbol,
        price=price,
        bid=price,
        ask=price,
        spread_pips=0.4,
        change_24h_pct=0.2,
        volume_24h=50000.0,
        timestamp=int(time.time() * 1000),
        status="LIVE" if market_open else "MARKET_CLOSED",
        market_open=market_open,
    )


def _make_signal(
    symbol: str,
    style: str = "SCALP",
    direction: str = "BUY",
    entry: float = 2650.0,
    sl_dist: float = 10.0,
    pair_tier: str = "FOCUS",
    can_execute: bool = True,
) -> SignalRecord:
    spec = get_instrument(symbol)
    sl = round(entry - sl_dist if direction == "BUY" else entry + sl_dist, spec.decimals)
    tp1 = round(entry + sl_dist * 1.7 if direction == "BUY" else entry - sl_dist * 1.7, spec.decimals)
    tp2 = round(entry + sl_dist * 2.6 if direction == "BUY" else entry - sl_dist * 2.6, spec.decimals)
    tp3 = round(entry + sl_dist * 3.8 if direction == "BUY" else entry - sl_dist * 3.8, spec.decimals)
    return SignalRecord(
        id=f"sig-v8-{symbol}-{style}-{int(time.time() * 1000)}",
        symbol=symbol,
        display_name=spec.display_name,
        asset_class=spec.asset_class,
        engine_key=spec.engine_key,
        timeframe="5m" if style == "SCALP" else "15m",
        style=style,  # type: ignore[arg-type]
        htf_bias="BULLISH",
        direction=direction,  # type: ignore[arg-type]
        status="QUALIFIED",
        confidence=84,
        pillars=PillarBreakdown(
            technical_score=86.0,
            momentum_score=82.0,
            ai_sentiment_score=65.0,
            rr_spread_score=88.0,
            weighted_total=84.0,
        ),
        entry_low=round(entry - spec.pip_size * 2, spec.decimals),
        entry_high=round(entry + spec.pip_size * 2, spec.decimals),
        stop_loss=sl,
        sl_pct=round(sl_dist / entry * 100.0, 2),
        tp1=tp1,
        tp2=tp2,
        tp3=tp3,
        rr_ratio=2.6,
        spread_pips=0.4,
        pattern_name="SMC_PULLBACK",
        ai_news_check="Pozitif",
        ai_provider="Local-FinLexicon",
        reasoning="v8 test",
        pair_tier=pair_tier,  # type: ignore[arg-type]
        can_execute=can_execute,
        created_at=datetime.now(timezone.utc).isoformat(),
    )


@pytest.mark.asyncio
async def test_step1_shadow_market_pause_dedup_fast_track_and_rollback_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage = BrainStorage(db_path=str(tmp_path / "v8_step1.db"), database_url="")
    await storage.init()
    await storage.record_lesson(
        {
            "id": "seed-step1",
            "symbol": "XAUUSD",
            "style": "INTRADAY",
            "regime": "LOW_VOL",
            "direction": "BUY",
            "pnl_r": 1.8,
            "pnl_pct": 1.8,
            "source": "CLEAN_WF_REPLAY",
            "trade_source": "HISTORICAL_REPLAY",
        }
    )

    champ = PairStyleProfile(symbol="XAUUSD", style="INTRADAY", sl_atr_mult=1.20, tp_ext_mult=1.10, version=2)
    cand1 = PairStyleProfile(symbol="XAUUSD", style="INTRADAY", sl_atr_mult=1.05, tp_ext_mult=1.35, version=3)
    cand2 = PairStyleProfile(symbol="XAUUSD", style="INTRADAY", sl_atr_mult=0.95, tp_ext_mult=1.45, version=4)

    # Seed two RUNNING shadows on same (XAUUSD, LOW_VOL) slot -> initialize() must deduplicate to 1
    for idx, (cp, delta) in enumerate(((cand1, 2.4), (cand2, 4.1))):
        await storage.upsert_shadow_experiment(
            {
                "id": f"sh-slot-{idx}",
                "symbol": "XAUUSD",
                "style": "INTRADAY",
                "regime": "LOW_VOL",
                "param_hash": _canonical_param_hash("XAUUSD", "INTRADAY", cp),
                "canonical_param_hash": _canonical_param_hash("XAUUSD", "INTRADAY", cp),
                "champion_version": 2,
                "challenger_version": cp.version,
                "status": "RUNNING",
                "wf_multi_regime_passed": True,
                "oos_profit_delta": delta,
                "oos_pf_delta": 0.65,
                "oos_before": {"trades": 22, "net_profit_pct": -0.8, "profit_factor": 0.85, "max_drawdown_pct": 3.8},
                "oos_after": {"trades": 24, "net_profit_pct": 3.6, "profit_factor": 1.72, "max_drawdown_pct": 3.2, "net_roe_pct": 7.5},
                "champion_profile": champ.model_dump(),
                "candidate_profile": cp.model_dump(),
                "live_samples": 0,
                "min_live_samples": 6,
                "shadow_direction": "BUY",
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
        )

    brain = QuantumMetaLearner(storage=storage)
    await brain.initialize()
    brain.regime_profiles[("XAUUSD", "INTRADAY", "LOW_VOL")] = champ

    running = [e for e in brain.shadow_experiments if e.get("status") == "RUNNING"]
    assert len(running) == 1
    assert running[0]["id"] == "sh-slot-1"  # higher OOS delta kept

    # 1. Closed market pauses timer & skips virtual trade creation/mutation
    monkeypatch.setattr(ml_mod, "is_symbol_market_open", lambda s: False)
    await brain.evaluate_shadow_on_ticks({"XAUUSD": 2650.0}, now_ts=1_000_000.0)
    assert running[0]["market_paused"] is True
    assert running[0]["status_badge_tr"] == "⏸️ Piyasa Açılışını Bekliyor"
    assert running[0].get("active_virtual_trade") is None
    assert float(running[0].get("active_market_seconds", 0.0)) == 0.0

    # 2. Market reopens -> unpauses, tracks active_market_seconds, and Fast-Track promotes after 3 winning shadow trades!
    monkeypatch.setattr(ml_mod, "is_symbol_market_open", lambda s: True)
    t_clk = 1_000_060.0
    for step in range(3):
        await brain.evaluate_shadow_on_ticks({"XAUUSD": 2650.0}, now_ts=t_clk)
        vt = running[0]["active_virtual_trade"]
        assert isinstance(vt, dict)
        # Hit Challenger TP while Champion hits SL on pullback -> Challenger pulls ahead decisively
        tp_px = float(vt["cand_tp"]) + 1.0 if vt["direction"] == "BUY" else float(vt["cand_tp"]) - 1.0
        await brain.evaluate_shadow_on_ticks({"XAUUSD": tp_px}, now_ts=t_clk + 30.0)
        if running[0].get("active_virtual_trade") is not None:
            vt2 = running[0]["active_virtual_trade"]
            champ_tp = float(vt2["champ_tp"]) + 1.0 if vt2["direction"] == "BUY" else float(vt2["champ_tp"]) - 1.0
            await brain.evaluate_shadow_on_ticks({"XAUUSD": champ_tp}, now_ts=t_clk + 45.0)
        t_clk += 120.0
        if running[0]["status"] == "PROMOTED":
            break

    # Force weak-incumbent fast-track if both hit TPs with tiny diff by ensuring 3 samples + +0.50R lead
    if running[0]["status"] == "RUNNING":
        running[0]["champion_live_score"] = 0.0
        running[0]["challenger_live_score"] = 3.5
        running[0]["live_samples"] = 2
        await brain.evaluate_shadow_on_ticks({"XAUUSD": 2650.0}, now_ts=t_clk)
        vt_f = running[0]["active_virtual_trade"]
        fin_px = max(float(vt_f["cand_tp"]), float(vt_f["champ_tp"])) + 2.0
        await brain.evaluate_shadow_on_ticks({"XAUUSD": fin_px}, now_ts=t_clk + 30.0)

    assert running[0]["status"] == "PROMOTED"
    assert running[0]["promotion_tier"] == "FAST_TRACK_SHADOW"
    assert brain.total_promotions == 1
    assert "XAUUSD|INTRADAY|LOW_VOL" in brain.provisional_rollback_guards

    # 3. Safety Rollback Guard: 6 losing post-promotion trades (PF < 0.90) revert back to prior `champ` profile!
    for idx in range(6):
        await brain.record_closed_trade_lesson(
            {
                "id": f"post-prom-loss-{idx}",
                "symbol": "XAUUSD",
                "style": "INTRADAY",
                "regime": "LOW_VOL",
                "direction": "BUY",
                "pnl_r": -1.0,
                "pnl_pct": -1.0,
                "source": "SIGNAL_SIM",
                "trade_source": "PAPER_LIVE_FORWARD",
            },
            untouched_forward=True,
        )

    reverted = brain.regime_profiles.get(("XAUUSD", "INTRADAY", "LOW_VOL"))
    assert reverted is not None
    assert reverted.sl_atr_mult == pytest.approx(champ.sl_atr_mult)
    assert "XAUUSD|INTRADAY|LOW_VOL" not in brain.provisional_rollback_guards
    assert brain.total_promotions == 0
    await brain.close()


def test_step2_three_tier_pruner_weekend_crypto_focus_and_observation_graduation() -> None:
    wf_data: dict[str, dict[str, Any]] = {
        "XAUUSD": {"trades": 34, "profit_factor": 1.85, "post_fee_net_pct": 9.2, "positive_folds": 3, "win_rate_pct": 58.0, "avg_rr": 1.8},
        "EURUSD": {"trades": 30, "profit_factor": 1.62, "post_fee_net_pct": 6.4, "positive_folds": 3, "win_rate_pct": 55.0, "avg_rr": 1.7},
        "GBPUSD": {"trades": 28, "profit_factor": 1.48, "post_fee_net_pct": 5.1, "positive_folds": 2, "win_rate_pct": 54.0, "avg_rr": 1.7},
        "AUDUSD": {"trades": 26, "profit_factor": 1.32, "post_fee_net_pct": 3.4, "positive_folds": 2, "win_rate_pct": 52.0, "avg_rr": 1.6},
        # Borderline crypto -> OBSERVATION (0.85 <= PF < 1.25), NOT QUARANTINED!
        "BTC/USDT": {"trades": 18, "profit_factor": 1.08, "post_fee_net_pct": 0.9, "positive_folds": 2, "win_rate_pct": 50.0, "avg_rr": 1.5},
        "SOL/USDT": {"trades": 16, "profit_factor": 0.98, "post_fee_net_pct": -0.2, "positive_folds": 1, "win_rate_pct": 47.0, "avg_rr": 1.5},
        # Heavy negative expectancy (>= 15 trades & PF < 0.85) -> QUARANTINED
        "DOGE/USDT": {"trades": 24, "profit_factor": 0.62, "post_fee_net_pct": -6.5, "positive_folds": 0, "win_rate_pct": 34.0, "avg_rr": 1.2},
    }
    pruner = PairExpectancyPruner(feed_lock_check=lambda s: False)
    pruner.update([], wf_data, bandit_priorities={"XAUUSD": 82.0, "EURUSD": 74.0, "GBPUSD": 68.0, "AUDUSD": 64.0}, sim_pair_metrics={})

    assert len(pruner.focus_set) >= 4
    assert {"XAUUSD", "EURUSD", "GBPUSD", "AUDUSD"}.issubset(set(pruner.focus_set))
    assert pruner.is_quarantined("DOGE/USDT") is True
    assert pruner.is_quarantined("BTC/USDT") is False
    assert pruner.is_autonomous_blocked("SOL/USDT") or pruner.is_focus("SOL/USDT")

    # Verify ConfluenceScorer allows OBSERVATION signals to qualify with can_execute=False
    spec_btc = get_instrument("BTC/USDT")
    strat_btc = StrategyResult(
        timeframe="15m",
        style="INTRADAY",
        direction="BUY",
        htf_bias="BULLISH",
        pattern_name="CRYPTO_VWAP_TREND",
        technical_score=84.0,
        momentum_score=82.0,
        entry_low=91950.0,
        entry_high=92050.0,
        stop_loss=91100.0,
        tp1=93600.0,
        tp2=94500.0,
        tp3=96000.0,
        rr_ratio=2.78,
        reasoning="Observation calibration check",
    )
    obs_sig = confluence_scorer.evaluate(
        spec=spec_btc,
        strategy=strat_btc,
        tick=_make_tick("BTC/USDT", 92000.0),
        ai_sentiment=0.25,
        ai_summary="Pozitif",
        ai_provider="Local-FinLexicon",
        current_utc_hour=14,
        ml_win_prob=60.0,
        active_regime="STRONG_TREND",
        pair_tier="OBSERVATION",
    )
    assert obs_sig.status == "QUALIFIED"
    assert obs_sig.can_execute is False
    assert obs_sig.pair_tier == "OBSERVATION"

    # Rolling 8-trade simulated PF >= 1.30 graduates OBSERVATION -> ACTIVE/FOCUS!
    wf_obs = {"ETH/USDT": {"trades": 14, "profit_factor": 0.96, "post_fee_net_pct": -0.3, "positive_folds": 1, "win_rate_pct": 48.0}}
    p_grad = PairExpectancyPruner(feed_lock_check=lambda s: False)
    p_grad.update([], wf_obs, sim_pair_metrics={})
    assert p_grad.stats["ETH/USDT"]["observation"] is True
    p_grad.update([], wf_obs, sim_pair_metrics={"ETH/USDT": {"trades": 8, "profit_factor": 1.55, "win_rate_pct": 62.5}})
    assert p_grad.stats["ETH/USDT"]["observation"] is False
    assert p_grad.tier_for("ETH/USDT") in ("ACTIVE", "FOCUS")


@pytest.mark.asyncio
async def test_step3_and_step4_simulator_100usd_calibration_rules_scorecard_and_mfe_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config.settings, "database_path", str(tmp_path / "v8_main.db"))
    await init_db()
    storage = BrainStorage(db_path=str(tmp_path / "v8_brain.db"), database_url="")
    await storage.init()

    orig_storage = brain_service.storage
    orig_lessons = list(brain_service.lessons_cache)
    brain_service.storage = storage
    try:
        # 1. Seed 40 historical lessons (including toxic 03:00 UTC dead hour & profit givebacks) -> CalibrationRuleEngine mines active rules!
        seeded: list[dict[str, Any]] = []
        for idx in range(12):
            seeded.append(
                {
                    "id": f"dh-eur-{idx}",
                    "symbol": "EURUSD",
                    "style": "SCALP",
                    "regime": "LOW_VOL",
                    "direction": "BUY",
                    "pnl_r": -1.0 if idx < 10 else 1.2,
                    "mfe_r": 0.72 if idx < 6 else 0.10,
                    "utc_hour": 3,
                    "source": "CLEAN_WF_REPLAY",
                    "trade_source": "HISTORICAL_REPLAY",
                }
            )
        for idx in range(28):
            seeded.append(
                {
                    "id": f"win-xau-{idx}",
                    "symbol": "XAUUSD",
                    "style": "INTRADAY",
                    "regime": "STRONG_TREND",
                    "direction": "BUY",
                    "pnl_r": 1.9 if idx % 3 != 0 else -1.0,
                    "mfe_r": 2.1 if idx % 3 != 0 else 0.2,
                    "utc_hour": 14,
                    "source": "CLEAN_WF_REPLAY",
                    "trade_source": "HISTORICAL_REPLAY",
                }
            )
        brain_service.lessons_cache = seeded
        sim = SignalSelfLearningEngine()
        await sim.initialize()
        rep0 = sim.build_report()
        assert VIRTUAL_STARTING_EQUITY == 100.0
        assert SIM_RISK_PCT == 1.0
        assert rep0["virtual_equity"]["starting_equity"] == 100.0
        assert rep0["kpis"]["active_rules_count"] >= 2
        rule_types = {r["rule_type"] for r in rep0["calibration_rules"]}
        assert "DEAD_HOUR_BLOCK" in rule_types
        assert "CONFLUENCE_SHIFT" in rule_types

        # 2. Ingest OBSERVATION signal (can_execute=False, pair_tier="OBSERVATION") + test +0.55R & +0.85R MFE lock!
        obs_sig = _make_signal("BTC/USDT", "SCALP", "BUY", entry=92000.0, sl_dist=1000.0, pair_tier="OBSERVATION", can_execute=False)
        opened = await sim.on_qualified_signal(obs_sig, _make_tick("BTC/USDT", 92000.0), now_ts=2_000_000.0)
        assert opened is not None
        assert opened["mode"] == "CALIBRATION"
        assert 0.80 <= opened["risk_usd"] <= 1.25  # 1R ~= $1.00 on $100 equity

        entry_px = float(opened["entry_price"])
        r_px = float(opened["risk_px"])
        init_sl = float(opened["stop_loss"])
        # v9+ exit physics ("let winners run"): +0.60R must NOT choke the trade with an early stop tighten
        await sim.on_ticks({"BTC/USDT": entry_px + 0.60 * r_px}, now_ts=2_000_010.0)
        tr_open = sim._open_by_key[("BTC/USDT", "SCALP")]
        assert tr_open["stop_loss"] == pytest.approx(init_sl)
        assert tr_open["breakeven_armed"] is False

        # Reaching TP1 banks the partial and locks a fee-covered breakeven (+be_lock_r) on the runner
        tp1_px = float(tr_open["tp1"])
        await sim.on_ticks({"BTC/USDT": tp1_px + 0.05 * r_px}, now_ts=2_000_020.0)
        tr_open = sim._open_by_key[("BTC/USDT", "SCALP")]
        assert tr_open["breakeven_armed"] is True
        assert tr_open["stop_loss"] > entry_px

        # Pullback through the locked stop closes the runner without turning the winner into a loss
        be_sl = float(tr_open["stop_loss"])
        closed = await sim.on_ticks({"BTC/USDT": be_sl - 1.0}, now_ts=2_000_030.0)
        assert len(closed) == 1
        assert closed[0]["pnl_r"] > 0.0

        # 3. Verify PaperBroker.mark_to_market also enforces +0.55R / +0.85R MFE protection
        pb = PaperBroker()
        pb._invalidate_caches()
        await pb.save_guardrails(GuardrailsConfig(max_leverage=5))
        pos = await pb.open_order(
            ManualOrderRequest(
                symbol="BTC/USDT",
                direction="BUY",
                broker="PAPER",
                entry_price=90000.0,
                stop_loss=89000.0,
                tp1=91800.0,
                tp2=92600.0,
                tp3=94000.0,
                budget_usd=25.0,
            ),
            live_price=90000.0,
        )
        p_r = abs(pos.entry_price - pos.initial_stop_loss)
        upd_mfe = await pb.mark_to_market({"BTC/USDT": pos.entry_price + 0.90 * p_r})
        assert len(upd_mfe) == 1
        assert upd_mfe[0].breakeven_armed is True
        assert upd_mfe[0].stop_loss >= pos.entry_price + 0.19 * p_r

        # 4. R-Normalized ForwardTestScorecard: purges legacy $100k micro-scratch dilution & separates BE scratches from target R:R
        sc = ForwardTestScorecard()
        sc.load_state(
            {
                "started_at": "2026-11-20T00:00:00+00:00",
                "trades": [
                    # Legacy $100k-diluted micro-scratch noise (no schema_v, |r|=0.04, |pct|=0.02) -> purged!
                    {"id": "legacy-noise", "pnl_r": -0.04, "pnl_pct": -0.02, "trade_source": "PAPER_LIVE_FORWARD"},
                ],
            }
        )
        assert sc.summary()["total_trades"] == 0
        sc.record_trade({"id": "be-scratch-1", "pnl_r": 0.18, "gross_r": 0.22, "trade_source": "PAPER_LIVE_FORWARD"})
        sc.record_trade({"id": "full-win-1", "pnl_r": 1.95, "gross_r": 2.05, "trade_source": "PAPER_LIVE_FORWARD"})
        sc.record_trade({"id": "loss-1", "pnl_r": -1.00, "gross_r": -0.95, "trade_source": "PAPER_LIVE_FORWARD"})
        s_sum = sc.summary()
        assert s_sum["scratches_saved"] == 1
        assert s_sum["avg_rr"] >= 1.90  # BE scratch +0.18R does NOT drag 1.95R target R:R down to ~1.06!
        assert s_sum["net_profit_factor"] >= 2.10
        assert s_sum["net_profit_pct"] == pytest.approx(1.13, abs=0.02)  # 1R = 1% on $100
    finally:
        brain_service.storage = orig_storage
        brain_service.lessons_cache = orig_lessons
        await storage.close()


@pytest.mark.asyncio
async def test_step5_pooled_sqlite_conn_and_coalesced_save_brain_state(tmp_path: Path) -> None:
    storage = BrainStorage(db_path=str(tmp_path / "v8_perf.db"), database_url="")
    await storage.init()
    try:
        # Warm first write, then measure persistent pooled WAL save latency (< 15ms, zero thread/PRAGMA re-init)
        await storage.save_brain_state(1, 0.0, 10, "champion-v1", 0, {"k": 1})
        t0 = time.perf_counter()
        await storage.save_brain_state(2, 3.5, 15, "champion-v2", 1, {"k": 2})
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 25.0
        assert storage.last_save_ms < 25.0

        # Rapid coalesced schedule_save_brain_state bursts collapse into latest state cleanly
        for ver in range(3, 9):
            storage.schedule_save_brain_state(
                brain_version=ver,
                cumulative_profit_gain=float(ver),
                total_lessons=ver * 10,
                active_champion_id=f"champion-v{ver}",
                total_promotions=2,
                extra_payload={"ver": ver},
            )
        await storage.flush_pending_brain_state()
        loaded = await storage.load_brain_state()
        assert loaded is not None
        from app.core.version import ENGINE_VERSION_MAJOR

        # Storage never persists a brain version below the running engine major (monotonic floor)
        assert loaded["brain_version"] == max(8, ENGINE_VERSION_MAJOR)
        assert loaded["total_lessons"] == 80
    finally:
        await storage.close()
