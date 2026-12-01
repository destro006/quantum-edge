"""Tests for Always-On Approved Signal Simulator, MFE/MAE Tracking & AI Self-Learning Engine."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from app.brain.meta_learner import brain_service
from app.brain.signal_learner import (
    capture_entry_snapshot,
    classify_trade_pathology,
    signal_learner,
)
from app.brain.storage import BrainStorage, compute_lesson_weight
from app.config import settings
from app.database import init_db
from app.execution.paper_broker import paper_broker
from app.main import api_sim_signal_report
from app.market.instruments import get_instrument
from app.models import ManualOrderRequest, PillarBreakdown, SignalRecord, TickSnapshot
from app.services.audit_report import generate_performance_report_text
from app.simulation.engine import MarketContext, SimulationEngine
from app.simulation.news_sync import neutral_decision
from app.strategies.base import StrategyResult
from app.strategies.confluence import confluence_scorer


def _make_live_tick(symbol: str, price: float, spread_pips: float = 0.8) -> TickSnapshot:
    spec = get_instrument(symbol)
    half = spread_pips * spec.pip_size * 0.5
    return TickSnapshot(
        symbol=spec.symbol,
        price=round(price, spec.decimals),
        bid=round(price - half, spec.decimals),
        ask=round(price + half, spec.decimals),
        spread_pips=spread_pips,
        change_24h_pct=1.15,
        volume_24h=350000.0,
        timestamp=int(datetime(2026, 11, 27, 14, 0, tzinfo=timezone.utc).timestamp() * 1000),
        status="LIVE",
        source="BINANCE WS" if spec.asset_class == "CRYPTO" else "SWISSQUOTE SPOT",
    )


def _make_qualified_signal(
    symbol: str = "XAUUSD",
    style: str = "INTRADAY",
    direction: str = "BUY",
    entry: float = 2650.0,
    sl_dist: float = 10.0,
    confidence: int = 84,
    regime: str = "TRENDING",
) -> SignalRecord:
    spec = get_instrument(symbol)
    d = 1.0 if direction == "BUY" else -1.0
    sl = round(entry - d * sl_dist, spec.decimals)
    tp1 = round(entry + d * sl_dist * 1.6, spec.decimals)
    tp2 = round(entry + d * sl_dist * 2.5, spec.decimals)
    tp3 = round(entry + d * sl_dist * 4.0, spec.decimals)
    return SignalRecord(
        id=f"sig-{symbol}-{style}-{direction}",
        symbol=spec.symbol,
        display_name=spec.display_name,
        asset_class=spec.asset_class,
        engine_key=spec.engine_key,
        timeframe="5m" if style == "SCALP" else ("4h" if style == "SWING" else "15m"),
        style=style,  # type: ignore[arg-type]
        htf_bias="BULLISH" if direction == "BUY" else "BEARISH",
        direction=direction,  # type: ignore[arg-type]
        status="QUALIFIED",
        confidence=confidence,
        pillars=PillarBreakdown(
            technical_score=86.0,
            momentum_score=82.0,
            ai_sentiment_score=78.0,
            rr_spread_score=88.0,
            weighted_total=84.3,
        ),
        entry_low=round(entry - spec.pip_size * 2, spec.decimals),
        entry_high=round(entry + spec.pip_size * 2, spec.decimals),
        stop_loss=sl,
        sl_pct=round((sl_dist / entry) * 100.0, 2),
        tp1=tp1,
        tp2=tp2,
        tp3=tp3,
        rr_ratio=2.5,
        spread_pips=0.8,
        pattern_name="SMC_OB_FVG_CONTINUATION",
        ai_news_check="Pozitif Makro Akış",
        ai_provider="Local-FinLexicon",
        reasoning="HTF uyumlu likidite süpürmesi + FVG onayı",
        recommended_leverage=4,
        projected_roe_pct=6.2,
        projected_roe_tp2_pct=9.8,
        liquidation_price=round(entry - d * sl_dist * 6.0, spec.decimals),
        broker_leverage_ratio="1:500",
        ml_win_prob=64.0,
        active_regime=regime,
        pair_tier="FOCUS",
        cost_to_tp1_pct=4.5,
        killzone_label="Londra/NY Kesişimi",
        is_a_plus=True,
        can_execute=True,
        ai_news_has_data=True,
        news_guard_active=False,
        created_at=datetime.now(timezone.utc).isoformat(),
    )


def _sample_13_features(symbol: str = "XAUUSD", style: str = "INTRADAY", chop: float = 36.5, vol: float = 1.45) -> dict:
    return {
        "symbol": symbol,
        "style": style,
        "active_regime": "TRENDING",
        "atr_ratio": 1.18,
        "adx": 29.4,
        "chop": chop,
        "ewo": 0.42,
        "rsi4": 58.2,
        "vwap_dist": 0.65,
        "relative_vol": vol,
        "spread_ratio": 0.28,
        "news_sentiment": 0.35,
        "utc_hour": 14,
        "htf_alignment": 0.82,
    }


@asynccontextmanager
async def _isolated_brain_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    old_storage = brain_service.storage
    old_lessons = list(brain_service.lessons_cache)
    old_total = brain_service.total_lessons
    old_sources = dict(brain_service.source_counts)
    old_db_path = settings.database_path

    tmp_brain_db = str(tmp_path / "test_quantum_brain.db")
    tmp_edge_db = str(tmp_path / "test_quantum_edge.db")
    monkeypatch.setattr(settings, "database_path", tmp_edge_db)

    temp_storage = BrainStorage(db_path=tmp_brain_db, database_url="")
    await temp_storage.init()
    brain_service.storage = temp_storage
    brain_service.lessons_cache = []
    brain_service.total_lessons = 0
    brain_service.source_counts = {}
    await init_db()
    paper_broker._invalidate_caches()
    await signal_learner.initialize()

    monkeypatch.setattr(
        "app.brain.meta_learner.quant_pool.run_cpu",
        AsyncMock(return_value={"fitted": False}),
    )
    # These tests exercise the simulator's own mechanics; the QUALIFIED signals are treated as already
    # approved upstream by the v12 NFI core (as the live engine loop guarantees).
    from tests.nfi_fixtures import approve_upstream_nfi_entry

    approve_upstream_nfi_entry(monkeypatch)

    try:
        yield temp_storage
    finally:
        await signal_learner.wait_pending_tasks()
        signal_learner.reset_memory()
        brain_service.storage = old_storage
        brain_service.lessons_cache = old_lessons
        brain_service.total_lessons = old_total
        brain_service.source_counts = old_sources
        monkeypatch.setattr(settings, "database_path", old_db_path)
        paper_broker._invalidate_caches()


@pytest.mark.asyncio
async def test_auto_signal_simulator_scaleout_chandelier_cooldown_and_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _isolated_brain_env(tmp_path, monkeypatch) as isolated_brain_env:
        await _body_test_sim(isolated_brain_env, monkeypatch)


async def _body_test_sim(
    isolated_brain_env: BrainStorage,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Ensure Broker Auto-Trade is explicitly OFF and PaperBroker.open_order is never called
    guardrails = await paper_broker.get_guardrails()
    assert guardrails.auto_execute_enabled is False
    broker_spy = AsyncMock(side_effect=AssertionError("Real/Paper broker must not be called by SignalSimulator"))
    monkeypatch.setattr(paper_broker, "open_order", broker_spy)

    sig = _make_qualified_signal("XAUUSD", "SCALP", "BUY", entry=2650.0, sl_dist=10.0)
    tick = _make_live_tick("XAUUSD", 2650.0, spread_pips=0.8)
    feats = _sample_13_features("XAUUSD", "SCALP", chop=34.0, vol=1.55)
    t0 = 1_760_000_000.0

    opened = await signal_learner.on_qualified_signal(sig, tick, live_features=feats, now_ts=t0)
    assert opened is not None
    assert opened["status"] == "OPEN"
    assert opened["entry_price"] > 2650.0  # half-spread + slippage applied
    assert opened["total_cost_usd"] > 0.0

    # Max 1 open simulated trade per (symbol, style)
    dup = await signal_learner.on_qualified_signal(sig, tick, live_features=feats, now_ts=t0 + 5.0)
    assert dup is None

    #Different style on same symbol IS allowed independently
    sig_intra = _make_qualified_signal("XAUUSD", "INTRADAY", "BUY", entry=2650.0, sl_dist=12.0)
    opened_intra = await signal_learner.on_qualified_signal(sig_intra, tick, live_features=feats, now_ts=t0 + 6.0)
    assert opened_intra is not None

    # Verify exact 13-feature snapshot + 4 pillars persisted
    snap = json.loads(opened["entry_snapshot_json"])
    for req_key in (
        "symbol",
        "style",
        "active_regime",
        "atr_ratio",
        "adx",
        "chop",
        "ewo",
        "rsi4",
        "vwap_dist",
        "relative_vol",
        "spread_ratio",
        "news_sentiment",
        "utc_hour",
        "htf_alignment",
        "signal_id",
        "engine_key",
        "pattern_name",
        "confidence",
        "technical_score",
        "momentum_score",
        "ai_sentiment_score",
        "rr_spread_score",
    ):
        assert req_key in snap

    # Step 1: Adverse dip to track MAE (-0.4R), then surge past TP1 -> 35% scale-out + +0.25R fee-plus BE
    await signal_learner.on_ticks({"XAUUSD": 2646.2}, now_ts=t0 + 20.0)
    open_scalp = signal_learner._open_by_key[("XAUUSD", "SCALP")]
    assert open_scalp["mae_r"] >= 0.35

    await signal_learner.on_ticks({"XAUUSD": float(opened["tp1"]) + 0.5}, now_ts=t0 + 40.0)
    open_scalp = signal_learner._open_by_key[("XAUUSD", "SCALP")]
    assert open_scalp["tp1_hit"] is True
    assert open_scalp["breakeven_armed"] is True
    from app.brain.signal_learner import TP1_FRACTION, TP2_FRACTION
    from app.quant.alpha_v9 import QUANT_V9_EXIT_PARAMS

    assert abs(open_scalp["quantity"] - opened["initial_quantity"] * (1.0 - TP1_FRACTION)) < 1e-5
    assert open_scalp["stop_loss"] >= opened["entry_price"] + opened["risk_px"] * (QUANT_V9_EXIT_PARAMS["be_lock_r"] - 0.01)

    # Step 2: Surge past TP2 -> another 35% scale-out, leaving 30% runner with 2.2x ATR Chandelier stop
    await signal_learner.on_ticks({"XAUUSD": float(opened["tp2"]) + 2.0}, now_ts=t0 + 60.0)
    open_scalp = signal_learner._open_by_key[("XAUUSD", "SCALP")]
    # TP2 is no longer a separate scale-out stage: the post-TP1 runner is managed by the Chandelier trail
    assert open_scalp["trailing_active"] is True
    assert abs(open_scalp["quantity"] - opened["initial_quantity"] * (1.0 - TP1_FRACTION - TP2_FRACTION)) < 1e-5
    chandelier_sl = open_scalp["stop_loss"]
    assert chandelier_sl > opened["entry_price"]

    # Step 3: Pullback hits ratcheted Chandelier stop -> closes 30% runner profitably as CLEAN_TREND_CAPTURE
    closed_list = await signal_learner.on_ticks({"XAUUSD": chandelier_sl - 0.2}, now_ts=t0 + 90.0, await_background=True)
    closed_scalp = next(c for c in closed_list if c["style"] == "SCALP")
    assert closed_scalp["exit_reason"] == "TRAILING_STOP"
    # Wider 3.0x ATR runner trail (v9+) locks less on this scripted pullback than the old 2.2x trail did
    assert closed_scalp["pnl_r"] > 0.5
    assert closed_scalp["mfe_r"] >= 2.2
    assert closed_scalp["mae_r"] >= 0.35
    assert closed_scalp["pathology"] == "CLEAN_TREND_CAPTURE"
    assert broker_spy.call_count == 0

    # Verify 15-minute (900s) same-direction cooldown after close
    blocked_reentry = await signal_learner.on_qualified_signal(sig, tick, live_features=feats, now_ts=t0 + 90.0 + 300.0)
    assert blocked_reentry is None

    # Opposite direction is NOT blocked by BUY cooldown
    sig_sell = _make_qualified_signal("XAUUSD", "SCALP", "SELL", entry=2650.0, sl_dist=10.0)
    allowed_opp = await signal_learner.on_qualified_signal(sig_sell, tick, live_features=feats, now_ts=t0 + 90.0 + 310.0)
    assert allowed_opp is not None
    # Close opposite trade and verify same-direction BUY opens cleanly after 900s
    await signal_learner.on_ticks({"XAUUSD": float(allowed_opp["stop_loss"]) + 1.0}, now_ts=t0 + 90.0 + 320.0)
    allowed_after_cooldown = await signal_learner.on_qualified_signal(
        sig, tick, live_features=feats, now_ts=t0 + 90.0 + 905.0
    )
    assert allowed_after_cooldown is not None

    # Check trade_lessons persisted with PAPER_LIVE_FORWARD and 2.0x ML weight + exact 13 features
    lessons = await isolated_brain_env.load_lessons(limit=20)
    sim_lesson = next(l for l in lessons if l["id"] == f"sigsim-{closed_scalp['id']}")
    assert sim_lesson["trade_source"] == "PAPER_LIVE_FORWARD"
    assert compute_lesson_weight(sim_lesson) == 2.0
    assert abs(float(sim_lesson["adx"]) - 29.4) < 0.2
    assert abs(float(sim_lesson["mfe_r"]) - closed_scalp["mfe_r"]) < 0.02
    assert abs(float(sim_lesson["mae_r"]) - closed_scalp["mae_r"]) < 0.02


@pytest.mark.asyncio
async def test_paper_broker_and_sim_engine_capture_13_features_and_mfe_mae(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _isolated_brain_env(tmp_path, monkeypatch) as isolated_brain_env:
        await _body_test_mfe_mae(isolated_brain_env)


async def _body_test_mfe_mae(
    isolated_brain_env: BrainStorage,
) -> None:
    # 1. PaperBroker entry_snapshot_json + MFE/MAE -> closed lesson
    spec = get_instrument("BTC/USDT")
    sig = _make_qualified_signal("BTC/USDT", "INTRADAY", "BUY", entry=92000.0, sl_dist=900.0)
    _, snap_json = capture_entry_snapshot(
        symbol="BTC/USDT",
        style="INTRADAY",
        direction="BUY",
        signal=sig,
        live_features=_sample_13_features("BTC/USDT", "INTRADAY", chop=39.2, vol=1.62),
    )
    pos = await paper_broker.open_order(
        ManualOrderRequest(
            symbol="BTC/USDT",
            direction="BUY",
            broker="PAPER",
            entry_price=92000.0,
            stop_loss=91100.0,
            tp1=93500.0,
            tp2=94400.0,
            tp3=95600.0,
            signal_id=sig.id,
            entry_snapshot_json=snap_json,
        ),
        live_price=92000.0,
    )
    assert pos.entry_snapshot_json
    await paper_broker.mark_to_market({"BTC/USDT": 91600.0})  # adverse excursion
    await paper_broker.mark_to_market({"BTC/USDT": 92950.0})  # favorable excursion > +1R
    await paper_broker.mark_to_market({"BTC/USDT": 91050.0})  # stop hit

    lessons = await isolated_brain_env.load_lessons(limit=20)
    paper_lsn = next(l for l in lessons if l["id"] == f"paper-{pos.id}")
    assert paper_lsn["mfe_r"] >= 0.9
    assert paper_lsn["mae_r"] >= 0.4
    assert abs(float(paper_lsn["chop"]) - 39.2) < 0.2
    assert abs(float(paper_lsn["relative_vol"]) - 1.62) < 0.05

    # 2. SimulationEngine entry_snapshot_json + MFE/MAE -> pending_lessons
    sim_eng = SimulationEngine()
    sim_eng.contexts["BTC/USDT"] = MarketContext(
        atr=450.0,
        ema20=91800.0,
        swing_low=90900.0,
        swing_high=93500.0,
        rsi=55.0,
        delta_z=0.1,
        updated_ts=1000.0,
        atr_median=420.0,
    )
    sim_pos = await sim_eng.open_position(
        "MANUAL",
        spec,
        "BUY",
        92000.0,
        92000.0,
        91100.0,
        93500.0,
        94400.0,
        95600.0,
        82,
        85,
        neutral_decision("BTC/USDT", "BUY"),
        signal=sig,
        entry_snapshot_json=snap_json,
    )
    sim_eng.on_tick({"BTC/USDT": 91550.0}, 1000.0)
    sim_eng.on_tick({"BTC/USDT": 92800.0}, 1010.0)
    sim_eng.on_tick({"BTC/USDT": 91000.0}, 1020.0)
    assert len(sim_eng.pending_lessons) == 1
    sim_lsn = sim_eng.pending_lessons[0]
    assert sim_lsn["id"] == f"sim-{sim_pos.id}"
    assert sim_lsn["mfe_r"] >= 0.85
    assert sim_lsn["mae_r"] >= 0.45
    assert abs(float(sim_lsn["chop"]) - 39.2) < 0.2


@pytest.mark.asyncio
async def test_pathology_calibration_bounds_invariants_ai_review_and_txt_section8(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _isolated_brain_env(tmp_path, monkeypatch) as isolated_brain_env:
        await _body_test_calib(isolated_brain_env, monkeypatch)


async def _body_test_calib(
    isolated_brain_env: BrainStorage,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evo_spy = AsyncMock(return_value={"created_shadows": 1, "state": {}})
    monkeypatch.setattr(brain_service, "run_evolution_cycle", evo_spy)

    # Verify pathology classifier edge cases directly
    assert classify_trade_pathology(pnl_r=-0.95, mfe_r=1.05, chop=42.0, relative_vol=1.3) == "REVERSED_FROM_PROFIT"
    assert classify_trade_pathology(pnl_r=-1.02, mfe_r=0.12, chop=58.0, relative_vol=0.75) == "FALSE_BREAKOUT_CHOP"
    assert classify_trade_pathology(pnl_r=1.65, mfe_r=2.10, chop=35.0, relative_vol=1.4) == "CLEAN_TREND_CAPTURE"

    # Baseline Confluence score BEFORE calibration on EURUSD SCALP
    spec_eur = get_instrument("EURUSD")
    tick_eur = _make_live_tick("EURUSD", 1.0850, spread_pips=0.5)
    strat = StrategyResult(
        timeframe="5m",
        style="SCALP",
        direction="BUY",
        htf_bias="BULLISH",
        pattern_name="FX_LONDON_PULLBACK",
        technical_score=80.0,
        momentum_score=78.0,
        entry_low=1.0848,
        entry_high=1.0852,
        stop_loss=1.0830,
        tp1=1.0885,
        tp2=1.0905,
        tp3=1.0935,
        rr_ratio=2.75,
        reasoning="Test kurulum",
    )
    base_sig = confluence_scorer.evaluate(
        spec=spec_eur,
        strategy=strat,
        tick=tick_eur,
        ai_sentiment=0.2,
        ai_summary="Pozitif",
        ai_provider="Local-FinLexicon",
        current_utc_hour=14,
        ml_win_prob=60.0,
        active_regime="RANGING",
        pair_tier="FOCUS",
    )

    # Feed 5 losing EURUSD SCALP trades -> triggers milestone #5 Turkish AI Review + evolution + [-10.0, -2.0] penalty
    t_cursor = 1_760_100_000.0
    for i in range(5):
        sig_lose = _make_qualified_signal(
            "EURUSD", "SCALP", "BUY", entry=1.0850, sl_dist=0.0020, regime="RANGING"
        )
        opened = await signal_learner.on_qualified_signal(
            sig_lose,
            tick_eur,
            live_features=_sample_13_features("EURUSD", "SCALP", chop=61.0, vol=0.72),
            now_ts=t_cursor,
        )
        assert opened is not None
        if i == 0:
            # First trade reaches +0.95R before reversing to stop -> REVERSED_FROM_PROFIT
            await signal_learner.on_ticks({"EURUSD": float(opened["entry_price"]) + opened["risk_px"] * 0.96}, now_ts=t_cursor + 10.0)
        await signal_learner.on_ticks(
            {"EURUSD": float(opened["stop_loss"]) - 0.0003},
            now_ts=t_cursor + 30.0,
            await_background=True,
        )
        t_cursor += 1000.0  # advance past 900s cooldown

    pen_delta, _ = signal_learner.get_calibration_adjustment("forex_majors", "EURUSD", "SCALP", "RANGING")
    assert -10.0 <= pen_delta <= -2.0

    pen_sig = confluence_scorer.evaluate(
        spec=spec_eur,
        strategy=strat,
        tick=tick_eur,
        ai_sentiment=0.2,
        ai_summary="Pozitif",
        ai_provider="Local-FinLexicon",
        current_utc_hour=14,
        ml_win_prob=60.0,
        active_regime="RANGING",
        pair_tier="FOCUS",
    )
    assert pen_sig.pillars.technical_score < base_sig.pillars.technical_score
    # Exact 4-pillar weighted sum invariant within ±1.0
    recomputed_pen = (
        0.40 * pen_sig.pillars.technical_score
        + 0.25 * pen_sig.pillars.momentum_score
        + 0.20 * pen_sig.pillars.ai_sentiment_score
        + 0.15 * pen_sig.pillars.rr_spread_score
    )
    assert abs(recomputed_pen - pen_sig.confidence) <= 1.0

    # Verify milestone #5 Turkish AI Review & Evolution trigger
    assert evo_spy.await_count == 1
    assert evo_spy.await_args.kwargs["max_pairs"] == 2
    assert "EURUSD" in evo_spy.await_args.kwargs["symbols"]

    # Now feed 5 winning XAUUSD INTRADAY trades -> triggers milestone #10 + [+1.5, +5.0] boost
    spec_gold = get_instrument("XAUUSD")
    tick_gold = _make_live_tick("XAUUSD", 2660.0, spread_pips=0.6)
    strat_gold = StrategyResult(
        timeframe="15m",
        style="INTRADAY",
        direction="BUY",
        htf_bias="BULLISH",
        pattern_name="GOLD_SMC_SWEEP",
        technical_score=80.0,
        momentum_score=80.0,
        entry_low=2659.5,
        entry_high=2660.5,
        stop_loss=2650.0,
        tp1=2678.0,
        tp2=2686.0,
        tp3=2702.0,
        rr_ratio=2.6,
        reasoning="Altın kurulum",
    )
    base_gold = confluence_scorer.evaluate(
        spec=spec_gold,
        strategy=strat_gold,
        tick=tick_gold,
        ai_sentiment=0.25,
        ai_summary="Pozitif",
        ai_provider="Local-FinLexicon",
        current_utc_hour=14,
        ml_win_prob=62.0,
        active_regime="TRENDING",
        pair_tier="FOCUS",
    )
    for _ in range(5):
        sig_win = _make_qualified_signal("XAUUSD", "INTRADAY", "BUY", entry=2660.0, sl_dist=10.0, regime="TRENDING")
        opened_g = await signal_learner.on_qualified_signal(
            sig_win,
            tick_gold,
            live_features=_sample_13_features("XAUUSD", "INTRADAY", chop=32.0, vol=1.7),
            now_ts=t_cursor,
        )
        assert opened_g is not None
        await signal_learner.on_ticks(
            {"XAUUSD": float(opened_g["tp3"]) + 2.0},
            now_ts=t_cursor + 45.0,
            await_background=True,
        )
        t_cursor += 1000.0

    boost_delta, _ = signal_learner.get_calibration_adjustment("gold_smc", "XAUUSD", "INTRADAY", "TRENDING")
    assert 1.5 <= boost_delta <= 5.0

    boost_gold = confluence_scorer.evaluate(
        spec=spec_gold,
        strategy=strat_gold,
        tick=tick_gold,
        ai_sentiment=0.25,
        ai_summary="Pozitif",
        ai_provider="Local-FinLexicon",
        current_utc_hour=14,
        ml_win_prob=62.0,
        active_regime="TRENDING",
        pair_tier="FOCUS",
    )
    assert boost_gold.pillars.technical_score > base_gold.pillars.technical_score
    recomputed_boost = (
        0.40 * boost_gold.pillars.technical_score
        + 0.25 * boost_gold.pillars.momentum_score
        + 0.20 * boost_gold.pillars.ai_sentiment_score
        + 0.15 * boost_gold.pillars.rr_spread_score
    )
    assert abs(recomputed_boost - boost_gold.confidence) <= 1.0

    # API report & Turkish .TXT Section 8 verification
    report = await api_sim_signal_report()
    assert report["kpis"]["closed_count"] == 10
    assert len(report["ai_reviews"]) == 2
    assert "başarı oranı" in report["ai_reviews"][0]["review_tr"].lower() or "pf" in report["ai_reviews"][0]["review_tr"].lower()
    pathologies = {r["pathology"] for r in report["recent_closed"]}
    assert {"REVERSED_FROM_PROFIT", "FALSE_BREAKOUT_CHOP", "CLEAN_TREND_CAPTURE"}.issubset(pathologies)

    txt = generate_performance_report_text()
    assert "8. ONAYLI SİNYAL SİMÜLATÖRÜ KÂR/ZARAR & AI ÖZ-ÖĞRENME RAPORU" in txt
    assert "EURUSD" in txt and "XAUUSD" in txt
