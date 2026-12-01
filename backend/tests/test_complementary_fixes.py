"""Comprehensive local tests for Complementary Fix Pack (Fixes 1–5)."""

from __future__ import annotations

from app.core.version import ENGINE_VERSION_MAJOR

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app import config
from app.brain.meta_learner import QuantumMetaLearner, optimize_pair_bayesian
from app.brain.pruner_and_scorecard import ForwardTestScorecard, PairExpectancyPruner
from app.brain.storage import BrainStorage
from app.database import init_db
from app.execution.paper_broker import PaperBroker
from app.market.feed import market_feed
from app.market.instruments import get_instrument
from app.models import GuardrailsConfig, ManualOrderRequest, TickSnapshot
from app.services.audit_report import generate_performance_report_text
from app.services.perf_monitor import EventLoopMonitor
from app.strategies.style_analyzers import scalp_analyzer
from app.utils.fast_json import dumps_str, loads
from app.veteran.models import PairStyleProfile
from app.veteran.service import VeteranMasterService
from app.veteran.validator import run_vectorized_replay


def _make_wave_df(n: int = 420, base: float = 2650.0) -> pd.DataFrame:
    rng = np.random.default_rng(21)
    start = int(datetime(2026, 8, 3, 6, 30, tzinfo=timezone.utc).timestamp())
    px = base
    rows = []
    for i in range(n):
        ts = start + (i // 120) * 86400 + (i % 120) * 300
        o = px
        c = o * (1.0 + 0.00045 + float(rng.normal(0.0, 0.0022)))
        h = max(o, c) + base * 0.0010
        l = min(o, c) - base * 0.0009
        rows.append({"time": ts, "open": round(o, 2), "high": round(h, 2), "low": round(l, 2), "close": round(c, 2), "volume": 1200.0})
        px = c
    return pd.DataFrame(rows)


def test_fix1_asymmetric_winner_scaling_and_xagusd_not_quarantined_by_seed() -> None:
    prof = PairStyleProfile(symbol="XAUUSD", style="INTRADAY")
    assert prof.breakeven_trigger_r >= 1.25
    assert prof.trailing_atr_mult >= 1.80

    # ScalpAnalyzer emits TP1 >= 1.6R and planned_blended_rr >= 1.60 when aligned
    df = _make_wave_df(n=200, base=2650.0)
    spec = get_instrument("XAUUSD")
    last_px = float(df["close"].iloc[-1])
    tick = TickSnapshot(
        symbol="XAUUSD",
        price=last_px,
        bid=last_px - 0.15,
        ask=last_px + 0.15,
        spread_pips=3.0,
        change_24h_pct=0.5,
        volume_24h=100000.0,
        timestamp=int(datetime.now(timezone.utc).timestamp()),
        source="SWISSQUOTE",
        status="LIVE",
    )
    res = scalp_analyzer.analyze(spec, df, df, df, tick)
    assert res.engine_metrics.get("planned_blended_rr", 0.0) >= 1.60

    # XAGUSD profitable in 126D WF must NEVER be quarantined by stale HISTORICAL_REPLAY seed rows.
    # Feed-lock is pinned off: this asserts seed quarantine, not the (process-global, timing-dependent)
    # live quote freshness that other tests leave behind.
    pruner = PairExpectancyPruner(feed_lock_check=lambda _s: False)
    stale_seeds = [
        {"symbol": "XAGUSD", "pnl_r": -1.0, "outcome": 0, "trade_source": "HISTORICAL_REPLAY", "source": "REAL_CANDLE_SEED"}
        for _ in range(12)
    ]
    wf_metrics = {
        "XAUUSD": {"trades": 58, "profit_factor": 1.55, "post_fee_net_pct": 7.17, "positive_folds": 3, "max_drawdown_pct": 2.06, "avg_rr": 1.65},
        "XAGUSD": {"trades": 61, "profit_factor": 1.48, "post_fee_net_pct": 5.74, "positive_folds": 3, "max_drawdown_pct": 5.18, "avg_rr": 1.62},
        "US30": {"trades": 55, "profit_factor": 0.42, "post_fee_net_pct": -10.90, "positive_folds": 1, "max_drawdown_pct": 12.69, "avg_rr": 0.73},
    }
    pruner.update(stale_seeds, wf_metrics)
    assert "XAGUSD" in pruner.focus_set and not pruner.is_quarantined("XAGUSD")
    assert "XAUUSD" in pruner.focus_set
    assert pruner.is_quarantined("US30")


@pytest.mark.asyncio
async def test_fix2_fast_json_and_low_latency_event_loop() -> None:
    import time
    sample = {"arr": np.array([1.25, 2.5]), "sym": "XAUUSD", "ok": True}
    raw = dumps_str(sample)
    parsed = loads(raw)
    assert parsed["sym"] == "XAUUSD" and parsed["arr"] == [1.25, 2.5]

    payload = {"ticks": [{"s": "XAUUSD", "p": 3568.7, "bid": 3568.5, "ask": 3568.9}] * 17}
    t0 = time.perf_counter()
    for _ in range(100):
        _ = dumps_str(payload)
    per_batch_ms = (time.perf_counter() - t0) * 1000.0 / 100.0
    assert per_batch_ms < 1.0

    mon = EventLoopMonitor(maxlen=60)
    task = asyncio.create_task(mon.run())
    try:
        # Allow settle + collect steady samples (Windows default timer tick is ~15.6ms)
        await asyncio.sleep(6.2)
        m = mon.metrics()
        assert m["p95_lag_ms"] < 35.0
        assert m["max_lag_ms"] < 50.0
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_fix3_paper_broker_wires_open_and_closed_forward_scorecard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.brain.meta_learner import brain_service

    monkeypatch.setattr(config.settings, "database_path", str(tmp_path / "fwd_test.db"))
    await init_db()
    orig_q = set(brain_service.pruner.quarantined_set)
    orig_sc = brain_service.scorecard.export_state()
    brain_service.pruner.quarantined_set.discard("XAUUSD")
    brain_service.scorecard.reset()

    try:
        broker = PaperBroker()
        await broker.save_guardrails(GuardrailsConfig(max_leverage=5, auto_execute_enabled=True))
        pos = await broker.open_order(
            ManualOrderRequest(
                symbol="XAUUSD",
                direction="BUY",
                entry_price=3500.0,
                stop_loss=3480.0,
                tp1=3532.0,
                tp2=3555.0,
                tp3=3575.0,
            ),
            live_price=3500.0,
        )
        assert brain_service.scorecard.summary()["open_trades"] == 1

        # Trigger TP2 close on mark_to_market -> closes cleanly and records PAPER_LIVE_FORWARD lesson & scorecard trade
        remaining = await broker.mark_to_market({"XAUUSD": 3560.0})
        assert remaining == []
        sc = brain_service.scorecard.summary()
        assert sc["open_trades"] == 0
        assert sc["total_trades"] >= 1
    finally:
        brain_service.pruner.quarantined_set = orig_q
        brain_service.scorecard.load_state(orig_sc)


@pytest.mark.asyncio
async def test_fix4_clean_reseed_migration_and_veteran_cache_invalidation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_file = str(tmp_path / "reseed.db")
    storage = BrainStorage(db_path=db_file, database_url="")
    await storage.init()
    await storage.save_brain_state(
        brain_version=6,
        cumulative_profit_gain=5.0,
        total_lessons=2,
        active_champion_id="champion-v6",
        total_promotions=3,
        extra_payload={"walk_forward_summary": {"post_fee_net_profit_pct": -99.0}},  # no engine_schema -> must invalidate
    )
    # Insert 1 corrupt REAL_CANDLE_SEED and 1 valid PAPER_LIVE_FORWARD lesson
    await storage.record_lesson({
        "id": "corrupt-seed-1", "symbol": "XAUUSD", "style": "SCALP", "leverage": 20.0,
        "pnl_r": 1.0, "pnl_pct": 1.0, "spread_ratio": 0.35, "htf_alignment": 1.0,
        "source": "REAL_CANDLE_SEED", "trade_source": "HISTORICAL_REPLAY",
    })
    await storage.record_lesson({
        "id": "live-fwd-keep", "symbol": "XAUUSD", "style": "INTRADAY", "leverage": 5.0,
        "pnl_r": 2.1, "pnl_pct": 1.05, "spread_ratio": 0.65, "htf_alignment": 0.72,
        "source": "PAPER", "trade_source": "PAPER_LIVE_FORWARD",
    })

    brain = QuantumMetaLearner(storage=storage)
    await brain.initialize()
    assert brain.brain_version == max(6, ENGINE_VERSION_MAJOR)  # Never resets to v1 (floored at engine major)
    assert brain.walk_forward_summary == {}  # Old schema invalidated
    lesson_ids = {r["id"] for r in brain.lessons_cache}
    assert "corrupt-seed-1" not in lesson_ids
    assert "live-fwd-keep" in lesson_ids
    await brain.close()

    # Veteran stale 20.0x last_blind_replay invalidation on load()
    monkeypatch.setattr(config.settings, "database_path", str(tmp_path / "vet_inv.db"))
    await init_db()
    from app.database import set_setting
    from app.veteran.service import VETERAN_SETTINGS_KEY
    await set_setting(VETERAN_SETTINGS_KEY, {"version": 4, "last_blind_replay": {"avg_leverage": 20.0, "after_net_profit_pct": 12.15}})
    vsvc = VeteranMasterService()
    await vsvc.load()
    assert vsvc.version == 4
    assert vsvc.last_blind_replay is None

    # Audit report renders Section 6 open/closed live forward counts cleanly
    txt = generate_performance_report_text()
    assert "Açık Canlı Test Pozisyonu" in txt


def test_fix5_spot_parity_and_delayed_scalp_lock() -> None:
    parity = market_feed.parity_snapshot("15m")
    assert len(parity) == 17
    for row in parity:
        if row.get("is_fallback"):
            assert row.get("scalp_locked") is True
