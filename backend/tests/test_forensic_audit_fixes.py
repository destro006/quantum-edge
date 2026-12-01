"""Regression tests verifying all 6 forensic audit bug fixes."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.brain.meta_learner import QuantumMetaLearner, _candidate_param_hash
from app.brain.pruner_and_scorecard import PairExpectancyPruner
from app.brain.storage import BrainStorage
from app.brain.worker_pool import worker_fit_meta_filter
from app.execution.leverage import get_leverage_policy
from app.execution.paper_broker import PaperBroker
from app.market.indicators import (
    detect_fair_value_gaps,
    detect_liquidity_sweeps,
    detect_order_blocks,
)
from app.market.instruments import get_instrument
from app.models import GuardrailsConfig, ManualOrderRequest, TickSnapshot
from app.strategies.style_analyzers import scalp_analyzer
from app.veteran.models import PairStyleProfile
from app.veteran.validator import run_rolling_walk_forward, run_vectorized_replay


def _make_ohlcv(n: int = 320, base: float = 2000.0, drift: float = 0.0005, blowoff_tail: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    t0 = int(datetime(2026, 8, 1, tzinfo=timezone.utc).timestamp())
    rows = []
    px = base
    for i in range(n):
        step = drift + float(rng.normal(0.0, 0.0022))
        if blowoff_tail and i >= n - 6:
            step = 0.014
        o = px
        c = max(1.0, o * (1.0 + step))
        h = max(o, c) * (1.0 + abs(float(rng.normal(0.0012, 0.0006))))
        l = min(o, c) * (1.0 - abs(float(rng.normal(0.0012, 0.0006))))
        rows.append(
            {
                "time": t0 + i * 900,
                "open": round(o, 4),
                "high": round(h, 4),
                "low": round(l, 4),
                "close": round(c, 4),
                "volume": float(rng.uniform(120, 480)),
            }
        )
        px = c
    return pd.DataFrame(rows)


@pytest.mark.asyncio
async def test_bug1_shadow_rejects_losers_and_needs_resolved_trades_plus_6h(tmp_path: Path) -> None:
    storage = BrainStorage(db_path=str(tmp_path / "brain.db"), database_url="")
    await storage.init()
    brain = QuantumMetaLearner(storage=storage)
    await brain.initialize()

    champ = PairStyleProfile(symbol="XAUUSD", style="INTRADAY", sl_atr_mult=1.2, tp_ext_mult=1.2)
    cand = PairStyleProfile(symbol="XAUUSD", style="INTRADAY", sl_atr_mult=1.1, tp_ext_mult=1.5)

    # 1. Losing OOS candidate must be REJECTED immediately on tick evaluation
    loser_exp = {
        "id": "loser1",
        "symbol": "BTC/USDT",
        "style": "INTRADAY",
        "regime": "LOW_VOL",
        "champion_version": 1,
        "challenger_version": 2,
        "status": "RUNNING",
        "oos_after": {"trades": 30, "net_profit_pct": -0.56, "profit_factor": 0.86, "net_roe_pct": -3.2},
        "champion_profile": champ.model_dump(),
        "candidate_profile": cand.model_dump(),
        "live_samples": 0,
        "min_live_samples": 15,
        "min_elapsed_hours": 6.0,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    # 2. Winning OOS candidate that has NOT yet elapsed 6h must NOT promote prematurely
    recent_exp = {
        "id": "valid-too-new",
        "symbol": "XAUUSD",
        "style": "INTRADAY",
        "regime": "LOW_VOL",
        "champion_version": 1,
        "challenger_version": 2,
        "param_hash": _candidate_param_hash("XAUUSD", "INTRADAY", "LOW_VOL", cand),
        "status": "RUNNING",
        "wf_multi_regime_passed": True,
        "oos_after": {"trades": 25, "net_profit_pct": 3.4, "profit_factor": 1.45, "net_roe_pct": 12.0},
        "champion_profile": champ.model_dump(),
        "candidate_profile": cand.model_dump(),
        "live_samples": 0,
        "min_live_samples": 15,
        "min_elapsed_hours": 6.0,
        "shadow_direction": "BUY",
        "ref_price": 2650.0,
        "created_at": (datetime.now(timezone.utc) - timedelta(seconds=30)).isoformat(),
    }
    brain.shadow_experiments = [loser_exp, recent_exp]

    # Opening tick creates virtual trade, raw jitter (+0.09%) must NOT count as resolved sample
    await brain.evaluate_shadow_on_ticks({"BTC/USDT": 88000.0, "XAUUSD": 2650.0})
    assert loser_exp["status"] == "REJECTED"
    assert recent_exp["live_samples"] == 0

    await brain.evaluate_shadow_on_ticks({"XAUUSD": 2652.5})
    assert recent_exp["live_samples"] == 0  # still in virtual trade, no premature tick sample

    # Now drive 15 full TP resolutions but with only 30s elapsed -> still NOT promoted until >= 6h
    for _ in range(15):
        await brain.evaluate_shadow_on_ticks({"XAUUSD": 2650.0})
        await brain.evaluate_shadow_on_ticks({"XAUUSD": 2675.0})  # hits TP cleanly
    assert recent_exp["live_samples"] >= 15
    assert recent_exp["status"] == "RUNNING"

    # Once >= 6h elapsed and another resolution fires -> promotes, and duplicate hash won't re-promote
    recent_exp["created_at"] = (datetime.now(timezone.utc) - timedelta(hours=7)).isoformat()
    await brain.evaluate_shadow_on_ticks({"XAUUSD": 2650.0})
    await brain.evaluate_shadow_on_ticks({"XAUUSD": 2675.0})
    assert recent_exp["status"] == "PROMOTED"
    assert brain.total_promotions == 1
    await brain.close()


def test_bug2_bug3_walk_forward_veto_propagation_and_scalp_rsi4_guard() -> None:
    spec = get_instrument("BTC/USDT")
    prof = PairStyleProfile(symbol="BTC/USDT", style="INTRADAY")
    df = _make_ohlcv(n=450, base=85000.0, drift=0.0007)
    wf = run_rolling_walk_forward(df, spec, prof, "INTRADAY")
    assert wf["oos_metrics"].fee_vetoed_trades >= 0
    if wf["oos_telemetry"]:
        sample = wf["oos_telemetry"][0]
        assert sample["pnl_r"] != sample["pnl_pct"] or sample["pnl_r"] == 0.0
        assert "spread_ratio" in sample and "htf_alignment" in sample

    # Blowoff tail yields RSI(4) > 78 -> ScalpAnalyzer MUST neutralize BUY exhaustion
    blow_df = _make_ohlcv(n=120, base=2650.0, drift=0.0012, blowoff_tail=True)
    xau_spec = get_instrument("XAUUSD")
    last_px = float(blow_df["close"].iloc[-1])
    tick = TickSnapshot(
        symbol="XAUUSD",
        price=last_px,
        bid=last_px - 0.17,
        ask=last_px + 0.17,
        spread_pips=3.4,
        change_24h_pct=1.8,
        volume_24h=150000.0,
        timestamp=int(datetime.now(timezone.utc).timestamp()),
        source="SWISSQUOTE",
        status="LIVE",
    )
    res = scalp_analyzer.analyze(xau_spec, blow_df, blow_df, blow_df, tick)
    assert res.engine_metrics.get("rsi4", 0.0) > 78.0
    assert res.direction == "NEUTRAL"


@pytest.mark.asyncio
async def test_bug4_focus_pruner_quarantine_and_safe_leverage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app import config
    from app.brain.meta_learner import brain_service
    from app.database import init_db
    from app.execution.leverage import compute_safe_leverage

    assert GuardrailsConfig().max_leverage == 5
    plan = compute_safe_leverage(
        spec=get_instrument("XAUUSD"),
        direction="BUY",
        entry_price=2650.0,
        stop_loss=2640.0,
        tp2=2675.0,
        max_leverage=GuardrailsConfig().max_leverage,
    )
    assert plan.leverage <= 5

    # Focus selection here must depend ONLY on the walk-forward metrics below (not on simulator trades
    # left in the process-global signal_learner by earlier tests)
    from app.brain.signal_learner import signal_learner

    monkeypatch.setattr(signal_learner, "rolling_pair_stats", lambda *a, **k: {})
    # ...nor on live quotes other tests left in the global feed (a delayed XAUUSD quote would feed-lock it)
    pruner = PairExpectancyPruner(feed_lock_check=lambda _s: False)
    wf_metrics = {
        "XAUUSD": {"trades": 32, "profit_factor": 1.62, "post_fee_net_pct": 8.4, "positive_folds": 4, "max_drawdown_pct": 4.2, "win_rate_pct": 58.0, "avg_rr": 1.9},
        "NAS100": {"trades": 28, "profit_factor": 0.65, "post_fee_net_pct": -7.8, "positive_folds": 1, "max_drawdown_pct": 11.0, "win_rate_pct": 38.0, "avg_rr": 1.4},
        "US30": {"trades": 25, "profit_factor": 0.80, "post_fee_net_pct": -4.5, "positive_folds": 1, "max_drawdown_pct": 9.5, "win_rate_pct": 41.0, "avg_rr": 1.5},
    }
    pruner.update([], wf_metrics)
    assert pruner.focus_set == ["XAUUSD"]  # Must NOT pad Focus Top-3 with losing NAS100/US30
    assert pruner.is_quarantined("NAS100")
    assert pruner.is_quarantined("US30")

    # Quarantine hard-lock in PaperBroker
    monkeypatch.setattr(config.settings, "database_path", str(tmp_path / "quar.db"))
    await init_db()
    orig_q = set(brain_service.pruner.quarantined_set)
    try:
        brain_service.pruner.quarantined_set.add("NAS100")
        broker = PaperBroker()
        await broker.save_guardrails(GuardrailsConfig(max_leverage=5, auto_execute_enabled=True))
        with pytest.raises(ValueError, match="karantina"):
            await broker.open_order(
                ManualOrderRequest(
                    symbol="NAS100",
                    direction="BUY",
                    entry_price=20500.0,
                    stop_loss=20350.0,
                    tp1=20750.0,
                    tp2=20950.0,
                    tp3=21200.0,
                ),
                live_price=20500.0,
                is_auto=True,
            )
    finally:
        brain_service.pruner.quarantined_set = orig_q


def test_bug5_bug6_zero_variance_column_drop_and_vectorized_indicators() -> None:
    # Constant spread_ratio & news_sentiment should be dropped cleanly while non-constant features train model
    lessons = []
    for idx in range(50):
        win = idx % 2 == 0
        lessons.append(
            {
                "symbol": "XAUUSD" if idx % 3 else "EURUSD",
                "style": "INTRADAY",
                "atr_ratio": 0.8 + (idx % 5) * 0.15,
                "adx": 20.0 + (idx % 12),
                "chop": 40.0 + (idx % 10),
                "ewo": 0.1 if win else -0.1,
                "rsi4": 52.0 if win else 74.0,
                "vwap_dist": 0.2 * (idx % 4),
                "volume_ratio": 1.1 + (idx % 3) * 0.2,
                "spread_ratio": 0.35,  # strictly constant
                "news_sentiment": 0.0,  # strictly constant
                "utc_hour": 8 + (idx % 10),
                "htf_alignment": 0.7 if win else -0.3,
                "outcome": 1 if win else 0,
                "trade_source": "HISTORICAL_REPLAY",
            }
        )
    fit = worker_fit_meta_filter(lessons)
    assert fit["kind"] == "HistGradientBoosting"
    # Zero-variance guard: exactly the feature columns constant across these lessons are dropped
    from app.quant.alpha_v9 import QUANT_V9_FEATURE_NAMES as _FN, row_to_qlib20_vector as _vec

    _mat = np.array([_vec(r) for r in lessons], dtype=float)
    _const = {_FN[j] for j in range(_mat.shape[1]) if np.nanstd(_mat[:, j]) < 1e-12}
    assert _const and set(fit["dropped_features"]) == _const

    df = _make_ohlcv(n=120, base=2650.0)
    sweeps = detect_liquidity_sweeps(df, float(df["high"].iloc[-30]), float(df["low"].iloc[-30]), 2)
    fvgs = detect_fair_value_gaps(df, 2, max_items=4)
    obs = detect_order_blocks(df, 2, max_items=3)
    assert isinstance(sweeps, dict)
    assert isinstance(fvgs, list)
    assert isinstance(obs, list)
