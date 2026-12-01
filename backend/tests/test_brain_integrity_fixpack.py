"""Comprehensive invariant tests for the 6-Defect Brain Integrity & Walk-Forward Surgical Fix Pack."""

from __future__ import annotations

from app.core.version import ENGINE_VERSION_MAJOR

from datetime import datetime, timedelta, timezone
from pathlib import Path
import time

import numpy as np
import pandas as pd
import pytest

from app import config
from app.brain.cost_model import RealCostModel, real_cost_model
from app.brain.meta_learner import (
    QuantumMetaLearner,
    _canonical_param_hash,
    _max_allowed_dd,
)
from app.brain.storage import BrainStorage
from app.brain.worker_pool import worker_fit_meta_filter
from app.database import init_db
from app.execution.paper_broker import PaperBroker
from app.market.feed import market_feed
from app.market.instruments import get_instrument
from app.market.providers.base import Quote
from app.models import GuardrailsConfig, ManualOrderRequest
from app.services.audit_report import generate_performance_report_text
from app.veteran.models import PairStyleProfile, ReplayMetrics
from app.veteran.validator import run_rolling_walk_forward, run_vectorized_replay


def _make_multi_regime_ohlcv(n: int = 480, base: float = 2650.0) -> pd.DataFrame:
    rng = np.random.default_rng(101)
    t0 = int(datetime(2026, 8, 1, tzinfo=timezone.utc).timestamp())
    rows = []
    px = base
    for i in range(n):
        if i < 160:
            # Choppy sideways / low trend
            step = float(rng.normal(0.0, 0.0014))
            rng_mult = 0.0008
        elif i < 320:
            # Strong trending phase
            step = 0.0013 + float(rng.normal(0.0, 0.0010))
            rng_mult = 0.0012
        else:
            # High volatility phase
            step = float(rng.normal(0.0002, 0.0045))
            rng_mult = 0.0038
        o = px
        c = max(1.0, o * (1.0 + step))
        h = max(o, c) * (1.0 + abs(float(rng.normal(rng_mult, rng_mult * 0.4))))
        l = min(o, c) * (1.0 - abs(float(rng.normal(rng_mult, rng_mult * 0.4))))
        rows.append(
            {
                "time": t0 + i * 900,
                "open": round(o, 4),
                "high": round(h, 4),
                "low": round(l, 4),
                "close": round(c, 4),
                "volume": float(rng.uniform(150, 900)),
            }
        )
        px = c
    return pd.DataFrame(rows)


@pytest.mark.asyncio
async def test_fix1_demote_rejected_champions_and_reconcile_counters(tmp_path: Path) -> None:
    db_file = str(tmp_path / "fix1_brain.db")
    s1 = BrainStorage(db_path=db_file, database_url="")
    await s1.init()
    await s1.save_brain_state(
        brain_version=6,
        cumulative_profit_gain=14.8,
        total_lessons=5,
        active_champion_id="champion-v6",
        total_promotions=5,
        extra_payload={},
    )
    # Seed legacy invalid champion profiles for US30 and BTC/USDT whose shadows are REJECTED
    for sym, ver in (("US30", 6), ("BTC/USDT", 5)):
        prof = PairStyleProfile(symbol=sym, style="INTRADAY", version=ver)
        await s1.upsert_pair_profile(sym, "INTRADAY", "LOW_VOL", ver, prof.model_dump(), is_champion=True)
        await s1.upsert_shadow_experiment(
            {
                "id": f"rej-{sym}",
                "symbol": sym,
                "style": "INTRADAY",
                "regime": "LOW_VOL",
                "champion_version": 1,
                "challenger_version": ver,
                "status": "REJECTED",
                "oos_profit_delta": 3.2,
                "oos_after": {"trades": 12, "net_profit_pct": -1.5, "profit_factor": 0.72, "net_roe_pct": -4.0},
                "champion_profile": prof.model_dump(),
                "candidate_profile": prof.model_dump(),
            }
        )
    # Seed 1 clean lesson so init doesn't touch external vault
    await s1.record_lesson(
        {
            "id": "clean-init-1",
            "symbol": "XAUUSD",
            "style": "INTRADAY",
            "regime": "LOW_VOL",
            "direction": "BUY",
            "leverage": 5.0,
            "pnl_r": 2.0,
            "pnl_pct": 1.0,
            "spread_ratio": 0.48,
            "htf_alignment": 0.65,
            "source": "CLEAN_WF_REPLAY",
            "trade_source": "HISTORICAL_REPLAY",
        }
    )

    brain = QuantumMetaLearner(storage=s1)
    await brain.initialize()

    # monotonic: one promotion step above the persisted version, floored at the engine major (never resets to v1)
    assert brain.brain_version == max(6, ENGINE_VERSION_MAJOR) + 1
    assert brain.total_promotions == 0
    assert brain.cumulative_profit_gain == 0.0
    assert ("US30", "INTRADAY", "LOW_VOL") not in brain.regime_profiles
    assert ("BTC/USDT", "INTRADAY", "LOW_VOL") not in brain.regime_profiles

    all_profiles = await s1.load_pair_profiles()
    assert all(not p["is_champion"] and p["status"] == "ARCHIVED_INVALID" for p in all_profiles)
    backup = await s1.export_backup()
    assert all(not p["is_champion"] for p in backup["pair_rule_profiles"])
    await brain.close()


@pytest.mark.asyncio
async def test_fix2_regime_isolation_dedup_drawdown_gate_and_virtual_rr(tmp_path: Path) -> None:
    df = _make_multi_regime_ohlcv(n=520, base=2650.0)
    spec = get_instrument("XAUUSD")
    prof = PairStyleProfile(symbol="XAUUSD", style="INTRADAY")

    # 1. Per-regime bar filtering yields strictly regime-matching trades
    _, tel_trend = run_vectorized_replay(df, spec, prof, "INTRADAY", target_regime="STRONG_TREND")
    _, tel_low = run_vectorized_replay(df, spec, prof, "INTRADAY", target_regime="LOW_VOL")
    assert all(t["regime"] == "STRONG_TREND" for t in tel_trend)
    assert all(t["regime"] == "LOW_VOL" for t in tel_low)
    trend_idx = {t["entry_idx"] for t in tel_trend}
    low_idx = {t["entry_idx"] for t in tel_low}
    assert not (trend_idx & low_idx) or (not trend_idx and not low_idx)

    # 2. Drawdown gate rejects worsening DD (2.06% -> 3.38%, PF delta +0.15 < +0.40)
    base_m = ReplayMetrics(trades=30, profit_factor=1.50, max_drawdown_pct=2.06)
    bad_dd = ReplayMetrics(trades=30, profit_factor=1.65, max_drawdown_pct=3.38)
    assert bad_dd.max_drawdown_pct > _max_allowed_dd(base_m, bad_dd)

    # Allows at most +0.25% tolerance ONLY if PF delta >= +0.40 and DD <= 6.0%
    good_jump = ReplayMetrics(trades=30, profit_factor=1.95, max_drawdown_pct=2.28)
    assert good_jump.max_drawdown_pct <= _max_allowed_dd(base_m, good_jump)

    # 3. Canonical param dedup + virtual shadow R:R >= 1.60
    s1 = BrainStorage(db_path=str(tmp_path / "fix2_brain.db"), database_url="")
    await s1.init()
    await s1.record_lesson(
        {
            "id": "clean-fix2-1",
            "symbol": "XAUUSD",
            "style": "INTRADAY",
            "regime": "LOW_VOL",
            "direction": "BUY",
            "leverage": 5.0,
            "pnl_r": 2.0,
            "pnl_pct": 1.0,
            "spread_ratio": 0.48,
            "htf_alignment": 0.65,
            "source": "CLEAN_WF_REPLAY",
            "trade_source": "HISTORICAL_REPLAY",
        }
    )
    cand = PairStyleProfile(symbol="XAUUSD", style="INTRADAY", sl_atr_mult=1.25, tp_ext_mult=1.10)
    champ = PairStyleProfile(symbol="XAUUSD", style="INTRADAY", sl_atr_mult=1.40, tp_ext_mult=1.30)
    c_hash = _canonical_param_hash("XAUUSD", "INTRADAY", cand)
    for idx, reg in enumerate(("LOW_VOL", "STRONG_TREND", "HIGH_VOL")):
        await s1.upsert_shadow_experiment(
            {
                "id": f"dup-{idx}",
                "symbol": "XAUUSD",
                "style": "INTRADAY",
                "regime": reg,
                "param_hash": c_hash,
                "canonical_param_hash": c_hash,
                "champion_version": 6,
                "challenger_version": 7,
                "status": "RUNNING",
                "oos_before": {"trades": 30, "net_profit_pct": 2.0, "profit_factor": 1.25, "max_drawdown_pct": 4.0},
                "oos_after": {"trades": 32, "net_profit_pct": 5.0, "profit_factor": 1.55, "max_drawdown_pct": 3.5, "net_roe_pct": 8.0},
                "champion_profile": champ.model_dump(),
                "candidate_profile": cand.model_dump(),
                "live_samples": 1 if idx == 0 else 0,
                "shadow_direction": "BUY",
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
        )

    brain = QuantumMetaLearner(storage=s1)
    await brain.initialize()
    running = [e for e in brain.shadow_experiments if e.get("status") == "RUNNING"]
    assert len(running) == 1
    assert running[0]["id"] == "dup-0"

    await brain.evaluate_shadow_on_ticks({"XAUUSD": 2650.0})
    vt = running[0].get("active_virtual_trade")
    assert isinstance(vt, dict)
    assert vt["cand_rr"] >= 1.60 and vt["champ_rr"] >= 1.60
    geom_rr = abs(vt["cand_tp"] - vt["entry_price"]) / max(abs(vt["entry_price"] - vt["cand_sl"]), 1e-9)
    assert geom_rr >= 1.60
    await brain.close()


@pytest.mark.asyncio
async def test_fix3_hard_block_quarantine_frozen_quotes_and_purge_mock_latency(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.brain.meta_learner import brain_service

    monkeypatch.setattr(config.settings, "database_path", str(tmp_path / "fix3.db"))
    await init_db()
    orig_q = set(brain_service.pruner.quarantined_set)
    orig_focus = list(brain_service.pruner.focus_set)
    orig_quote = market_feed.quotes.get("XAUUSD")
    orig_owner = market_feed.owner.get("XAUUSD", "spot")
    orig_fp = market_feed._quote_repeat_count.get("XAUUSD")

    try:
        # 1. Purge mock 42.0ms & quarantined NAS100 from RealCostModel calibration
        cm = RealCostModel()
        cm.live_latency_ms = {"NAS100": 42.0, "XAUUSD": 18.4, "EURUSD": 85.0}
        cm.live_slippage_pct = {"NAS100": 0.02, "XAUUSD": 0.004, "EURUSD": 0.01}
        cm.live_slippage_logs = [
            {"symbol": "NAS100", "latency_ms": 42.0},
            {"symbol": "XAUUSD", "latency_ms": 18.4},
            {"symbol": "EURUSD", "latency_ms": 85.0},
        ]
        cm.sanitize_calibration(blocked_symbols={"NAS100"})
        assert "NAS100" not in cm.live_latency_ms
        assert "EURUSD" not in cm.live_latency_ms
        assert cm.live_latency_ms == {"XAUUSD": 18.4}
        assert len(cm.live_slippage_logs) == 1 and cm.live_slippage_logs[0]["symbol"] == "XAUUSD"

        # 2. Frozen/fallback quote blocks PaperBroker auto execution
        brain_service.pruner.quarantined_set.discard("XAUUSD")
        brain_service.pruner.focus_set = ["XAUUSD"]
        market_feed.owner["XAUUSD"] = "yahoo"
        now_ts = time.time() - 5.0
        q_fb = Quote(
            symbol="XAUUSD",
            price=2650.0,
            bid=2649.8,
            ask=2650.2,
            change_pct=0.0,
            volume_24h=0.0,
            quote_ts=now_ts,
            received_ts=time.time(),
            provider="yahoo",
            provider_label="YFINANCE FALLBACK",
            provider_symbol="GC=F",
            is_fallback=True,
        )
        market_feed.update_quote(q_fb)
        market_feed.update_quote(q_fb)
        assert market_feed.is_quote_frozen("XAUUSD") is True
        ok, _ = market_feed.can_autonomous_execute("XAUUSD")
        assert ok is False

        broker = PaperBroker()
        await broker.save_guardrails(GuardrailsConfig(max_leverage=5, auto_execute_enabled=True))
        with pytest.raises(ValueError):
            await broker.open_order(
                ManualOrderRequest(
                    symbol="XAUUSD",
                    direction="BUY",
                    entry_price=2650.0,
                    stop_loss=2640.0,
                    tp1=2667.0,
                    tp2=2680.0,
                    tp3=2695.0,
                ),
                live_price=2650.0,
                is_auto=True,
            )
    finally:
        brain_service.pruner.quarantined_set = orig_q
        brain_service.pruner.focus_set = orig_focus
        market_feed.owner["XAUUSD"] = orig_owner
        if orig_quote is not None:
            market_feed.quotes["XAUUSD"] = orig_quote
        else:
            market_feed.quotes.pop("XAUUSD", None)
        if orig_fp is not None:
            market_feed._quote_repeat_count["XAUUSD"] = orig_fp
        else:
            market_feed._quote_repeat_count.pop("XAUUSD", None)


@pytest.mark.asyncio
async def test_fix4_purge_all_corrupt_seeds_preserve_forward_and_zero_variance_guard(tmp_path: Path) -> None:
    s1 = BrainStorage(db_path=str(tmp_path / "fix4_brain.db"), database_url="")
    await s1.init()
    await s1.record_lessons_batch(
        [
            {"id": "bad-src", "symbol": "XAUUSD", "source": "REAL_CANDLE_SEED", "trade_source": "HISTORICAL_REPLAY", "leverage": 5.0, "pnl_r": 1.2, "pnl_pct": 0.6, "spread_ratio": 0.44, "rsi4": 55.0},
            {"id": "bad-lev", "symbol": "XAUUSD", "source": "CLEAN_WF_REPLAY", "trade_source": "HISTORICAL_REPLAY", "leverage": 20.0, "pnl_r": 1.2, "pnl_pct": 0.6, "spread_ratio": 0.44, "rsi4": 55.0},
            {"id": "bad-spr", "symbol": "XAUUSD", "source": "CLEAN_WF_REPLAY", "trade_source": "HISTORICAL_REPLAY", "leverage": 5.0, "pnl_r": 1.2, "pnl_pct": 0.6, "spread_ratio": 0.35, "rsi4": 55.0},
            {"id": "bad-eqr", "symbol": "XAUUSD", "source": "CLEAN_WF_REPLAY", "trade_source": "HISTORICAL_REPLAY", "leverage": 5.0, "pnl_r": 1.5, "pnl_pct": 1.5, "spread_ratio": 0.44, "rsi4": 55.0},
            {"id": "bad-rsi", "symbol": "XAUUSD", "source": "CLEAN_WF_REPLAY", "trade_source": "HISTORICAL_REPLAY", "leverage": 5.0, "direction": "BUY", "pnl_r": 1.2, "pnl_pct": 0.6, "spread_ratio": 0.44, "rsi4": 83.2},
            {"id": "good-fwd", "symbol": "XAUUSD", "source": "PAPER", "trade_source": "PAPER_LIVE_FORWARD", "leverage": 5.0, "pnl_r": 2.0, "pnl_pct": 1.0, "spread_ratio": 0.52, "rsi4": 50.0},
        ]
    )
    purged = await s1.purge_legacy_corrupt_seeds()
    assert purged == 5
    remaining = await s1.load_lessons(limit=50)
    assert [r["id"] for r in remaining] == ["good-fwd"]

    # Zero-variance columns must NEVER be passed to sklearn .fit()
    rows = []
    for i in range(48):
        w = (i % 2) == 0
        rows.append(
            {
                "symbol": "XAUUSD" if i % 3 else "XAGUSD",
                "style": "INTRADAY" if i % 2 else "SCALP",
                "atr_ratio": 0.9 + (i % 4) * 0.2,
                "adx": 21.0 + (i % 9),
                "chop": 42.0 + (i % 10),
                "ewo": 0.2 if w else -0.2,
                "rsi4": 54.0 if w else 72.0,
                "vwap_dist": 0.15 * (i % 4),
                "relative_vol": 1.05 + (i % 3) * 0.2,
                "spread_ratio": 0.42,  # zero-variance
                "news_sentiment": 0.0,  # zero-variance
                "utc_hour": 10 + (i % 6),
                "htf_alignment": 0.6 if w else -0.4,
                "outcome": 1 if w else 0,
                "trade_source": "HISTORICAL_REPLAY",
            }
        )
    fit = worker_fit_meta_filter(rows)
    assert fit["kind"] == "HistGradientBoosting"
    # Zero-variance guard: exactly the feature columns that are constant across these rows are dropped
    import numpy as _np

    from app.quant.alpha_v9 import QUANT_V9_FEATURE_NAMES, row_to_qlib20_vector

    mat = _np.array([row_to_qlib20_vector(r) for r in rows], dtype=float)
    constant = {QUANT_V9_FEATURE_NAMES[j] for j in range(mat.shape[1]) if _np.nanstd(mat[:, j]) < 1e-12}
    assert constant and set(fit["dropped_features"]) == constant
    assert all(QUANT_V9_FEATURE_NAMES.index(n) not in fit["active_indices"] for n in constant)
    await s1.close()


def test_fix5_multi_regime_passed_strict_criteria() -> None:
    # Monotonic narrow 1-regime uptrend (no multi-regime variety) MUST NOT get multi_regime_passed=True
    rng = np.random.default_rng(7)
    t0 = int(datetime(2026, 9, 1, tzinfo=timezone.utc).timestamp())
    px = 2600.0
    mono_rows = []
    for i in range(160):
        o = px
        c = o * 1.0008
        mono_rows.append({"time": t0 + i * 900, "open": o, "high": c * 1.0005, "low": o * 0.9995, "close": c, "volume": 200.0})
        px = c
    short_wf = run_rolling_walk_forward(pd.DataFrame(mono_rows), get_instrument("XAUUSD"), PairStyleProfile(symbol="XAUUSD", style="INTRADAY"), "INTRADAY")
    assert short_wf["multi_regime_passed"] is False


@pytest.mark.asyncio
async def test_fix6_forward_scorecard_wiring_and_coverage_transparency(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.brain.meta_learner import brain_service

    monkeypatch.setattr(config.settings, "database_path", str(tmp_path / "fix6.db"))
    await init_db()
    orig_storage = brain_service.storage
    tmp_storage = BrainStorage(db_path=str(tmp_path / "fix6_brain.db"), database_url="")
    await tmp_storage.init()
    brain_service.storage = tmp_storage
    orig_sc = brain_service.scorecard.export_state()
    orig_q = set(brain_service.pruner.quarantined_set)
    orig_focus = list(brain_service.pruner.focus_set)
    orig_quote = market_feed.quotes.get("XAUUSD")
    orig_owner = market_feed.owner.get("XAUUSD", "spot")
    orig_fp = market_feed._quote_repeat_count.get("XAUUSD")
    orig_spot_conn = market_feed.spot.health.connected
    orig_spot_ok = market_feed.spot.health.last_ok_ts
    orig_cal = real_cost_model.export_calibration()

    brain_service.scorecard.reset()
    brain_service.pruner.quarantined_set = {"NAS100"}
    brain_service.pruner.focus_set = ["XAUUSD", "XAGUSD"]
    market_feed.owner["XAUUSD"] = "spot"
    now_ts = time.time()
    market_feed.spot.health.connected = True
    market_feed.spot.health.last_ok_ts = now_ts
    market_feed.update_quote(
        Quote(
            symbol="XAUUSD",
            price=2650.0,
            bid=2649.85,
            ask=2650.15,
            change_pct=0.25,
            volume_24h=10000.0,
            quote_ts=now_ts,
            received_ts=now_ts,
            provider="spot",
            provider_label="SWISSQUOTE SPOT",
            provider_symbol="XAU/USD",
            is_fallback=False,
        )
    )

    try:
        broker = PaperBroker()
        await broker.save_guardrails(GuardrailsConfig(max_leverage=5, auto_execute_enabled=True))
        await broker.open_order(
            ManualOrderRequest(
                symbol="XAUUSD",
                direction="BUY",
                entry_price=2650.0,
                stop_loss=2635.0,
                tp1=2675.0,
                tp2=2695.0,
                tp3=2715.0,
            ),
            live_price=2650.0,
            is_auto=True,
        )
        assert brain_service.scorecard.summary()["open_forward_trades"] == 1
        assert len(brain_service.scorecard.records) == 0

        # Close XAUUSD -> increments forward_scorecard.records by exactly 1
        await broker.mark_to_market({"XAUUSD": 2698.0})
        sc_after_xau = brain_service.scorecard.summary()
        assert len(brain_service.scorecard.records) == 1
        assert sc_after_xau["closed_forward_trades"] == 1
        assert sc_after_xau["open_forward_trades"] == 0

        # HISTORICAL_REPLAY & quarantined NAS100 MUST increment records by 0
        await brain_service.record_closed_trade_lesson(
            {"id": "rep-ignored", "symbol": "XAUUSD", "pnl_r": 2.0, "source": "CLEAN_WF_REPLAY", "trade_source": "HISTORICAL_REPLAY"}
        )
        brain_service.pruner.quarantined_set.add("NAS100")
        with pytest.raises(ValueError, match="karantina"):
            await broker.open_order(
                ManualOrderRequest(
                    symbol="NAS100",
                    direction="BUY",
                    entry_price=20500.0,
                    stop_loss=20400.0,
                    tp1=20670.0,
                    tp2=20800.0,
                    tp3=20950.0,
                ),
                live_price=20500.0,
                is_auto=True,
            )
        assert len(brain_service.scorecard.records) == 1

        orig_wf = dict(brain_service.walk_forward_summary)
        brain_service.walk_forward_summary = {
            **orig_wf,
            "vault_span_days": 127.4,
            "evaluated_15m_days": 85.4,
            "coverage_days": 127.4,
        }
        txt = generate_performance_report_text()
        assert "Kasa Kapsamı: 127.4 gün | 15m Walk-Forward: 85.4 gün" in txt
        brain_service.walk_forward_summary = orig_wf
    finally:
        await tmp_storage.close()
        brain_service.storage = orig_storage
        brain_service.scorecard.load_state(orig_sc)
        brain_service.pruner.quarantined_set = orig_q
        brain_service.pruner.focus_set = orig_focus
        real_cost_model.load_calibration(orig_cal)
        market_feed.owner["XAUUSD"] = orig_owner
        market_feed.spot.health.connected = orig_spot_conn
        market_feed.spot.health.last_ok_ts = orig_spot_ok
        if orig_quote is not None:
            market_feed.quotes["XAUUSD"] = orig_quote
        else:
            market_feed.quotes.pop("XAUUSD", None)
        if orig_fp is not None:
            market_feed._quote_repeat_count["XAUUSD"] = orig_fp
        else:
            market_feed._quote_repeat_count.pop("XAUUSD", None)
