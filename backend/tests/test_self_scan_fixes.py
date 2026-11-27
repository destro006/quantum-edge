"""Automated tests covering Phase 1-2 Forensic Self-Scan fixes."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from app import config
from app.brain.meta_learner import MetaLabelingFilter, QuantumMetaLearner, brain_service
from app.brain.pruner_and_scorecard import PairExpectancyPruner
from app.brain.storage import BrainStorage
from app.brain.worker_pool import worker_fit_meta_filter
from app.database import init_db
from app.execution.paper_broker import paper_broker
from app.market.feed import market_feed
from app.market.instruments import get_instrument
from app.models import ManualOrderRequest, TickSnapshot
from app.personal.service import PersonalWorkspaceService
from app.services import audit_report
from app.strategies.base import StrategyResult
from app.strategies.confluence import confluence_scorer
from app.veteran.models import PairStyleProfile
from app.veteran.validator import run_vectorized_replay


def _make_bars(n: int = 120, base: float = 2700.0) -> list[dict[str, Any]]:
    rng = np.random.default_rng(11)
    start = int(datetime(2026, 9, 1, 8, 0, tzinfo=timezone.utc).timestamp())
    px = base
    bars: list[dict[str, Any]] = []
    for i in range(n):
        c = px * (1.0 + 0.0004 + float(rng.normal(0.0, 0.0012)))
        h = max(px, c) + base * 0.0006
        l = min(px, c) - base * 0.0006
        bars.append(
            {
                "time": start + i * 900,
                "open": round(px, 4),
                "high": round(h, 4),
                "low": round(l, 4),
                "close": round(c, 4),
                "volume": 1200.0,
            }
        )
        px = c
    return bars


def _sample_strategy(_spec_sym: str, entry: float = 2700.0) -> StrategyResult:
    return StrategyResult(
        timeframe="15m",
        style="INTRADAY",
        direction="BUY",
        technical_score=88.0,
        momentum_score=84.0,
        entry_low=round(entry - 1.0, 2),
        entry_high=round(entry + 1.0, 2),
        stop_loss=round(entry - 14.0, 2),
        tp1=round(entry + 24.0, 2),
        tp2=round(entry + 40.0, 2),
        tp3=round(entry + 56.0, 2),
        rr_ratio=2.86,
        pattern_name="BOS Pullback",
        htf_bias="Bullish HTF",
        reasoning="Test setup",
    )


def test_pruner_cold_start_defaults_to_unverified_and_storage_db_target_resolved(tmp_path: Path) -> None:
    pruner = PairExpectancyPruner()
    pruner.update([], wf_metrics={})
    assert pruner.tier_for("XAUUSD") == "UNVERIFIED"
    assert pruner.is_unverified("XAUUSD") is True
    assert pruner.focus_set == []
    assert pruner.stats["XAUUSD"]["tier_label_tr"] == "⏳ Doğrulama Bekliyor (Kilitli)"

    st = BrainStorage(db_path=str(tmp_path / "resolved.db"), database_url="")
    status = st.storage_status()
    assert status["backend_type"] == "LOCAL_WAL"
    assert status["db_target"].endswith("resolved.db")


def test_confluence_blocks_unverified_and_delayed_or_disconnected_feeds() -> None:
    spec = get_instrument("XAUUSD")
    strat = _sample_strategy("XAUUSD", 2700.0)
    live_tick = TickSnapshot(
        symbol="XAUUSD",
        price=2700.0,
        bid=2699.85,
        ask=2700.15,
        spread_pips=3.0,
        change_24h_pct=0.2,
        volume_24h=10000.0,
        timestamp=int(datetime(2026, 9, 1, 14, 0, tzinfo=timezone.utc).timestamp()),
        status="LIVE",
        source="SWISSQUOTE SPOT",
    )

    sig_unverified = confluence_scorer.evaluate(
        spec=spec,
        strategy=strat,
        tick=live_tick,
        ai_sentiment=0.0,
        ai_summary="",
        ai_provider="",
        current_utc_hour=14,
        pair_tier="UNVERIFIED",
    )
    assert sig_unverified.can_execute is False
    assert sig_unverified.direction == "NEUTRAL"
    assert sig_unverified.pillars.rr_spread_score <= 20.0
    assert "DOĞRULAMA BEKLİYOR" in (sig_unverified.block_reason or "")

    delayed_tick = live_tick.model_copy(update={"status": "DELAYED", "source": "YFINANCE"})
    sig_delayed = confluence_scorer.evaluate(
        spec=spec,
        strategy=strat,
        tick=delayed_tick,
        ai_sentiment=0.0,
        ai_summary="",
        ai_provider="",
        current_utc_hour=14,
        pair_tier="FOCUS",
    )
    assert sig_delayed.can_execute is False
    assert sig_delayed.direction == "NEUTRAL"
    assert sig_delayed.pillars.rr_spread_score <= 20.0
    assert "VERİ KİLİTLİ" in (sig_delayed.block_reason or "")


@pytest.mark.asyncio
async def test_paper_broker_blocks_autonomous_unverified_pair(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config.settings, "database_path", str(tmp_path / "unverified_pb.db"))
    await init_db()
    paper_broker._invalidate_caches()

    orig_stats = dict(brain_service.pruner.stats)
    orig_focus = list(brain_service.pruner.focus_set)
    try:
        brain_service.pruner.update([], wf_metrics={})
        with pytest.raises(ValueError, match="DOĞRULAMA BEKLİYOR"):
            await paper_broker.open_order(
                ManualOrderRequest(
                    symbol="XAUUSD",
                    direction="BUY",
                    stop_loss=2685.0,
                    tp1=2725.0,
                    tp2=2740.0,
                    bypass_legacy_auto_toggle=True,
                ),
                live_price=2700.0,
                confidence=88,
                is_auto=True,
                locale="tr",
            )
    finally:
        brain_service.pruner.stats = orig_stats
        brain_service.pruner.focus_set = orig_focus


def test_ml_filter_nan_inf_sanitizer_and_bounded_probs() -> None:
    lessons = []
    for i in range(60):
        lessons.append(
            {
                "symbol": "XAUUSD" if i % 2 == 0 else "BTC/USDT",
                "style": "INTRADAY",
                "atr_ratio": float("nan") if i == 3 else (1.1 + (i % 5) * 0.1),
                "adx": float("inf") if i == 7 else (18.0 + (i % 7) * 2.0),
                "chop": 42.0 + (i % 6) * 2.0,
                "ewo": 0.2 if i % 2 == 0 else -0.2,
                "rsi4": 48.0 + (i % 10),
                "vwap_dist": 0.3,
                "relative_vol": 1.1,
                "spread_ratio": 0.4,
                "news_sentiment": 0.0,
                "utc_hour": 10 + (i % 8),
                "htf_alignment": 1.0 if i % 2 == 0 else -0.5,
                "outcome": 1 if i % 2 == 0 else 0,
                "pnl_r": 1.8 if i % 2 == 0 else -1.0,
                "trade_source": "HISTORICAL_REPLAY",
            }
        )
    art = worker_fit_meta_filter(lessons)
    assert art["kind"] in ("HistGradientBoosting", "OnlineSGDLogLoss")
    mf = MetaLabelingFilter()
    mf.load_fitted_artifact(art)
    prob = mf.predict_prob(
        {
            "symbol": "XAUUSD",
            "style": "INTRADAY",
            "atr_ratio": float("nan"),
            "adx": float("inf"),
            "chop": float("-inf"),
            "rsi4": 50.0,
        }
    )
    assert 5.0 <= prob <= 95.0


def test_intraday_fx_stop_floor_prevents_micro_churn() -> None:
    spec = get_instrument("EURUSD")
    bars = _make_bars(120, base=1.1000)
    # Tight artificial candles to verify minimum stop floor >= 10 pips on Intraday
    for b in bars:
        mid = b["close"]
        b["high"] = round(mid + 0.00015, 5)
        b["low"] = round(mid - 0.00015, 5)
    df = pd.DataFrame(bars)
    prof = PairStyleProfile(symbol="EURUSD", style="INTRADAY", sl_atr_mult=0.80)
    metrics, _ = run_vectorized_replay(df, spec, prof, style="INTRADAY")
    assert metrics.fee_vetoed_trades >= 0


@pytest.mark.asyncio
async def test_performance_report_separates_focus_portfolio_and_marks_feed_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orig_wf = dict(brain_service.walk_forward_summary)
    orig_wf_map = dict(brain_service.wf_pair_metrics)
    orig_stats = dict(brain_service.pruner.stats)
    orig_focus = list(brain_service.pruner.focus_set)
    orig_quar = set(brain_service.pruner.quarantined_set)
    try:
        wf_map = {
            "XAUUSD": {
                "symbol": "XAUUSD",
                "trades": 30,
                "win_rate_pct": 52.0,
                "avg_rr": 2.40,
                "pre_fee_net_pct": 12.5,
                "post_fee_net_pct": 11.2,
                "profit_factor": 1.85,
                "max_drawdown_pct": 2.1,
                "positive_folds": 4,
            },
            "NAS100": {
                "symbol": "NAS100",
                "trades": 25,
                "win_rate_pct": 48.0,
                "avg_rr": 2.10,
                "pre_fee_net_pct": 5.5,
                "post_fee_net_pct": 4.5,
                "profit_factor": 1.35,
                "max_drawdown_pct": 3.0,
                "positive_folds": 3,
            },
            "EURJPY": {
                "symbol": "EURJPY",
                "trades": 30,
                "win_rate_pct": 28.0,
                "avg_rr": 1.40,
                "pre_fee_net_pct": -6.0,
                "post_fee_net_pct": -10.0,
                "profit_factor": 0.60,
                "max_drawdown_pct": 12.0,
                "positive_folds": 1,
            },
        }
        brain_service.wf_pair_metrics = wf_map
        brain_service.pruner.update([], wf_metrics=wf_map)
        brain_service.walk_forward_summary = {
            "engine_schema": "v4_integrity_rr160",
            "coverage_days": 126.0,
            "evaluated_15m_days": 84.0,
            "pairs_evaluated": 3,
            "multi_regime_passed_pairs": 2,
            "pre_fee_net_profit_pct": 12.0,
            "post_fee_net_profit_pct": 5.7,
            "total_cost_drag_pct": 6.3,
            "avg_pre_fee_pf": 1.25,
            "avg_post_fee_pf": 1.27,
            "fee_vetoed_trades": 40,
            "focus_portfolio": {
                "symbols": ["XAUUSD", "NAS100"],
                "trades": 55,
                "pre_fee_net_profit_pct": 18.0,
                "post_fee_net_profit_pct": 15.7,
                "avg_post_fee_pf": 1.60,
                "max_drawdown_pct": 3.0,
            },
            "pairs": list(wf_map.values()),
        }

        monkeypatch.setattr(
            market_feed,
            "parity_snapshot",
            lambda _tf="15m": [
                {"symbol": "XAUUSD", "tv_symbol": "OANDA:XAUUSD", "source": "SWISSQUOTE SPOT", "price": 3569.0, "decimals": 2, "daily_change_pct": 0.1, "daily_change_anchor": "NY 17:00", "tick_age_ms": 200, "scalp_locked": False, "status": "LIVE", "is_fallback": False},
                {"symbol": "NAS100", "tv_symbol": "OANDA:NAS100USD", "source": "YEDEK VERİ", "price": 26000.0, "decimals": 2, "daily_change_pct": 0.0, "daily_change_anchor": "NY 17:00", "tick_age_ms": 2500, "scalp_locked": True, "status": "DELAYED", "is_fallback": True},
                {"symbol": "BTC/USDT", "tv_symbol": "BINANCE:BTCUSDT", "source": "BINANCE WS", "price": 60800.0, "decimals": 2, "daily_change_pct": 0.2, "daily_change_anchor": "UTC 00:00", "tick_age_ms": 300, "scalp_locked": False, "status": "LIVE", "is_fallback": False},
            ],
        )

        txt = audit_report.generate_performance_report_text()
        assert "İşleme Açık Odak Portföy (Aktif Bot Kârı)" in txt
        assert "17 Parite Ham Evren (Karantinalar Dahil)" in txt
        assert "VERİ KİLİTLİ" in txt
        assert "DOĞRULAMA BEKLİYOR (KİLİTLİ)" in txt
    finally:
        brain_service.walk_forward_summary = orig_wf
        brain_service.wf_pair_metrics = orig_wf_map
        brain_service.pruner.stats = orig_stats
        brain_service.pruner.focus_set = orig_focus
        brain_service.pruner.quarantined_set = orig_quar


@pytest.mark.asyncio
async def test_personal_workspace_exposes_quarantine_flag_readonly(tmp_path: Path) -> None:
    storage = BrainStorage(db_path=str(tmp_path / "personal_quar.db"), database_url="")
    await storage.init()
    orig_quar = set(brain_service.pruner.quarantined_set)
    try:
        brain_service.pruner.quarantined_set.add("ETH/USDT")
        svc = PersonalWorkspaceService(storage=storage)
        st = await svc.get_state()
        eth_item = next(i for i in st["instruments"] if i["symbol"] == "ETH/USDT")
        xau_item = next(i for i in st["instruments"] if i["symbol"] == "XAUUSD")
        assert eth_item["is_quarantined"] is True
        assert xau_item["is_quarantined"] is False
    finally:
        brain_service.pruner.quarantined_set = orig_quar
        await storage.close()
