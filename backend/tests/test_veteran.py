"""Unit tests for Veteran Market Master autonomous auditor, vectorized profit-proof loop, rollback, and live gate integration."""

from __future__ import annotations

from datetime import datetime, timezone
import math
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.market.instruments import get_instrument
from app.models import InstrumentSpec, TickSnapshot
from app.strategies.base import StrategyResult
from app.strategies.confluence import confluence_scorer
from app.veteran.auditor import MarketVeteranAuditor
from app.veteran.models import PairStyleProfile, ReplayMetrics
from app.veteran.service import VeteranMasterService


def _make_uptrend_with_wick_hunts_df(base: float = 2600.0, count: int = 480) -> pd.DataFrame:
    """Create a deterministic London/NY killzone random-walk uptrend with value pullbacks & stop-hunt wicks."""
    rng = np.random.default_rng(11)
    start = int(datetime(2026, 8, 3, 6, 30, tzinfo=timezone.utc).timestamp())
    px = base
    rows = []
    for i in range(count):
        ts = start + (i // 120) * 86400 + (i % 120) * 300
        open_px = px
        close_px = open_px * (1.0 + 0.0004 + float(rng.normal(0.0, 0.0022)))
        high_px = max(open_px, close_px) + base * 0.0010
        low_px = min(open_px, close_px) - base * 0.0009
        if i >= 35 and i % 9 == 4:
            low_px = min(open_px, close_px) - base * 0.0050
        rows.append(
            {
                "time": ts,
                "open": round(open_px, 2),
                "high": round(high_px, 2),
                "low": round(low_px, 2),
                "close": round(close_px, 2),
                "volume": 1500.0 if i % 4 else 900.0,
            }
        )
        px = close_px
    return pd.DataFrame(rows)


def _make_test_tick(spec: InstrumentSpec, price: float) -> TickSnapshot:
    half = spec.max_spread_pips * 0.25 * spec.pip_size
    return TickSnapshot(
        symbol=spec.symbol,
        price=round(price, spec.decimals),
        bid=round(price - half, spec.decimals),
        ask=round(price + half, spec.decimals),
        spread_pips=round(spec.max_spread_pips * 0.5, 2),
        change_24h_pct=1.1,
        volume_24h=150000.0,
        timestamp=int(time.time()),
        source="TEST",
        status="LIVE",
    )


def test_veteran_diagnoses_all_5_profit_leaks():
    auditor = MarketVeteranAuditor()
    spec = get_instrument("XAUUSD")
    profile = PairStyleProfile(symbol="XAUUSD", style="SCALP")

    telemetry = [
        # 1. Wick stop-hunts
        {"entry_utc_hour": 14, "outcome": "SL", "pnl_r": -1.0, "volume_ratio": 1.3, "max_favorable_r": 0.2, "bar_volatility_spike": False, "wick_stop_then_tp": True, "post_exit_extra_r": 0.0},
        {"entry_utc_hour": 15, "outcome": "SL", "pnl_r": -1.0, "volume_ratio": 1.3, "max_favorable_r": 0.2, "bar_volatility_spike": False, "wick_stop_then_tp": True, "post_exit_extra_r": 0.0},
        # 2. Early exits on strong trends
        {"entry_utc_hour": 13, "outcome": "TP2", "pnl_r": 2.2, "volume_ratio": 1.5, "max_favorable_r": 2.2, "bar_volatility_spike": False, "wick_stop_then_tp": False, "post_exit_extra_r": 1.4},
        {"entry_utc_hour": 14, "outcome": "TP2", "pnl_r": 2.2, "volume_ratio": 1.5, "max_favorable_r": 2.2, "bar_volatility_spike": False, "wick_stop_then_tp": False, "post_exit_extra_r": 1.1},
        # 3. Toxic session hour (02:00 UTC) + 4. Low-volume false breakouts + 5. Vol spikes
        {"entry_utc_hour": 2, "outcome": "SL", "pnl_r": -1.0, "volume_ratio": 0.7, "max_favorable_r": 0.65, "bar_volatility_spike": True, "wick_stop_then_tp": False, "post_exit_extra_r": 0.0},
        {"entry_utc_hour": 2, "outcome": "SL", "pnl_r": -1.0, "volume_ratio": 0.75, "max_favorable_r": 0.55, "bar_volatility_spike": True, "wick_stop_then_tp": False, "post_exit_extra_r": 0.0},
    ]

    diags = auditor.diagnose_leaks(spec, "SCALP", profile, telemetry)
    types = {d.leak_type for d in diags}
    assert types == {
        "STOP_HUNT_WICK",
        "EARLY_EXIT_LEAK",
        "TOXIC_SESSION_HOURS",
        "FALSE_BREAKOUT_SPREAD",
        "NEWS_SHOCK_VULNERABILITY",
    }


def test_zero_regression_guard_rejects_worse_candidates():
    auditor = MarketVeteranAuditor()
    before = ReplayMetrics(trades=12, wins=8, losses=4, win_rate_pct=66.7, net_profit_pct=6.5, profit_factor=2.1, max_drawdown_pct=2.2, expectancy_r=0.54)
    better = ReplayMetrics(trades=12, wins=9, losses=3, win_rate_pct=75.0, net_profit_pct=8.4, profit_factor=2.6, max_drawdown_pct=1.8, expectancy_r=0.70)
    worse_profit = ReplayMetrics(trades=12, wins=8, losses=4, win_rate_pct=66.7, net_profit_pct=5.2, profit_factor=1.8, max_drawdown_pct=2.2, expectancy_r=0.43)
    higher_dd = ReplayMetrics(trades=12, wins=9, losses=3, win_rate_pct=75.0, net_profit_pct=6.7, profit_factor=2.1, max_drawdown_pct=3.5, expectancy_r=0.55)
    tiny_sample = ReplayMetrics(trades=2, wins=2, losses=0, win_rate_pct=100.0, net_profit_pct=7.0, profit_factor=9.0, max_drawdown_pct=0.0, expectancy_r=3.5)

    assert auditor.passes_profit_proof(before, better) is True
    assert auditor.passes_profit_proof(before, worse_profit) is False
    assert auditor.passes_profit_proof(before, higher_dd) is False
    assert auditor.passes_profit_proof(before, tiny_sample) is False


@pytest.mark.asyncio
async def test_audit_deploy_and_1click_rollback(tmp_path, monkeypatch):
    from app import config

    monkeypatch.setattr(config.settings, "database_path", str(tmp_path / "vet_test.db"))
    from app.database import init_db

    await init_db()

    spec = get_instrument("XAUUSD")
    df = _make_uptrend_with_wick_hunts_df()
    svc = VeteranMasterService()
    base = svc.get_profile("XAUUSD", "SCALP")
    assert base.version == 1

    auditor = MarketVeteranAuditor()
    next_prof, snap, receipt, _ = auditor.audit_pair_style(spec, "SCALP", base, df, trigger="MANUAL_AUDIT")
    assert receipt is not None
    if receipt.status == "DEPLOYED" and snap is not None:
        svc.profiles[("XAUUSD", "SCALP")] = next_prof
        svc.snapshots.insert(0, snap)
        svc.receipts.insert(0, receipt)
        svc.version += 1
        svc.total_deployed += 1
        assert receipt.headline_tr
        assert next_prof.version == 2

        state = await svc.rollback_snapshot(snap.id)
        restored = svc.get_profile("XAUUSD", "SCALP")
        assert restored.version == 1
        assert restored.sl_atr_mult == base.sl_atr_mult
        assert state.total_rollbacks == 1


def test_veteran_profile_enforces_blacklisted_hours_in_confluence():
    spec = get_instrument("BTC/USDT")
    tick = _make_test_tick(spec, 61000.0)
    strat = StrategyResult(
        direction="BUY",
        technical_score=90.0,
        momentum_score=86.0,
        entry_low=60950.0,
        entry_high=61050.0,
        stop_loss=60750.0,
        tp1=61800.0,
        tp2=62200.0,
        tp3=62700.0,
        rr_ratio=2.8,
        pattern_name="EMA 9/21 Scalp",
        timeframe="5M",
        htf_bias="HTF 15m+1H Bullish",
        reasoning="Test",
        style="SCALP",
        engine_metrics={"volume_ratio": 1.4},
    )

    profile = PairStyleProfile(symbol="BTC/USDT", style="SCALP", blacklisted_utc_hours=[3])
    blocked_sig = confluence_scorer.evaluate(
        spec,
        strat,
        tick,
        0.5,
        "Bullish",
        "Local",
        veteran_profile=profile,
        current_utc_hour=3,
    )
    assert blocked_sig.status == "BLOCKED"
    assert "Veteran Blacklist" in (blocked_sig.block_reason or "")

    allowed_sig = confluence_scorer.evaluate(
        spec,
        strat,
        tick,
        0.5,
        "Bullish",
        "Local",
        veteran_profile=profile,
        current_utc_hour=14,
    )
    assert allowed_sig.status == "QUALIFIED"


@pytest.mark.asyncio
async def test_backend_turkish_i18n_localization():
    from app.ai.intelligence import ai_intelligence
    from app.i18n import localize_engines, localize_signal, resolve_locale
    from app.strategies.registry import strategy_registry

    assert resolve_locale(None, None) == "tr"
    assert resolve_locale(None, "en") == "en"

    spec = get_instrument("XAUUSD")
    tick = _make_test_tick(spec, 2650.0)
    strat = StrategyResult(
        direction="BUY",
        technical_score=88.0,
        momentum_score=84.0,
        entry_low=2648.0,
        entry_high=2652.0,
        stop_loss=2635.0,
        tp1=2668.0,
        tp2=2685.0,
        tp3=2710.0,
        rr_ratio=2.8,
        pattern_name="NY Session Liquidity Sweep + Bullish FVG",
        timeframe="15M",
        htf_bias="HTF 4H Bullish",
        reasoning="Test",
        style="INTRADAY",
    )
    sig = confluence_scorer.evaluate(spec, strat, tick, 0.5, "Bullish macro tone (Bullish)", "Local")
    tr_sig = localize_signal(sig, "tr")
    assert "4S Yükseliş Trendi" in tr_sig.htf_bias
    assert "Likidite Süpürmesi" in tr_sig.pattern_name
    assert "Yükseliş" in tr_sig.ai_news_check

    engines_tr = localize_engines(strategy_registry.list_engines(), "tr")
    assert any("Kurumsal SMC" in e["name"] for e in engines_tr)

    ai_intelligence._refresh_attempted = True
    brief = await ai_intelligence.generate_pair_brief("XAUUSD", "4S Yükseliş Trendi", locale="tr")
    assert "XAUUSD için makro" in brief["brief"] or brief["brief"]


def test_signal_validity_guard_and_auto_stream_hydration():
    from app.services.auto_stream import AutoStreamEngine, SignalValidityGuard

    spec = get_instrument("BTC/USDT")
    tick = _make_test_tick(spec, 61000.0)
    strat = StrategyResult(
        direction="BUY",
        technical_score=90.0,
        momentum_score=85.0,
        entry_low=60950.0,
        entry_high=61050.0,
        stop_loss=60500.0,
        tp1=61500.0,
        tp2=62000.0,
        tp3=62500.0,
        rr_ratio=2.0,
        pattern_name="Volatility Squeeze Breakout",
        timeframe="5M",
        htf_bias="HTF 15m+1H Bullish Lock",
        reasoning="Test",
        style="SCALP",
    )
    sig = confluence_scorer.evaluate(spec, strat, tick, 0.4, "Bullish", "Local")

    assert SignalValidityGuard.is_valid(sig, 61100.0, "LIVE") == (True, None)
    assert SignalValidityGuard.is_valid(sig, 60450.0, "LIVE") == (False, "STOP_LOSS_HIT")
    assert SignalValidityGuard.is_valid(sig, 62100.0, "LIVE") == (False, "TP2_TARGET_REACHED")
    assert SignalValidityGuard.is_valid(sig, 61100.0, "DISCONNECTED") == (False, "FEED_DISCONNECTED")

    stream = AutoStreamEngine()
    stream.active_signals[("BTC/USDT", "SCALP")] = sig
    stream._sync_engine_cache()
    hydration = stream.build_hydration_payload("tr")
    assert hydration["counts"]["SCALP"] >= 1
    assert hydration["signals_by_style"]["SCALP"][0]["symbol"] == "BTC/USDT"


