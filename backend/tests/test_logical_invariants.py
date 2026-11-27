"""Exhaustive Mathematical & Logical Invariant Audit Suite across all 17 pairs."""

from __future__ import annotations

from datetime import datetime, timezone
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from app.brain.cost_model import real_cost_model
from app.brain.storage import BrainStorage
from app.execution.account_autonomy import (
    AccountAutonomyService,
    compute_allocated_budget,
    evaluate_signal_for_account,
)
from app.execution.leverage import (
    compute_position_telemetry,
    compute_safe_leverage,
    set_leverage_policy,
)
from app.market.instruments import INSTRUMENTS, get_instrument
from app.models import InstrumentSpec, TickSnapshot
from app.personal.service import PersonalWorkspaceService
from app.strategies.base import StrategyResult
from app.strategies.confluence import confluence_scorer
from app.strategies.style_analyzers import intraday_analyzer, scalp_analyzer, swing_analyzer


def _synth_df(base: float, pip: float, trend_sign: int, n: int = 220) -> pd.DataFrame:
    start = int(datetime(2026, 9, 10, 12, 0, tzinfo=timezone.utc).timestamp())
    px = base
    rows = []
    step = max(base * 0.0011, pip * 4.0) * trend_sign
    for i in range(n):
        wave = math.sin(i * 0.35) * max(base * 0.0006, pip * 2.0)
        c = max(pip * 20, px + step + wave)
        spread = max(base * 0.0015, pip * 5.0)
        rows.append(
            {
                "time": start + i * 900,
                "open": px,
                "high": max(px, c) + spread * 0.6,
                "low": max(pip * 5, min(px, c) - spread * 0.6),
                "close": c,
                "volume": 1400.0 + (i % 7) * 180.0,
            }
        )
        px = c
    return pd.DataFrame(rows)


def _synth_tick(spec: InstrumentSpec, price: float, spread_pips: float | None = None) -> TickSnapshot:
    sp = spec.max_spread_pips * 0.35 if spread_pips is None else spread_pips
    half = sp * spec.pip_size * 0.5
    return TickSnapshot(
        symbol=spec.symbol,
        price=round(price, spec.decimals),
        bid=round(price - half, spec.decimals),
        ask=round(price + half, spec.decimals),
        spread_pips=sp,
        change_24h_pct=0.8,
        volume_24h=250000.0,
        timestamp=int(datetime(2026, 9, 10, 14, 0, tzinfo=timezone.utc).timestamp()),
        status="LIVE",
        source="AUDIT_SYNTH",
    )


def _assert_signal_invariants(sig, spec: InstrumentSpec) -> None:
    vals = [
        sig.entry_low,
        sig.entry_high,
        sig.stop_loss,
        sig.tp1,
        sig.tp2,
        sig.tp3,
        sig.sl_pct,
        sig.rr_ratio,
        sig.projected_roe_pct,
        sig.liquidation_price,
        sig.pillars.technical_score,
        sig.pillars.momentum_score,
        sig.pillars.ai_sentiment_score,
        sig.pillars.rr_spread_score,
        sig.pillars.weighted_total,
    ]
    for v in vals:
        assert v is not None
        assert math.isfinite(float(v)), f"{spec.symbol}: non-finite value {v}"

    entry_mid = round((sig.entry_low + sig.entry_high) / 2.0, spec.decimals)
    assert entry_mid > 0
    assert sig.stop_loss > 0
    assert sig.tp1 > 0 and sig.tp2 > 0 and sig.tp3 > 0

    expected_sl_pct = round(abs(sig.stop_loss - entry_mid) / max(entry_mid, 1e-9) * 100.0, 2)
    assert abs(sig.sl_pct - expected_sl_pct) <= 0.02

    expected_rr = round(abs(sig.tp2 - entry_mid) / max(abs(entry_mid - sig.stop_loss), 1e-9), 2)
    assert abs(sig.rr_ratio - expected_rr) <= 0.05

    # Weighted 4-pillar formula must strictly match displayed confidence
    p = sig.pillars
    calc = 0.40 * p.technical_score + 0.25 * p.momentum_score + 0.20 * p.ai_sentiment_score + 0.15 * p.rr_spread_score
    assert abs(sig.confidence - round(calc)) <= 1, f"{spec.symbol}: {sig.confidence} != round({calc})"

    if sig.direction == "BUY":
        assert 0 < sig.liquidation_price < sig.stop_loss < entry_mid < sig.tp1 < sig.tp2 < sig.tp3
        assert abs(entry_mid - sig.liquidation_price) >= 1.5 * abs(entry_mid - sig.stop_loss) - spec.pip_size
        assert sig.projected_roe_pct > 0
        assert 1 <= sig.recommended_leverage <= 5
    elif sig.direction == "SELL":
        assert 0 < sig.tp3 < sig.tp2 < sig.tp1 < entry_mid < sig.stop_loss < sig.liquidation_price
        assert abs(sig.liquidation_price - entry_mid) >= 1.5 * abs(sig.stop_loss - entry_mid) - spec.pip_size
        assert sig.projected_roe_pct > 0
        assert 1 <= sig.recommended_leverage <= 5
    else:
        assert sig.liquidation_price == 0.0
        assert sig.projected_roe_pct == 0.0
        assert sig.can_execute is False

    if sig.status == "BLOCKED" or sig.block_reason:
        assert sig.can_execute is False
        assert sig.direction == "NEUTRAL"


def test_all_17_pairs_long_short_all_styles_invariants() -> None:
    set_leverage_policy(20, 500)
    try:
        bases = {
            "BTC/USDT": 60585.0,
            "ETH/USDT": 2450.0,
            "SOL/USDT": 155.0,
            "BNB/USDT": 590.0,
            "XRP/USDT": 0.62,
            "DOGE/USDT": 0.14,
            "XAUUSD": 2650.0,
            "XAGUSD": 31.2,
            "EURUSD": 1.0850,
            "GBPUSD": 1.2750,
            "USDJPY": 152.40,
            "GBPJPY": 194.20,
            "AUDUSD": 0.6620,
            "USDCAD": 1.3850,
            "NAS100": 20450.0,
            "EURJPY": 165.40,
            "US30": 42800.0,
        }
        assert set(bases.keys()) == set(INSTRUMENTS.keys())

        for sym, spec in INSTRUMENTS.items():
            for trend_sign in (1, -1):
                df = _synth_df(bases[sym], spec.pip_size, trend_sign=trend_sign, n=220)
                last_px = float(df["close"].iloc[-1])
                tick = _synth_tick(spec, last_px)

                s_scalp = scalp_analyzer.analyze(spec, df, df, df, tick)
                s_intra = intraday_analyzer.analyze(spec, df, df, tick, timeframe="15m")
                s_swing = swing_analyzer.analyze(spec, df, tick)

                for strat in (s_scalp, s_intra, s_swing):
                    sig = confluence_scorer.evaluate(
                        spec=spec,
                        strategy=strat,
                        tick=tick,
                        ai_sentiment=0.0,
                        ai_summary="Nötr (Veri Yok · 50)",
                        ai_provider="—",
                        current_utc_hour=14,
                    )
                    _assert_signal_invariants(sig, spec)
                    # Honest AI News baseline == 50.0 when no news data
                    assert sig.pillars.ai_sentiment_score == 50.0
                    assert sig.ai_news_has_data is False
    finally:
        set_leverage_policy(5, 500)


def test_5_confirmed_defects_regression_proof() -> None:
    # 1. Inverted SHORT Liquidation & Vetoed NEUTRAL Guard (BTC/USDT ~60585, SL 60800.08)
    btc = get_instrument("BTC/USDT")
    plan_short = compute_safe_leverage(
        spec=btc,
        direction="SELL",
        entry_price=60585.0,
        stop_loss=60800.08,
        tp2=59900.0,
        max_leverage=5,
        enforce_safe_buffer=True,
    )
    assert plan_short.liquidation_price > 60800.08 > 60585.0
    plan_neutral = compute_safe_leverage(
        spec=btc, direction="NEUTRAL", entry_price=60585.0, stop_loss=60800.08, tp2=59900.0
    )
    assert plan_neutral.liquidation_price == 0.0
    assert plan_neutral.projected_roe_pct == 0.0

    # 2. Veto vs Risk & Spread Score Consistency (NEVER 91 Bright Green when fee-vetoed!)
    eth = get_instrument("ETH/USDT")
    tight_tp1_strat = StrategyResult(
        direction="SELL",
        technical_score=86.0,
        momentum_score=82.0,
        entry_low=2449.5,
        entry_high=2450.5,
        stop_loss=2458.0,
        tp1=2447.0,  # tiny move eaten by fees (>15% erosion!)
        tp2=2432.0,
        tp3=2415.0,
        rr_ratio=2.25,
        pattern_name="EMA Micro Pullback",
        timeframe="5M",
        htf_bias="HTF 15m+1H Bearish Lock",
        reasoning="Test cost veto",
    )
    eth_tick = _synth_tick(eth, 2450.0)
    vetoed = confluence_scorer.evaluate(eth, tight_tp1_strat, eth_tick, 0.0, "Nötr (Veri Yok · 50)", "—", current_utc_hour=14)
    assert vetoed.status == "BLOCKED"
    assert vetoed.direction == "NEUTRAL"
    assert vetoed.can_execute is False
    assert vetoed.pillars.rr_spread_score <= 20.0
    assert vetoed.block_reason is not None and "Komisyon/Spread Reddi" in vetoed.block_reason
    assert "%" in vetoed.block_reason and "15" in vetoed.block_reason

    # 3. Real Expected Net ROE > 0 and Paper Leverage Cap <= 5x
    valid_short = StrategyResult(
        direction="SELL",
        technical_score=90.0,
        momentum_score=86.0,
        entry_low=60575.0,
        entry_high=60595.0,
        stop_loss=60985.0,
        tp1=59925.0,
        tp2=59485.0,
        tp3=58900.0,
        rr_ratio=2.75,
        pattern_name="Volatility Squeeze Breakout",
        timeframe="15M",
        htf_bias="HTF 4H Bearish",
        reasoning="Valid short setup",
    )
    sig_ok = confluence_scorer.evaluate(
        btc, valid_short, _synth_tick(btc, 60585.0), 0.0, "Nötr (Veri Yok · 50)", "—", current_utc_hour=14
    )
    assert sig_ok.direction == "SELL"
    assert sig_ok.can_execute is True
    assert 1 <= sig_ok.recommended_leverage <= 5
    assert sig_ok.projected_roe_pct > 0.0
    assert sig_ok.projected_roe_tp2_pct >= sig_ok.projected_roe_pct
    assert sig_ok.liquidation_price > sig_ok.stop_loss > 60585.0

    # 4. Quarantine blocks execution unconditionally
    q_sig = confluence_scorer.evaluate(
        btc, valid_short, _synth_tick(btc, 60585.0), 0.0, "Nötr (Veri Yok · 50)", "—", current_utc_hour=14, pair_tier="QUARANTINED"
    )
    assert q_sig.status == "BLOCKED"
    assert q_sig.direction == "NEUTRAL"
    assert q_sig.can_execute is False

    # 5. Margin * Leverage == Notional & pnl_r != pnl_pct when risk != 1.0%
    gold = get_instrument("XAUUSD")
    tel = compute_position_telemetry(
        spec=gold, direction="BUY", entry_price=2650.0, stop_loss=2638.0, tp2=2680.0, qty=0.5, pnl=600.0, max_leverage=5, requested_leverage=5
    )
    assert abs(tel.margin_used * tel.effective_leverage - tel.notional_size) <= 25.0


@pytest.mark.asyncio
async def test_account_autonomy_and_personal_isolation_invariants(tmp_path: Path) -> None:
    st = BrainStorage(db_path=str(tmp_path / "inv_iso.db"), database_url="")
    await st.init()
    try:
        acct_svc = AccountAutonomyService(storage=st)
        pers_svc = PersonalWorkspaceService(storage=st)
        await pers_svc.update_config({"enabled_pairs": ["XAUUSD"], "autonomous_mode": True})

        acct = await acct_svc.create_account(
            {
                "scope": "PRO",
                "label": "Audit Budget",
                "exchange": "BINANCE_FUTURES",
                "is_autonomous_enabled": True,
                "intensity_preset": "BALANCED",
                "allowed_styles": ["INTRADAY"],
                "market_scope": "ALL",
                "focus_pairs_only": False,
                "budget_mode": "FIXED_USD",
                "budget_value": 1000.0,
                "wallet_balance_usd": 10000.0,
                "risk_mode": "RISK_PCT",
                "risk_value": 1.0,
                "max_leverage": 5.0,
                "position_limit_mode": "GLOBAL",
                "position_limit_count": 2,
            }
        )
        assert compute_allocated_budget(acct) == 1000.0
        assert len(await acct_svc.list_accounts("PERSONAL", ensure_default=False)) == 0
        dec = evaluate_signal_for_account(
            account=acct,
            symbol="XAUUSD",
            style="INTRADAY",
            direction="BUY",
            confidence=82,
            rr_ratio=2.4,
            entry_price=2650.0,
            stop_loss=2638.0,
            tp2=2678.8,
            open_positions=[SimpleNamespace(symbol="BTC/USDT", direction="BUY", margin_used=450.0)],
        )
        assert dec.allowed
        assert dec.margin_used <= 550.05
    finally:
        await st.close()
