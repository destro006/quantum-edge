"""Unit tests for LeverageRiskEngine, 1.5x Liquidation Safety Buffer, PaperBroker Margin/ROE persistence & WhatsApp leverage line."""

from __future__ import annotations

from pathlib import Path
import sys
import time

import pytest

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.alerts.formatter import format_whatsapp_signal
from app.config import settings
from app.database import init_db
from app.execution.leverage import (
    compute_position_telemetry,
    compute_safe_leverage,
    set_leverage_policy,
)
from app.execution.paper_broker import PaperBroker
from app.market.indicators import candles_to_df
from app.market.instruments import get_instrument
from app.models import GuardrailsConfig, ManualOrderRequest, TickSnapshot
from app.strategies.base import StrategyResult
from app.strategies.confluence import confluence_scorer
from app.veteran.models import PairStyleProfile
from app.veteran.validator import run_vectorized_replay
from tests.test_engines import _make_test_bars


def test_safe_leverage_enforces_liquidation_buffer_and_max_cap():
    set_leverage_policy(20, 500)
    for sym, entry, sl, tp2, side in (
        ("BTC/USDT", 90000.0, 89640.0, 90900.0, "BUY"),
        ("XAUUSD", 2650.0, 2662.0, 2620.0, "SELL"),
        ("EURUSD", 1.0850, 1.0800, 1.0975, "BUY"),
        ("USDJPY", 152.00, 151.10, 154.25, "BUY"),
        ("NAS100", 20500.0, 20300.0, 21000.0, "BUY"),
    ):
        spec = get_instrument(sym)
        plan = compute_safe_leverage(
            spec=spec,
            direction=side,
            entry_price=entry,
            stop_loss=sl,
            tp2=tp2,
            max_leverage=20,
            enforce_safe_buffer=True,
        )
        sl_dist = abs(entry - sl)
        liq_dist = abs(entry - plan.liquidation_price)
        assert plan.liquidation_safe is True
        assert liq_dist >= 1.5 * sl_dist - spec.pip_size
        assert 1 <= plan.leverage <= 20
        assert plan.projected_roe_pct > 0

        if spec.asset_class == "CRYPTO":
            assert plan.broker_leverage_ratio == ""
        else:
            assert plan.broker_leverage_ratio == "1:500"
    set_leverage_policy(5, 500)

    # Strict max_leverage cap enforcement even when SL is tight or requested higher
    btc = get_instrument("BTC/USDT")
    capped = compute_safe_leverage(
        spec=btc,
        direction="BUY",
        entry_price=90000.0,
        stop_loss=89850.0,
        tp2=90450.0,
        max_leverage=5,
        requested_leverage=20,
        enforce_safe_buffer=True,
    )
    assert capped.leverage <= 5
    assert capped.risk_tier == "LOW"

    # FX MT5 account leverage mapping
    gold = get_instrument("XAUUSD")
    mt5_plan = compute_safe_leverage(
        spec=gold,
        direction="BUY",
        entry_price=2650.0,
        stop_loss=2640.0,
        tp2=2675.0,
        broker_account_leverage=100,
    )
    assert mt5_plan.broker_leverage_ratio == "1:100"


def test_position_telemetry_and_whatsapp_formatter():
    gold = get_instrument("XAUUSD")
    tel = compute_position_telemetry(
        spec=gold,
        direction="BUY",
        entry_price=2650.0,
        stop_loss=2640.0,
        tp2=2675.0,
        qty=1.0,
        pnl=500.0,
        max_leverage=20,
        requested_leverage=10,
        broker_account_leverage=500,
    )
    assert tel.leverage == 10.0
    assert tel.broker_leverage_ratio == "1:500"
    assert tel.notional_size == pytest.approx(265000.0)
    assert tel.margin_used == pytest.approx(26500.0)
    assert tel.effective_leverage == pytest.approx(10.0)
    assert tel.roe_pct == pytest.approx((500.0 / 26500.0) * 100.0, abs=0.05)

    tick = TickSnapshot(
        symbol="XAUUSD",
        price=2643.25,
        bid=2643.1,
        ask=2643.4,
        spread_pips=0.3,
        change_24h_pct=0.8,
        volume_24h=100000.0,
        timestamp=int(time.time()),
        status="LIVE",
    )
    strat = StrategyResult(
        direction="BUY",
        technical_score=91.0,
        momentum_score=86.0,
        entry_low=2642.5,
        entry_high=2644.0,
        stop_loss=2635.0,
        tp1=2652.0,
        tp2=2660.0,
        tp3=2672.0,
        rr_ratio=3.2,
        pattern_name="NY Session Liquidity Sweep + Bullish FVG",
        timeframe="15M",
        htf_bias="HTF 4H Bullish",
        reasoning="Test setup",
    )
    sig = confluence_scorer.evaluate(gold, strat, tick, 0.55, "Bullish", "Local", current_utc_hour=14)
    assert sig.recommended_leverage >= 1
    assert sig.projected_roe_pct > 0
    assert sig.liquidation_price < sig.stop_loss
    assert sig.broker_leverage_ratio == "1:500"

    msg = format_whatsapp_signal(sig)
    assert f"⚡ Önerilen Kaldıraç: {sig.recommended_leverage}x (1:500) | Net ROE: +%" in msg
    assert "🛡️ Likidasyon (Güvenli):" in msg


@pytest.mark.asyncio
async def test_paper_broker_leverage_persistence_and_roe_updates(tmp_path):
    from app.brain.cost_model import real_cost_model
    orig_db = settings.database_path
    orig_cal = real_cost_model.export_calibration()
    settings.database_path = str(tmp_path / "test_leverage.db")
    try:
        await init_db()
        broker = PaperBroker()
        await broker.save_guardrails(GuardrailsConfig(max_leverage=20, mt5_account_leverage=500))

        pos = await broker.open_order(
            ManualOrderRequest(
                symbol="BTC/USDT",
                direction="BUY",
                entry_price=90000.0,
                stop_loss=89000.0,
                tp1=91500.0,
                tp2=92500.0,
                tp3=94000.0,
                leverage=10,
            ),
            live_price=90000.0,
        )
        assert pos.leverage == 10.0
        assert pos.margin_used > 0
        assert pos.notional_size > pos.margin_used
        assert pos.liquidation_price < pos.stop_loss

        updated = await broker.mark_to_market({"BTC/USDT": 90900.0})
        assert len(updated) == 1
        assert updated[0].unrealized_pnl > 0
        assert updated[0].roe_pct > 0

        loaded = await broker.list_positions(status="OPEN")
        assert len(loaded) == 1
        assert loaded[0].leverage == 10.0
        assert loaded[0].roe_pct == pytest.approx(updated[0].roe_pct)
    finally:
        settings.database_path = orig_db
        real_cost_model.load_calibration(orig_cal)


def test_vectorized_replay_outputs_leverage_and_roe():
    spec = get_instrument("BTC/USDT")
    bars = _make_test_bars(spec, tf_sec=300, count=220, drift_pct=0.0004)
    # Inject realistic intraday waves around Session VWAP so RSI(4) exhaustion filter allows valid pullbacks
    px = bars[0]["open"]
    for idx, b in enumerate(bars):
        step = 0.0016 if (idx % 6) in (1, 2, 3) else -0.0011
        o = px
        c = o * (1.0 + step)
        b["open"] = round(o, spec.decimals)
        b["close"] = round(c, spec.decimals)
        b["high"] = round(max(o, c) * 1.0012, spec.decimals)
        b["low"] = round(min(o, c) * 0.9988, spec.decimals)
        px = c
    df = candles_to_df(bars)
    metrics, _ = run_vectorized_replay(df, spec, PairStyleProfile(symbol="BTC/USDT", style="SCALP"), style="SCALP")
    assert metrics.trades > 0
    assert metrics.avg_leverage >= 1.0
    assert isinstance(metrics.net_roe_pct, float)
