"""A completed-bar signal must fill no earlier than the following bar's open."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from app.market.instruments import get_instrument
from app.brain.pruner_and_scorecard import ForwardTestScorecard
from app.veteran.models import PairStyleProfile
from app.veteran.validator import _trade_risk_metrics, run_vectorized_replay


def test_veteran_replay_fills_at_next_bar_open() -> None:
    rng = np.random.default_rng(42)
    price = 85000.0
    bars = []
    for idx in range(450):
        step = 0.0007 + float(rng.normal(0.0, 0.0022))
        open_px = price
        close_px = max(1.0, open_px * (1.0 + step))
        high_px = max(open_px, close_px) * (1.0 + abs(float(rng.normal(0.0012, 0.0006))))
        low_px = min(open_px, close_px) * (1.0 - abs(float(rng.normal(0.0012, 0.0006))))
        bars.append(
            {
                "time": 1_730_000_000 + idx * 900,
                "open": round(open_px, 4),
                "high": round(high_px, 4),
                "low": round(low_px, 4),
                "close": round(close_px, 4),
                "volume": float(rng.uniform(120, 480)),
            }
        )
        price = close_px

    spec = get_instrument("BTC/USDT")
    profile = PairStyleProfile(symbol="BTC/USDT", style="INTRADAY")
    _, telemetry = run_vectorized_replay(pd.DataFrame(bars), spec, profile, "INTRADAY")

    assert telemetry
    half_spread = spec.max_spread_pips * 0.35 * spec.pip_size * max(0.5, min(1.2, profile.max_spread_mult)) * 0.5
    for trade in telemetry:
        signal_idx = trade["signal_idx"]
        entry_idx = trade["entry_idx"]
        direction = 1 if trade["direction"] == "BUY" else -1
        assert entry_idx == signal_idx + 1
        assert trade["entry_raw_open"] == pytest.approx(bars[entry_idx]["open"], abs=10 ** -spec.decimals)
        assert trade["entry_price"] == pytest.approx(
            bars[entry_idx]["open"] + direction * half_spread,
            abs=10 ** -spec.decimals,
        )


def test_trade_risk_metrics_require_sample_and_count_loss_streak() -> None:
    assert _trade_risk_metrics(np.array([1.0, -1.0, -0.5, 0.0])) == (None, None, 2)
    sharpe, sortino, streak = _trade_risk_metrics(
        np.array([1.0, -1.0, -0.5, 0.0, 2.0, -0.2, 1.2, -0.3, 0.8, -0.1])
    )
    assert sharpe is not None and sortino is not None
    assert streak == 2


def test_forward_profitability_gate_requires_days_and_closed_trades() -> None:
    scorecard = ForwardTestScorecard()
    for idx in range(scorecard.TARGET_TRADES):
        won = idx % 5 != 0
        assert scorecard.record_trade(
            {
                "id": f"proof-{idx}",
                "symbol": "XAUUSD",
                "trade_source": "PAPER_LIVE_FORWARD",
                "pnl_r": 2.0 if won else -1.0,
                "pnl_pct": 2.0 if won else -1.0,
                "rr_target": 2.0,
            }
        )
    assert scorecard.summary()["verdict"] != "APPROVED"
    scorecard.started_at = (datetime.now(timezone.utc) - timedelta(days=scorecard.TARGET_DAYS + 1)).isoformat()
    assert scorecard.summary()["verdict"] == "APPROVED"
