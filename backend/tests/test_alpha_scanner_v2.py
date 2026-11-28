"""Verification suite for Alpha Scanner v2 (Live-Market Priority, Brain v8 Stats, Synced Slider & Breakout Radar)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
import pytest

from app.brain.meta_learner import brain_service
from app.market.indicators import candles_to_df
from app.market.instruments import get_instrument
from app.models import AlphaFilterConfig, TickSnapshot
from app.services import engine_loop
from app.strategies.alpha_scorer import (
    PRESET_DEFAULTS,
    alpha_scorer,
    apply_preset_defaults,
    strictness_to_thresholds,
)
from app.strategies.confluence import confluence_scorer
from app.strategies.registry import strategy_registry


def _make_bars(base: float, step_sec: int = 900, count: int = 180, seed: int = 7) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    t0 = int(time.time()) - count * step_sec
    px = base
    rows: list[dict[str, Any]] = []
    for i in range(count):
        drift = float(rng.normal(0.0004, 0.0022))
        o = px
        c = max(0.0001, o * (1.0 + drift))
        h = max(o, c) * (1.0 + abs(float(rng.normal(0.0012, 0.0006))))
        l = min(o, c) * (1.0 - abs(float(rng.normal(0.0012, 0.0006))))
        rows.append(
            {
                "time": t0 + i * step_sec,
                "open": round(o, 5),
                "high": round(h, 5),
                "low": round(l, 5),
                "close": round(c, 5),
                "volume": float(rng.uniform(250.0, 2500.0)),
            }
        )
        px = c
    return rows


def test_synced_preset_and_slider_thresholds_zero_contradiction() -> None:
    for preset_name, expected in PRESET_DEFAULTS.items():
        cfg = apply_preset_defaults(AlphaFilterConfig(preset=preset_name))  # type: ignore[arg-type]
        s_alpha, s_rr = strictness_to_thresholds(expected["strictness"])
        assert cfg.min_alpha_score == expected["min_alpha_score"] == s_alpha
        assert cfg.min_rr == pytest.approx(expected["min_rr"]) == pytest.approx(s_rr)


def test_real_pair_specific_stats_and_trigger_radar_zero_static_clones() -> None:
    cfg = apply_preset_defaults(AlphaFilterConfig(preset="BALANCED"))
    pairs = ("BTC/USDT", "SOL/USDT", "DOGE/USDT", "XAUUSD", "EURUSD")
    wrs: list[tuple[float, float]] = []

    for idx, sym in enumerate(pairs):
        spec = get_instrument(sym)
        df_ltf = candles_to_df(_make_bars(100.0 * (idx + 1), 900, 180, seed=10 + idx))
        df_1h = candles_to_df(_make_bars(100.0 * (idx + 1), 3600, 180, seed=30 + idx))
        df_4h = candles_to_df(_make_bars(100.0 * (idx + 1), 14400, 180, seed=50 + idx))
        px = float(df_ltf["close"].iloc[-1])
        tick = TickSnapshot(
            symbol=sym,
            price=px,
            bid=px,
            ask=px,
            spread_pips=0.3,
            change_24h_pct=0.8,
            volume_24h=80000.0,
            timestamp=int(time.time() * 1000),
            status="LIVE",
            market_open=True,
        )
        strat = strategy_registry.get_engine(spec).analyze(spec, df_ltf, df_4h, tick, "15m")
        sig = confluence_scorer.evaluate(spec, strat, tick, 0.0, "Nötr", "—")
        opp = alpha_scorer.score_opportunity(spec, strat, sig, tick, df_ltf, df_1h, df_4h, 0.0, cfg)
        assert opp.trigger_price > 0
        assert opp.trigger_distance_pct >= 0.0
        assert opp.nearest_direction in ("BUY", "SELL")
        assert len(opp.missing_for_trigger_tr) > 10
        assert opp.sample_trades >= 5
        wrs.append((opp.win_rate_pct, opp.profit_factor))

    # Crypto pairs must NOT all share a cloned static (51.5, 1.05) or (61.5, 2.05) pair!
    assert len(set(wrs[:3])) >= 2


@pytest.mark.asyncio
async def test_open_markets_strictly_rank_above_weekend_closed_markets(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = apply_preset_defaults(AlphaFilterConfig(preset="BALANCED"))

    async def _fake_score_single(symbol: str, timeframe: str, filter_cfg: AlphaFilterConfig, now_ts: float, persist: bool = False):
        spec = get_instrument(symbol)
        is_crypto = spec.asset_class == "CRYPTO"
        df = candles_to_df(_make_bars(2500.0 if not is_crypto else 150.0, 900, 140, seed=hash(symbol) % 997))
        px = float(df["close"].iloc[-1])
        tick = TickSnapshot(
            symbol=symbol,
            price=px,
            bid=px,
            ask=px,
            spread_pips=0.3,
            change_24h_pct=1.1,
            volume_24h=90000.0,
            timestamp=int(time.time() * 1000),
            status="LIVE" if is_crypto else "MARKET_CLOSED",
            market_open=is_crypto,
            reopens_at_tr="" if is_crypto else "Pazar 01:00",
        )
        strat = strategy_registry.get_engine(spec).analyze(spec, df, df, tick, timeframe)
        sig = confluence_scorer.evaluate(spec, strat, tick, 0.2, "Pozitif", "Local-FinLexicon")
        return alpha_scorer.score_opportunity(
            spec, strat, sig, tick, df, df, df, 0.2, filter_cfg, bandit_priority=brain_service.bandit.priority_for(symbol)
        )

    monkeypatch.setattr(engine_loop, "_score_single_alpha", _fake_score_single)
    snap = await engine_loop.compute_alpha_opportunities(cfg_override=cfg, trigger_auto_forward=False)

    # All 5 open 24/7 CRYPTO pairs MUST rank #1..#5 ahead of every weekend-closed FX/Metals/Index pair!
    top5_classes = [o.asset_class for o in snap.opportunities[:5]]
    assert all(ac == "CRYPTO" for ac in top5_classes), f"Closed markets leaked above open Crypto: {[o.symbol for o in snap.opportunities[:6]]}"
    assert all(not o.passes_filter for o in snap.opportunities if not o.market_open)
    assert len(snap.radar_top3) == 3
    assert all(o.market_open for o in snap.radar_top3)
