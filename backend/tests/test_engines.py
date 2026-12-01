"""Comprehensive unit tests for QUANTUM EDGE engines, real-feed disconnection safety, multi-style analyzers, confluence gate, AI fallback, WhatsApp formatter, and execution guardrails."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import time

import pytest

# Ensure backend package is importable
BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.ai.intelligence import local_finlexicon_score
from app.alerts.formatter import format_whatsapp_signal
from app.execution.guardrails import calculate_position_size, check_pretrade_guardrails
from app.market.feed import FeedUnavailableError, MarketDataFeed
from app.market.indicators import candles_to_df
from app.market.instruments import get_instrument
from app.models import AlphaFilterConfig, GuardrailsConfig, InstrumentSpec, SignalRecord, TickSnapshot
from app.strategies.alpha_scorer import alpha_scorer, apply_preset_defaults
from app.strategies.base import StrategyResult
from app.strategies.confluence import confluence_scorer
from app.strategies.registry import strategy_registry
from app.strategies.style_analyzers import (
    intraday_analyzer,
    scalp_analyzer,
    sort_signals_strict,
    swing_analyzer,
)


_TEST_REF_PRICES: dict[str, float] = {
    "BTC/USDT": 61000.0,
    "XAUUSD": 2650.0,
    "EURUSD": 1.0850,
    "NAS100": 20500.0,
    "US30": 43800.0,
}


def _make_test_bars(
    spec: InstrumentSpec,
    tf_sec: int = 900,
    count: int = 240,
    drift_pct: float = 0.0008,
) -> list[dict]:
    """Deterministic OHLCV fixture purely for unit tests (never imported by production app)."""
    base = _TEST_REF_PRICES.get(spec.symbol, 100.0)
    px = base * 0.96
    now = int(time.time())
    start = (now // tf_sec) * tf_sec - count * tf_sec
    bars: list[dict] = []
    for i in range(count):
        wave = math.sin(i * 0.25) * (base * 0.0012)
        open_px = px
        close_px = max(spec.pip_size * 10, open_px * (1.0 + drift_pct) + wave * 0.2)
        wick = abs(close_px - open_px) * 0.6 + base * 0.0008
        high_px = max(open_px, close_px) + wick
        low_px = min(open_px, close_px) - wick * 0.85
        bars.append(
            {
                "time": start + i * tf_sec,
                "open": round(open_px, spec.decimals),
                "high": round(high_px, spec.decimals),
                "low": round(low_px, spec.decimals),
                "close": round(close_px, spec.decimals),
                "volume": 1200.0 + (i % 7) * 280.0,
            }
        )
        px = close_px
    return bars


def _make_test_tick(spec: InstrumentSpec, price: float, spread_pips: float | None = None) -> TickSnapshot:
    sp = spread_pips if spread_pips is not None else spec.max_spread_pips * 0.35
    half = sp * spec.pip_size / 2.0
    return TickSnapshot(
        symbol=spec.symbol,
        price=round(price, spec.decimals),
        bid=round(price - half, spec.decimals),
        ask=round(price + half, spec.decimals),
        spread_pips=round(sp, 2),
        change_24h_pct=1.45,
        volume_24h=250000.0,
        dxy_proxy=103.85,
        dxy_change_pct=-0.22,
        funding_rate=0.0001 if spec.asset_class == "CRYPTO" else None,
        open_interest_delta_pct=1.2 if spec.asset_class == "CRYPTO" else None,
        timestamp=int(time.time()),
        source="TEST FIXTURE",
        status="LIVE",
    )


@pytest.mark.asyncio
async def test_disconnected_feed_never_invents_prices(monkeypatch):
    # Isolate from candles earlier tests left in the process-global ring store
    from app.database import ring_store

    monkeypatch.setattr(ring_store, "get_candles", lambda *_a, **_k: [])
    fresh = MarketDataFeed()
    assert fresh.data_source("BTC/USDT") == "DISCONNECTED"
    status, age = fresh.quote_status("XAUUSD")
    assert status == "DISCONNECTED"
    assert age is None
    with pytest.raises(FeedUnavailableError):
        await fresh.get_latest_tick("BTC/USDT")
    with pytest.raises(FeedUnavailableError):
        await fresh.ensure_candles("XAUUSD", "15m")


@pytest.mark.asyncio
async def test_all_strategy_engines_produce_valid_levels_and_overlays():
    for symbol in ("BTC/USDT", "XAUUSD", "EURUSD"):
        spec = get_instrument(symbol)
        bars_ltf = _make_test_bars(spec, 900, 240)
        bars_htf = _make_test_bars(spec, 14400, 240)
        df_ltf = candles_to_df(bars_ltf)
        df_htf = candles_to_df(bars_htf)
        tick = _make_test_tick(spec, float(df_ltf["close"].iloc[-1]))

        engine = strategy_registry.get_engine(spec)
        res = engine.analyze(spec, df_ltf, df_htf, tick, "15m", news_guard_active=False)

        assert res.direction in ("BUY", "SELL", "NEUTRAL")
        assert 0 <= res.technical_score <= 100
        assert 0 <= res.momentum_score <= 100
        assert res.rr_ratio >= 2.0
        assert len(res.price_lines) >= 2
        if res.direction == "BUY":
            assert res.stop_loss < res.entry_low <= res.entry_high < res.tp1 < res.tp2 < res.tp3
        elif res.direction == "SELL":
            assert res.stop_loss > res.entry_high >= res.entry_low > res.tp1 > res.tp2 > res.tp3


@pytest.mark.asyncio
async def test_style_analyzers_and_strict_descending_sorting():
    spec = get_instrument("XAUUSD")
    df_5m = candles_to_df(_make_test_bars(spec, 300, 200))
    df_15m = candles_to_df(_make_test_bars(spec, 900, 200))
    df_1h = candles_to_df(_make_test_bars(spec, 3600, 200))
    df_4h = candles_to_df(_make_test_bars(spec, 14400, 240))
    tick = _make_test_tick(spec, float(df_5m["close"].iloc[-1]))

    scalp_res = scalp_analyzer.analyze(spec, df_5m, df_15m, df_1h, tick)
    intraday_res = intraday_analyzer.analyze(spec, df_15m, df_4h, tick, "15m")
    swing_res = swing_analyzer.analyze(spec, df_4h, tick, ai_sentiment=0.45)

    assert scalp_res.style == "SCALP" and scalp_res.timeframe == "5M"
    assert intraday_res.style == "INTRADAY"
    assert swing_res.style == "SWING" and swing_res.timeframe == "4H"
    assert swing_res.rr_ratio >= 3.0

    scalp_sl_pct = abs(tick.price - scalp_res.stop_loss) / tick.price * 100.0
    assert 0.14 <= scalp_sl_pct <= 0.42

    sig_s = confluence_scorer.evaluate(spec, scalp_res, tick, 0.4, "Bullish", "Local")
    sig_i = confluence_scorer.evaluate(spec, intraday_res, tick, 0.4, "Bullish", "Local")
    sig_w = confluence_scorer.evaluate(spec, swing_res, tick, 0.4, "Bullish", "Local")
    assert {sig_s.style, sig_i.style, sig_w.style} == {"SCALP", "INTRADAY", "SWING"}

    # Strict descending sort: confidence DESC -> rr_ratio DESC -> created_at DESC
    a = sig_s.model_copy(update={"id": "a", "confidence": 84, "rr_ratio": 2.2, "created_at": "2026-11-26T10:00:00+00:00"})
    b = sig_i.model_copy(update={"id": "b", "confidence": 91, "rr_ratio": 2.1, "created_at": "2026-11-26T09:00:00+00:00"})
    c = sig_w.model_copy(update={"id": "c", "confidence": 84, "rr_ratio": 3.2, "created_at": "2026-11-26T08:00:00+00:00"})
    d = sig_w.model_copy(update={"id": "d", "confidence": 84, "rr_ratio": 3.2, "created_at": "2026-11-26T11:00:00+00:00"})
    ordered = sort_signals_strict([a, b, c, d])
    assert [x.id for x in ordered] == ["b", "d", "c", "a"]


@pytest.mark.asyncio
async def test_confluence_4_pillar_gate_and_rr_enforcement():
    spec = get_instrument("XAUUSD")
    tick = _make_test_tick(spec, 2643.25)

    strong = StrategyResult(
        direction="BUY",
        technical_score=92.0,
        momentum_score=88.0,
        entry_low=2642.5,
        entry_high=2644.0,
        stop_loss=2635.0,
        tp1=2656.45,
        tp2=2669.65,
        tp3=2676.25,
        rr_ratio=3.2,
        pattern_name="NY Session Liquidity Sweep + Bullish FVG",
        timeframe="15M",
        htf_bias="HTF 4H Bullish",
        reasoning="Test strong setup",
    )
    sig_ok = confluence_scorer.evaluate(
        spec=spec,
        strategy=strong,
        tick=tick,
        ai_sentiment=0.72,
        ai_summary="DXY Weakening / No Red-Folder News (Bullish)",
        ai_provider="Local-FinLexicon",
        news_guard_active=False,
    )
    assert sig_ok.status == "QUALIFIED"
    assert sig_ok.confidence >= 75

    low_rr = StrategyResult(**{**strong.__dict__, "rr_ratio": 1.4})
    sig_bad_rr = confluence_scorer.evaluate(
        spec=spec,
        strategy=low_rr,
        tick=tick,
        ai_sentiment=0.72,
        ai_summary="Bullish",
        ai_provider="Local-FinLexicon",
        news_guard_active=False,
    )
    assert sig_bad_rr.status == "BLOCKED"
    assert "R:R" in (sig_bad_rr.block_reason or "")

    sig_contra = confluence_scorer.evaluate(
        spec=spec,
        strategy=strong,
        tick=tick,
        ai_sentiment=-0.75,
        ai_summary="Hawkish Fed shock",
        ai_provider="Local-FinLexicon",
        news_guard_active=False,
    )
    assert sig_contra.status == "BLOCKED"
    assert "Contradiction" in (sig_contra.block_reason or "")


@pytest.mark.asyncio
async def test_whatsapp_formatter_contains_institutional_template():
    spec = get_instrument("XAUUSD")
    tick = _make_test_tick(spec, 2643.25)
    res = StrategyResult(
        direction="BUY",
        technical_score=92.0,
        momentum_score=88.0,
        entry_low=2642.50,
        entry_high=2644.00,
        stop_loss=2635.00,
        tp1=2656.45,
        tp2=2669.65,
        tp3=2676.25,
        rr_ratio=3.2,
        pattern_name="NY Session Liquidity Sweep + Bullish FVG",
        timeframe="15M",
        htf_bias="HTF 4H Bullish",
        reasoning="Test",
    )
    sig = confluence_scorer.evaluate(
        spec=spec,
        strategy=res,
        tick=tick,
        ai_sentiment=0.65,
        ai_summary="DXY Weakening / No Red-Folder News (Bullish)",
        ai_provider="Local-FinLexicon",
    )
    msg = format_whatsapp_signal(sig)
    assert "⚡ QUANTUM EDGE SİNYALİ | XAUUSD (ALTIN)" in msg
    assert "🟢 İŞLEM: AL (LONG) | Güven Skoru: %" in msg
    assert "📍 Giriş Bölgesi: 2642.50 - 2644.00" in msg
    assert "🛑 Zarar Kes (SL): 2635.00 (-%" in msg
    assert "🎯 TP1: 2656.45 | TP2: 2669.65 | TP3: 2676.25" in msg
    assert "⚖️ Risk / Ödül: 1 : 3.2" in msg
    assert "📊 Yapı: NY Seansı Likidite Süpürmesi + Yükseliş FVG Boşluğu" in msg
    assert "📰 AI Haber Kontrolü:" in msg
    assert "⏱️ Zaman Dilimi: 15D (Üst Trend: 4S Yükseliş Trendi)" in msg


def test_local_ai_finlexicon_and_guardrails():
    score, _ = local_finlexicon_score("DXY softens as spot gold ETF inflows surge", symbol="XAUUSD")
    assert score > 0.3

    cfg = GuardrailsConfig(kill_switch_active=True)
    ok, reason = check_pretrade_guardrails(cfg, [], 100000.0, 100000.0, 0.0, False)
    assert not ok
    assert "Kill Switch" in (reason or "")

    qty = calculate_position_size("BTC/USDT", equity=100000.0, risk_pct=1.0, entry_price=95000.0, stop_loss=94000.0)
    assert pytest.approx(qty, rel=1e-3) == 1.0


@pytest.mark.asyncio
async def test_alpha_scorer_weights_trend_lock_and_frequency_presets():
    for sym in ("NAS100", "US30", "XAUUSD", "BTC/USDT"):
        spec = get_instrument(sym)
        df_ltf = candles_to_df(_make_test_bars(spec, 900, 240))
        df_1h = candles_to_df(_make_test_bars(spec, 3600, 240))
        df_4h = candles_to_df(_make_test_bars(spec, 14400, 240))
        tick = _make_test_tick(spec, float(df_ltf["close"].iloc[-1]))
        engine = strategy_registry.get_engine(spec)
        strat = engine.analyze(spec, df_ltf, df_4h, tick, "15m")
        sig = confluence_scorer.evaluate(spec, strat, tick, 0.5, "Bullish", "Local-FinLexicon")

        cfg_active = apply_preset_defaults(AlphaFilterConfig(preset="ACTIVE"))
        cfg_sniper = apply_preset_defaults(AlphaFilterConfig(preset="SNIPER"))
        assert cfg_sniper.min_alpha_score > cfg_active.min_alpha_score
        assert cfg_sniper.min_rr > cfg_active.min_rr

        opp_active = alpha_scorer.score_opportunity(
            spec, strat, sig, tick, df_ltf, df_1h, df_4h, 0.5, cfg_active
        )
        assert 0 <= opp_active.alpha_score <= 100
        assert len(opp_active.sparkline) == 24

        opp_dir = "SELL" if sig.direction == "BUY" else "BUY"
        opp_sig = sig.model_copy(update={"direction": opp_dir})
        opp_blocked = alpha_scorer.score_opportunity(
            spec, strat, opp_sig, tick, df_ltf, df_1h, df_4h, 0.5, cfg_active
        )
        if not opp_blocked.trend_lock_passed:
            assert opp_blocked.alpha_score <= 58
            assert not opp_blocked.passes_filter


@pytest.mark.asyncio
async def test_simulation_precision_exits_and_news_sync():
    from app.simulation.autonomous_trial import evaluate_elite_criteria
    from app.simulation.engine import MarketContext, SimulationEngine
    from app.simulation.news_sync import classify_news_weight, neutral_decision

    assert classify_news_weight(0.6, False)["label"] == "STRONG_TAILWIND"
    assert classify_news_weight(0.6, False)["allow_tp_extension"] is True
    assert classify_news_weight(0.0, False)["label"] == "NEUTRAL"
    assert classify_news_weight(-0.3, False)["tighten_stop"] is True
    assert classify_news_weight(-0.6, False)["force_exit"] is True
    assert classify_news_weight(0.2, True)["label"] == "UNCERTAIN"

    sim = SimulationEngine()
    spec = get_instrument("XAUUSD")
    now = time.time()
    ctx = MarketContext(atr=4.0, ema20=2600.0, swing_low=2590.0, swing_high=2700.0, rsi=55.0, delta_z=0.0, updated_ts=now)
    sim.contexts["XAUUSD"] = ctx
    neutral = neutral_decision("XAUUSD", "BUY")

    pos = await sim.open_position("TRIAL", spec, "BUY", 2650.0, 2650.0, 2640.0, 2665.0, 2675.0, 2690.0, 85, 88, neutral)
    book = sim.books["TRIAL"]
    assert pos.stop_loss == 2640.0 and pos.tp1 == 2665.0 and pos.initial_qty > 0
    sim.manage_position(book, pos, 2666.0, ctx, neutral, now + 10)
    assert pos.stage == "TP1_SCALED" and pos.breakeven_active and pos.stop_loss >= 2650.0
    assert pos.remaining_qty < pos.initial_qty
    sim.manage_position(book, pos, 2676.0, ctx, neutral, now + 20)
    assert pos.stage == "TP2_TRAILING" and pos.trailing_active and pos.stop_loss > 2650.0
    sim.manage_position(book, pos, 2691.0, ctx, neutral, now + 30)
    assert pos.status == "CLOSED" and pos.exit_reason == "TP3_TARGET" and pos.realized_pnl > 0

    tail = neutral.model_copy(update={"news_weight": 0.6, "impact_label": "STRONG_TAILWIND", "allow_tp_extension": True, "trail_atr_mult": 3.0})
    pos_t = await sim.open_position("TRIAL", spec, "BUY", 2650.0, 2650.0, 2640.0, 2665.0, 2675.0, 2690.0, 85, 88, tail)
    for px, dt in ((2666.0, 10), (2676.0, 20), (2691.0, 30)):
        sim.manage_position(book, pos_t, px, ctx, tail, now + dt)
    assert pos_t.status == "OPEN" and pos_t.stage == "EXTENDED"

    contra = neutral.model_copy(update={"news_weight": -0.7, "impact_label": "CONTRADICTION", "force_exit": True, "tighten_stop": True})
    pos2 = await sim.open_position("MANUAL", spec, "BUY", 2650.0, 2650.0, 2640.0, 2665.0, 2675.0, 2690.0, 80, 82, neutral)
    sim.manage_position(sim.books["MANUAL"], pos2, 2655.0, ctx, contra, now + 5)
    assert pos2.status == "CLOSED" and pos2.exit_reason == "NEWS_CONTRADICTION_EXIT" and pos2.news_driven_exit
    assert pos2.news_protected_pnl > 0

    with pytest.raises(ValueError):
        await sim.open_position("MANUAL", spec, "BUY", 2650.0, 2650.0, 2640.0, 2665.0, 2675.0, 2690.0, 80, 82, contra)

    pos3 = await sim.open_position("MANUAL", spec, "BUY", 2650.0, 2650.0, 2640.0, 2665.0, 2675.0, 2690.0, 80, 82, neutral)
    broken = MarketContext(atr=4.0, ema20=2652.0, swing_low=2648.0, swing_high=2700.0, rsi=50.0, delta_z=0.0, updated_ts=now)
    sim.manage_position(sim.books["MANUAL"], pos3, 2645.0, broken, neutral, now + 30)
    assert pos3.status == "OPEN"
    sim.manage_position(sim.books["MANUAL"], pos3, 2645.0, broken, neutral, now + 200)
    assert pos3.status == "CLOSED" and pos3.exit_reason == "STRUCTURE_BREAK_EXIT"

    df = candles_to_df(_make_test_bars(spec, 900, 240))
    tick = _make_test_tick(spec, float(df["close"].iloc[-1]))
    strat = strategy_registry.get_engine(spec).analyze(spec, df, df, tick, "15m")
    sig = confluence_scorer.evaluate(spec, strat, tick, 0.3, "Bullish", "Local-FinLexicon")
    opp = alpha_scorer.score_opportunity(spec, strat, sig, tick, df, df, df, 0.3, AlphaFilterConfig(preset="ACTIVE"))
    assert any("News" in r for r in evaluate_elite_criteria(opp, contra.model_copy(update={"direction": opp.direction})))
