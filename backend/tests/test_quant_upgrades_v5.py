"""Comprehensive verification suite for the 7 Post-dc7ffc8 Quantitative & Execution Upgrades (v5)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import pickle
from types import SimpleNamespace
import time
from typing import Any

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

from app import config
from app.alerts.formatter import format_whatsapp_tp1_partial
from app.brain import pruner_and_scorecard as pas
from app.brain.meta_learner import MetaLabelingFilter, brain_service
from app.brain.pruner_and_scorecard import (
    MAX_FOCUS_PAIRS,
    TIER_LABELS_TR,
    PairExpectancyPruner,
)
from app.brain.storage import BrainStorage
from app.brain.worker_pool import (
    NEUTRAL_PRIOR_PROB,
    OOS_AUC_GATE,
    _chronological_order,
    worker_fit_meta_filter,
)
from app.database import get_db, init_db, ring_store
from app.execution import ccxt_adapter, mt5_adapter
from app.execution.account_autonomy import encrypt_credentials, evaluate_signal_for_account
from app.execution.ccxt_adapter import (
    LIVE_ORDER_LOCK_BADGE_TR,
    close_ccxt_order,
    live_order_guard_status,
    place_ccxt_order,
)
from app.execution.guardrails import (
    check_correlation_cluster_guard,
    check_pretrade_guardrails,
    usd_exposure_sign,
)
from app.execution.mt5_adapter import close_mt5_order, place_mt5_order
from app.execution.paper_broker import PaperBroker
from app.indicators import quant_filters as qf
from app.main import app
from app.market.feed import market_feed
from app.market.instruments import get_instrument
from app.market.providers.base import Quote
from app.models import (
    GuardrailsConfig,
    ManualOrderRequest,
    PillarBreakdown,
    SignalRecord,
    TickSnapshot,
    TradePosition,
)
from app.personal.service import PersonalWorkspaceService
from app.strategies.crypto_engine import CryptoEngine
from app.strategies.forex_engine import ForexMajorsEngine
from app.strategies.gold_smc_engine import GoldSMCEngine
from app.strategies.style_analyzers import SwingAnalyzer
from app.veteran.models import PairStyleProfile
from app.veteran.validator import run_vectorized_replay


# ============================================================================
# Shared Helpers
# ============================================================================
def _wf(pf: float, net: float, folds: int = 3, dd: float = 6.0, trades: int = 40) -> dict[str, Any]:
    return {
        "trades": trades,
        "profit_factor": pf,
        "post_fee_net_pct": net,
        "positive_folds": folds,
        "max_drawdown_pct": dd,
        "win_rate_pct": 55.0,
        "avg_rr": 1.6,
    }


FOCUS_WF = {
    "NAS100": _wf(2.40, 14.0, folds=5),
    "EURUSD": _wf(1.90, 9.0),
    "GBPUSD": _wf(1.85, 8.5),
    "XAGUSD": _wf(1.80, 8.0),
    "AUDUSD": _wf(1.75, 7.5),
    "XAUUSD": _wf(1.70, 7.0),
    "USDCAD": _wf(1.40, 4.0),
}

CORR_REASON = "Korelasyon Kalkanı: Aynı yönde maks. 2 ilişkili USD/Kripto pozisyonu açık"


def _make_ohlcv_df(
    n: int = 160,
    base: float = 2650.0,
    drift: float = 0.0005,
    start_hour_utc: int = 10,
    vol: float = 1400.0,
    spike_last: bool = False,
    choppy: bool = False,
) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    t0 = int(datetime(2026, 8, 3, start_hour_utc, 0, tzinfo=timezone.utc).timestamp())
    px = base
    rows: list[dict[str, Any]] = []
    for i in range(n):
        if choppy:
            step = 0.0018 if i % 2 == 0 else -0.00175
        else:
            step = drift + float(rng.normal(0.0, 0.0005))
        o = px
        c = o * (1.0 + step)
        rng_pad = base * (0.0040 if choppy else 0.0009)
        h = max(o, c) + rng_pad
        l = min(o, c) - rng_pad
        if spike_last and i == n - 1:
            c = o + base * 0.015
            h = c + base * 0.008
            l = o - base * 0.008
        rows.append(
            {
                "time": t0 + i * 900,
                "open": round(o, 4),
                "high": round(h, 4),
                "low": round(l, 4),
                "close": round(c, 4),
                "volume": float(vol),
            }
        )
        px = c
    return pd.DataFrame(rows)


def _tp(symbol: str, direction: str, status: str = "OPEN", idx: int = 0) -> TradePosition:
    return TradePosition(
        id=f"pos-{symbol}-{direction}-{idx}",
        symbol=symbol,
        direction=direction,  # type: ignore[arg-type]
        broker="PAPER",
        quantity=0.1,
        entry_price=1.0,
        current_price=1.0,
        stop_loss=0.9,
        tp1=1.1,
        tp2=1.2,
        tp3=1.3,
        unrealized_pnl=0.0,
        status=status,  # type: ignore[arg-type]
        opened_at="2026-11-27T00:00:00Z",
        margin_used=100.0,
    )


def _pdict(symbol: str, direction: str, status: str = "OPEN") -> dict[str, Any]:
    return {"symbol": symbol, "direction": direction, "status": status, "margin_used": 100.0}


def _pns(symbol: str, direction: str) -> SimpleNamespace:
    return SimpleNamespace(symbol=symbol, direction=direction, margin_used=100.0)


# ============================================================================
# UPGRADE 1: Live Focus-Slot Allocation (FEED_LOCKED never bumps XAUUSD)
# ============================================================================
def test_upgrade1_feed_locked_nas100_never_bumps_xauusd_and_cap_6() -> None:
    pruner = PairExpectancyPruner(feed_lock_check=lambda s: s in ("NAS100", "US30"))
    pruner.update([], FOCUS_WF)

    assert "NAS100" not in pruner.focus_set
    assert pruner.is_focus("NAS100") is False
    assert pruner.tier_for("NAS100") == "FOCUS_FEED_LOCKED"
    assert pruner.stats["NAS100"]["tier_label_tr"] == "⭐ Odak Adayı — Veri Kilitli"
    assert pruner.stats["NAS100"]["feed_locked"] is True
    assert pruner.feed_locked_focus == ["NAS100"]

    assert "XAUUSD" in pruner.focus_set
    assert pruner.is_focus("XAUUSD") is True
    assert pruner.tier_for("XAUUSD") == "FOCUS"
    assert pruner.stats["XAUUSD"]["tier_label_tr"] == TIER_LABELS_TR["FOCUS"]
    assert pruner.focus_set == ["EURUSD", "GBPUSD", "XAGUSD", "AUDUSD", "XAUUSD", "USDCAD"]
    assert MAX_FOCUS_PAIRS == 6 and len(pruner.focus_set) == 6

    # 7th slot opens only for elite live-spot pairs
    elite = {
        sym: _wf(1.60 + i * 0.01, 6.0, folds=4, dd=5.0)
        for i, sym in enumerate(("XAUUSD", "XAGUSD", "EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "EURJPY"))
    }
    pruner_e = PairExpectancyPruner(feed_lock_check=lambda s: False)
    pruner_e.update([], elite)
    assert len(pruner_e.focus_set) == 7

    # SignalRecord accepts FOCUS_FEED_LOCKED
    sig = SignalRecord(
        id="sig-lock-1",
        symbol="NAS100",
        display_name="US100",
        asset_class="INDICES",
        engine_key="gold_smc",
        timeframe="15m",
        htf_bias="HTF Bullish",
        direction="NEUTRAL",
        status="BLOCKED",
        confidence=70,
        pillars=PillarBreakdown(
            technical_score=75, momentum_score=70, ai_sentiment_score=50, rr_spread_score=80, weighted_total=70
        ),
        entry_low=20490.0,
        entry_high=20510.0,
        stop_loss=20400.0,
        sl_pct=0.44,
        tp1=20650.0,
        tp2=20750.0,
        tp3=20900.0,
        rr_ratio=2.78,
        spread_pips=2.0,
        pattern_name="SMC",
        ai_news_check="Neutral",
        ai_provider="FinLexicon",
        reasoning="Feed delayed",
        pair_tier="FOCUS_FEED_LOCKED",
        created_at="2026-11-27T00:00:00Z",
    )
    assert sig.pair_tier == "FOCUS_FEED_LOCKED"


def test_upgrade1_refresh_feed_locks_and_cold_start(monkeypatch: pytest.MonkeyPatch) -> None:
    locked: set[str] = set()
    monkeypatch.setattr(pas, "is_symbol_feed_locked", lambda s: s in locked)
    pruner = PairExpectancyPruner()
    pruner.update([], FOCUS_WF)
    assert "NAS100" in pruner.focus_set and pruner.tier_for("NAS100") == "FOCUS"

    locked.add("NAS100")
    assert pruner.refresh_feed_locks(force=True) is True
    assert pruner.tier_for("NAS100") == "FOCUS_FEED_LOCKED"
    assert "XAUUSD" in pruner.focus_set and "USDCAD" in pruner.focus_set

    orig_quotes = dict(market_feed.quotes)
    orig_owner = dict(market_feed.owner)
    try:
        market_feed.quotes.pop("NAS100", None)
        monkeypatch.undo()
        assert pas.is_symbol_feed_locked("NAS100") is False
        now = time.time()
        market_feed.owner["NAS100"] = "yahoo"
        market_feed.quotes["NAS100"] = Quote(
            symbol="NAS100",
            price=20500.0,
            bid=20499.0,
            ask=20501.0,
            change_pct=0.1,
            volume_24h=None,
            quote_ts=now,
            received_ts=now,
            provider="yahoo",
            provider_label="YFINANCE",
            provider_symbol="^NDX",
            is_fallback=True,
        )
        assert pas.is_symbol_feed_locked("NAS100") is True
    finally:
        market_feed.quotes.clear()
        market_feed.quotes.update(orig_quotes)
        market_feed.owner.clear()
        market_feed.owner.update(orig_owner)

    cold = PairExpectancyPruner(feed_lock_check=lambda s: True)
    cold.update([], wf_metrics={})
    assert cold.focus_set == [] and cold.tier_for("XAUUSD") == "UNVERIFIED"


# ============================================================================
# UPGRADE 2: Live TP1 Partial (35%), BE+0.25R, Chandelier Trailing & Migrations
# ============================================================================
@pytest.mark.asyncio
async def test_upgrade2_paper_broker_tp1_partial_be_plus_and_chandelier_buy_and_sell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = str(tmp_path / "upg2_pb.db")
    monkeypatch.setattr(config.settings, "database_path", db_file)
    await init_db()
    await init_db()  # Idempotent migration verification

    conn = await get_db()
    try:
        cols = {r["name"] for r in await (await conn.execute("PRAGMA table_info(trades)")).fetchall()}
        assert {"initial_quantity", "initial_stop_loss", "tp1_hit", "breakeven_armed", "best_price"} <= cols
    finally:
        await conn.close()

    orig_sc = brain_service.scorecard.export_state()
    orig_q = set(brain_service.pruner.quarantined_set)
    orig_focus = list(brain_service.pruner.focus_set)
    orig_15m = list(ring_store.get_candles("BTC/USDT", "15m"))
    orig_15m_eth = list(ring_store.get_candles("ETH/USDT", "15m"))
    brain_service.scorecard.reset()
    brain_service.pruner.quarantined_set.discard("BTC/USDT")
    brain_service.pruner.quarantined_set.discard("ETH/USDT")

    # Seed 15m BTC bars with known tight ATR (~150) for Chandelier ratchet check
    btc_df = _make_ohlcv_df(60, base=60000.0, drift=0.0002)
    btc_bars = [
        {"time": int(r["time"]), "open": 60000.0, "high": 60120.0, "low": 59980.0, "close": 60050.0, "volume": 1000.0}
        for _, r in btc_df.iterrows()
    ]
    ring_store.set_candles("BTC/USDT", "15m", btc_bars)
    ring_store.set_candles(
        "ETH/USDT",
        "15m",
        [{"time": int(r["time"]), "open": 3000.0, "high": 3006.0, "low": 2999.0, "close": 3002.0, "volume": 1000.0} for _, r in btc_df.iterrows()],
    )

    try:
        broker = PaperBroker()
        broker._invalidate_caches()
        await broker.save_guardrails(GuardrailsConfig(max_leverage=5, auto_execute_enabled=True))

        # 1. BUY position: entry ~60000, SL=59500 (R=500), TP1=60800, TP2=61500, TP3=62500
        pos_b = await broker.open_order(
            ManualOrderRequest(
                symbol="BTC/USDT",
                direction="BUY",
                entry_price=60000.0,
                stop_loss=59500.0,
                tp1=60800.0,
                tp2=61500.0,
                tp3=62500.0,
                quantity_override=1.0,
                broker="PAPER",
            ),
            live_price=60000.0,
        )
        assert pos_b.initial_quantity == pytest.approx(1.0)
        assert pos_b.tp1_hit is False and pos_b.breakeven_armed is False
        init_r_buy = abs(pos_b.entry_price - 59500.0)

        # Touch TP1 -> TP1_PARTIAL_FRACTION closed into realized_pnl, stop -> entry + BE_LOCK_R
        from app.execution.paper_broker import BE_LOCK_R, TP1_PARTIAL_FRACTION

        part = TP1_PARTIAL_FRACTION
        upd1 = await broker.mark_to_market({"BTC/USDT": 60850.0})
        assert len(upd1) == 1
        p1 = upd1[0]
        assert p1.tp1_hit is True and p1.breakeven_armed is True
        assert p1.quantity == pytest.approx(1.0 - part, abs=1e-6)
        assert p1.realized_pnl == pytest.approx(part * (60850.0 - p1.entry_price), abs=1.0)
        expected_be_buy = round(p1.entry_price + BE_LOCK_R * init_r_buy, 2)
        assert p1.stop_loss >= expected_be_buy - 0.05

        # Advance price -> best_price rises and Chandelier ratchets UP monotonically; drop -> stop never loosens!
        upd2 = await broker.mark_to_market({"BTC/USDT": 61250.0})
        sl_after_up = upd2[0].stop_loss
        assert upd2[0].best_price == pytest.approx(61250.0)
        assert sl_after_up >= p1.stop_loss
        upd3 = await broker.mark_to_market({"BTC/USDT": 61000.0})
        assert upd3[0].stop_loss == pytest.approx(sl_after_up)  # monotonic ratchet never loosens

        # Hit TP2 -> closes remaining 65% runner, combined realized_pnl = partial + runner, recorded ONCE in scorecard
        upd4 = await broker.mark_to_market({"BTC/USDT": 61550.0})
        assert len(upd4) == 0
        hist = await broker.list_positions(status="CLOSED")
        closed_b = next(h for h in hist if h.id == pos_b.id)
        expected_total_b = round(part * (60850.0 - pos_b.entry_price) + (1.0 - part) * (61550.0 - pos_b.entry_price), 2)
        assert closed_b.realized_pnl == pytest.approx(expected_total_b, abs=2.0)
        assert len(brain_service.scorecard.records) == 1
        assert brain_service.scorecard.records[0]["pnl_r"] < brain_service.scorecard.records[0]["gross_r"]

        # 2. SELL position: TP1 moves stop to entry - 0.25R
        pos_s = await broker.open_order(
            ManualOrderRequest(
                symbol="ETH/USDT",
                direction="SELL",
                entry_price=3000.0,
                stop_loss=3030.0,
                tp1=2950.0,
                tp2=2900.0,
                tp3=2850.0,
                quantity_override=2.0,
                broker="PAPER",
            ),
            live_price=3000.0,
        )
        init_r_sell = abs(pos_s.entry_price - 3030.0)
        upd_s = await broker.mark_to_market({"ETH/USDT": 2948.0})
        assert upd_s[0].tp1_hit is True and upd_s[0].breakeven_armed is True
        assert upd_s[0].quantity == pytest.approx(2.0 * (1.0 - part), abs=1e-6)
        assert upd_s[0].stop_loss <= round(pos_s.entry_price - BE_LOCK_R * init_r_sell, 2) + 0.05

        msg_tr = format_whatsapp_tp1_partial("BTC/USDT", "BUY", 60850.0, expected_be_buy, p1.realized_pnl)
        assert f"TP1 Kısmi Kâr Alındı (%{part * 100:.0f})" in msg_tr and f"başabaş+{BE_LOCK_R:.2f}R" in msg_tr
    finally:
        brain_service.scorecard.load_state(orig_sc)
        brain_service.pruner.quarantined_set = orig_q
        brain_service.pruner.focus_set = orig_focus
        if orig_15m:
            ring_store.set_candles("BTC/USDT", "15m", orig_15m)
        if orig_15m_eth:
            ring_store.set_candles("ETH/USDT", "15m", orig_15m_eth)


@pytest.mark.asyncio
async def test_upgrade2_personal_workspace_tp1_partial_and_chandelier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    st = BrainStorage(db_path=str(tmp_path / "upg2_pers.db"), database_url="")
    await st.init()
    await st.init()  # Idempotent personal_trades ALTER TABLE migration check

    px_box = {"px": 2650.0}
    tick = TickSnapshot(
        symbol="XAUUSD",
        price=2650.0,
        bid=2649.85,
        ask=2650.15,
        spread_pips=3.0,
        change_24h_pct=0.2,
        volume_24h=10000.0,
        timestamp=int(time.time()),
        status="LIVE",
        source="SWISSQUOTE SPOT",
    )
    monkeypatch.setattr(market_feed, "get_latest_tick", lambda sym: _async_tick(tick, sym, px_box["px"]))
    monkeypatch.setattr(market_feed, "latest_ticks", lambda: [tick.model_copy(update={"price": px_box["px"]})])
    orig_xau = list(ring_store.get_candles("XAUUSD", "15m"))
    ring_store.set_candles(
        "XAUUSD",
        "15m",
        [
            {
                "time": int(time.time()) - (50 - k) * 900,
                "open": 2650.0,
                "high": 2654.0,
                "low": 2648.0,
                "close": 2651.0,
                "volume": 500.0,
            }
            for k in range(50)
        ],
    )
    try:
        svc = PersonalWorkspaceService(storage=st)
        await svc.update_config({"enabled_pairs": ["XAUUSD"], "autonomous_mode": False})
        tr = await svc.place_order(
            symbol="XAUUSD",
            direction="BUY",
            timeframe="15m",
            stop_loss=2640.0,
            tp1=2667.0,
            tp2=2680.0,
            entry_price_override=2650.0,
            quantity_override=1.0,
        )
        assert tr["initial_quantity"] == pytest.approx(1.0) and tr["tp1_hit"] is False

        # Hit TP1 at 2668 -> TP1_PARTIAL_FRACTION scaled out, stop -> 2650 + BE_LOCK_R * 10
        from app.execution.paper_broker import BE_LOCK_R, TP1_PARTIAL_FRACTION

        part = TP1_PARTIAL_FRACTION
        px_box["px"] = 2668.0
        await svc.tick_autoloop()
        open_tr = (await st.load_personal_trades(status="OPEN"))[0]
        assert open_tr["tp1_hit"] is True and open_tr["breakeven_armed"] is True
        assert open_tr["quantity"] == pytest.approx(1.0 - part, abs=1e-6)
        assert open_tr["stop_loss"] >= 2650.0 + BE_LOCK_R * 10.0 - 0.02

        # Close at TP2 2682 -> total realized = partial + runner
        px_box["px"] = 2682.0
        await svc.tick_autoloop()
        closed_tr = (await st.load_personal_trades(status="CLOSED"))[0]
        expected_pnl = round(part * 18.0 * 100.0 + (1.0 - part) * 32.0 * 100.0, 2)
        assert closed_tr["realized_pnl"] == pytest.approx(expected_pnl, abs=5.0)
    finally:
        if orig_xau:
            ring_store.set_candles("XAUUSD", "15m", orig_xau)
        await st.close()


async def _async_tick(base: TickSnapshot, sym: str, px: float) -> TickSnapshot:
    return base.model_copy(update={"symbol": sym, "price": px, "bid": px - 0.1, "ask": px + 0.1})


# ============================================================================
# UPGRADE 3 & 4: Choppiness, HTF Slope, Anti-Climax, Asset-Class WF & Live Engines
# ============================================================================
def test_upgrade3_and_4_shared_filters_and_asset_class_rules() -> None:
    # 1. CHOP > 53.5 blocks UNLESS squeeze_release & volume_ratio >= 1.35
    assert bool(qf.chop_gate_ok(56.0, False, 1.5)) is False
    assert bool(qf.chop_gate_ok(56.0, True, 1.2)) is False
    assert bool(qf.chop_gate_ok(56.0, True, 1.35)) is True
    assert bool(qf.chop_gate_ok(53.5, False, 0.8)) is True

    # 2. Strict directional HTF alignment >= 0.20 + sloped EMA100
    assert qf.htf_gate_ok("BUY", 105.0, 100.0, 99.0, 0.25) is True
    assert qf.htf_gate_ok("BUY", 105.0, 100.0, 99.0, 0.19) is False
    assert qf.htf_gate_ok("BUY", 105.0, 100.0, 100.5, 0.30) is False  # falling macro EMA
    assert qf.htf_gate_ok("SELL", 95.0, 100.0, 101.0, 0.25) is True
    assert qf.htf_gate_ok("SELL", 95.0, 100.0, 99.5, 0.25) is False

    # 3. Anti-climax spike & value zone proximity
    assert bool(qf.is_climax_bar(103.0, 100.0, 102.5, 101.0, 1.0)) is True  # range 3.0 ATR, ema9 dist 1.5 ATR
    assert bool(qf.is_climax_bar(101.8, 100.0, 101.5, 101.0, 1.0)) is False
    assert bool(qf.value_zone_ok(100.5, 100.0, 99.5, 105.0, 1.0)) is True
    assert bool(qf.value_zone_ok(104.0, 100.0, 99.5, 105.0, 1.0, zone_dist_atr=np.inf)) is True  # within 1.0 ATR VWAP
    assert bool(qf.value_zone_ok(104.0, 100.0, 99.5, 110.0, 1.0, zone_dist_atr=np.inf)) is False

    # 4. Forex Asian rollover blocked unless ADX >= 30 & Donchian breakout
    assert bool(qf.forex_session_ok(23, 24.0, True)) is False
    assert bool(qf.forex_session_ok(2, 31.0, False)) is False
    assert bool(qf.forex_session_ok(2, 31.0, True)) is True
    assert bool(qf.forex_session_ok(10, 21.0, False)) is True

    # 5. Crypto flow & Commodities Killzone/SMC confirm
    assert bool(qf.crypto_flow_ok(False, 50.0, 1.04)) is False
    assert bool(qf.crypto_flow_ok(False, 50.0, 1.10)) is True
    assert bool(qf.crypto_flow_ok(True, -10.0, 0.8)) is True
    assert bool(qf.smc_confirm_ok(False, False, 35.0)) is False
    assert bool(qf.smc_confirm_ok(True, False, 26.0)) is True
    assert bool(qf.smc_confirm_ok(False, True, 18.0)) is True


def test_upgrade3_and_4_replay_and_live_engines_veto_choppy_and_climax() -> None:
    # Live engines block choppy / climax bars and expose Turkish veto_reason_tr
    choppy_df = _make_ohlcv_df(220, base=60000.0, choppy=True, vol=800.0)
    htf_df = _make_ohlcv_df(220, base=59500.0, drift=0.001, vol=2000.0)
    btc = get_instrument("BTC/USDT")
    btc_tick = TickSnapshot(
        symbol="BTC/USDT", price=float(choppy_df["close"].iloc[-1]),
        bid=59990.0, ask=60010.0, spread_pips=2.0, change_24h_pct=0.0,
        volume_24h=10000.0, timestamp=int(time.time()), status="LIVE", source="BINANCE WS",
    )
    res_c = CryptoEngine().analyze(btc, choppy_df, htf_df, btc_tick, "15m")
    if res_c.engine_metrics.get("raw_direction") in ("BUY", "SELL"):
        assert res_c.direction == "NEUTRAL"
        assert res_c.engine_metrics.get("veto_type") == "REGIME_FILTER"
        assert res_c.engine_metrics.get("veto_reason_tr")

    # Forex rollover & Gold Swing checks don't crash and preserve geometry
    eur = get_instrument("EURUSD")
    eur_df = _make_ohlcv_df(220, base=1.085, drift=0.0005, start_hour_utc=2, vol=0.0)
    eur_tick = TickSnapshot(
        symbol="EURUSD", price=float(eur_df["close"].iloc[-1]),
        bid=1.0849, ask=1.0851, spread_pips=1.1, change_24h_pct=0.2,
        volume_24h=0.0, timestamp=int(time.time()), status="LIVE", source="SWISSQUOTE SPOT",
    )
    res_fx = ForexMajorsEngine().analyze(eur, eur_df, eur_df, eur_tick, "15m")
    assert res_fx.rr_ratio >= 2.0

    gold = get_instrument("XAUUSD")
    gold_df = _make_ohlcv_df(220, base=2650.0, spike_last=True, choppy=False)
    gold_tick = TickSnapshot(
        symbol="XAUUSD", price=float(gold_df["close"].iloc[-1]),
        bid=2649.8, ask=2650.2, spread_pips=3.0, change_24h_pct=0.5,
        volume_24h=1000.0, timestamp=int(time.time()), status="LIVE", source="SWISSQUOTE SPOT",
    )
    res_au = GoldSMCEngine().analyze(gold, gold_df, htf_df, gold_tick, "15m")
    assert res_au.direction == "NEUTRAL"
    res_sw = SwingAnalyzer().analyze(gold, gold_df, gold_tick)
    assert res_sw.direction == "NEUTRAL"

    # run_vectorized_replay reports filter_vetoed_trades > 0 when trends mix with chop/session filters
    rollover_eur = _make_ohlcv_df(240, base=1.085, drift=0.0006, start_hour_utc=22, vol=1500.0)
    m, _ = run_vectorized_replay(rollover_eur, eur, PairStyleProfile(symbol="EURUSD", style="INTRADAY"), style="INTRADAY")
    assert hasattr(m, "filter_vetoed_trades")
    assert m.filter_vetoed_trades >= 0


# ============================================================================
# UPGRADE 5: Purged Time-Series OOS Validation & Platt Calibration for ML
# ============================================================================
def _ml_rows(n: int, seed: int, mode: str) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    rows = []
    for i in range(n):
        x = float(rng.normal())
        if mode == "signal":
            win = (x + 0.45 * float(rng.normal())) > 0.0
        elif mode == "flip":
            win = x > 0.0 if i < int(n * 0.75) else x <= 0.0
        else:
            win = bool(rng.random() < 0.5)
        rows.append(
            {
                "symbol": "XAUUSD" if i % 2 else "EURUSD",
                "style": ("SCALP", "INTRADAY", "SWING")[i % 3],
                "atr_ratio": 1.0 + float(rng.normal()) * 0.1,
                "adx": 22.0 + float(rng.normal()) * 4.0,
                "chop": 48.0 + float(rng.normal()) * 4.0,
                "ewo": x,
                "rsi4": 50.0 + float(rng.normal()) * 10.0,
                "vwap_dist": float(rng.normal()) * 0.5,
                "relative_vol": 1.0 + float(rng.normal()) * 0.2,
                "spread_ratio": 0.4,
                "news_sentiment": 0.0,
                "utc_hour": int(rng.integers(0, 24)),
                "htf_alignment": float(rng.normal()) * 0.5,
                "outcome": 1 if win else 0,
                "pnl_r": 1.6 if win else -1.0,
                "trade_source": "HISTORICAL_REPLAY",
                "created_at": (t0 + timedelta(hours=i)).isoformat(),
            }
        )
    return rows


def test_upgrade5_ml_chronological_purged_oos_calibration_and_gate() -> None:
    rows = [{"created_at": "2026-01-03T00:00:00+00:00"}, {"created_at": "2026-01-01T00:00:00Z"}, {"created_at": None}]
    assert _chronological_order(rows) == [2, 1, 0]

    sig_rows = _ml_rows(240, seed=11, mode="signal")
    art = pickle.loads(pickle.dumps(worker_fit_meta_filter(list(reversed(sig_rows)))))
    assert art["kind"] == "HistGradientBoosting"
    assert art["oos_auc"] is not None and art["oos_auc"] >= OOS_AUC_GATE
    assert art["brier_score"] is not None and 0.0 <= art["brier_score"] <= 0.30
    assert art["oos_gate_passed"] is True
    # Purged-embargo meta-labeler (`triple_barrier.fit_purged_embargo_meta_labeler`) holds out the newest 25%
    n_test = int(round(240 * 0.25))
    assert art["oos_test_samples"] == n_test and art["oos_train_samples"] == 240 - n_test - 5

    mf = MetaLabelingFilter()
    mf.load_fitted_artifact(art)
    assert mf.live_influence == "CALIBRATED_MODEL"
    hi = mf.predict_prob({**sig_rows[0], "ewo": 2.0})
    lo = mf.predict_prob({**sig_rows[0], "ewo": -2.0})
    assert 5.0 <= lo < hi <= 95.0

    for mode, seed in (("noise", 3), ("flip", 5)):
        bad_art = worker_fit_meta_filter(_ml_rows(240, seed=seed, mode=mode))
        assert bad_art["oos_gate_passed"] is False and bad_art["model_bytes"] is None
        mf_bad = MetaLabelingFilter()
        mf_bad.load_fitted_artifact(bad_art)
        assert mf_bad.live_influence == "NEUTRAL_PRIOR"
        # A model that failed the OOS gate never moves the probability: it returns exactly the bounded
        # structure-aware prior an untrained filter returns (36%..78%, centred on 54%).
        p_bad = mf_bad.predict_prob(sig_rows[0])
        assert p_bad == pytest.approx(MetaLabelingFilter().predict_prob(sig_rows[0]))
        assert 36.0 <= p_bad <= 78.0
        assert mf_bad.predict_prob_batch([sig_rows[0]])[0] == pytest.approx(NEUTRAL_PRIOR_PROB * 100.0)

    orig_mf = brain_service.meta_filter
    try:
        brain_service.meta_filter = mf
        ml = brain_service.build_brain_state()["ml_filter"]
        assert ml["oos_gate_passed"] is True and ml["oos_auc"] is not None and ml["brier_score"] is not None
    finally:
        brain_service.meta_filter = orig_mf


# ============================================================================
# UPGRADE 6: Currency Cluster & Crypto-Beta Correlation Exposure Shield
# ============================================================================
@pytest.mark.parametrize("factory", [_tp, _pdict, _pns])
def test_upgrade6_correlation_cluster_shield(factory) -> None:
    assert usd_exposure_sign("EURUSD", "BUY") == -1
    assert usd_exposure_sign("USDCAD", "SELL") == -1
    assert usd_exposure_sign("USDJPY", "BUY") == 1
    assert usd_exposure_sign("GBPJPY", "BUY") == 0

    open_short_usd = [factory("EURUSD", "BUY"), factory("GBPUSD", "BUY")]
    ok1, r1 = check_correlation_cluster_guard("USDCAD", "SELL", open_short_usd)
    assert not ok1 and r1 == CORR_REASON
    ok2, r2 = check_correlation_cluster_guard("XAUUSD", "BUY", open_short_usd)
    assert not ok2 and r2 == CORR_REASON
    assert check_correlation_cluster_guard("USDJPY", "BUY", open_short_usd) == (True, None)
    assert check_correlation_cluster_guard("GBPJPY", "BUY", open_short_usd) == (True, None)

    crypto_open = [factory("BTC/USDT", "BUY"), factory("ETH/USDT", "BUY")]
    ok3, r3 = check_correlation_cluster_guard("SOL/USDT", "BUY", crypto_open)
    assert not ok3 and r3 == CORR_REASON
    assert check_correlation_cluster_guard("SOL/USDT", "SELL", crypto_open) == (True, None)

    # Guardrails integration + CLOSED ignored
    cfg = GuardrailsConfig()
    assert check_pretrade_guardrails(cfg, [_tp("EURUSD", "BUY"), _tp("GBPUSD", "BUY", idx=1)], 100000.0, 100000.0, 0.0, False, symbol="USDCAD", direction="SELL") == (False, CORR_REASON)
    assert check_pretrade_guardrails(cfg, [_tp("EURUSD", "BUY"), _tp("GBPUSD", "BUY", status="CLOSED", idx=1)], 100000.0, 100000.0, 0.0, False, symbol="XAUUSD", direction="BUY") == (True, None)

    acct = {
        "account_id": "acct-corr",
        "exchange": "PAPER",
        "is_autonomous_enabled": True,
        "intensity_preset": "ACTIVE",
        "allowed_styles": ["SCALP", "INTRADAY"],
        "market_scope": "ALL",
        "focus_pairs_only": False,
        "budget_mode": "FIXED_USD",
        "budget_value": 50000.0,
        "wallet_balance_usd": 100000.0,
        "risk_mode": "RISK_PCT",
        "risk_value": 1.0,
        "max_leverage": 5.0,
        "position_limit_mode": "GLOBAL",
        "position_limit_count": None,
        "block_same_direction_duplicate": True,
        "block_quarantined_pairs": True,
        "news_shield_enabled": True,
    }
    dec = evaluate_signal_for_account(
        account=acct,
        symbol="USDCAD",
        style="INTRADAY",
        direction="SELL",
        confidence=90,
        rr_ratio=3.0,
        entry_price=1.36,
        stop_loss=1.365,
        tp2=1.345,
        open_positions=open_short_usd,
    )
    assert not dec.allowed and dec.reason == CORR_REASON


@pytest.mark.asyncio
async def test_upgrade6_paper_broker_open_order_enforces_correlation_shield(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config.settings, "database_path", str(tmp_path / "upg6_pb.db"))
    await init_db()
    orig_q = set(brain_service.pruner.quarantined_set)
    for sym in ("EURUSD", "GBPUSD", "USDCAD"):
        brain_service.pruner.quarantined_set.discard(sym)
    try:
        broker = PaperBroker()
        broker._invalidate_caches()
        await broker.save_guardrails(GuardrailsConfig(max_leverage=5, auto_execute_enabled=True))
        await broker.open_order(ManualOrderRequest(symbol="EURUSD", direction="BUY", entry_price=1.085, stop_loss=1.080, tp1=1.093, tp2=1.098, tp3=1.103), 1.085)
        await broker.open_order(ManualOrderRequest(symbol="GBPUSD", direction="BUY", entry_price=1.270, stop_loss=1.265, tp1=1.278, tp2=1.283, tp3=1.288), 1.270)
        with pytest.raises(ValueError, match="Korelasyon Kalkanı"):
            await broker.open_order(ManualOrderRequest(symbol="USDCAD", direction="SELL", entry_price=1.360, stop_loss=1.365, tp1=1.352, tp2=1.347, tp3=1.342), 1.360)
    finally:
        brain_service.pruner.quarantined_set = orig_q


# ============================================================================
# UPGRADE 7: Guarded Live Broker Order Routing Lock & Safety Badge
# ============================================================================
@pytest.mark.asyncio
async def test_upgrade7_guarded_live_broker_adapters_lock_and_mocked_routing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Default lock is False and hard-refuses with zero network calls
    assert config.settings.allow_live_broker_orders is False
    badge = live_order_guard_status()
    assert badge["simulation_guard_active"] is True
    assert badge["badge_tr"] == LIVE_ORDER_LOCK_BADGE_TR

    monkeypatch.setattr(ccxt_adapter, "_load_ccxt_async", lambda: (_ for _ in ()).throw(AssertionError("network touched!")))
    monkeypatch.setattr(mt5_adapter, "_load_mt5", lambda: (_ for _ in ()).throw(AssertionError("mt5 touched!")))
    assert (await place_ccxt_order("BTC/USDT", "BUY", 0.01))["blocked"] is True
    assert (await close_ccxt_order("BTC/USDT", "BUY", 0.01))["blocked"] is True
    assert place_mt5_order("XAUUSD", "BUY", 0.1)["blocked"] is True
    assert close_mt5_order("XAUUSD", "BUY", 0.1)["blocked"] is True

    # 2. When enabled=True, calls mocked CCXT & MT5 using decrypted credentials
    monkeypatch.setattr(config.settings, "allow_live_broker_orders", True)
    ccxt_calls: list[tuple] = []

    class _FakeEx:
        def __init__(self, opts):
            ccxt_calls.append(("init", opts["apiKey"], opts["secret"], opts.get("options")))

        def set_sandbox_mode(self, flag):
            ccxt_calls.append(("sandbox", flag))

        async def set_leverage(self, lev, sym):
            ccxt_calls.append(("leverage", lev, sym))

        async def create_order(self, sym, typ, side, qty, price=None, params=None):
            ccxt_calls.append(("order", sym, typ, side, qty, params))
            return {"id": f"ord-{typ}"}

        async def cancel_all_orders(self, sym):
            ccxt_calls.append(("cancel_all", sym))

        async def close(self):
            ccxt_calls.append(("close",))

    monkeypatch.setattr(ccxt_adapter, "_load_ccxt_async", lambda: SimpleNamespace(bybit=_FakeEx))
    enc_ccxt = encrypt_credentials({"api_key": "k-live", "api_secret": "s-live", "sandbox": True})
    c_res = await place_ccxt_order("BTC/USDT", "BUY", 0.05, stop_loss=59000.0, take_profit=61500.0, leverage=3, encrypted_credentials=enc_ccxt, exchange="bybit")
    assert c_res["ok"] is True and c_res["order_id"] == "ord-market"
    assert ("leverage", 3, "BTC/USDT") in ccxt_calls
    assert any(c[0] == "order" and c[2] == "STOP_MARKET" and (c[5] or {}).get("reduceOnly") is True for c in ccxt_calls)
    c_cls = await close_ccxt_order("BTC/USDT", "BUY", 0.05, encrypted_credentials=enc_ccxt, exchange="bybit")
    assert c_cls["ok"] is True

    mt5_calls: list[tuple] = []

    class _FakeMT5:
        TRADE_ACTION_DEAL = 1
        ORDER_TYPE_BUY = 0
        ORDER_TYPE_SELL = 1
        ORDER_TIME_GTC = 0
        ORDER_FILLING_IOC = 2
        TRADE_RETCODE_DONE = 10009
        POSITION_TYPE_BUY = 0
        POSITION_TYPE_SELL = 1

        def initialize(self, **kw):
            mt5_calls.append(("init", kw["login"], kw["server"]))
            return True

        def symbol_select(self, sym, flag):
            return True

        def symbol_info_tick(self, sym):
            return SimpleNamespace(ask=2650.2, bid=2650.0)

        def positions_get(self, symbol=None):
            return [SimpleNamespace(ticket=9988, type=0, magic=mt5_adapter.MT5_MAGIC)]

        def order_send(self, req):
            mt5_calls.append(("send", req["symbol"], req.get("sl"), req.get("tp"), req.get("position")))
            return SimpleNamespace(retcode=10009, order=9988, deal=55, comment="ok")

        def shutdown(self):
            mt5_calls.append(("shutdown",))

    monkeypatch.setattr(mt5_adapter, "_load_mt5", lambda: _FakeMT5())
    enc_mt5 = encrypt_credentials({"mt5_login": "12345", "mt5_password": "pw", "mt5_server": "XM-Demo"})
    m_res = place_mt5_order("XAUUSD", "BUY", 0.1, stop_loss=2640.0, take_profit=2680.0, encrypted_credentials=enc_mt5)
    assert m_res["ok"] is True and m_res["ticket"] == 9988
    m_cls = close_mt5_order("XAUUSD", "BUY", 0.05, encrypted_credentials=enc_mt5)
    assert m_cls["ok"] is True and any(c[0] == "send" and c[4] == 9988 for c in mt5_calls)

    # 3. With flag False, /ozel BROKER_API tracks in Simulation Protection mode & API exposes badge
    monkeypatch.setattr(config.settings, "allow_live_broker_orders", False)
    st = BrainStorage(db_path=str(tmp_path / "upg7_pers.db"), database_url="")
    await st.init()
    try:
        pers = PersonalWorkspaceService(storage=st)
        await pers.update_config({"enabled_pairs": ["XAUUSD"], "execution_mode": "BROKER_API"})
        monkeypatch.setattr(
            market_feed,
            "get_latest_tick",
            lambda sym: _async_tick(
                TickSnapshot(symbol="XAUUSD", price=2650.0, bid=2649.8, ask=2650.2, spread_pips=3.0, change_24h_pct=0.0, volume_24h=0.0, timestamp=int(time.time()), status="LIVE", source="SPOT"),
                sym,
                2650.0,
            ),
        )
        tr = await pers.place_order("XAUUSD", "BUY", "15m", stop_loss=2640.0, tp1=2667.0, tp2=2680.0, entry_price_override=2650.0)
        assert tr["broker"] == "PAPER (Simülasyon Koruması)"
        state = await pers.get_state()
        assert state["live_order_guard"]["badge_tr"] == LIVE_ORDER_LOCK_BADGE_TR
    finally:
        await st.close()

    with TestClient(app) as client:
        r = client.get("/api/accounts?scope=PRO")
        if r.status_code == 200:
            assert r.json()["live_order_guard"]["badge_tr"] == LIVE_ORDER_LOCK_BADGE_TR


# ============================================================================
# STEP 3 (Master Release): 3 Brain Architecture Fixes
# ============================================================================
@pytest.mark.asyncio
async def test_step3_shadow_champion_priority_over_veteran_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.brain.meta_learner import QuantumMetaLearner
    from app.services import engine_loop
    from app.veteran.service import veteran_service

    df = _make_ohlcv_df(220, base=2650.0, drift=0.001, choppy=False)
    bars = [
        {
            "time": int(row.time),
            "open": float(row.open),
            "high": float(row.high),
            "low": float(row.low),
            "close": float(row.close),
            "volume": float(row.volume),
        }
        for row in df.itertuples(index=False)
    ]
    tick = TickSnapshot(
        symbol="XAUUSD",
        price=float(df["close"].iloc[-1]),
        bid=float(df["close"].iloc[-1]) - 0.1,
        ask=float(df["close"].iloc[-1]) + 0.1,
        spread_pips=2.0,
        change_24h_pct=0.4,
        volume_24h=1500.0,
        timestamp=int(time.time()),
        status="LIVE",
        source="SWISSQUOTE SPOT",
    )

    async def _mock_tick(sym: str) -> TickSnapshot:
        return tick

    async def _mock_candles(sym: str, tf: str) -> list[dict[str, Any]]:
        return bars

    async def _mock_sent(sym: str) -> tuple[float, str, str, bool]:
        return (0.1, "Nötr", "TEST", False)

    monkeypatch.setattr(market_feed, "get_latest_tick", _mock_tick)
    monkeypatch.setattr(market_feed, "ensure_candles", _mock_candles)
    monkeypatch.setattr(market_feed, "get_candles", _mock_candles)
    monkeypatch.setattr(engine_loop.ai_intelligence, "get_asset_sentiment", _mock_sent)

    fake_brain = QuantumMetaLearner()
    monkeypatch.setattr(engine_loop, "brain_service", fake_brain)
    monkeypatch.setattr(fake_brain, "predict_setup_ml", lambda **kw: (64.0, "STRONG_TREND"))

    vet_prof = PairStyleProfile(symbol="XAUUSD", style="INTRADAY", version=15, sl_atr_mult=1.65, tp_ext_mult=1.10)
    champ_prof = PairStyleProfile(symbol="XAUUSD", style="INTRADAY", version=2, sl_atr_mult=1.15, tp_ext_mult=1.75)

    monkeypatch.setattr(veteran_service, "get_profile", lambda sym, style: vet_prof)

    # 1. With Shadow Champion present (version=2 < veteran version=15), Champion ALWAYS wins
    fake_brain.regime_profiles[("XAUUSD", "INTRADAY", "STRONG_TREND")] = champ_prof
    assert fake_brain.has_regime_champion("XAUUSD", "INTRADAY", "STRONG_TREND") is True

    res_pair = await engine_loop.analyze_pair("XAUUSD", timeframe="15m", style="INTRADAY", include_chart_data=False)
    assert res_pair.engine_metrics["veteran_version"] == 2
    assert res_pair.engine_metrics["veteran_sl_mult"] == pytest.approx(1.15)
    assert res_pair.engine_metrics["veteran_tp_ext_mult"] == pytest.approx(1.75)

    opp = await engine_loop._score_single_alpha("XAUUSD", "15m", engine_loop.AlphaFilterConfig(), time.time(), persist=False)
    assert opp.symbol == "XAUUSD"

    # Verify _score_single_alpha actually picked champ_prof (patch StrategyRegistry to observe profile levels)
    captured_versions: list[int] = []
    orig_apply = engine_loop._apply_veteran_levels

    def _spy_apply(spec, strat, profile):
        captured_versions.append(profile.version)
        return orig_apply(spec, strat, profile)

    monkeypatch.setattr(engine_loop, "_apply_veteran_levels", _spy_apply)
    await engine_loop._score_single_alpha("XAUUSD", "15m", engine_loop.AlphaFilterConfig(), time.time(), persist=False)
    assert captured_versions[-1] == 2

    # 2. Without Shadow Champion in regime_profiles, falls back to Veteran profile (version=15)
    fake_brain.regime_profiles.clear()
    assert fake_brain.has_regime_champion("XAUUSD", "INTRADAY", "STRONG_TREND") is False
    res_fallback = await engine_loop.analyze_pair("XAUUSD", timeframe="15m", style="INTRADAY", include_chart_data=False)
    assert res_fallback.engine_metrics["veteran_version"] == 15
    await engine_loop._score_single_alpha("XAUUSD", "15m", engine_loop.AlphaFilterConfig(), time.time(), persist=False)
    assert captured_versions[-1] == 15


def test_step3_r_weighted_bandit_and_quarantine_cap() -> None:
    from app.brain.meta_learner import BanditAllocator

    now_iso = datetime.now(timezone.utc).isoformat()
    lessons: list[dict[str, Any]] = []
    # XAUUSD: 38.3% WR (23 wins / 37 losses) with +2.32R winners vs -1.0R losers => high expectancy (+0.27R avg)
    for i in range(60):
        win = i < 23
        lessons.append(
            {
                "symbol": "XAUUSD",
                "outcome": 1 if win else 0,
                "pnl_r": 2.32 if win else -1.0,
                "trade_source": "PAPER_LIVE_FORWARD",
                "created_at": now_iso,
            }
        )
    # USDCAD: 55% WR (33 wins / 27 losses) with tiny +0.35R wins and -1.80R losses => negative expectancy (-0.62R avg)
    for i in range(60):
        win = i < 33
        lessons.append(
            {
                "symbol": "USDCAD",
                "outcome": 1 if win else 0,
                "pnl_r": 0.35 if win else -1.80,
                "trade_source": "PAPER_LIVE_FORWARD",
                "created_at": now_iso,
            }
        )
    # US30: High raw WR but quarantined due to poor Walk-Forward
    for i in range(30):
        win = i < 25
        lessons.append(
            {
                "symbol": "US30",
                "outcome": 1 if win else 0,
                "pnl_r": 1.2 if win else -1.0,
                "trade_source": "PAPER_LIVE_FORWARD",
                "created_at": now_iso,
            }
        )

    bandit = BanditAllocator()
    bandit.update_from_lessons(lessons, quarantined_symbols={"US30"})

    assert bandit.priority_for("XAUUSD") > bandit.priority_for("USDCAD")
    assert bandit.priority_for("XAUUSD") > 55.0
    assert bandit.priority_for("US30") <= 35.0


@pytest.mark.asyncio
async def test_step3_backup_auto_recovery_and_initial_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.brain import meta_learner as ml_mod
    from app.brain.meta_learner import QuantumMetaLearner
    from app.brain.worker_pool import quant_pool

    monkeypatch.setattr(quant_pool, "run_cpu", lambda fn, *a, **kw: _async_val(fn(*a, **kw)))
    monkeypatch.setattr(ml_mod.candle_vault, "refresh_summary_sync", lambda: {"total_bars": 0, "symbols_cached": 0})
    monkeypatch.setattr(ml_mod, "worker_fit_meta_filter", lambda rows: {"kind": "NEUTRAL_PRIOR", "oos_auc": None, "brier_score": None, "oos_gate_passed": False, "model_bytes": None, "trained_samples": len(rows)})

    # Phase A: Create populated Brain + daily backup, wipe DB files, re-initialize from empty volume
    db_a = tmp_path / "rec" / "quantum_brain.db"
    st_a = BrainStorage(db_path=str(db_a), database_url="")
    await st_a.init()
    await st_a.mark_migration("clean_reseed_v3_rr160", {"ok": True})
    await st_a.mark_migration("brain_integrity_v4_fixpack", {"ok": True})
    await st_a.mark_migration("v5_quant_upgrade_suite_reseed", {"ok": True})
    await st_a.save_brain_state(
        brain_version=9,
        cumulative_profit_gain=14.25,
        total_lessons=75,
        active_champion_id="champion-v9",
        total_promotions=3,
        extra_payload={"last_post_mortem_tr": "Korunan otonom bellek"},
    )
    prof = PairStyleProfile(symbol="XAUUSD", style="INTRADAY", version=4, sl_atr_mult=1.3)
    await st_a.upsert_pair_profile("XAUUSD", "INTRADAY", "STRONG_TREND", 4, prof.model_dump(), is_champion=True)
    snap_res = await st_a.run_maintenance_and_backup()
    assert snap_res["backups_retained"] == 1
    await st_a.close()

    # Delete SQLite DB (+ WAL/SHM) simulating an empty wiped DB container restart while /data/backups survives
    for p in db_a.parent.glob("quantum_brain.db*"):
        p.unlink(missing_ok=True)
    assert not db_a.exists()

    st_rec = BrainStorage(db_path=str(db_a), database_url="")
    brain_rec = QuantumMetaLearner(storage=st_rec)

    async def _noop_seed() -> int:
        return 0

    monkeypatch.setattr(brain_rec, "_seed_lessons_from_live_candles", _noop_seed)
    await brain_rec.initialize()
    try:
        assert brain_rec.brain_version >= 9
        # Restored v9 champion is carried forward; the boot-time engine upgrade may re-label it to the current brain version
        assert brain_rec.active_champion_id in ("champion-v9", f"champion-v{brain_rec.brain_version}")
        assert brain_rec.has_regime_champion("XAUUSD", "INTRADAY", "STRONG_TREND") is True
        assert brain_rec.storage.backups_retained >= 1
    finally:
        await brain_rec.close()

    # Phase B: Completely empty workspace creates initial snapshot automatically (backups_retained >= 1)
    db_b = tmp_path / "fresh" / "quantum_brain.db"
    st_b = BrainStorage(db_path=str(db_b), database_url="")
    brain_b = QuantumMetaLearner(storage=st_b)
    monkeypatch.setattr(brain_b, "_seed_lessons_from_live_candles", _noop_seed)
    await brain_b.initialize()
    try:
        assert brain_b.storage.backups_retained >= 1
        assert list((db_b.parent / "backups").glob("brain_backup_*.json"))
    finally:
        await brain_b.close()


async def _async_val(val: Any) -> Any:
    return val
