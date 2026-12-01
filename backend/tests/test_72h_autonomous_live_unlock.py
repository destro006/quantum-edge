"""End-to-End Verification for 72H Autonomous Trial Live Unlock, Dual-Regime Execution & Closed-Loop Brain v8 Sync."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

import httpx
import pytest

from app.brain.meta_learner import brain_service
from app.brain.signal_learner import signal_learner
from app.brain.storage import BrainStorage
from app.config import settings
from app.main import app
from app.market.feed import market_feed
from app.market.instruments import INSTRUMENTS
from app.market.schedule import MarketScheduleInfo
from app.models import AlphaFactorBreakdown, AlphaOpportunity, PillarBreakdown, SignalRecord, TickSnapshot
from app.simulation.engine import MarketContext
from app.simulation.service import sim_service
from app.simulation.test_workspace import test_workspace_service


@dataclass
class _MockQuote:
    price: float
    bid: float
    ask: float
    provider: str = "binance"
    provider_label: str = "BINANCE WS"
    provider_symbol: str = "BTCUSDT"
    quote_ts: float = 0.0
    is_fallback: bool = False


def _make_low_adx_opp(symbol: str, price: float, m_open: bool) -> AlphaOpportunity:
    spec = INSTRUMENTS[symbol]
    sig = SignalRecord(
        id=f"sig-72h-{symbol}",
        symbol=symbol,
        display_name=spec.display_name,
        asset_class=spec.asset_class,
        engine_key=spec.engine_key,
        timeframe="15m",
        style="INTRADAY",
        htf_bias="RANGING",
        direction="NEUTRAL",
        status="MONITORING",
        confidence=53,
        pillars=PillarBreakdown(
            technical_score=56.0,
            momentum_score=52.0,
            ai_sentiment_score=54.0,
            rr_spread_score=60.0,
            weighted_total=53.0,
        ),
        entry_low=price * 0.999,
        entry_high=price * 1.001,
        stop_loss=price * 0.994,
        sl_pct=0.6,
        tp1=price * 1.009,
        tp2=price * 1.015,
        tp3=price * 1.022,
        rr_ratio=1.55,
        spread_pips=0.8,
        pattern_name="Range Pullback",
        ai_news_check="CLEAR",
        ai_provider="LOCAL_QUANT",
        reasoning="Weekend range pullback",
        can_execute=False,
        active_regime="LOW_VOL",
        created_at="2026-11-28T06:40:00+00:00",
    )
    return AlphaOpportunity(
        rank=1,
        signal_id=sig.id,
        symbol=symbol,
        display_name=spec.display_name,
        asset_class=spec.asset_class,
        engine_key=spec.engine_key,
        timeframe="15m",
        direction="NEUTRAL",
        price=price,
        change_24h_pct=0.65,
        alpha_score=53,
        factors=AlphaFactorBreakdown(
            rr_score=60.0,
            trend_momentum_score=48.0,
            volatility_expansion_score=50.0,
            ai_catalyst_score=55.0,
            historical_expectancy_score=52.0,
        ),
        projected_profit_pct=0.95,
        rr_ratio=1.55,
        entry_low=sig.entry_low,
        entry_high=sig.entry_high,
        stop_loss=sig.stop_loss,
        tp1=sig.tp1,
        tp2=sig.tp2,
        tp3=sig.tp3,
        trend_lock_passed=False,
        trend_lock_label="Yatay Bant",
        trend_regime="RANGING_CHOP",
        adx=13.5,  # Low weekend ADX (< 18) that previously deadlocked 72H trial at 0/0!
        squeeze_active=False,
        killzone_active=True,
        ai_catalyst="Canlı kripto likiditesi",
        win_rate_pct=56.0,
        profit_factor=1.42,
        spread_pips=0.8,
        max_spread_pips=spec.max_spread_pips,
        spread_ok=True,
        sparkline=[price * 0.998, price * 0.999, price],
        passes_filter=False,
        filter_reasons=["ADX < 18"],
        cooldown_remaining_sec=0,
        market_open=m_open,
        feed_status="LIVE" if m_open else "MARKET_CLOSED",
        nearest_direction="BUY",
        signal=sig,
    )


@pytest.mark.asyncio
async def test_72h_autonomous_live_unlock_and_closed_loop_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 0. Verify zero "$100,000" occurrences remain in SimulationLabView.tsx
    sim_view_path = Path(__file__).resolve().parents[2] / "frontend" / "src" / "components" / "SimulationLabView.tsx"
    sim_view_src = sim_view_path.read_text(encoding="utf-8")
    assert "$100,000" not in sim_view_src
    assert "Açık piyasalarda $100.00 sanal sermayeyle 7/24 otonom işlem açar" in sim_view_src

    monkeypatch.setattr(settings, "database_url", "")
    monkeypatch.setattr(settings, "data_dir", str(tmp_path))
    isolated_storage = BrainStorage()
    await isolated_storage.init()

    orig_storage = brain_service.storage
    orig_test_storage = test_workspace_service._explicit_storage
    orig_quarantine = set(brain_service.pruner.quarantined_set)
    orig_rules = dict(signal_learner._calibration_rules)

    brain_service.storage = isolated_storage
    test_workspace_service._explicit_storage = isolated_storage
    signal_learner._calibration_rules = {}

    now_ts = time.time()
    live_crypto = {
        "BTC/USDT": 94200.0,
        "ETH/USDT": 3260.0,
        "SOL/USDT": 189.0,
        "BNB/USDT": 645.0,
        "XRP/USDT": 1.48,
        "DOGE/USDT": 0.38,
    }

    tick_map: dict[str, TickSnapshot] = {}
    for sym, spec in INSTRUMENTS.items():
        is_open = sym in live_crypto
        px = live_crypto.get(sym, 3653.49 if sym == "XAUUSD" else 1.0850)
        tick_map[sym] = TickSnapshot(
            symbol=sym,
            price=px,
            bid=px * 0.9999,
            ask=px * 1.0001,
            spread_pips=0.8,
            change_24h_pct=1.1,
            volume_24h=2_000_000.0,
            timestamp=int(now_ts),
            source="BINANCE WS" if is_open else "SWISSQUOTE SPOT",
            status="LIVE" if is_open else "MARKET_CLOSED",
            market_open=is_open,
            status_label_tr="🟢 CANLI" if is_open else "🌙 Piyasa Kapalı",
        )
        sim_service.sim.contexts[sym] = MarketContext(
            atr=px * 0.004,
            ema20=px * 0.998,
            swing_low=px * 0.992,
            swing_high=px * 1.008,
            rsi=44.0,
            delta_z=0.35,
            updated_ts=now_ts,
            atr_median=px * 0.004,
        )

    async def _mock_get_latest_tick(sym: str) -> TickSnapshot:
        return tick_map[sym]

    def _mock_quote_status(sym: str) -> tuple[str, float]:
        return ("LIVE" if sym in live_crypto else "MARKET_CLOSED", 0.2)

    def _mock_effective_schedule(sym: str) -> MarketScheduleInfo:
        is_open = sym in live_crypto
        return MarketScheduleInfo(
            symbol=sym,
            asset_class=INSTRUMENTS[sym].asset_class,
            market_open=is_open,
            closure_kind="OPEN" if is_open else "WEEKEND",
            closed_since_ts=0.0,
            reopens_at_ts=0.0,
            reopens_at_tr="" if is_open else "Pazar 01:00 TSİ",
            status_label_tr="🟢 CANLI" if is_open else "🌙 Piyasa Kapalı",
        )

    async def _mock_score_single_alpha(sym: str, *_args: object, **_kwargs: object) -> AlphaOpportunity:
        return _make_low_adx_opp(sym, tick_map[sym].price, sym in live_crypto)

    monkeypatch.setattr(market_feed, "get_latest_tick", _mock_get_latest_tick)
    monkeypatch.setattr(market_feed, "latest_ticks", lambda: list(tick_map.values()))
    monkeypatch.setattr(market_feed, "latest_prices", lambda: {s: t.price for s, t in tick_map.items()})
    monkeypatch.setattr(market_feed, "quote_status", _mock_quote_status)
    monkeypatch.setattr(market_feed, "effective_schedule", _mock_effective_schedule)
    monkeypatch.setattr("app.simulation.autonomous_trial._score_single_alpha", _mock_score_single_alpha)
    # Trial mechanics under test; the mocked opportunities are treated as approved upstream by the v12 NFI core
    from tests.nfi_fixtures import approve_upstream_nfi_entry

    approve_upstream_nfi_entry(monkeypatch)

    try:
        await brain_service.initialize()
        await sim_service.reset_trial()
        await sim_service.set_starting_capital(100.0, book="ALL")

        # Mark ALL 6 Crypto pairs as QUARANTINED for real-broker protection — 72H Trial MUST bypass quarantine!
        brain_service.pruner.quarantined_set = set(live_crypto.keys())
        base_lessons = int(brain_service.total_lessons)
        base_ml = await isolated_storage.count_ml_training_samples()

        # 1. Start 72H Trial in default `ACTIVE_AI_TRAIN` mode on low-ADX (13.5) quarantined live Crypto pairs
        await sim_service.start_trial()
        trial_book = sim_service.sim.books["TRIAL"]
        assert sim_service.trial.state.status == "RUNNING"
        assert sim_service.trial.state.intensity_mode == "ACTIVE_AI_TRAIN"
        assert len(trial_book.positions) >= 1  # Zero 0/0 deadlock!
        assert sim_service.trial.state.total_entries >= 1
        assert sim_service.trial.state.scan_seq >= 1

        # Verify ONLY open Crypto pairs were traded and weekend-closed XAUUSD/FX were untouched
        opened_syms = {p.symbol for p in trial_book.positions}
        assert opened_syms.issubset(set(live_crypto.keys()))
        assert "XAUUSD" not in opened_syms
        assert "EURUSD" not in opened_syms

        # 2. Live Price Movement (+0.35%, below TP1 +0.61% so position stays OPEN) -> Equity ($100.xx) & Return % tick live!
        first_pos = trial_book.positions[0]
        eq_before_move = sim_service.sim.book_equity(trial_book)
        bumped_prices = {s: t.price for s, t in tick_map.items()}
        bumped_prices[first_pos.symbol] = first_pos.entry_price * (1.0035 if first_pos.direction == "BUY" else 0.9965)
        sim_service.sim.on_tick(bumped_prices, time.time() + 15)
        eq_after_move = sim_service.sim.book_equity(trial_book)
        summary_after_move = sim_service.sim.book_summary("TRIAL")
        assert eq_after_move > eq_before_move
        assert summary_after_move.return_pct > 0.0

        # 3. Verify `/api/simulation/state` AND `/api/test-workspace/state` mirror 72S positions cleanly
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r_sim = await client.get("/api/simulation/state")
            assert r_sim.status_code == 200
            sim_json = r_sim.json()
            assert sim_json["books"]["TRIAL"]["open_positions"] >= 1
            assert sim_json["scan_telemetry"]["scan_seq"] >= 1
            # The scan universe now also covers the 24/7 crypto pool (not just the 6 mocked core pairs)
            assert sim_json["scan_telemetry"]["open_markets_count"] >= 6

            r_test_ws = await client.get("/api/test-workspace/state")
            assert r_test_ws.status_code == 200
            mirrored_72h = [
                t for t in r_test_ws.json()["open_trades"] if t.get("strategy_source") == "72H_TRIAL"
            ]
            assert len(mirrored_72h) == len(trial_book.positions)

            # 4. Close 72H position -> Trains OnlineMetaLearner + Bandit + CalibrationRuleEngine + attaches ai_lesson_tr!
            closed_pos = await sim_service.close_position_async(first_pos.id)
            await brain_service.wait_pending_ml_tasks()
            assert closed_pos.brain_trained is True
            assert "🧬 Ders #" in closed_pos.ai_lesson_tr
            assert int(brain_service.total_lessons) == base_lessons + 1
            assert await isolated_storage.count_ml_training_samples() == base_ml + 1
            assert sim_service.trial.state.lessons_from_72h >= 1

            # Verify strict 3-Workspace Isolation: Pro & Personal remain at 0 simulated trades
            r_pro = await client.get("/api/execution/state?scope=PRO")
            assert r_pro.status_code == 200
            assert len(r_pro.json()["open_positions"]) == 0

            r_pers = await client.get("/api/personal/state")
            assert r_pers.status_code == 200
            assert len(r_pers.json().get("open_trades") or []) == 0
    finally:
        await sim_service.reset_trial()
        brain_service.storage = orig_storage
        test_workspace_service._explicit_storage = orig_test_storage
        brain_service.pruner.quarantined_set = orig_quarantine
        signal_learner._calibration_rules = orig_rules
        await isolated_storage.close()
