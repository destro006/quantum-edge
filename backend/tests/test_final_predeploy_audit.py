"""Comprehensive regression tests verifying all 7 Final Pre-Deploy Source-Level Audit fixes."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
import pytest

from app import config
from app.ai.intelligence import ai_intelligence
from app.brain.cost_model import real_cost_model
from app.brain.meta_learner import QuantumMetaLearner, brain_service
from app.brain.pruner_and_scorecard import ForwardTestScorecard
from app.brain.storage import BrainStorage, normalize_trade_source
from app.brain.worker_pool import worker_fit_meta_filter
from app.database import init_db
from app.execution.account_autonomy import AccountAutonomyService, account_autonomy_service
from app.execution.paper_broker import paper_broker
from app.market.feed import market_feed
from app.market.instruments import get_instrument
from app.market.providers.base import Quote
from app.models import GuardrailsConfig, ManualOrderRequest, PairAnalysisResponse, TickSnapshot
from app.personal.service import PersonalWorkspaceService, _build_personal_ai_insight, default_strategy_params
from app.services import audit_report, engine_loop
from app.services.auto_stream import AutoStreamEngine
from app.simulation.engine import SimulationEngine
from app.simulation.news_sync import neutral_decision
from app.strategies.base import StrategyResult
from app.strategies.confluence import confluence_scorer
from app.veteran.models import PairStyleProfile
from app.veteran.validator import run_vectorized_replay


def _make_bars(n: int = 120, base: float = 2650.0, step_pct: float = 0.0005, end_ts: int | None = None) -> list[dict[str, Any]]:
    rng = np.random.default_rng(42)
    t_end = end_ts or int(time.time())
    t0 = t_end - n * 300
    px = base
    bars: list[dict[str, Any]] = []
    for i in range(n):
        c = px * (1.0 + step_pct + float(rng.normal(0.0, 0.0008)))
        h = max(px, c) + base * 0.0008
        l = min(px, c) - base * 0.0008
        bars.append(
            {
                "time": t0 + i * 300,
                "open": round(px, 2),
                "high": round(h, 2),
                "low": round(l, 2),
                "close": round(c, 2),
                "volume": 1400.0,
            }
        )
        px = c
    return bars


@pytest.mark.asyncio
async def test_defect1_news_guard_active_and_pro_autostream_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config.settings, "database_path", str(tmp_path / "def1_paper.db"))
    await init_db()
    paper_broker._invalidate_caches()

    st = BrainStorage(db_path=str(tmp_path / "def1_brain.db"), database_url="")
    await st.init()
    orig_acct_storage = account_autonomy_service._explicit_storage
    orig_focus = list(brain_service.pruner.focus_set)
    orig_quar = set(brain_service.pruner.quarantined_set)
    orig_stats = dict(brain_service.pruner.stats)
    orig_quote = market_feed.quotes.get("XAUUSD")
    orig_owner = market_feed.owner.get("XAUUSD", "spot")
    orig_fp = market_feed._quote_repeat_count.get("XAUUSD")
    orig_spot_conn = market_feed.spot.health.connected
    orig_spot_ok = market_feed.spot.health.last_ok_ts

    try:
        spec = get_instrument("XAUUSD")
        now_ts = time.time()
        tick = TickSnapshot(
            symbol="XAUUSD",
            price=2650.0,
            bid=2649.85,
            ask=2650.15,
            spread_pips=3.0,
            change_24h_pct=0.4,
            volume_24h=20000.0,
            timestamp=int(now_ts),
            status="LIVE",
            source="SWISSQUOTE SPOT",
        )
        strat = StrategyResult(
            direction="BUY",
            technical_score=90.0,
            momentum_score=86.0,
            entry_low=2649.5,
            entry_high=2650.5,
            stop_loss=2638.0,
            tp1=2672.0,
            tp2=2692.0,
            tp3=2710.0,
            rr_ratio=3.5,
            pattern_name="London Pullback",
            timeframe="15m",
            htf_bias="HTF 4H Bullish",
            reasoning="Test",
            style="INTRADAY",
        )
        sig = confluence_scorer.evaluate(
            spec=spec,
            strategy=strat,
            tick=tick,
            ai_sentiment=0.0,
            ai_summary="Nötr",
            ai_provider="—",
            news_guard_active=False,
            current_utc_hour=14,
            pair_tier="FOCUS",
        )
        assert hasattr(sig, "news_guard_active")
        assert sig.news_guard_active is False
        assert sig.can_execute is True

        sig_guarded = confluence_scorer.evaluate(
            spec=spec,
            strategy=strat,
            tick=tick,
            ai_sentiment=0.0,
            ai_summary="Haber",
            ai_provider="—",
            news_guard_active=True,
            current_utc_hour=14,
            pair_tier="FOCUS",
        )
        assert sig_guarded.news_guard_active is True

        # Pro autonomous account must open a TradePosition inside auto_stream.evaluate_styles (no silent AttributeError)
        monkeypatch.setattr(config.settings, "allow_live_broker_orders", True)
        monkeypatch.setattr(
            "app.execution.paper_broker.place_mt5_order",
            lambda *a, **k: {"ok": True, "ticket": 1001, "order_id": "mt5-1001"},
        )
        account_autonomy_service._explicit_storage = st
        acct = await account_autonomy_service.create_account(
            {
                "scope": "PRO",
                "label": "Pro Auto Live MT5",
                "exchange": "XM_MT5",
                "credentials": {"mt5_login": "80412991", "mt5_password": "secret", "mt5_server": "XMGlobal-MT5 2"},
                "is_autonomous_enabled": True,
                "intensity_preset": "ACTIVE",
                "allowed_styles": ["INTRADAY"],
                "market_scope": "ALL",
                "focus_pairs_only": True,
                "budget_mode": "FIXED_USD",
                "budget_value": 2000.0,
                "wallet_balance_usd": 10000.0,
                "risk_mode": "RISK_PCT",
                "risk_value": 1.0,
                "max_leverage": 5.0,
                "position_limit_mode": "GLOBAL",
                "position_limit_count": 3,
            }
        )
        brain_service.pruner.quarantined_set.discard("XAUUSD")
        brain_service.pruner.focus_set = ["XAUUSD"]
        brain_service.pruner.stats["XAUUSD"] = {"tier": "FOCUS"}
        market_feed.owner["XAUUSD"] = "spot"
        market_feed.spot.health.connected = True
        market_feed.spot.health.last_ok_ts = now_ts
        market_feed.update_quote(
            Quote(
                symbol="XAUUSD",
                price=2650.0,
                bid=2649.85,
                ask=2650.15,
                change_pct=0.4,
                volume_24h=20000.0,
                quote_ts=now_ts,
                received_ts=now_ts,
                provider="spot",
                provider_label="SWISSQUOTE SPOT",
                provider_symbol="XAU/USD",
                is_fallback=False,
            )
        )

        async def _fake_analyze_pair(sym: str, timeframe: str = "15m", **_kw: Any) -> PairAnalysisResponse:
            sp = get_instrument(sym)
            if sym == "XAUUSD":
                return PairAnalysisResponse(
                    symbol=sym,
                    timeframe=timeframe,
                    tick=tick,
                    candles=[],
                    indicators={},  # type: ignore[arg-type]
                    zones=[],
                    price_lines=[],
                    markers=[],
                    signal=sig,
                    engine_metrics={},
                )
            neutral_sig = sig.model_copy(
                update={"id": f"n-{sym}", "symbol": sym, "direction": "NEUTRAL", "status": "MONITORING", "can_execute": False}
            )
            return PairAnalysisResponse(
                symbol=sym,
                timeframe=timeframe,
                tick=tick.model_copy(update={"symbol": sym, "status": "DISCONNECTED"}),
                candles=[],
                indicators={},  # type: ignore[arg-type]
                zones=[],
                price_lines=[],
                markers=[],
                signal=neutral_sig,
                engine_metrics={},
            )

        async def _fake_dispatch(_sig: Any) -> list[Any]:
            return []

        monkeypatch.setattr(engine_loop, "analyze_pair", _fake_analyze_pair)
        monkeypatch.setattr("app.services.auto_stream.dispatch_signal_to_recipients", _fake_dispatch)

        stream = AutoStreamEngine()
        await stream.evaluate_styles(("INTRADAY",), dispatch_alerts=True, persist_all=False)
        open_pos = await paper_broker.list_positions("OPEN")
        assert len(open_pos) == 1
        assert open_pos[0].symbol == "XAUUSD"
        assert open_pos[0].account_id == acct["account_id"]
    finally:
        account_autonomy_service._explicit_storage = orig_acct_storage
        brain_service.pruner.focus_set = orig_focus
        brain_service.pruner.quarantined_set = orig_quar
        brain_service.pruner.stats = orig_stats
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
        await st.close()


@pytest.mark.asyncio
async def test_defect2_ozel_short_geometry_mirroring_and_saved_personal_creds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    st = BrainStorage(db_path=str(tmp_path / "def2_pers.db"), database_url="")
    await st.init()
    try:
        px = 2650.0
        tick = TickSnapshot(
            symbol="XAUUSD",
            price=px,
            bid=2649.85,
            ask=2650.15,
            spread_pips=3.0,
            change_24h_pct=0.2,
            volume_24h=15000.0,
            timestamp=int(time.time()),
            status="LIVE",
            source="SWISSQUOTE SPOT",
        )

        async def _fake_latest_tick(sym: str) -> TickSnapshot:
            return tick.model_copy(update={"symbol": sym})

        monkeypatch.setattr(market_feed, "get_latest_tick", _fake_latest_tick)
        monkeypatch.setattr(market_feed, "latest_ticks", lambda: [tick])

        svc = PersonalWorkspaceService(storage=st)
        await svc.update_config({"enabled_pairs": ["XAUUSD"], "max_leverage": 3})

        # Send inverted BUY geometry (sl < entry < tp1 < tp2) on a SELL order -> must mirror cleanly!
        tr = await svc.place_order(
            symbol="XAUUSD",
            direction="SELL",
            timeframe="5m",
            stop_loss=2640.0,
            tp1=2667.0,
            tp2=2680.0,
            entry_price_override=2650.0,
        )
        assert tr["tp2"] < tr["tp1"] < tr["entry_price"] < tr["stop_loss"]

        # Running tick_autoloop on unchanged price must NOT instant-close as STOP_LOSS
        await svc.tick_autoloop()
        open_trades = await st.load_personal_trades(status="OPEN", limit=20)
        assert any(t["id"] == tr["id"] for t in open_trades)

        # Saved scope="PERSONAL" credentials used in BROKER_API mode
        seen_calls: list[dict[str, Any]] = []

        async def _fake_ccxt(exchange=None, api_key=None, api_secret=None, sandbox=None):
            seen_calls.append({"exchange": exchange, "api_key": api_key, "api_secret": api_secret, "sandbox": sandbox})
            return {"connected": bool(api_key), "exchange": exchange or "bybit"}

        monkeypatch.setattr("app.personal.service.test_ccxt_connection", _fake_ccxt)
        acct_svc = AccountAutonomyService(storage=st)
        await acct_svc.create_account(
            {
                "scope": "PERSONAL",
                "label": "Personal Bybit",
                "exchange": "BYBIT",
                "credentials": {"api_key": "pers_key_1234", "api_secret": "pers_sec_5678", "sandbox": True},
            }
        )
        bstat = await svc.broker_status()
        assert bstat["ccxt"]["connected"] is True
        assert seen_calls[-1]["api_key"] == "pers_key_1234"
    finally:
        await st.close()


@pytest.mark.asyncio
async def test_defect3_ozel_autonomy_sync_freshness_and_quarantine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    st = BrainStorage(db_path=str(tmp_path / "def3_pers.db"), database_url="")
    await st.init()
    orig_quar = set(brain_service.pruner.quarantined_set)
    orig_focus = list(brain_service.pruner.focus_set)
    try:
        monkeypatch.setattr(config.settings, "allow_live_broker_orders", True)
        monkeypatch.setattr(
            "app.personal.service.place_mt5_order",
            lambda *a, **k: {"ok": True, "ticket": 2002, "order_id": "mt5-2002"},
        )
        svc = PersonalWorkspaceService(storage=st)
        acct_svc = AccountAutonomyService(storage=st)
        acct = await acct_svc.create_account(
            {
                "scope": "PERSONAL",
                "label": "Özel Hesap",
                "exchange": "XM_MT5",
                "credentials": {"mt5_login": "80412991", "mt5_password": "secret", "mt5_server": "XMGlobal-MT5 2"},
                "is_autonomous_enabled": False,
                "market_scope": "CUSTOM",
                "custom_symbols": ["XAUUSD", "ETH/USDT"],
                "focus_pairs_only": False,
                "block_quarantined_pairs": True,
                "budget_mode": "FIXED_USD",
                "budget_value": 1000.0,
                "wallet_balance_usd": 10000.0,
            }
        )
        # Enabling account toggles PersonalConfig.autonomous_mode ON synchronously
        await acct_svc.toggle_autonomy(acct["account_id"], True)
        assert (await svc.get_config())["autonomous_mode"] is True

        # Turning TopBar switch OFF disables personal account too and blocks tick_autoloop
        await svc.update_config({"autonomous_mode": False, "enabled_pairs": ["XAUUSD", "ETH/USDT"], "default_timeframe": "5m"})
        assert (await acct_svc.get_account(acct["account_id"]))["is_autonomous_enabled"] is False
        await svc.tick_autoloop()
        assert len(await st.load_personal_trades(status="OPEN")) == 0

        # Now turn TopBar switch ON, quarantine ETH/USDT, test stale vs fresh markers
        await svc.update_config({"autonomous_mode": True})
        brain_service.pruner.quarantined_set.add("ETH/USDT")
        brain_service.pruner.quarantined_set.discard("XAUUSD")
        now_i = int(time.time())
        bars_xau = _make_bars(80, base=2650.0, end_ts=now_i)

        async def _fake_ensure_candles(sym: str, _tf: str = "5m") -> list[dict[str, Any]]:
            return bars_xau

        async def _fake_latest_tick(sym: str) -> TickSnapshot:
            return TickSnapshot(
                symbol=sym,
                price=float(bars_xau[-1]["close"]),
                bid=float(bars_xau[-1]["close"]) - 0.1,
                ask=float(bars_xau[-1]["close"]) + 0.1,
                spread_pips=2.0,
                change_24h_pct=0.2,
                volume_24h=10000.0,
                timestamp=now_i,
                status="LIVE",
                source="SWISSQUOTE SPOT" if sym == "XAUUSD" else "BINANCE WS",
            )

        monkeypatch.setattr(market_feed, "ensure_candles", _fake_ensure_candles)
        monkeypatch.setattr(market_feed, "get_latest_tick", _fake_latest_tick)
        monkeypatch.setattr(market_feed, "latest_ticks", lambda: [])
        monkeypatch.setattr(market_feed, "can_autonomous_execute", lambda _sym: (True, "OK"))

        # Insert STALE XAUUSD ACTIVE marker (10 bars = 3000s old) -> must NOT enter
        ep_cur = float(bars_xau[-1]["close"])
        await st.upsert_personal_chart_signals(
            [
                {
                    "id": "psig-stale-xau",
                    "symbol": "XAUUSD",
                    "timeframe": "5m",
                    "direction": "BUY",
                    "trigger_time": now_i - 3000,
                    "entry_price": ep_cur,
                    "sl_price": ep_cur - 10.0,
                    "tp1_price": ep_cur + 16.5,
                    "tp2_price": ep_cur + 27.5,
                    "status": "ACTIVE",
                    "outcome_r": 0.0,
                    "source": "LIVE",
                    "created_at": datetime.now(timezone.utc).isoformat(),
                },
                {
                    "id": "psig-fresh-eth-quar",
                    "symbol": "ETH/USDT",
                    "timeframe": "5m",
                    "direction": "BUY",
                    "trigger_time": now_i,
                    "entry_price": ep_cur,
                    "sl_price": ep_cur - 10.0,
                    "tp1_price": ep_cur + 16.5,
                    "tp2_price": ep_cur + 27.5,
                    "status": "ACTIVE",
                    "outcome_r": 0.0,
                    "source": "LIVE",
                    "created_at": datetime.now(timezone.utc).isoformat(),
                },
            ]
        )
        # Prevent _compute_personal_overlays_sync from injecting a fresh setup when testing staleness
        orig_get_signals = svc.get_chart_signals

        async def _fake_stale_signals(sym: str, tf: str = "5m", include_ai: Any = None) -> dict[str, Any]:
            if sym == "XAUUSD":
                return {
                    "symbol": "XAUUSD",
                    "timeframe": tf,
                    "candles": bars_xau,
                    "tick": (await _fake_latest_tick("XAUUSD")).model_dump(),
                    "overlays": {"latest_atr": 4.0},
                    "active_signal": {
                        "id": "psig-stale-xau",
                        "direction": "BUY",
                        "trigger_time": now_i - 3000,
                        "entry_price": ep_cur,
                        "sl_price": ep_cur - 10.0,
                        "tp1_price": ep_cur + 16.5,
                        "tp2_price": ep_cur + 27.5,
                        "status": "ACTIVE",
                        "source": "LIVE",
                    },
                }
            return {
                "symbol": sym,
                "timeframe": tf,
                "candles": bars_xau,
                "tick": (await _fake_latest_tick(sym)).model_dump(),
                "overlays": {"latest_atr": 4.0},
                "active_signal": {
                    "id": "psig-fresh-eth-quar",
                    "direction": "BUY",
                    "trigger_time": now_i,
                    "entry_price": ep_cur,
                    "sl_price": ep_cur - 10.0,
                    "tp1_price": ep_cur + 16.5,
                    "tp2_price": ep_cur + 27.5,
                    "status": "ACTIVE",
                    "source": "LIVE",
                },
            }

        monkeypatch.setattr(svc, "get_chart_signals", _fake_stale_signals)
        await svc.tick_autoloop()
        assert len(await st.load_personal_trades(status="OPEN")) == 0

        # Fresh XAUUSD signal within 0.35 ATR enters cleanly
        async def _fake_fresh_xau(sym: str, tf: str = "5m", include_ai: Any = None) -> dict[str, Any]:
            res = await _fake_stale_signals(sym, tf, include_ai)
            if sym == "XAUUSD":
                res["active_signal"]["trigger_time"] = now_i
            return res

        monkeypatch.setattr(svc, "get_chart_signals", _fake_fresh_xau)
        await svc.tick_autoloop()
        trades_after = await st.load_personal_trades(status="OPEN")
        assert len(trades_after) == 1
        assert trades_after[0]["symbol"] == "XAUUSD"
    finally:
        brain_service.pruner.quarantined_set = orig_quar
        brain_service.pruner.focus_set = orig_focus
        await st.close()


@pytest.mark.asyncio
async def test_defect4_purge_sim_trial_outliers_and_paper_broker_fee_deduction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. SimulationEngine emits SHADOW_LIVE (never PAPER_LIVE_FORWARD)
    assert normalize_trade_source("PAPER_LIVE_FORWARD", "SIM_TRIAL") == "SHADOW_LIVE"
    from app.database import ring_store

    orig_15m = list(ring_store.get_candles("XAUUSD", "15m"))
    ring_store.set_candles("XAUUSD", "15m", _make_bars(120, base=2650.0, step_pct=0.0005))
    try:
        sim = SimulationEngine()
        spec = get_instrument("XAUUSD")
        await sim.open_position(
            "TRIAL",
            spec,
            "BUY",
            2650.0,
            2650.0,
            2640.0,
            2667.0,
            2680.0,
            2695.0,
            85,
            84,
            neutral_decision("XAUUSD", "BUY"),
        )
        sim.close_position(sim.books["TRIAL"], sim.books["TRIAL"].positions[0], 2670.0, "TP1_TEST", "TARGET")
        assert sim.pending_lessons[-1]["trade_source"] == "SHADOW_LIVE"
    finally:
        if orig_15m:
            ring_store.set_candles("XAUUSD", "15m", orig_15m)

    # 2. ForwardTestScorecard.load_state & BrainStorage.sanitize_forward_and_outlier_lessons purge sim-* & outliers
    sc = ForwardTestScorecard()
    sc.load_state(
        {
            "started_at": "2026-11-01T00:00:00Z",
            "records": [
                {"id": "sim-e983a507d991", "symbol": "BTC/USDT", "source": "SIM_TRIAL", "trade_source": "PAPER_LIVE_FORWARD", "pnl_r": -61.02, "pnl_pct": -65.902},
                {"id": "sim-f10f5fbd4acb", "symbol": "XAUUSD", "source": "SIM_TRIAL", "trade_source": "PAPER_LIVE_FORWARD", "pnl_r": 140.98, "pnl_pct": 140.0},
            ],
        }
    )
    assert sc.summary()["closed_forward_trades"] == 0
    assert sc.summary()["max_drawdown_pct"] == 0.0

    st = BrainStorage(db_path=str(tmp_path / "def4_brain.db"), database_url="")
    await st.init()
    await st.record_lessons_batch(
        [
            {"id": "sim-legacy", "symbol": "XAUUSD", "source": "SIM_TRIAL", "trade_source": "PAPER_LIVE_FORWARD", "pnl_r": -1.2, "pnl_pct": -0.6, "roe_pct": -3.0},
            {"id": "sim-bad", "symbol": "XAUUSD", "source": "SIM_TRIAL", "trade_source": "PAPER_LIVE_FORWARD", "pnl_r": -61.02, "pnl_pct": -65.9, "roe_pct": -65.9},
            {"id": "sim-roe-outlier", "symbol": "AUDUSD", "source": "SIM_TRIAL", "trade_source": "SHADOW_LIVE", "pnl_r": 7.69, "pnl_pct": 8.267, "roe_pct": 827187.0},
            {"id": "out-bad", "symbol": "XAUUSD", "source": "PAPER", "trade_source": "PAPER_LIVE_FORWARD", "pnl_r": 25.4, "pnl_pct": 12.7, "roe_pct": 63.5},
            {"id": "clean-good", "symbol": "XAUUSD", "source": "CLEAN_WF_REPLAY", "trade_source": "HISTORICAL_REPLAY", "pnl_r": 2.1, "pnl_pct": 1.05, "roe_pct": 5.25, "spread_ratio": 0.44},
        ]
    )
    # Simulate legacy pre-fix DB state where SIM_TRIAL carried PAPER_LIVE_FORWARD
    raw_conn = await st._sqlite_conn()
    try:
        await raw_conn.execute("UPDATE trade_lessons SET trade_source = 'PAPER_LIVE_FORWARD' WHERE id = 'sim-legacy'")
        await raw_conn.commit()
    finally:
        await raw_conn.close()
    san = await st.sanitize_forward_and_outlier_lessons()
    assert san["retagged_sim"] >= 1
    assert san["deleted_outliers"] >= 3
    rem = await st.load_lessons(limit=20)
    rem_by_id = {r["id"]: r for r in rem}
    assert set(rem_by_id.keys()) == {"sim-legacy", "clean-good"}
    assert rem_by_id["sim-legacy"]["trade_source"] == "SHADOW_LIVE"
    await st.close()

    # 3. PaperBroker._record_forward_close deducts fees so net_pf != gross_pf
    monkeypatch.setattr(config.settings, "database_path", str(tmp_path / "def4_pb.db"))
    await init_db()
    paper_broker._invalidate_caches()
    orig_sc = brain_service.scorecard.export_state()
    orig_q = set(brain_service.pruner.quarantined_set)
    brain_service.scorecard.reset()
    brain_service.pruner.quarantined_set.discard("XAUUSD")
    try:
        await paper_broker.save_guardrails(GuardrailsConfig(max_leverage=5, auto_execute_enabled=True))
        await paper_broker.open_order(
            ManualOrderRequest(
                symbol="XAUUSD",
                direction="BUY",
                entry_price=2650.0,
                stop_loss=2638.0,
                tp1=2670.0,
                tp2=2685.0,
                tp3=2700.0,
            ),
            live_price=2650.0,
        )
        await paper_broker.mark_to_market({"XAUUSD": 2690.0})
        assert len(brain_service.scorecard.records) == 1
        rec = brain_service.scorecard.records[0]
        assert rec["pnl_r"] < rec["gross_r"]
    finally:
        brain_service.scorecard.load_state(orig_sc)
        brain_service.pruner.quarantined_set = orig_q


def test_defect5_honest_ozel_ai_card_no_hardcoded_72_or_74_floor() -> None:
    spec = get_instrument("BTC/USDT")
    tick = TickSnapshot(
        symbol="BTC/USDT",
        price=60000.0,
        bid=59999.0,
        ask=60001.0,
        spread_pips=2.0,
        change_24h_pct=0.2,
        volume_24h=10000.0,
        timestamp=int(time.time()),
        status="LIVE",
        source="BINANCE WS",
    )
    sp = default_strategy_params()
    # Neutral/unaligned setup with ZERO real news -> news MUST be 50.0 and confidence naturally < 74 (no floor)
    overlays_neutral = {
        "latest_rsi": 69.0,
        "latest_atr": 320.0,
        "support_level": 59300.0,
        "resistance_level": 60800.0,
        "supertrend": [{"time": 1, "value": 60500.0, "trend": "DOWN"}],
        "latest_setup": {
            "direction": "BUY",
            "trigger_time": 1,
            "entry_price": 60000.0,
            "sl_price": 59550.0,
            "tp1_price": 60750.0,
            "tp2_price": 61250.0,
            "rr_ratio": 2.78,
        },
    }
    res = _build_personal_ai_insight(spec, tick, [], overlays_neutral, sp, ai_sentiment=0.0, ai_provider="—", news_guard_active=False)
    assert res["pillars"]["news"] == 50.0
    expected_conf = round(
        res["pillars"]["technical"] * 0.40
        + res["pillars"]["momentum"] * 0.25
        + res["pillars"]["news"] * 0.20
        + res["pillars"]["risk_spread"] * 0.15
    )
    assert res["confidence_pct"] == expected_conf
    assert res["confidence_pct"] < 74  # Proves max(confidence, 74) artificial override is gone!

    # Tiny crypto TP1 eaten by Binance fees -> cost_erosion_pct > 15% and blocked
    overlays_tiny = {
        **overlays_neutral,
        "supertrend": [{"time": 1, "value": 59400.0, "trend": "UP"}],
        "latest_setup": {
            "direction": "BUY",
            "trigger_time": 1,
            "entry_price": 60000.0,
            "sl_price": 59850.0,
            "tp1_price": 60120.0,
            "tp2_price": 60350.0,
            "rr_ratio": 2.33,
        },
    }
    res_veto = _build_personal_ai_insight(spec, tick, [], overlays_tiny, sp, ai_sentiment=0.0, ai_provider="—")
    assert res_veto["can_execute"] is False
    assert res_veto["bias"] == "BEKLE"
    assert res_veto["cost_erosion_pct"] > 15.0


@pytest.mark.asyncio
async def test_defect6_profile_defaults_cost_veto_and_ml_parity(tmp_path: Path) -> None:
    prof = PairStyleProfile(symbol="BTC/USDT", style="INTRADAY")
    assert prof.sl_atr_mult == 1.10
    assert prof.tp_ext_mult == 1.05
    assert prof.breakeven_trigger_r == 1.35
    assert prof.trailing_atr_mult == 2.20

    # Tight natural-ATR BTC bars trigger genuine fee_vetoed_trades > 0 in validator.py
    spec = get_instrument("BTC/USDT")
    fixed_end_ts = 1795782000
    bars = _make_bars(160, base=60000.0, step_pct=0.00025, end_ts=fixed_end_ts)
    for b in bars:
        mid = b["close"]
        b["open"] = round(mid * 0.9999, 2)
        b["high"] = round(mid + 65.0, 2)
        b["low"] = round(mid - 65.0, 2)
    df = pd.DataFrame(bars)
    m, _ = run_vectorized_replay(df, spec, prof, style="INTRADAY")
    assert m.fee_vetoed_trades > 0

    # extract_live_features computes continuous signed tanh htf_alignment (not binary 0/1)
    tick = TickSnapshot(
        symbol="BTC/USDT",
        price=float(df["close"].iloc[-1]),
        bid=float(df["close"].iloc[-1]) - 1.0,
        ask=float(df["close"].iloc[-1]) + 1.0,
        spread_pips=2.0,
        change_24h_pct=0.5,
        volume_24h=100000.0,
        timestamp=int(time.time()),
        status="LIVE",
        source="BINANCE WS",
    )
    feats_buy, _ = brain_service.extract_live_features(spec, "INTRADAY", df, tick, 0.0, True, direction="BUY")
    feats_sell, _ = brain_service.extract_live_features(spec, "INTRADAY", df, tick, 0.0, True, direction="SELL")
    assert feats_buy["htf_alignment"] != 0.0 and feats_buy["htf_alignment"] != 1.0
    assert feats_buy["htf_alignment"] == pytest.approx(-feats_sell["htf_alignment"], abs=1e-4)

    # Multi-style replay lessons keep style_id active (not dropped)
    rows = []
    for idx, st_val in enumerate(("SCALP", "INTRADAY", "SWING") * 18):
        w = idx % 2 == 0
        rows.append(
            {
                "symbol": "XAUUSD" if idx % 3 else "BTC/USDT",
                "style": st_val,
                "atr_ratio": 0.9 + (idx % 4) * 0.15,
                "adx": 22.0 + (idx % 8),
                "chop": 42.0 + (idx % 9),
                "ewo": 0.2 if w else -0.2,
                "rsi4": 54.0 if w else 70.0,
                "vwap_dist": 0.25 * (idx % 4),
                "relative_vol": 1.1 + (idx % 3) * 0.15,
                "spread_ratio": 0.41 + (idx % 5) * 0.03,
                "news_sentiment": 0.0,
                "utc_hour": 8 + (idx % 10),
                "htf_alignment": 0.65 if w else -0.45,
                "outcome": 1 if w else 0,
                "trade_source": "HISTORICAL_REPLAY",
            }
        )
    fit = worker_fit_meta_filter(rows)
    assert "style_id" not in (fit.get("dropped_features") or [])

    # Pre-schema shadow experiments with trailing_atr_mult < 2.0 are purged even if canonical_param_hash is set
    st_sh = BrainStorage(db_path=str(tmp_path / "def6_shadows.db"), database_url="")
    await st_sh.init()
    try:
        await st_sh.upsert_shadow_experiment(
            {
                "id": "stale-18",
                "symbol": "XAUUSD",
                "style": "INTRADAY",
                "regime": "LOW_VOL",
                "champion_version": 1,
                "challenger_version": 2,
                "status": "RUNNING",
                "canonical_param_hash": "abc123",
                "candidate_profile": {"symbol": "XAUUSD", "style": "INTRADAY", "trailing_atr_mult": 1.8},
            }
        )
        await st_sh.upsert_shadow_experiment(
            {
                "id": "valid-22",
                "symbol": "BTC/USDT",
                "style": "INTRADAY",
                "regime": "LOW_VOL",
                "champion_version": 1,
                "challenger_version": 2,
                "status": "RUNNING",
                "canonical_param_hash": "def456",
                "candidate_profile": {"symbol": "BTC/USDT", "style": "INTRADAY", "trailing_atr_mult": 2.2},
            }
        )
        purged_sh = await st_sh.purge_pre_schema_shadow_experiments()
        assert purged_sh == 1
        remaining_sh = await st_sh.load_shadow_experiments(limit=20)
        assert [e["id"] for e in remaining_sh] == ["valid-22"]
    finally:
        await st_sh.close()


def test_defect7_audit_report_copy_matches_v2_stack() -> None:
    txt = audit_report.generate_audit_report_text()
    assert "Yahoo Finance ile Forex canlı" not in txt
    assert "10x–20x" not in txt
    assert "ProcessPoolExecutor" in txt
    assert "<= 5x" in txt
    assert "+1.35R" in txt
