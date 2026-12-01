"""End-to-End Verification for Unified `/test` Cockpit & Closed-Loop AI Self-Training Engine."""

from __future__ import annotations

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
from app.models import PillarBreakdown, SignalRecord, TickSnapshot
from app.services.auto_stream import auto_stream
from app.simulation.test_workspace import test_workspace_service


def _build_mock_ticks() -> dict[str, TickSnapshot]:
    now_ts = int(time.time())
    base_quotes = {
        "BTC/USDT": (94000.0, 93998.0, 94002.0, 1.85, "LIVE", True),
        "ETH/USDT": (3250.0, 3249.5, 3250.5, 2.10, "LIVE", True),
        "SOL/USDT": (188.50, 188.45, 188.55, 3.40, "LIVE", True),
        "XAUUSD": (3653.49, 3653.30, 3653.68, 0.42, "MARKET_CLOSED", False),
        "EURUSD": (1.0845, 1.0844, 1.0846, -0.15, "MARKET_CLOSED", False),
    }
    out: dict[str, TickSnapshot] = {}
    for sym, spec in INSTRUMENTS.items():
        if sym in base_quotes:
            px, bid, ask, chg, status, m_open = base_quotes[sym]
        else:
            is_crypto = spec.asset_class == "CRYPTO"
            px = 100.0
            bid = 99.98
            ask = 100.02
            chg = 0.5
            status = "LIVE" if is_crypto else "MARKET_CLOSED"
            m_open = is_crypto
        out[sym] = TickSnapshot(
            symbol=sym,
            price=px,
            bid=bid,
            ask=ask,
            spread_pips=1.2,
            change_24h_pct=chg,
            volume_24h=1_500_000.0,
            timestamp=now_ts,
            source="BINANCE WS" if spec.asset_class == "CRYPTO" else "SWISSQUOTE SPOT",
            status=status,
            market_open=m_open,
            status_label_tr="🟢 CANLI" if m_open else "🌙 Piyasa Kapalı",
            reopens_at_tr="" if m_open else "Pazar 01:00 TSİ",
        )
    return out


def _make_signal(
    sig_id: str,
    symbol: str,
    asset_class: str,
    engine_key: str,
    confidence: int,
    entry_low: float,
    entry_high: float,
    stop_loss: float,
    tp1: float,
    tp2: float,
    tp3: float,
    rr_ratio: float,
) -> SignalRecord:
    return SignalRecord(
        id=sig_id,
        symbol=symbol,
        display_name=symbol,
        asset_class=asset_class,  # type: ignore[arg-type]
        engine_key=engine_key,
        timeframe="5m",
        style="SCALP",
        htf_bias="BULLISH",
        direction="BUY",
        status="QUALIFIED",
        confidence=confidence,
        pillars=PillarBreakdown(
            technical_score=80.0,
            momentum_score=76.0,
            ai_sentiment_score=70.0,
            rr_spread_score=78.0,
            weighted_total=float(confidence),
        ),
        entry_low=entry_low,
        entry_high=entry_high,
        stop_loss=stop_loss,
        sl_pct=1.0,
        tp1=tp1,
        tp2=tp2,
        tp3=tp3,
        rr_ratio=rr_ratio,
        spread_pips=1.0,
        pattern_name="Squeeze Breakout",
        ai_news_check="CLEAR",
        ai_provider="LOCAL_QUANT",
        reasoning="Institutional momentum breakout",
        can_execute=True,
        active_regime="STRONG_TREND",
        created_at="2026-11-28T09:00:00+00:00",
    )


@pytest.mark.asyncio
async def test_closed_loop_ai_training_from_test_trades(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "database_url", "")
    monkeypatch.setattr(settings, "data_dir", str(tmp_path))
    isolated_storage = BrainStorage()
    await isolated_storage.init()

    orig_storage = brain_service.storage
    orig_svc_storage = test_workspace_service._explicit_storage
    orig_cfg_cache = test_workspace_service._config_cache
    orig_rules = dict(signal_learner._calibration_rules)

    brain_service.storage = isolated_storage
    test_workspace_service._explicit_storage = isolated_storage
    test_workspace_service._config_cache = None
    test_workspace_service._cooldowns.clear()
    test_workspace_service._counterfactual_watchers.clear()
    signal_learner._calibration_rules = {}

    tick_map = _build_mock_ticks()

    async def _mock_get_latest_tick(sym: str) -> TickSnapshot:
        return tick_map[sym]

    monkeypatch.setattr(market_feed, "get_latest_tick", _mock_get_latest_tick)
    monkeypatch.setattr(market_feed, "latest_ticks", lambda: list(tick_map.values()))
    monkeypatch.setattr(
        "app.simulation.test_workspace.is_symbol_market_open",
        lambda sym: bool(tick_map[sym].market_open),
    )

    try:
        await brain_service.initialize()
        initial_lessons = int(brain_service.total_lessons)
        initial_ml_samples = await isolated_storage.count_ml_training_samples()

        # ------------------------------------------------------------------
        # 1. Entry Snapshot Persistence + Human-Like MTM (+0.55R SL Tighten -> TP1 30% -> TP2 Close -> ML Lesson)
        # ------------------------------------------------------------------
        t_win = await test_workspace_service.place_order(
            symbol="BTC/USDT",
            direction="BUY",
            timeframe="5m",
            entry_price_override=94000.0,
            stop_loss=93500.0,
            tp1=94800.0,
            tp2=95400.0,
            budget_usd=25.0,
            leverage_override=3.0,
            strategy_source="MANUAL",
            entry_context_override={"confluence_score": 76.0, "regime": "STRONG_TREND", "adx": 31.0},
        )
        assert t_win["status"] == "OPEN"
        assert isinstance(t_win["entry_context"], dict)
        assert t_win["entry_context"]["confluence_score"] == 76.0
        assert t_win["initial_risk_usd"] > 0

        # Step A: Advance to +0.60R (94300) -> v9+ exit physics: NO premature stop tighten below TP1
        await test_workspace_service.mark_to_market(price_map={"BTC/USDT": 94300.0}, now_ts=time.time() + 30)
        open_after_half = await isolated_storage.load_test_workspace_trades(status="OPEN")
        win_open = next(x for x in open_after_half if x["id"] == t_win["id"])
        assert win_open["sl_tightened_half"] is False
        assert win_open["stop_loss"] == pytest.approx(93500.0)
        assert win_open["mfe_r"] >= 0.55

        # Step B: Hit TP1 (94850) -> 30% partial profit banked + SL locked above entry (+0.12R)
        await test_workspace_service.mark_to_market(price_map={"BTC/USDT": 94850.0}, now_ts=time.time() + 90)
        open_after_tp1 = await isolated_storage.load_test_workspace_trades(status="OPEN")
        win_tp1 = next(x for x in open_after_tp1 if x["id"] == t_win["id"])
        assert win_tp1["tp1_hit"] is True
        assert win_tp1["breakeven_armed"] is True
        assert win_tp1["stop_loss"] > 94000.0
        assert win_tp1["quantity"] < win_tp1["initial_quantity"]

        # Step C: Hit TP2 (95450) -> Full close + Mandatory Closed-Loop Brain Training!
        t0_close = time.perf_counter()
        await test_workspace_service.mark_to_market(price_map={"BTC/USDT": 95450.0}, now_ts=time.time() + 180)
        close_ms = (time.perf_counter() - t0_close) * 1000.0
        assert close_ms < 500.0

        await brain_service.wait_pending_ml_tasks()

        closed_rows = await isolated_storage.load_test_workspace_trades(status="CLOSED")
        win_closed = next(x for x in closed_rows if x["id"] == t_win["id"])
        assert win_closed["brain_trained"] is True
        assert "🧬 Ders #" in win_closed["ai_lesson_tr"]
        assert "BTC/USDT" in win_closed["ai_lesson_tr"]
        assert int(brain_service.total_lessons) == initial_lessons + 1
        assert await isolated_storage.count_ml_training_samples() == initial_ml_samples + 1

        ml_samples = await isolated_storage.load_ml_training_samples(limit=5)
        assert ml_samples[0]["trade_id"] == t_win["id"]
        assert ml_samples[0]["win_target"] == 1
        assert ml_samples[0]["sample_weight"] == pytest.approx(0.9)

        # ------------------------------------------------------------------
        # 2. Anti-Noise Weighting (Low-Confluence MANUAL = 0.5x) + Post-SL Counterfactual Watcher
        # ------------------------------------------------------------------
        t_loss = await test_workspace_service.place_order(
            symbol="SOL/USDT",
            direction="BUY",
            timeframe="5m",
            entry_price_override=188.50,
            stop_loss=186.50,
            tp1=191.80,
            tp2=194.50,
            budget_usd=20.0,
            leverage_override=3.0,
            strategy_source="MANUAL",
            entry_context_override={"confluence_score": 32.0, "regime": "LOW_VOL", "adx": 15.0},
        )
        await test_workspace_service.mark_to_market(price_map={"SOL/USDT": 189.34}, now_ts=time.time() + 60)
        await test_workspace_service.mark_to_market(price_map={"SOL/USDT": 186.40}, now_ts=time.time() + 200)
        await brain_service.wait_pending_ml_tasks()

        ml_samples_after_loss = await isolated_storage.load_ml_training_samples(limit=5)
        loss_sample = next(s for s in ml_samples_after_loss if s["trade_id"] == t_loss["id"])
        assert loss_sample["win_target"] == 0
        assert loss_sample["sample_weight"] == pytest.approx(0.5)
        assert t_loss["id"] in test_workspace_service._counterfactual_watchers

        # Counterfactual price rebounds straight to original TP1 (192.00) -> STOP_TOO_TIGHT_WICKED!
        resolved_cf = await test_workspace_service.evaluate_counterfactual_watchers(
            price_map={"SOL/USDT": 192.00},
            now_ts=time.time() + 900,
        )
        assert len(resolved_cf) == 1
        assert resolved_cf[0]["verdict"] == "STOP_TOO_TIGHT_WICKED"
        assert "RULE:TEST_STOP_BUFFER:SOL/USDT:LOW_VOL" in signal_learner._calibration_rules

        # ------------------------------------------------------------------
        # 3. Human-Like Autonomous AI_TRADER: Opens on Live Crypto, Skips Closed Weekend XAUUSD
        # ------------------------------------------------------------------
        await test_workspace_service.update_config(
            {
                "autonomous_enabled": True,
                # This section covers the legacy NFI entry path; Supertrend 4h has its own suite
                "autonomous_engine": "NFI_V12",
                "autonomous_mode_preset": "ACTIVE",
                "autonomous_stake_usd": 20.0,
                "autonomous_scope": "ALL_LIVE",
                "max_open_test_positions": 4,
            }
        )
        auto_stream.active_signals[("ETH/USDT", "SCALP")] = _make_signal(
            sig_id="sig-eth-live",
            symbol="ETH/USDT",
            asset_class="CRYPTO",
            engine_key="crypto",
            confidence=74,
            entry_low=3248.0,
            entry_high=3252.0,
            stop_loss=3215.0,
            tp1=3305.0,
            tp2=3345.0,
            tp3=3390.0,
            rr_ratio=2.15,
        )
        auto_stream.active_signals[("XAUUSD", "SCALP")] = _make_signal(
            sig_id="sig-xau-closed",
            symbol="XAUUSD",
            asset_class="COMMODITIES",
            engine_key="gold_smc",
            confidence=88,
            entry_low=3652.0,
            entry_high=3655.0,
            stop_loss=3635.0,
            tp1=3685.0,
            tp2=3710.0,
            tp3=3740.0,
            rr_ratio=2.40,
        )

        # The live stream signals are treated as already approved upstream by the v12 NFI core
        from tests.nfi_fixtures import approve_upstream_nfi_entry

        approve_upstream_nfi_entry(monkeypatch)
        await test_workspace_service.tick_autoloop()
        open_auto = await isolated_storage.load_test_workspace_trades(status="OPEN")
        auto_syms = {t["symbol"] for t in open_auto}
        assert "ETH/USDT" in auto_syms
        assert "XAUUSD" not in auto_syms
        eth_pos = next(t for t in open_auto if t["symbol"] == "ETH/USDT")
        assert eth_pos["strategy_source"] == "AI_TRADER"

        # ------------------------------------------------------------------
        # 4. Unified `/api/test-workspace/state` & `/api/evolution/status` + Strict 3-Workspace Isolation
        # ------------------------------------------------------------------
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r_test = await client.get("/api/test-workspace/state")
            assert r_test.status_code == 200
            st_json = r_test.json()
            assert len(st_json["instruments"]) == 17
            assert st_json["instruments"][0]["market_open"] is True
            assert st_json["ai_training_telemetry"]["total_lessons"] == brain_service.total_lessons
            assert st_json["ai_training_telemetry"]["ml_samples"] >= 2
            assert st_json["ai_training_telemetry"]["active_rules_count"] >= 1

            r_evo = await client.get("/api/evolution/status")
            assert r_evo.status_code == 200
            evo_json = r_evo.json()
            assert evo_json["total_lessons"] == st_json["ai_training_telemetry"]["total_lessons"]
            assert evo_json["active_calibration_rules_count"] == st_json["ai_training_telemetry"]["active_rules_count"]

            r_pro = await client.get("/api/execution/state?scope=PRO")
            assert r_pro.status_code == 200
            assert len(r_pro.json()["open_positions"]) == 0

            r_pers = await client.get("/api/personal/state")
            assert r_pers.status_code == 200
            pers_open = r_pers.json().get("open_trades") or []
            assert all(str(p.get("broker", "")).upper() != "TEST_SIM" for p in pers_open)

        # Resetting `/test` wallet clears test_workspace_trades while preserving 100% of Brain v8 learned ML samples!
        lessons_before_reset = int(brain_service.total_lessons)
        ml_before_reset = await isolated_storage.count_ml_training_samples()
        await test_workspace_service.reset_account(100.0)
        assert int(brain_service.total_lessons) == lessons_before_reset
        assert await isolated_storage.count_ml_training_samples() == ml_before_reset
    finally:
        brain_service.storage = orig_storage
        test_workspace_service._explicit_storage = orig_svc_storage
        test_workspace_service._config_cache = orig_cfg_cache
        signal_learner._calibration_rules = orig_rules
        await isolated_storage.close()
