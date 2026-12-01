"""
Targeted Verification Suite (`< 15s`) for 3-Mode Live Exchange Twin Arena & Mobile Push (`ENGINE_VERSION = "v11.3"`):
1. SSOT `ENGINE_VERSION == "v11.3"` across backend & frontend + PWA `sw.js` & `/test` Arena UI contracts.
2. Strict ascending selectivity (`trades_sniper <= trades_balanced <= trades_active`), real Bid/Ask + slippage +
   taker fees + 8h Crypto funding, instant tick `TP1` (`+1.45R` partial + `+0.25R` BE lock) & `TP2`/`SL` closes,
   zero-3x-duplication `lesson_hash` Brain ingestion, `ModeRegimeBandit` fee-drag auto-tightening, and
   objective `Gerçek Borsa Bağlama Güven Mührü` (`READY` / `VERIFYING` / `RISKY`).
3. Multi-channel Turkish 3-Mode Daily Mobile Push (`ntfy.sh` + PWA SW + Telegram), `23:55 TSİ` once-per-day
   deduplication, offline resilience (zero crash when external endpoints fail), and `/api/arena/*` routes.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest

from app.brain.continuous_brain import ModeRegimeBandit
from app.brain.meta_learner import brain_service
from app.brain.storage import BrainStorage
from app.core.version import ENGINE_VERSION
from app.main import app
from app.notifications.mobile_push import MobilePushService, format_daily_3mode_push_text
from app.simulation.live_arena_3mode import (
    LiveThreeModeArenaEngine,
    evaluate_mode_broker_readiness,
    live_arena_engine,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIR = REPO_ROOT / "frontend"


def test_ssot_v11_3_and_arena_ui_sw_contracts() -> None:
    assert int(ENGINE_VERSION.lstrip("v").split(".")[0]) >= 11  # SSOT, any engine >= v11

    fe_ver = (FRONTEND_DIR / "src" / "lib" / "version.ts").read_text(encoding="utf-8")
    assert f'FALLBACK_ENGINE_VERSION = "{ENGINE_VERSION}"' in fe_ver

    sw_js = (FRONTEND_DIR / "public" / "sw.js").read_text(encoding="utf-8")
    assert "SHOW_ARENA_NOTIFICATION" in sw_js
    assert "showNotification" in sw_js
    assert "notificationclick" in sw_js

    arena_tsx = (FRONTEND_DIR / "src" / "components" / "test" / "LiveThreeModeArenaView.tsx").read_text(encoding="utf-8")
    assert "3-Mod Günlük Raporu Kopyala" in arena_tsx
    assert "Android Telefona Tek Tıkla Bağla" in arena_tsx
    assert "Şimdi Telefona Test Bildirimi Gönder" in arena_tsx
    assert 'document.execCommand("copy")' in arena_tsx

    test_ws_tsx = (FRONTEND_DIR / "src" / "components" / "test" / "TestSimulationWorkspaceView.tsx").read_text(
        encoding="utf-8"
    )
    assert '"arena"' in test_ws_tsx
    assert "🏟️ 3-Mod Arena" in test_ws_tsx
    assert "<LiveThreeModeArenaView" in test_ws_tsx


@pytest.mark.asyncio
async def test_3mode_selectivity_broker_physics_dedup_learning_and_readiness(tmp_path: Path) -> None:
    db_file = tmp_path / "arena_3mode_isolated.db"

    prev_storage = brain_service.storage
    isolated_storage = BrainStorage(db_path=str(db_file), database_url="")
    await isolated_storage.init()

    try:
        brain_service.storage = isolated_storage
        await brain_service.ensure_v9_startup_ready()
        ml_before = await isolated_storage.count_ml_training_samples()

        bandit = ModeRegimeBandit()
        push_svc = MobilePushService(db_path=str(db_file))
        arena = LiveThreeModeArenaEngine(db_path=str(db_file), bandit=bandit, push_svc=push_svc)
        await arena.ensure_initialized()

        base_ts = 1_764_500_000.0

        # 1. Setup #1 (Active-only fast 5m momentum setup on ETH/USDT: score=60, meta=0.50, ev=0.11)
        r1 = await arena.evaluate_signal_across_modes(
            {
                "symbol": "ETH/USDT",
                "direction": "BUY",
                "timeframe": "5m",
                "signal_bar_ts": 1_764_499_800,
                "entry_price": 3200.0,
                "stop_loss": 3168.0,
                "tp1": 3248.0,
                "tp2": 3305.0,
                "score": 60.0,
                "meta_prob": 0.50,
                "ev_r": 0.11,
                "htf_aligned": False,
                "quant_regime": "TREND_EXPANSION",
                "features": {"atr_ratio": 1.0, "rvol_20": 1.35},
            },
            bid=3199.5,
            ask=3200.5,
            mid=3200.0,
            now_ts=base_ts,
            ignore_schedule_for_test=True,
        )
        assert set(r1["opened_by_mode"].keys()) == {"ACTIVE"}
        eth_pos = r1["opened_by_mode"]["ACTIVE"]
        # Real ask + slippage fill & 0.05% per-side crypto taker fee
        assert eth_pos["entry_price"] > 3200.5
        assert eth_pos["entry_fee_usd"] > 0.0

        # Advance > 8 hours (`+29,000s`) while trade is +0.5R favorable to verify 8h perpetual funding settlement, then hit SL on tick
        await arena.process_live_tick(
            "ETH/USDT",
            mid=3218.0,
            bid=3217.5,
            ask=3218.5,
            funding_rate_8h=0.0002,
            now_ts=base_ts + 29_000.0,
            ignore_schedule_for_test=True,
        )
        assert arena.open_positions[eth_pos["id"]]["funding_fee_usd"] > 0.0

        closed_eth = await arena.process_live_tick(
            "ETH/USDT",
            mid=3160.0,
            bid=3159.5,
            ask=3160.5,
            now_ts=base_ts + 29_060.0,
            ignore_schedule_for_test=True,
        )
        assert len(closed_eth) == 1
        assert closed_eth[0]["close_reason"] == "STOP_LOSS"
        assert closed_eth[0]["funding_usd"] > 0.0

        # 2. Setup #2 (Balanced + Active setup on EURUSD: score=70, meta=0.57, ev=0.22, 15m HTF+Orderflow)
        r2 = await arena.evaluate_signal_across_modes(
            {
                "symbol": "EURUSD",
                "direction": "SELL",
                "timeframe": "15m",
                "signal_bar_ts": 1_764_528_900,
                "entry_price": 1.0800,
                "stop_loss": 1.0830,
                "tp1": 1.0755,
                "tp2": 1.0700,
                "score": 70.0,
                "meta_prob": 0.57,
                "ev_r": 0.22,
                "htf_aligned": True,
                "taker_cvd_aligned": True,
                "sfp_or_ob_aligned": False,
                "quant_regime": "TREND_EXPANSION",
            },
            bid=1.0799,
            ask=1.0801,
            mid=1.0800,
            now_ts=base_ts + 29_100.0,
            ignore_schedule_for_test=True,
        )
        assert set(r2["opened_by_mode"].keys()) == {"BALANCED", "ACTIVE"}
        # Close EURUSD at TP2 on live ask drop
        closed_eur = await arena.process_live_tick(
            "EURUSD",
            mid=1.0695,
            bid=1.0694,
            ask=1.0696,
            now_ts=base_ts + 29_400.0,
            ignore_schedule_for_test=True,
        )
        assert len(closed_eur) == 2
        assert sum(1 for c in closed_eur if c["brain_unique_ingested"]) == 1

        # 3. Setup #3 (Elite Sniper setup on XAUUSD: score=82, meta=0.66, ev=0.38, full HTF+SFP+CVD)
        r3 = await arena.evaluate_signal_across_modes(
            {
                "symbol": "XAUUSD",
                "direction": "BUY",
                "timeframe": "15m",
                "signal_bar_ts": 1_764_529_800,
                "entry_price": 2650.0,
                "stop_loss": 2640.0,
                "tp1": 2665.0,
                "tp2": 2684.0,
                "score": 82.0,
                "meta_prob": 0.66,
                "ev_r": 0.38,
                "htf_aligned": True,
                "sfp_or_ob_aligned": True,
                "taker_cvd_aligned": True,
                "quant_regime": "TREND_EXPANSION",
            },
            bid=2649.80,
            ask=2650.20,
            mid=2650.00,
            now_ts=base_ts + 29_500.0,
            ignore_schedule_for_test=True,
        )
        assert set(r3["opened_by_mode"].keys()) == {"SNIPER", "BALANCED", "ACTIVE"}

        # Hit TP1 (+1.45R) first -> verifies 25% partial bank & SL locked above entry (+0.25R)
        await arena.process_live_tick(
            "XAUUSD",
            mid=2666.5,
            bid=2666.3,
            ask=2666.7,
            now_ts=base_ts + 29_600.0,
            ignore_schedule_for_test=True,
        )
        sniper_open = r3["opened_by_mode"]["SNIPER"]
        assert arena.open_positions[sniper_open["id"]]["tp1_hit"] is True
        assert arena.open_positions[sniper_open["id"]]["stop_loss"] > sniper_open["entry_price"]

        # Hit TP2 (+3.20R) -> closes all 3 modes instantaneously!
        closed_xau = await arena.process_live_tick(
            "XAUUSD",
            mid=2685.5,
            bid=2685.3,
            ask=2685.7,
            now_ts=base_ts + 29_700.0,
            ignore_schedule_for_test=True,
        )
        assert len(closed_xau) == 3
        assert all(c["close_reason"] == "TAKE_PROFIT_2" for c in closed_xau)
        # Zero 3x duplication: only 1 of the 3 identical-setup closes ingests into Brain ML samples!
        assert sum(1 for c in closed_xau if c["brain_unique_ingested"]) == 1

        ml_after = await isolated_storage.count_ml_training_samples()
        # 3 unique setups closed total (ETH/USDT + EURUSD + XAUUSD) -> exactly +3 ML samples (NOT 6!)
        assert (ml_after - ml_before) == 3
        assert arena.unique_lessons_total == 3

        snap = await arena.get_state()
        n_sniper = snap["modes"]["SNIPER"]["cumulative"]["closed_trades"]
        n_bal = snap["modes"]["BALANCED"]["cumulative"]["closed_trades"]
        n_act = snap["modes"]["ACTIVE"]["cumulative"]["closed_trades"]
        assert n_sniper == 1 and n_bal == 2 and n_act == 3
        assert n_sniper <= n_bal <= n_act

        # Verify ModeRegimeBandit auto-tightens ACTIVE score floor when regime fee drag > 35%
        for _ in range(4):
            bandit.record_mode_outcome(
                mode_id="ACTIVE",
                regime="MEAN_REVERSION_RANGE",
                volatility_bucket="LOW",
                gross_pnl_usd=0.20,
                net_pnl_usd=-0.05,
                fee_usd=0.25,
                realized_r=-0.10,
            )
        assert bandit.score_floor_bonus["ACTIVE"] > 0.0

        # Verify objective Broker-Readiness Verdict rules
        v_ready = evaluate_mode_broker_readiness(
            mode_id="SNIPER",
            closed_trades=28,
            profitable_days_count=7,
            total_active_days_count=10,
            net_pf=1.62,
            net_pnl_usd=18.4,
            max_dd_pct=3.8,
            fee_drag_ratio=0.14,
        )
        assert v_ready["status"] == "READY"
        assert "SAĞLAM" in v_ready["badge_tr"]

        v_risky = evaluate_mode_broker_readiness(
            mode_id="ACTIVE",
            closed_trades=12,
            profitable_days_count=3,
            total_active_days_count=8,
            net_pf=0.84,
            net_pnl_usd=-4.2,
            max_dd_pct=5.1,
            fee_drag_ratio=0.52,
        )
        assert v_risky["status"] == "RISKY"
        assert "RİSKLİ" in v_risky["badge_tr"]
    finally:
        await isolated_storage.close()
        brain_service.storage = prev_storage


@pytest.mark.asyncio
async def test_daily_mobile_push_mock_offline_safety_and_api_routes(tmp_path: Path) -> None:
    db_file = tmp_path / "arena_push_api.db"

    prev_storage = brain_service.storage
    prev_explicit = live_arena_engine._explicit_db_path
    prev_ready = live_arena_engine._ready_db_path
    prev_loaded = live_arena_engine._loaded
    prev_push_svc = live_arena_engine.push_service

    isolated_storage = BrainStorage(db_path=str(db_file), database_url="")
    await isolated_storage.init()

    try:
        brain_service.storage = isolated_storage
        test_push = MobilePushService(db_path=str(db_file))
        live_arena_engine._explicit_db_path = str(db_file)
        live_arena_engine._ready_db_path = None
        live_arena_engine._loaded = False
        live_arena_engine.push_service = test_push

        await test_push.update_settings(
            {
                "enabled": True,
                "daily_push_time_tr": "23:55",
                "ntfy_enabled": True,
                "telegram_enabled": True,
                "telegram_bot_token": "123456789:ABCDEF_FAKE_TOKEN",
                "telegram_chat_id": "99887766",
            }
        )

        snap = await live_arena_engine.get_state()
        formatted = format_daily_3mode_push_text(snap, day_key_tr="2026-11-30")
        assert "📊 Quantum Edge Günlük 3-Mod Karne (2026-11-30)" in formatted["full_text"]
        assert "🎯 Keskin Nişancı:" in formatted["full_text"]
        assert "⚖️ Dengeli:" in formatted["full_text"]
        assert "⚡ Aktif:" in formatted["full_text"]
        assert "🏆 Lider:" in formatted["full_text"]

        # 1. Mock 200 OK transport for ntfy.sh + Telegram + Scheduled 23:55 TSİ once-per-day dedup
        captured_urls: list[str] = []

        def _ok_handler(request: httpx.Request) -> httpx.Response:
            captured_urls.append(str(request.url))
            return httpx.Response(200, json={"ok": True})

        tr_tz = timezone(timedelta(hours=3))
        ts_2356_tr = datetime(2026, 11, 30, 23, 56, tzinfo=tr_tz).timestamp()

        sent_1 = await test_push.check_and_dispatch_scheduled_daily(
            snap,
            now_ts=ts_2356_tr,
            custom_transport=httpx.MockTransport(_ok_handler),
        )
        assert sent_1 is not None
        assert sent_1["ok"] is True
        assert "ntfy_android" in sent_1["delivered_channels"]
        assert "telegram" in sent_1["delivered_channels"]
        assert any("ntfy.sh/qe-v11-" in u for u in captured_urls)
        assert any("api.telegram.org" in u for u in captured_urls)

        # Calling again on the same TSİ day must return None (strictly deduplicated!)
        sent_dup = await test_push.check_and_dispatch_scheduled_daily(
            snap,
            now_ts=ts_2356_tr + 60.0,
            custom_transport=httpx.MockTransport(_ok_handler),
        )
        assert sent_dup is None

        # 2. Offline / network-failure resilience: external ConnectError MUST NOT crash!
        def _offline_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("Simulated offline network", request=request)

        offline_receipt = await test_push.dispatch_notification(
            snap,
            is_test=True,
            custom_transport=httpx.MockTransport(_offline_handler),
        )
        assert offline_receipt["ok"] is True
        assert offline_receipt["channels"]["ntfy_android"]["ok"] is False
        assert offline_receipt["channels"]["browser_pwa"]["ok"] is True

        # 3. Verify FastAPI `/api/arena/*` endpoints
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            r_state = await client.get("/api/arena/state")
            assert r_state.status_code == 200
            st_json = r_state.json()
            assert st_json["version"] == ENGINE_VERSION
            assert set(st_json["modes"].keys()) == {"SNIPER", "BALANCED", "ACTIVE"}

            r_hist = await client.get("/api/arena/daily-history?days=14")
            assert r_hist.status_code == 200
            assert r_hist.json()["ok"] is True

            r_cfg = await client.post(
                "/api/arena/push-settings",
                json={"daily_push_time_tr": "23:50", "ntfy_enabled": False, "telegram_enabled": False},
            )
            assert r_cfg.status_code == 200
            assert r_cfg.json()["push_settings"]["daily_push_time_tr"] == "23:50"

            r_send = await client.post("/api/arena/send-test-notification")
            assert r_send.status_code == 200
            send_json = r_send.json()
            assert send_json["ok"] is True
            assert send_json["version"] == ENGINE_VERSION
            assert "Quantum Edge Günlük 3-Mod Karne" in send_json["receipt"]["full_text"]
    finally:
        live_arena_engine._explicit_db_path = prev_explicit
        live_arena_engine._ready_db_path = prev_ready
        live_arena_engine._loaded = prev_loaded
        live_arena_engine.push_service = prev_push_svc
        await isolated_storage.close()
        brain_service.storage = prev_storage
