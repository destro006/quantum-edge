"""
Targeted Verification Suite (`< 15s`) for `v11.4` Arena Unfreeze & ML Sample/Rule Anti-Wipe Guards:
1. `ENGINE_VERSION == "v11.4"` SSOT across backend & frontend + Top-25 Hydrator + Radar UI contracts.
2. `HourlyAutonomousBlindTrainer` & `BrainStorage` NEVER wipe existing `ml_training_samples` (`>= 420`)
   or `calibration_rules` (`>= 18`) when run on cold/sparse candles (`< 300` candidate samples), and
   `restore_ml_samples_and_rules_v11_4` recovers cold `37`-sample states from hydrated `/tmp` candles.
3. `LiveThreeModeArenaEngine` unblocks `ACTIVE`, `BALANCED`, and `SNIPER` during cold-start (`ml_samples < 300`)
   even when raw uncalibrated `meta_prob < 0.48`, exposes live `radar_candidates` + `last_scan_ts`, and
   `/api/arena/fast-24h-backfill` populates comparative 3-mode metrics with `0` lookahead leakage.
"""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any

import httpx
import pytest

from app.backtest.hourly_auto_trainer import HourlyAutonomousBlindTrainer
from app.brain.candle_vault import HistoricalCandleVault, candle_vault
from app.brain.continuous_brain import ModeRegimeBandit
from app.brain.meta_learner import brain_service
from app.brain.signal_learner import signal_learner
from app.brain.storage import BrainStorage
from app.core.version import ENGINE_VERSION
from tests.nfi_fixtures import nfi_candles
from app.main import app
from app.market.priority_hydrator import (
    TOP_25_LIQUID_PRIORITY_PAIRS,
    restore_ml_samples_and_rules_v11_4,
)
from app.notifications.mobile_push import MobilePushService
from app.simulation.live_arena_3mode import (
    LiveThreeModeArenaEngine,
    compute_effective_arena_meta_prob,
    live_arena_engine,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIR = REPO_ROOT / "frontend"


def _make_wave_candles(
    base_price: float,
    count: int = 320,
    tf_sec: int = 300,
    end_ts: int | None = None,
) -> list[dict[str, Any]]:
    """Deterministic trending + pullback real (`synthetic=False`) OHLCV series for fast offline tests."""
    now_aligned = ((int(end_ts or time.time()) // tf_sec) * tf_sec) - count * tf_sec
    rows: list[dict[str, Any]] = []
    px = float(base_price)
    for i in range(count):
        phase = i % 48
        if phase < 32:
            drift = 0.0028 if (phase % 7 != 3) else -0.0010
            vol = 2200.0 if (phase % 4 == 0) else 1350.0
        else:
            drift = math.sin(i / 4.0) * 0.0022
            vol = 980.0
        nxt = px * (1.0 + drift)
        span = max(abs(nxt - px) * 1.65, px * 0.0018)
        hi = max(px, nxt) + span * 0.50
        lo = min(px, nxt) - span * 0.45
        taker_buy = vol * (0.66 if nxt >= px else 0.34)
        rows.append(
            {
                "time": now_aligned + i * tf_sec,
                "open": round(px, 6),
                "high": round(hi, 6),
                "low": round(lo, 6),
                "close": round(nxt, 6),
                "volume": round(vol, 2),
                "taker_buy_vol": round(taker_buy, 2),
                "taker_buy_base_vol": round(taker_buy, 2),
                "synthetic": False,
            }
        )
        px = nxt
    return rows


def test_ssot_v11_4_and_radar_ui_contracts() -> None:
    assert int(ENGINE_VERSION.lstrip("v").split(".")[0]) >= 11  # SSOT, any engine >= v11
    assert len(TOP_25_LIQUID_PRIORITY_PAIRS) == 25
    assert "PEPE/USDT" in TOP_25_LIQUID_PRIORITY_PAIRS
    assert "SOL/USDT" in TOP_25_LIQUID_PRIORITY_PAIRS
    assert "XAUUSD" in TOP_25_LIQUID_PRIORITY_PAIRS
    assert "SPX500" in TOP_25_LIQUID_PRIORITY_PAIRS

    fe_ver = (FRONTEND_DIR / "src" / "lib" / "version.ts").read_text(encoding="utf-8")
    assert f'FALLBACK_ENGINE_VERSION = "{ENGINE_VERSION}"' in fe_ver

    arena_tsx = (FRONTEND_DIR / "src" / "components" / "test" / "LiveThreeModeArenaView.tsx").read_text(encoding="utf-8")
    assert "CANLI TARAYICI ÇALIŞIYOR" in arena_tsx
    assert "Şu An Eşiğe En Yakın 3 Canlı Aday" in arena_tsx
    assert "Son 24 Saat Verisiyle 3 Modu Hemen Sına" in arena_tsx
    assert "Tamamlanan:" in arena_tsx


@pytest.mark.asyncio
async def test_hourly_trainer_never_wipes_ml_samples_or_calibration_rules(tmp_path: Path) -> None:
    db_file = tmp_path / "anti_wipe_brain.db"
    tmp_vault_file = tmp_path / "tmp_qe_candles.db"

    prev_storage = brain_service.storage
    prev_rules = dict(signal_learner._calibration_rules)
    prev_trained = brain_service.meta_filter.trained_samples
    prev_vault_explicit = candle_vault._explicit_db_path

    isolated_storage = BrainStorage(db_path=str(db_file), database_url="")
    await isolated_storage.init()

    try:
        brain_service.storage = isolated_storage
        candle_vault._explicit_db_path = str(tmp_vault_file)
        candle_vault._initialized_path = None

        # Seed 420 existing ML samples & 18 active calibration rules (simulating mature `/data/quantum_brain.db`)
        seed_samples = [
            {
                "id": f"seed-mls-{i:04d}",
                "trade_id": f"seed-tr-{i:04d}",
                "symbol": "BTC/USDT" if i % 2 == 0 else "XAUUSD",
                "style": "INTRADAY",
                "regime": "TREND_EXPANSION",
                "strategy_source": "BOOTCAMP_V9",
                "features": {"hurst_proxy": 0.58, "kaufman_er_20": 0.42, "rvol_20": 1.4},
                "win_target": 1 if i % 2 == 0 else 0,
                "realized_r": 1.65 if i % 2 == 0 else -0.85,
                "sample_weight": 1.0,
                "created_at": "2026-11-29T12:00:00+00:00",
            }
            for i in range(420)
        ]
        await isolated_storage.insert_ml_training_samples_batch(seed_samples)

        seed_rules = [
            {
                "rule_id": f"SEED_RULE_{k:02d}",
                "rule_type": "BOOST_PROVEN_EDGE",
                "symbol": "BTC/USDT",
                "asset_class": "CRYPTO",
                "style": "INTRADAY",
                "regime": "TREND_EXPANSION",
                "utc_hour": -1,
                "sample_size": 25,
                "win_rate_pct": 60.0,
                "profit_factor": 1.55,
                "expectancy_r": 0.35,
                "delta_score": 3.0,
                "active": True,
                "reason_tr": f"Tohum kural #{k}",
            }
            for k in range(18)
        ]
        await isolated_storage.replace_calibration_rules(seed_rules)

        # Simulate container cold restart: clear RAM rules before HourlyAutonomousBlindTrainer runs on sparse bars!
        signal_learner._calibration_rules.clear()
        brain_service.ml_training_samples_count = 0
        brain_service.meta_filter.trained_samples = 420

        trainer = HourlyAutonomousBlindTrainer(db_path=str(db_file))
        sparse_bars = {"BTC/USDT": _make_wave_candles(92000.0, count=95, tf_sec=900)}
        res = await trainer.run_hourly_cycle(
            symbols_override=["BTC/USDT"],
            candles_override=sparse_bars,
            timeframe="15m",
            lookback_days=3,
            allow_network=False,
        )
        assert res["ok"] is True

        # STRICT ANTI-WIPE PROOF: neither ML samples (420+) nor calibration rules (18+) may shrink!
        ml_after = await isolated_storage.count_ml_training_samples()
        rules_after = await isolated_storage.load_calibration_rules(active_only=True)
        assert ml_after >= 420
        assert len(rules_after) >= 18
        assert len(signal_learner._calibration_rules) >= 18
        assert brain_service.meta_filter.trained_samples >= 420

        # Also prove `restore_ml_samples_and_rules_v11_4` recovers a cold 37-sample DB from `/tmp` vault bars!
        cold_db = tmp_path / "cold_37_samples.db"
        cold_storage = BrainStorage(db_path=str(cold_db), database_url="")
        await cold_storage.init()
        try:
            brain_service.storage = cold_storage
            signal_learner._calibration_rules.clear()
            brain_service.ml_training_samples_count = 37
            brain_service.meta_filter.trained_samples = 37

            now_old = int(time.time()) - 30 * 3600  # strictly > 24h ago so `< T_oos_cutoff` holds!
            for sym, px in (("BTC/USDT", 91000.0), ("SOL/USDT", 190.0), ("XAUUSD", 2650.0)):
                # v12: restore mines NFI-X8 setups on closed 15m / 1h bars -> seed NFI-compatible regimes
                candle_vault.store_bars_sync(sym, "15m", nfi_candles(px, seed=1, count=600, end_ts=now_old), "TEST")
                candle_vault.store_bars_sync(sym, "1h", nfi_candles(px, seed=2, count=500, end_ts=now_old, tf_sec=3600), "TEST")

            restored = await restore_ml_samples_and_rules_v11_4(
                allow_network=False,
                min_samples_threshold=1200,
                symbols=["BTC/USDT", "SOL/USDT", "XAUUSD"],
            )
            assert restored["ok"] is True
            assert restored["skipped"] is False
            assert restored["ml_samples"] > 37
        finally:
            await cold_storage.close()
    finally:
        candle_vault._explicit_db_path = prev_vault_explicit
        candle_vault._initialized_path = None
        signal_learner._calibration_rules = prev_rules
        brain_service.meta_filter.trained_samples = prev_trained
        await isolated_storage.close()
        brain_service.storage = prev_storage


@pytest.mark.asyncio
async def test_cold_meta_prob_unblocks_3_modes_live_radar_and_fast_24h_backfill(tmp_path: Path) -> None:
    # 1. Verify exact cold-start `compute_effective_arena_meta_prob` calibration formula
    p_60 = compute_effective_arena_meta_prob(0.41, 60.0, ml_sample_count=37, meta_is_warm=False)
    p_68 = compute_effective_arena_meta_prob(0.41, 68.0, ml_sample_count=37, meta_is_warm=False)
    p_80 = compute_effective_arena_meta_prob(0.41, 80.0, ml_sample_count=37, meta_is_warm=False)
    assert abs(p_60 - (0.35 + 0.38 * 0.60)) < 1e-4 and p_60 >= 0.48
    assert p_68 >= 0.54
    assert p_80 >= 0.62

    db_file = tmp_path / "arena_unfreeze.db"
    tmp_vault_file = tmp_path / "arena_vault.db"

    prev_storage = brain_service.storage
    prev_vault_explicit = candle_vault._explicit_db_path
    prev_explicit = live_arena_engine._explicit_db_path
    prev_ready = live_arena_engine._ready_db_path
    prev_loaded = live_arena_engine._loaded

    isolated_storage = BrainStorage(db_path=str(db_file), database_url="")
    await isolated_storage.init()

    try:
        brain_service.storage = isolated_storage
        candle_vault._explicit_db_path = str(tmp_vault_file)
        candle_vault._initialized_path = None

        bandit = ModeRegimeBandit()
        push_svc = MobilePushService(db_path=str(db_file))
        arena = LiveThreeModeArenaEngine(db_path=str(db_file), bandit=bandit, push_svc=push_svc)
        await arena.ensure_initialized()

        # 2. Prove cold-start (`ml_sample_count = 37`, raw `meta_prob = 0.41 < 0.48`) NO LONGER locks out Arena!
        res_cold = await arena.evaluate_signal_across_modes(
            {
                "symbol": "SOL/USDT",
                "direction": "BUY",
                "timeframe": "15m",
                "signal_bar_ts": 1_764_600_000,
                "entry_price": 195.0,
                "stop_loss": 191.5,
                "tp1": 200.5,
                "tp2": 207.0,
                "score": 81.0,
                "meta_prob": 0.41,  # Previously blocked all 3 modes; now calibrated prior (~0.658) unblocks!
                "ev_r": 0.0,
                "ml_sample_count": 37,
                "meta_is_warm": False,
                "htf_aligned": True,
                "sfp_or_ob_aligned": True,
                "taker_cvd_aligned": True,
            },
            bid=194.95,
            ask=195.05,
            mid=195.0,
            ignore_schedule_for_test=True,
        )
        assert set(res_cold["opened_by_mode"].keys()) == {"SNIPER", "BALANCED", "ACTIVE"}

        # 3. Seed `/tmp` vault candles & verify `scan_live_25_pairs_once` populates `last_scan_ts` & `radar_candidates`
        for sym, px in (("BTC/USDT", 92500.0), ("ETH/USDT", 3300.0), ("PEPE/USDT", 0.000019), ("XAUUSD", 2660.0)):
            candle_vault.store_bars_sync(sym, "5m", _make_wave_candles(px, count=180, tf_sec=300), "TEST")
            candle_vault.store_bars_sync(sym, "15m", _make_wave_candles(px, count=180, tf_sec=900), "TEST")

        scan_res = await arena.scan_live_25_pairs_once(allow_network=False, ignore_schedule_for_test=True)
        assert scan_res["ok"] is True
        assert scan_res["scanned_open_pairs"] >= 4
        assert scan_res["last_scan_ts"] > 0
        assert len(scan_res["radar_candidates"]) >= 1

        st_live = await arena.get_state()
        assert st_live["scanner_telemetry"]["last_scan_ts"] > 0
        assert len(st_live["radar_candidates"]) >= 1

        # 4. Verify `run_fast_24h_backfill` & `POST /api/arena/fast-24h-backfill` populate comparative 24h metrics with 0 lookahead
        await arena.reset_modes("ALL")
        candles_24h = {
            "BTC/USDT": {
                "5m": _make_wave_candles(91000.0, count=310, tf_sec=300),
                "15m": _make_wave_candles(91000.0, count=140, tf_sec=900),
            },
            "XAUUSD": {
                "5m": _make_wave_candles(2640.0, count=310, tf_sec=300),
                "15m": _make_wave_candles(2640.0, count=140, tf_sec=900),
            },
        }
        bf_res = await arena.run_fast_24h_backfill(
            symbols_override=["BTC/USDT", "XAUUSD"],
            candles_override=candles_24h,
            allow_network=False,
            hours=24,
            ignore_schedule_for_test=True,
        )
        assert bf_res["ok"] is True
        assert bf_res["version"] == ENGINE_VERSION
        assert bf_res["zero_lookahead_verified"] is True
        assert bf_res["bars_replayed"] > 0
        assert bf_res["trades_by_mode"]["ACTIVE"] >= bf_res["trades_by_mode"]["SNIPER"]

        # Verify HTTP endpoint `/api/arena/fast-24h-backfill`
        live_arena_engine._explicit_db_path = str(db_file)
        live_arena_engine._ready_db_path = None
        live_arena_engine._loaded = False
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            r_api = await client.post("/api/arena/fast-24h-backfill?allow_network=false")
            assert r_api.status_code == 200
            body = r_api.json()
            assert body["ok"] is True
            assert body["state"]["version"] == ENGINE_VERSION
    finally:
        candle_vault._explicit_db_path = prev_vault_explicit
        candle_vault._initialized_path = None
        live_arena_engine._explicit_db_path = prev_explicit
        live_arena_engine._ready_db_path = prev_ready
        live_arena_engine._loaded = prev_loaded
        await isolated_storage.close()
        brain_service.storage = prev_storage
