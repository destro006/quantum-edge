"""
Targeted Verification Suite (`< 15s`) for Autonomous Hourly Blind-Test & Daily Report (`v11.2`):
1. Enabled by default (`enabled = True`), persisted in `quantum_brain.db`.
2. Leak-free Stage A mining (`t < T_oos_cutoff` with 10-bar Purged Embargo, `synthetic == False` only)
   with SHA-1 `lesson_hash` deduplication (`hourly_lesson_dedup`) so running twice on identical candles
   adds `0` duplicate ML samples and does NOT inflate `Eğitim Turu (#generation)`.
3. Strict `500 MB`-safe rolling SQLite retention (`hourly_blind_runs <= 168`, `daily_blind_reports <= 90`).
4. `/api/test-hub/daily-reports` and `/api/test-hub/auto-hourly/toggle` API + `/test` UI contract.
"""

from __future__ import annotations

import math
from pathlib import Path
import sqlite3
from typing import Any

import httpx
import pytest

from app.backtest.hourly_auto_trainer import (
    HOURLY_TRAINER_DDL,
    MAX_DAILY_REPORTS_ROWS,
    MAX_HOURLY_RUNS_ROWS,
    HourlyAutonomousBlindTrainer,
    hourly_auto_trainer,
)
from app.brain.meta_learner import brain_service
from app.brain.storage import BrainStorage
from app.core.version import ENGINE_VERSION
from app.main import app

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_APP_DIR = REPO_ROOT / "backend" / "app"
FRONTEND_SRC_DIR = REPO_ROOT / "frontend" / "src"


def _make_closed_candles(base_price: float, count: int = 260, start_ts: int = 1_762_000_000) -> list[dict[str, Any]]:
    """Deterministic multi-wave OHLCV + taker buy volume series (+ synthetic tail bar to test filtering)."""
    rows: list[dict[str, Any]] = []
    px = base_price
    for i in range(count):
        wave = math.sin(i / 11.0) * (base_price * 0.0055) + (i * base_price * 0.00020)
        target = base_price + wave
        o = round(px, 4)
        c = round(target, 4)
        span = max(abs(c - o) * 1.70, base_price * 0.0022)
        h = round(max(o, c) + span * 0.55, 4)
        l = round(min(o, c) - span * 0.45, 4)
        vol = 1350.0 + (i % 15) * 110.0
        taker_buy = vol * (0.65 if c >= o else 0.35)
        rows.append(
            {
                "time": start_ts + i * 900,
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "volume": round(vol, 2),
                "taker_buy_base_vol": round(taker_buy, 2),
                "synthetic": False,
            }
        )
        px = c

    # Append a synthetic continuity bar that MUST be ignored by Stage A & Stage B
    rows.append(
        {
            "time": start_ts + count * 900,
            "open": px,
            "high": px * 1.01,
            "low": px * 0.99,
            "close": px,
            "volume": 0.0,
            "synthetic": True,
        }
    )
    return rows


@pytest.mark.asyncio
async def test_default_enabled_dedup_mining_and_zero_lookahead_cycle(tmp_path: Path) -> None:
    assert int(ENGINE_VERSION.lstrip("v").split(".")[0]) >= 11  # SSOT, any engine >= v11
    db_file = tmp_path / "hourly_trainer_isolated.db"

    prev_storage = brain_service.storage
    prev_gen = brain_service.brain_generation
    isolated_storage = BrainStorage(db_path=str(db_file), database_url="")
    await isolated_storage.init()

    try:
        brain_service.storage = isolated_storage
        brain_service.brain_generation = 0
        await brain_service.ensure_v9_startup_ready()

        trainer = HourlyAutonomousBlindTrainer(db_path=str(db_file))
        await trainer.ensure_initialized()
        assert trainer.enabled is True

        from tests.nfi_fixtures import nfi_candles

        candles_map = {  # NFI-X8-compatible regimes so the blind cycle has real setups to learn from
            "XAUUSD": nfi_candles(2650.0, seed=0, count=1400),
            "BTC/USDT": nfi_candles(91000.0, seed=1, count=1400),
        }

        # Run #1: Discovers unseen real closed-candle lessons prior to T_oos_cutoff & runs blind OOS exam
        res1 = await trainer.run_hourly_cycle(
            symbols_override=["XAUUSD", "BTC/USDT"],
            candles_override=candles_map,
            timeframe="15m",
            lookback_days=14,
            allow_network=False,
            trigger_source="TEST_CYCLE_1",
        )
        assert res1["ok"] is True
        assert res1["version"] == ENGINE_VERSION
        assert res1["zero_lookahead_verified"] is True
        assert res1["run"]["new_lessons_learned"] >= 1

        ml_after_1 = await isolated_storage.count_ml_training_samples()
        gen_after_1 = res1["generation"]
        assert ml_after_1 >= 1
        assert gen_after_1 >= 1

        # Run #2 on the EXACT SAME candles: SHA-1 `lesson_hash` dedup must prevent duplicate ML ingestion!
        res2 = await trainer.run_hourly_cycle(
            symbols_override=["XAUUSD", "BTC/USDT"],
            candles_override=candles_map,
            timeframe="15m",
            lookback_days=14,
            allow_network=False,
            trigger_source="TEST_CYCLE_2",
        )
        assert res2["ok"] is True
        assert res2["run"]["new_lessons_learned"] == 0
        assert await isolated_storage.count_ml_training_samples() == ml_after_1
        assert res2["generation"] == gen_after_1

        today_rep = res2["today_report"]
        assert today_rep["runs_completed"] == 2
        assert today_rep["total_new_lessons_today"] == res1["run"]["new_lessons_learned"]
        report_txt = today_rep["daily_copyable_report_text"]
        assert "QUANTUM EDGE — GÜNLÜK OTONOM KÖR TEST & AI RAPORU" in report_txt
        assert f"Motor: {ENGINE_VERSION}" in report_txt
        assert "Bugün 2 Saatlik Kör Test Koştu" in report_txt
    finally:
        await isolated_storage.close()
        brain_service.storage = prev_storage
        brain_service.brain_generation = prev_gen


@pytest.mark.asyncio
async def test_500mb_safe_rolling_retention_caps(tmp_path: Path) -> None:
    db_file = tmp_path / "retention_caps.db"

    conn = sqlite3.connect(str(db_file))
    conn.executescript(HOURLY_TRAINER_DDL)
    for i in range(175):
        conn.execute(
            """
            INSERT INTO hourly_blind_runs (
                run_id, run_ts_utc, run_iso_utc, hour_label_tr, day_key_tr,
                engine_version, generation
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (f"seed-hr-{i:04d}", float(1_700_000_000 + i * 3600), "2025-01-01T00:00:00Z", "03:00 TSİ", "2025-01-01", "v11.2", 1),
        )
    for d in range(96):
        day_str = f"2024-{(d // 28) + 1:02d}-{(d % 28) + 1:02d}"
        conn.execute(
            """
            INSERT OR REPLACE INTO daily_blind_reports (
                day_key_tr, updated_at, engine_version, generation, runs_completed, daily_copyable_report_text
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (day_str, "2024-06-01T00:00:00Z", "v11.2", 1, 1, "seed"),
        )
    conn.commit()
    conn.close()

    prev_storage = brain_service.storage
    isolated_storage = BrainStorage(db_path=str(db_file), database_url="")
    await isolated_storage.init()
    try:
        brain_service.storage = isolated_storage
        trainer = HourlyAutonomousBlindTrainer(db_path=str(db_file))
        await trainer.run_hourly_cycle(
            symbols_override=["XAUUSD"],
            candles_override={"XAUUSD": _make_closed_candles(2650.0, count=220)},
            allow_network=False,
        )

        verify_conn = sqlite3.connect(str(db_file))
        hourly_cnt = verify_conn.execute("SELECT COUNT(*) FROM hourly_blind_runs").fetchone()[0]
        daily_cnt = verify_conn.execute("SELECT COUNT(*) FROM daily_blind_reports").fetchone()[0]
        verify_conn.close()

        assert hourly_cnt == MAX_HOURLY_RUNS_ROWS == 168
        assert daily_cnt == MAX_DAILY_REPORTS_ROWS == 90
    finally:
        await isolated_storage.close()
        brain_service.storage = prev_storage


@pytest.mark.asyncio
async def test_daily_reports_and_toggle_endpoints_and_ui_contract(tmp_path: Path) -> None:
    db_file = tmp_path / "api_hourly_state.db"

    prev_storage = brain_service.storage
    prev_explicit = hourly_auto_trainer._explicit_db_path
    prev_ready = hourly_auto_trainer._ready_db_path
    prev_loaded = hourly_auto_trainer._state_loaded

    isolated_storage = BrainStorage(db_path=str(db_file), database_url="")
    await isolated_storage.init()
    try:
        brain_service.storage = isolated_storage
        hourly_auto_trainer._explicit_db_path = str(db_file)
        hourly_auto_trainer._ready_db_path = None
        hourly_auto_trainer._state_loaded = False

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            r_get = await client.get("/api/test-hub/daily-reports?days=14")
            assert r_get.status_code == 200
            body = r_get.json()
            assert body["ok"] is True
            assert body["version"] == ENGINE_VERSION
            assert body["scheduler_state"]["enabled"] is True
            assert "QUANTUM EDGE — GÜNLÜK OTONOM KÖR TEST & AI RAPORU" in body["today_report"]["daily_copyable_report_text"]

            r_pause = await client.post("/api/test-hub/auto-hourly/toggle", json={"enabled": False})
            assert r_pause.status_code == 200
            paused = r_pause.json()
            assert paused["scheduler_state"]["enabled"] is False
            assert "DURAKLATILDI" in paused["today_report"]["daily_copyable_report_text"]

            r_resume = await client.post("/api/test-hub/auto-hourly/toggle", json={"enabled": True})
            assert r_resume.status_code == 200
            resumed = r_resume.json()
            assert resumed["scheduler_state"]["enabled"] is True
            assert "AKTİF" in resumed["today_report"]["daily_copyable_report_text"]
    finally:
        hourly_auto_trainer._explicit_db_path = prev_explicit
        hourly_auto_trainer._ready_db_path = prev_ready
        hourly_auto_trainer._state_loaded = prev_loaded
        await isolated_storage.close()
        brain_service.storage = prev_storage

    # Verify FastAPI lifespan wiring & `/test` DailyAutonomousReportCard UI contracts
    main_py = (BACKEND_APP_DIR / "main.py").read_text(encoding="utf-8")
    assert "background_hourly_blind_trainer_loop" in main_py
    assert '"hourly_blind_trainer"' in main_py

    daily_card = (FRONTEND_SRC_DIR / "components" / "test" / "DailyAutonomousReportCard.tsx").read_text(encoding="utf-8")
    assert "GÜNLÜK RAPORU KOPYALA" in daily_card
    assert "Günlük Rapor Kopyalandı!" in daily_card
    assert 'document.execCommand("copy")' in daily_card
    assert "Şimdi Koştur" in daily_card

    lab_view = (FRONTEND_SRC_DIR / "components" / "test" / "BacktestLabView.tsx").read_text(encoding="utf-8")
    assert "<DailyAutonomousReportCard" in lab_view
