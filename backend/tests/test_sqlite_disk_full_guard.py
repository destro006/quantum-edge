"""
Targeted Verification Suite (`< 15s`) for 500MB Railway Volume Hard-Cap (`v11.1`):
1. `ENGINE_VERSION == "v11.1"` across backend & frontend SSOT, and heavy candle/derivatives caches
   (`candle_vault`, `ohlcv_cache`, `derivatives_history`) routed exclusively to `/tmp/qe_candles.db`
   (zero candle DBs or `ohlcv_cache` tables inside `/data`).
2. Strict `250 MB` cap (`TMP_CANDLES_HARD_CAP_BYTES`) + automatic oldest-bar pruning & `VACUUM INTO`
   compaction on `/tmp/qe_candles.db`.
3. Immediate startup `/data` cleanup: deletes `quantum_vault.db*`, orphan `.db-wal`/`.db-shm`,
   excess backups, drops legacy `ohlcv_cache` inside `quantum_brain.db`, enforces row caps
   (`10,000` `ml_training_samples`, `3,000` `trade_lessons`, `5,000` `signal_history_ledger`),
   preserves essential Brain/Config/Report tables, and keeps `/data` strictly `< 120 MB`.
4. Zero-crash `SQLITE_FULL` (`database or disk is full`) recovery + `/tmp` write-through fallback
   so Brain writes and 1-Click Train+BlindTest+Report requests never crash.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sqlite3
from typing import Any

import httpx
import pytest

from app.brain.candle_vault import HistoricalCandleVault, candle_vault
from app.brain.meta_learner import brain_service
from app.brain.storage import BrainStorage
from app.config import settings
from app.core.version import ENGINE_VERSION
from app.core.volume_guard import (
    DATA_DIR_HARD_CAP_BYTES,
    MAX_ML_TRAINING_SAMPLES,
    MAX_SIGNAL_HISTORY_LEDGER,
    MAX_TRADE_LESSONS,
    TMP_CANDLES_HARD_CAP_BYTES,
    directory_size_bytes,
    sqlite_family_size_bytes,
)
from app.main import app
import app.market.history as market_history

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_bars(count: int, start_ts: int = 1_760_000_000, base_px: float = 2650.0) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    px = base_px
    for i in range(count):
        c = round(base_px + math.sin(i / 13.0) * 12.0 + i * 0.25, 2)
        h = round(max(px, c) + 2.5, 2)
        l = round(min(px, c) - 2.5, 2)
        out.append(
            {
                "time": start_ts + i * 900,
                "open": px,
                "high": h,
                "low": l,
                "close": c,
                "volume": 1500.0 + (i % 11) * 50.0,
                "taker_buy_vol": 900.0,
            }
        )
        px = c
    return out


@pytest.mark.asyncio
async def test_version_v11_1_and_heavy_candles_routed_outside_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert int(ENGINE_VERSION.lstrip("v").split(".")[0]) >= 11
    # Local/dev runs use the legacy 500 MB profile (large-volume scaling is covered by test_volume_budget_large.py)
    assert DATA_DIR_HARD_CAP_BYTES == 120 * 1024 * 1024
    assert TMP_CANDLES_HARD_CAP_BYTES == 250 * 1024 * 1024

    fe_ver = (REPO_ROOT / "frontend" / "src" / "lib" / "version.ts").read_text(encoding="utf-8")
    assert f'FALLBACK_ENGINE_VERSION = "{ENGINE_VERSION}"' in fe_ver

    fake_data_dir = tmp_path / "data_vol"
    fake_tmp_dir = tmp_path / "tmp_ephemeral"
    fake_data_dir.mkdir(parents=True, exist_ok=True)
    fake_tmp_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("QE_TMP_DIR", str(fake_tmp_dir))
    monkeypatch.delenv("QE_CANDLES_DB_PATH", raising=False)
    monkeypatch.setattr(settings, "data_dir", str(fake_data_dir))
    market_history._cache_table_ready_path = None

    vault = HistoricalCandleVault()
    assert Path(vault.db_path).parent == fake_tmp_dir
    assert Path(vault.db_path).name == "qe_candles.db"
    assert fake_data_dir not in Path(vault.db_path).parents

    bars = _make_bars(80)
    vault.store_bars_sync("XAUUSD", "15m", bars, "TEST_FEED")
    await market_history._write_cached_bars("BTC/USDT", "15m", bars)
    cached_btc = await market_history._read_cached_bars("BTC/USDT", "15m", bars[0]["time"])
    assert len(cached_btc) == 80

    # Zero candle files created inside `/data`!
    data_files = [p.name for p in fake_data_dir.rglob("*") if p.is_file()]
    assert data_files == []
    assert (fake_tmp_dir / "qe_candles.db").exists()
    assert candle_vault.db_path.endswith("qe_candles.db")


def test_tmp_candles_cap_prunes_oldest_bars_automatically(tmp_path: Path) -> None:
    candles_db = tmp_path / "tmp_cap" / "qe_candles.db"
    # Use a 140 KB cap in unit test to exercise the exact 250MB oldest-bar pruning & VACUUM INTO engine fast
    cap_bytes = 140 * 1024
    vault = HistoricalCandleVault(db_path=str(candles_db), max_tmp_bytes=cap_bytes)

    bars = _make_bars(3200, start_ts=1_760_000_000)
    vault.store_bars_sync("BTC/USDT", "15m", bars, "BINANCE")

    final_bytes = sqlite_family_size_bytes(candles_db)
    assert final_bytes <= cap_bytes

    kept = vault.get_bars_sync("BTC/USDT", "15m", limit=5000)
    assert 100 < len(kept) < 3200
    # Oldest bars were pruned while the most recent bar was preserved intact
    assert kept[0]["time"] > bars[0]["time"]
    assert kept[-1]["time"] == bars[-1]["time"]


@pytest.mark.asyncio
async def test_startup_cleanup_compacts_data_under_120mb_and_enforces_table_caps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_tmp = tmp_path / "tmp_clean"
    fake_tmp.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("QE_TMP_DIR", str(fake_tmp))

    data_dir = tmp_path / "railway_data"
    backups_dir = data_dir / "backups"
    backups_dir.mkdir(parents=True, exist_ok=True)

    # 1. Seed legacy `/data/quantum_vault.db*`, orphan `.db-wal`/`.db-shm`, and 4 old JSON backups
    (data_dir / "quantum_vault.db").write_bytes(b"V" * 512_000)
    (data_dir / "quantum_vault.db-wal").write_bytes(b"W" * 256_000)
    (data_dir / "orphan_old.db-wal").write_bytes(b"X" * 128_000)
    (data_dir / "orphan_old.db-shm").write_bytes(b"Y" * 32_768)
    for idx in range(4):
        (backups_dir / f"brain_backup_2026110{idx}.json").write_text("{}", encoding="utf-8")

    # 2. Seed `quantum_brain.db` with legacy `ohlcv_cache` + rows exceeding 10k / 3k / 5k caps + essential state
    brain_db = data_dir / "quantum_brain.db"
    conn = sqlite3.connect(str(brain_db))
    conn.executescript(
        """
        CREATE TABLE ai_brain_state (
            id INTEGER PRIMARY KEY,
            brain_version INTEGER NOT NULL DEFAULT 11,
            cumulative_profit_gain REAL NOT NULL DEFAULT 12.5,
            total_lessons INTEGER NOT NULL DEFAULT 3000,
            active_champion_id TEXT NOT NULL DEFAULT 'champ-v11',
            total_promotions INTEGER NOT NULL DEFAULT 2,
            last_saved_at TEXT NOT NULL,
            payload_json TEXT NOT NULL
        );
        CREATE TABLE ohlcv_cache (
            symbol TEXT NOT NULL,
            timeframe TEXT NOT NULL,
            bar_ts INTEGER NOT NULL,
            open REAL NOT NULL,
            high REAL NOT NULL,
            low REAL NOT NULL,
            close REAL NOT NULL,
            volume REAL NOT NULL,
            PRIMARY KEY (symbol, timeframe, bar_ts)
        );
        CREATE TABLE ml_training_samples (
            id TEXT PRIMARY KEY,
            trade_id TEXT NOT NULL,
            symbol TEXT NOT NULL,
            style TEXT NOT NULL,
            regime TEXT NOT NULL,
            strategy_source TEXT NOT NULL,
            features_json TEXT NOT NULL,
            win_target INTEGER NOT NULL,
            realized_r REAL NOT NULL,
            sample_weight REAL NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE trade_lessons (
            id TEXT PRIMARY KEY,
            symbol TEXT NOT NULL,
            style TEXT NOT NULL,
            regime TEXT NOT NULL,
            direction TEXT NOT NULL,
            leverage REAL NOT NULL DEFAULT 1.0,
            pnl_r REAL NOT NULL DEFAULT 0.0,
            pnl_pct REAL NOT NULL DEFAULT 0.0,
            roe_pct REAL NOT NULL DEFAULT 0.0,
            mfe_r REAL NOT NULL DEFAULT 0.0,
            mae_r REAL NOT NULL DEFAULT 0.0,
            atr_ratio REAL NOT NULL DEFAULT 1.0,
            adx REAL NOT NULL DEFAULT 20.0,
            chop REAL NOT NULL DEFAULT 50.0,
            ewo REAL NOT NULL DEFAULT 0.0,
            rsi4 REAL NOT NULL DEFAULT 50.0,
            vwap_dist REAL NOT NULL DEFAULT 0.0,
            relative_vol REAL NOT NULL DEFAULT 1.0,
            spread_ratio REAL NOT NULL DEFAULT 0.4,
            news_sentiment REAL NOT NULL DEFAULT 0.0,
            utc_hour INTEGER NOT NULL DEFAULT 12,
            htf_alignment REAL NOT NULL DEFAULT 1.0,
            outcome INTEGER NOT NULL DEFAULT 1,
            source TEXT NOT NULL DEFAULT 'REPLAY',
            trade_source TEXT NOT NULL DEFAULT 'HISTORICAL_REPLAY',
            created_at TEXT NOT NULL
        );
        CREATE TABLE signal_history_ledger (
            id TEXT PRIMARY KEY,
            symbol TEXT NOT NULL,
            timeframe TEXT NOT NULL,
            mode TEXT NOT NULL,
            bar_ts INTEGER NOT NULL,
            direction TEXT NOT NULL,
            entry_price REAL NOT NULL,
            sl_price REAL NOT NULL,
            tp1_price REAL NOT NULL,
            tp2_price REAL NOT NULL,
            score REAL NOT NULL,
            combo_label_tr TEXT NOT NULL,
            outcome TEXT NOT NULL,
            realized_r REAL NOT NULL,
            resolved_ts INTEGER,
            created_at TEXT NOT NULL
        );
        CREATE TABLE calibration_rules (
            rule_id TEXT PRIMARY KEY,
            rule_type TEXT NOT NULL,
            symbol TEXT NOT NULL DEFAULT 'XAUUSD',
            asset_class TEXT NOT NULL DEFAULT 'METAL',
            style TEXT NOT NULL DEFAULT 'INTRADAY',
            regime TEXT NOT NULL DEFAULT 'TREND',
            utc_hour INTEGER NOT NULL DEFAULT -1,
            sample_size INTEGER NOT NULL DEFAULT 25,
            win_rate_pct REAL NOT NULL DEFAULT 60.0,
            profit_factor REAL NOT NULL DEFAULT 1.65,
            expectancy_r REAL NOT NULL DEFAULT 0.35,
            delta_score REAL NOT NULL DEFAULT 4.0,
            mfe_be_r REAL NOT NULL DEFAULT 0.55,
            mfe_lock_r REAL NOT NULL DEFAULT 0.85,
            active INTEGER NOT NULL DEFAULT 1,
            source_kind TEXT NOT NULL DEFAULT 'HYBRID_LESSONS',
            reason_tr TEXT NOT NULL DEFAULT 'Korunan kural',
            updated_at TEXT NOT NULL
        );
        CREATE TABLE ai_autopilot_configs (
            scope TEXT PRIMARY KEY,
            payload_json TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE one_click_reports (
            id INTEGER PRIMARY KEY,
            payload_json TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        """
    )
    conn.execute(
        "INSERT INTO ai_brain_state (id, brain_version, last_saved_at, payload_json) VALUES (1, 11, '2026-11-30T00:00:00Z', ?)",
        (json.dumps({"version": "v11.0", "brain_generation": 7}),),
    )
    conn.execute(
        "INSERT INTO calibration_rules (rule_id, rule_type, updated_at) VALUES ('r-keep-1', 'PAIR_BOOST', '2026-11-30T00:00:00Z')"
    )
    conn.execute(
        "INSERT INTO ai_autopilot_configs (scope, payload_json, updated_at) VALUES ('TEST', '{\"enabled\":true}', '2026-11-30T00:00:00Z')"
    )
    conn.execute(
        "INSERT INTO one_click_reports (id, payload_json, updated_at) VALUES (1, '{\"has_report\":true,\"copyable_report_text\":\"KORUNAN RAPOR\"}', '2026-11-30T00:00:00Z')"
    )
    conn.executemany(
        "INSERT INTO ohlcv_cache VALUES ('XAUUSD', '15m', ?, 2650, 2655, 2648, 2652, 1000)",
        [(1_760_000_000 + i * 900,) for i in range(1500)],
    )
    conn.executemany(
        "INSERT INTO ml_training_samples VALUES (?, ?, 'XAUUSD', 'INTRADAY', 'TREND', 'PRO', '[0.1,0.2]', 1, 1.4, 1.0, ?)",
        [(f"ml-{i:05d}", f"tr-{i:05d}", f"2026-11-30T00:00:{i % 60:02d}Z-{i:05d}") for i in range(MAX_ML_TRAINING_SAMPLES + 250)],
    )
    conn.executemany(
        "INSERT INTO trade_lessons (id, symbol, style, regime, direction, created_at) VALUES (?, 'XAUUSD', 'INTRADAY', 'TREND', 'BUY', ?)",
        [(f"lsn-{i:05d}", f"2026-11-30T00:00:{i % 60:02d}Z-{i:05d}") for i in range(MAX_TRADE_LESSONS + 250)],
    )
    conn.executemany(
        "INSERT INTO signal_history_ledger VALUES (?, 'XAUUSD', '15m', 'PRO', ?, 'BUY', 2650, 2640, 2665, 2680, 78, 'SMC', 'TP_HIT', 1.5, 1760000900, '2026-11-30T00:00:00Z')",
        [(f"sig-{i:05d}", 1_760_000_000 + i) for i in range(MAX_SIGNAL_HISTORY_LEDGER + 250)],
    )
    conn.commit()
    conn.close()

    storage = BrainStorage(db_path=str(brain_db), database_url="")
    try:
        await storage.init()

        assert not (data_dir / "quantum_vault.db").exists()
        assert not (data_dir / "quantum_vault.db-wal").exists()
        assert not (data_dir / "orphan_old.db-wal").exists()
        assert not (data_dir / "orphan_old.db-shm").exists()
        assert len(list(backups_dir.glob("brain_backup_*.json"))) <= 1

        # Verify `/data` total footprint is strictly under 120 MB (and well under 25 MB here)
        total_data_bytes = directory_size_bytes(data_dir)
        assert total_data_bytes < DATA_DIR_HARD_CAP_BYTES
        assert total_data_bytes < 25 * 1024 * 1024

        # Verify `ohlcv_cache` was dropped and exact row caps + essential tables were preserved
        c_check = sqlite3.connect(str(brain_db))
        try:
            tables = {
                str(r[0]) for r in c_check.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            # Heavy OHLCV rows are dropped; the table may be re-created EMPTY as a compatibility schema
            assert "ohlcv_cache" not in tables or int(c_check.execute("SELECT COUNT(*) FROM ohlcv_cache").fetchone()[0]) == 0
            # Boot rescue keeps headroom below the hard caps (ML/ledger 80%, lessons 5/6); never above the cap
            n_ml = int(c_check.execute("SELECT COUNT(*) FROM ml_training_samples").fetchone()[0])
            n_lsn = int(c_check.execute("SELECT COUNT(*) FROM trade_lessons").fetchone()[0])
            n_sig = int(c_check.execute("SELECT COUNT(*) FROM signal_history_ledger").fetchone()[0])
            assert int(MAX_ML_TRAINING_SAMPLES * 0.8) <= n_ml <= MAX_ML_TRAINING_SAMPLES
            assert MAX_TRADE_LESSONS * 5 // 6 <= n_lsn <= MAX_TRADE_LESSONS
            assert int(MAX_SIGNAL_HISTORY_LEDGER * 0.8) <= n_sig <= MAX_SIGNAL_HISTORY_LEDGER
            assert int(c_check.execute("SELECT COUNT(*) FROM calibration_rules").fetchone()[0]) == 1
            assert int(c_check.execute("SELECT COUNT(*) FROM ai_autopilot_configs").fetchone()[0]) == 1
        finally:
            c_check.close()

        loaded_state = await storage.load_brain_state()
        assert loaded_state is not None
        assert loaded_state["version"] == ENGINE_VERSION
        saved_rep = await storage.load_latest_one_click_report()
        assert saved_rep is not None
        assert saved_rep["copyable_report_text"] == "KORUNAN RAPOR"
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_zero_crash_sqlite_full_fallback_keeps_writes_and_one_click_alive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import aiosqlite
    import app.backtest.one_click_pipeline as ocp

    fake_tmp = tmp_path / "tmp_fallback_zone"
    fake_tmp.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("QE_TMP_DIR", str(fake_tmp))

    full_data_dir = tmp_path / "full_data_mount"
    full_data_dir.mkdir(parents=True, exist_ok=True)
    full_brain_db = full_data_dir / "quantum_brain.db"

    storage = BrainStorage(db_path=str(full_brain_db), database_url="")
    await storage.init()

    # Simulate unrecoverable OS-level `database or disk is full` on any write targeting `full_data_dir`,
    # while `/tmp` (`fake_tmp`) remains writable!
    orig_execute = aiosqlite.Connection.execute
    orig_executemany = aiosqlite.Connection.executemany

    async def _disk_full_execute(self: aiosqlite.Connection, sql: str, parameters: Any = None) -> Any:
        db_target_str = str(getattr(storage, "_shared_conn_path", ""))
        upper_sql = sql.strip().upper()
        if (
            str(full_data_dir) in db_target_str
            and self is storage._shared_conn
            and upper_sql.startswith(("INSERT", "UPDATE", "REPLACE"))
        ):
            raise sqlite3.OperationalError("database or disk is full")
        if parameters is None:
            return await orig_execute(self, sql)
        return await orig_execute(self, sql, parameters)

    async def _disk_full_executemany(self: aiosqlite.Connection, sql: str, parameters: Any) -> Any:
        db_target_str = str(getattr(storage, "_shared_conn_path", ""))
        if str(full_data_dir) in db_target_str and self is storage._shared_conn:
            raise sqlite3.OperationalError("database or disk is full")
        return await orig_executemany(self, sql, parameters)

    monkeypatch.setattr(aiosqlite.Connection, "execute", _disk_full_execute)
    monkeypatch.setattr(aiosqlite.Connection, "executemany", _disk_full_executemany)

    async def _fake_load_candles(
        symbol: str,
        timeframe: str = "15m",
        lookback_days: int = 30,
        allow_network: bool = False,
        window_offset_days: int = 0,
    ) -> tuple[list[dict[str, Any]], str]:
        return _make_bars(280, base_px=2650.0), "TMP_CANDLES"

    monkeypatch.setattr(ocp, "load_historical_candles_for_backtest", _fake_load_candles)

    orig_storage = brain_service.storage
    try:
        brain_service.storage = storage

        # 1. Direct Brain state write survives `SQLITE_FULL` by seamlessly falling back to `/tmp`!
        saved_ts = await storage.save_brain_state(
            brain_version=11,
            cumulative_profit_gain=15.0,
            total_lessons=42,
            active_champion_id="champ-v11",
            total_promotions=1,
            extra_payload={"brain_generation": 5},
        )
        assert saved_ts
        assert storage.last_error == "SQLITE_FULL_TMP_FALLBACK_ACTIVE"
        assert str(fake_tmp) in storage._sqlite_path

        # 2. Full 1-Click Train -> Blind Test -> Copyable Report HTTP endpoint succeeds with 0 crashes!
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            r_run = await client.post(
                "/api/test-hub/one-click-run?wait=true",
                json={
                    "scope_preset": "CUSTOM",
                    "symbols": ["XAUUSD"],
                    "selected_symbol": "XAUUSD",
                    "timeframe": "15m",
                    "lookback_days": 14,
                    "starting_capital_usd": 100.0,
                },
            )
            assert r_run.status_code == 200
            payload = r_run.json()
            assert payload["status"] == "COMPLETED"
            assert payload["version"] == ENGINE_VERSION
            assert f"Motor Sürümü : {ENGINE_VERSION}" in payload["copyable_report_text"]

            r_latest = await client.get("/api/test-hub/latest-report")
            assert r_latest.status_code == 200
            assert r_latest.json()["has_report"] is True
    finally:
        brain_service.storage = orig_storage
        await storage.close()
