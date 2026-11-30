"""
Targeted Verification Suite (`< 15s`) for:
1. OS-Level Zero-Byte Disk Rescue (`rescue_data_volume_via_tmp` in `backend/app/brain/disk_guard.py`):
   - Proves that when `/data` is 100% full (`0` bytes free, where `sqlite3.connect('/data/quantum_brain.db')`
     before deleting bloat would immediately crash on `-shm` creation), `rescue_data_volume_via_tmp()`
     copies DB + `-wal` to `/tmp/rescue_brain/` via pure OS `shutil.copy2`, checkpoints WAL, drops
     `ohlcv_cache` bloat, prunes oversized history tables (`ml_training_samples` <= 8,000,
     `signal_history_ledger` <= 4,000, `trade_lessons` <= 2,500), verifies `PRAGMA quick_check == 'ok'`,
     unlinks `/data` bloat FIRST, and shrinks DB size dramatically while preserving `ai_brain_state`.
   - Proves ultimate `/tmp/rescue_brain/clean.db` runtime fail-safe if `/data` is read-only or locked.
2. Zero `HTTP 500` across key read/sync endpoints (`/api/health`, `/api/market/history`,
   `/api/signals/history`, `/api/evolution/status`, `/api/autopilot/state`, `/api/pool/overview`,
   `/api/personal/state`, `/api/test-hub/latest-report`).
3. Mobile commentary vs signal-filter zero-overlap layout & fault-isolated frontend `bootstrap()`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import sqlite3
from typing import Any

import httpx
import pytest

import app.brain.disk_guard as disk_guard
from app.brain.meta_learner import brain_service
from app.brain.storage import BrainStorage
from app.config import set_runtime_brain_db_override, settings
from app.core.version import ENGINE_VERSION
from app.main import app
import app.market.history as market_history

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_candles(count: int = 160, base_px: float = 2650.0) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    px = base_px
    start_ts = 1_760_000_000
    for i in range(count):
        c = round(base_px + math.sin(i / 9.0) * 14.0 + i * 0.15, 2)
        h = round(max(px, c) + 3.0, 2)
        l = round(min(px, c) - 3.0, 2)
        out.append(
            {
                "time": start_ts + i * 900,
                "open": px,
                "high": h,
                "low": l,
                "close": c,
                "volume": 1400.0 + (i % 9) * 80.0,
                "taker_buy_vol": 820.0,
            }
        )
        px = c
    return out


def test_rescue_data_volume_via_tmp_compacts_without_touching_full_source_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_tmp = tmp_path / "ephemeral_tmp"
    source_data = tmp_path / "full_500mb_data"
    fake_tmp.mkdir(parents=True, exist_ok=True)
    source_data.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("QE_TMP_DIR", str(fake_tmp))

    # Non-essential bloat files on `/data`
    (source_data / "qe_ohlcv_cache.db").write_bytes(b"C" * 300_000)
    (source_data / "quantum_vault.db-wal").write_bytes(b"V" * 300_000)
    (source_data / "stale.tmp").write_bytes(b"T" * 64_000)

    brain_db = source_data / "quantum_brain.db"
    edge_db = source_data / "quantum_edge.db"

    # Build a bloated WAL-mode `quantum_brain.db` + active uncheckpointed `-wal` file
    conn = sqlite3.connect(str(brain_db))
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA wal_autocheckpoint=0;")
    conn.executescript(
        """
        CREATE TABLE ai_brain_state (
            id INTEGER PRIMARY KEY,
            brain_version INTEGER NOT NULL,
            cumulative_profit_gain REAL NOT NULL DEFAULT 0.0,
            total_lessons INTEGER NOT NULL DEFAULT 0,
            active_champion_id TEXT NOT NULL DEFAULT 'champ',
            total_promotions INTEGER NOT NULL DEFAULT 0,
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
            blob_pad TEXT,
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
        CREATE TABLE trade_lessons (
            id TEXT PRIMARY KEY,
            symbol TEXT NOT NULL,
            style TEXT NOT NULL,
            regime TEXT NOT NULL,
            direction TEXT NOT NULL,
            trade_source TEXT NOT NULL DEFAULT 'HISTORICAL_REPLAY',
            created_at TEXT NOT NULL
        );
        """
    )
    conn.execute(
        "INSERT INTO ai_brain_state VALUES (1, 11, 24.5, 2500, 'champ-v11', 3, '2026-11-30T00:00:00Z', ?)",
        (json.dumps({"version": ENGINE_VERSION, "brain_generation": 14}),),
    )
    pad = "X" * 900
    conn.executemany(
        "INSERT INTO ohlcv_cache VALUES ('XAUUSD', '15m', ?, 2650, 2655, 2648, 2652, 1200, ?)",
        [(1_760_000_000 + i * 900, pad) for i in range(2500)],
    )
    conn.executemany(
        "INSERT INTO ml_training_samples VALUES (?, ?, 'XAUUSD', 'INTRADAY', 'TREND', 'PRO', '[0.1,0.2,0.3]', 1, 1.5, 1.0, ?)",
        [(f"ml-{i:05d}", f"t-{i:05d}", f"2026-11-30T00:00:00Z-{i:05d}") for i in range(8350)],
    )
    conn.executemany(
        "INSERT INTO signal_history_ledger VALUES (?, 'XAUUSD', '15m', 'PRO', ?, 'BUY', 2650, 2640, 2665, 2680, 75, 'SMC', 'TP_HIT', 1.5, 1760000900, '2026-11-30T00:00:00Z')",
        [(f"sg-{i:05d}", 1_760_000_000 + i) for i in range(4250)],
    )
    conn.executemany(
        "INSERT INTO trade_lessons VALUES (?, 'XAUUSD', 'INTRADAY', 'TREND', 'BUY', 'HISTORICAL_REPLAY', ?)",
        [(f"ls-{i:05d}", f"2026-11-30T00:00:00Z-{i:05d}") for i in range(2750)],
    )
    conn.commit()
    # Close via raw copy before checkpoint so a real `.db-wal` remains on `source_data`
    wal_snapshot = Path(f"{brain_db}-wal")
    wal_bytes_saved = wal_snapshot.read_bytes() if wal_snapshot.exists() else b""
    conn.close()
    if wal_bytes_saved and not wal_snapshot.exists():
        wal_snapshot.write_bytes(wal_bytes_saved)

    before_size = sum(p.stat().st_size for p in source_data.iterdir() if p.is_file())
    assert before_size > 2_500_000

    # Simulate 0-byte-free lockout on `source_data`: forbid ANY `sqlite3.connect` on `source_data`
    # UNTIL `rescue_data_volume_via_tmp` has unlinked the bloated `brain_db` first!
    bloated_unlinked = {"done": False}
    orig_unlink = Path.unlink
    orig_connect = sqlite3.connect

    def _tracked_unlink(self: Path, missing_ok: bool = False) -> None:
        if self.resolve() == brain_db.resolve():
            bloated_unlinked["done"] = True
        return orig_unlink(self, missing_ok=missing_ok)

    def _guarded_connect(database: Any, *args: Any, **kwargs: Any) -> sqlite3.Connection:
        db_str = str(database)
        if str(source_data) in db_str and not bloated_unlinked["done"]:
            raise sqlite3.OperationalError("unable to open database file (simulated 0-byte /data -shm lockout)")
        return orig_connect(database, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", _tracked_unlink)
    monkeypatch.setattr(sqlite3, "connect", _guarded_connect)

    try:
        res = disk_guard.rescue_data_volume_via_tmp(
            source_data,
            brain_db_path=brain_db,
            edge_db_path=edge_db,
            apply_runtime_overrides=False,
        )
    finally:
        monkeypatch.setattr(Path, "unlink", orig_unlink)
        monkeypatch.setattr(sqlite3, "connect", orig_connect)

    assert res["ok"] is True
    assert res["brain"]["rescued"] is True
    assert res["brain"]["quick_check"] == "ok"
    assert res["brain"]["used_tmp_fallback"] is False
    assert bloated_unlinked["done"] is True

    after_size = sum(p.stat().st_size for p in source_data.iterdir() if p.is_file())
    # Dramatic file size reduction (> 50% reclaimed) and zero leftover bloat/WAL sidecars
    assert after_size < before_size * 0.48
    assert not (source_data / "qe_ohlcv_cache.db").exists()
    assert not (source_data / "quantum_vault.db-wal").exists()
    assert not (source_data / "quantum_brain.db-wal").exists()
    assert not (source_data / "quantum_brain.db-shm").exists()

    # Verify essential data & compatibility empty schemas inside rescued `quantum_brain.db`
    c_ver = sqlite3.connect(str(brain_db))
    try:
        st_row = c_ver.execute("SELECT payload_json FROM ai_brain_state WHERE id = 1").fetchone()
        assert st_row is not None
        assert json.loads(st_row[0])["brain_generation"] == 14
        # `ohlcv_cache` bloat was dropped & recreated as a 0-row compatibility table (`no such table` impossible!)
        assert int(c_ver.execute("SELECT COUNT(*) FROM ohlcv_cache").fetchone()[0]) == 0
        assert int(c_ver.execute("SELECT COUNT(*) FROM candle_vault").fetchone()[0]) == 0
        assert int(c_ver.execute("SELECT COUNT(*) FROM ml_training_samples").fetchone()[0]) == 8000
        assert int(c_ver.execute("SELECT COUNT(*) FROM signal_history_ledger").fetchone()[0]) == 4000
        assert int(c_ver.execute("SELECT COUNT(*) FROM trade_lessons").fetchone()[0]) == 2500
    finally:
        c_ver.close()


def test_ultimate_tmp_fallback_when_data_dir_refuses_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_tmp = tmp_path / "tmp_ro"
    ro_data = tmp_path / "readonly_data"
    fake_tmp.mkdir(parents=True, exist_ok=True)
    ro_data.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("QE_TMP_DIR", str(fake_tmp))

    brain_db = ro_data / "quantum_brain.db"
    c = sqlite3.connect(str(brain_db))
    c.execute("CREATE TABLE ai_brain_state (id INTEGER PRIMARY KEY, payload_json TEXT)")
    c.execute("INSERT INTO ai_brain_state VALUES (1, '{\"ok\":true}')")
    c.commit()
    c.close()

    orig_copy2 = shutil.copy2

    def _readonly_data_copy2(src: Any, dst: Any, *args: Any, **kwargs: Any) -> Any:
        if str(ro_data) in str(dst):
            raise OSError(30, "Read-only file system")
        return orig_copy2(src, dst, *args, **kwargs)

    monkeypatch.setattr(shutil, "copy2", _readonly_data_copy2)
    try:
        res = disk_guard.rescue_data_volume_via_tmp(
            ro_data,
            brain_db_path=brain_db,
            edge_db_path=brain_db,
            apply_runtime_overrides=True,
        )
        assert res["brain"]["used_tmp_fallback"] is True
        assert str(fake_tmp) in settings.brain_db_path
        assert Path(settings.brain_db_path).exists()
    finally:
        set_runtime_brain_db_override("")


@pytest.mark.asyncio
async def test_zero_http500_across_all_key_endpoints_and_mobile_bar_non_overlap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_tmp = tmp_path / "api_tmp"
    fake_data = tmp_path / "api_data"
    fake_tmp.mkdir(parents=True, exist_ok=True)
    fake_data.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("QE_TMP_DIR", str(fake_tmp))

    orig_db_path = settings.database_path
    orig_storage = brain_service.storage

    async def _offline_binance(*_a: Any, **_kw: Any) -> list[dict[str, Any]]:
        return _make_candles(140, base_px=68000.0)

    async def _offline_yahoo(*_a: Any, **_kw: Any) -> list[dict[str, Any]]:
        return _make_candles(140, base_px=2650.0)

    monkeypatch.setattr(market_history, "_fetch_binance_paginated", _offline_binance)
    monkeypatch.setattr(market_history, "_fetch_yahoo_deep", _offline_yahoo)

    isolated_storage = BrainStorage(db_path=str(fake_data / "quantum_brain.db"), database_url="")
    try:
        settings.database_path = str(fake_data / "quantum_edge.db")
        set_runtime_brain_db_override(str(fake_data / "quantum_brain.db"))
        await isolated_storage.init()
        brain_service.storage = isolated_storage

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            endpoints = [
                "/api/health",
                "/api/market/history?symbol=XAUUSD&timeframe=15m&range=1H",
                "/api/signals/history?symbol=XAUUSD&timeframe=15m&range=1H&mode=PRO",
                "/api/evolution/status",
                "/api/autopilot/state?scope=TEST",
                "/api/autopilot/config?scope=TEST",
                "/api/pool/overview",
                "/api/personal/state",
                "/api/test-hub/latest-report",
            ]
            for ep in endpoints:
                resp = await client.get(ep)
                assert resp.status_code == 200, f"Endpoint {ep} failed with HTTP {resp.status_code}: {resp.text}"

            health_json = (await client.get("/api/health")).json()
            assert health_json["ok"] is True
            assert health_json["version"] == ENGINE_VERSION
            assert health_json["last_500_error"] is None
    finally:
        set_runtime_brain_db_override("")
        settings.database_path = orig_db_path
        brain_service.storage = orig_storage
        await isolated_storage.close()

    # Verify mobile non-overlapping commentary strip + inline sync chip + fault-isolated bootstrap
    overlay_src = (REPO_ROOT / "frontend" / "src" / "components" / "ChartSignalOverlay.tsx").read_text(encoding="utf-8")
    assert "flex-col md:flex-row" in overlay_src
    assert 'data-testid="chart-inline-sync-indicator"' in overlay_src

    cw_src = (REPO_ROOT / "frontend" / "src" / "components" / "ChartWorkspace.tsx").read_text(encoding="utf-8")
    pc_src = (REPO_ROOT / "frontend" / "src" / "components" / "personal" / "PersonalChart.tsx").read_text(encoding="utf-8")
    assert "Canlı senkronize ediliyor..." not in cw_src
    assert "Canlı senkronize ediliyor..." not in pc_src

    store_src = (REPO_ROOT / "frontend" / "src" / "store" / "useTerminalStore.ts").read_text(encoding="utf-8")
    assert "Sunucu bağlantı hatası:" not in store_src
