"""
Targeted Verification Suite (`< 15s`) for:
1. System-Wide Single Source of Truth (`SSOT`) Versioning (`ENGINE_VERSION = "v11.0"`),
   Startup DB Auto-Sync (`ai_brain_state.version`), Zero Generation-Decimal Concatenation,
   and API Version Unity across `/api/system/version`, `/api/evolution/status`,
   `/api/simulation/state`, and `/api/test-hub/latest-report`.
2. 1-Click `EĞİT ➔ KÖR TEST ➔ KOPYALANABİLİR RAPOR` Atomic Pipeline (`/api/test-hub/one-click-run`)
   with strict `0-bar` Zero-Lookahead training/OOS separation and SQLite report persistence.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import sqlite3
from typing import Any

import httpx
import pytest

from app.brain.meta_learner import brain_service
from app.brain.storage import BrainStorage
from app.core.version import (
    ENGINE_VERSION,
    build_system_version_payload,
    format_engine_cycle_label_tr,
    make_backtest_job_id,
)
from app.main import app

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_APP_DIR = REPO_ROOT / "backend" / "app"
FRONTEND_SRC_DIR = REPO_ROOT / "frontend" / "src"


def _make_trending_candles(base_price: float, count: int = 380, start_ts: int = 1_760_000_000) -> list[dict[str, Any]]:
    """Deterministic multi-wave OHLCV + taker buy volume series for fast offline 1-click pipeline tests."""
    rows: list[dict[str, Any]] = []
    px = base_price
    for i in range(count):
        wave = math.sin(i / 14.0) * (base_price * 0.0045) + (i * base_price * 0.00018)
        target = base_price + wave
        o = round(px, 4)
        c = round(target, 4)
        span = max(abs(c - o) * 1.65, base_price * 0.0018)
        h = round(max(o, c) + span * 0.55, 4)
        l = round(min(o, c) - span * 0.45, 4)
        vol = 1200.0 + (i % 17) * 95.0
        taker_buy = vol * (0.64 if c >= o else 0.36)
        rows.append(
            {
                "time": start_ts + i * 900,
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "volume": round(vol, 2),
                "taker_buy_base_vol": round(taker_buy, 2),
            }
        )
        px = c
    return rows


def test_ssot_version_constants_and_repo_hygiene() -> None:
    assert int(ENGINE_VERSION.lstrip("v").split(".")[0]) >= 11  # SSOT, any engine >= v11
    badge = format_engine_cycle_label_tr(9)
    assert badge == f"Motor: {ENGINE_VERSION} · Eğitim Turu: #9"
    # Strictly forbid concatenating generation as a decimal onto version (`v10.9` / `v11.1.9`)
    assert "v10.9" not in badge
    assert f"{ENGINE_VERSION}.9" not in badge

    jid = make_backtest_job_id("a1b2c3d4")
    assert jid == f"bt-{ENGINE_VERSION.replace('.', '_')}-a1b2c3d4"
    assert "bt-qv9" not in jid

    payload = build_system_version_payload(12)
    assert payload["version"] == ENGINE_VERSION
    assert payload["engine_version"] == ENGINE_VERSION
    assert payload["generation"] == 12
    assert payload["display_badge_tr"] == f"Motor: {ENGINE_VERSION} · Eğitim Turu: #12"

    fe_version_ts = (FRONTEND_SRC_DIR / "lib" / "version.ts").read_text(encoding="utf-8")
    assert f'FALLBACK_ENGINE_VERSION = "{ENGINE_VERSION}"' in fe_version_ts

    # Verify zero stale `bt-qv9` or decimal `f"v10.{` / `f"v9.{` concatenations remain in backend/app
    forbidden_patterns = [
        re.compile(r"bt-qv9"),
        re.compile(r'f"v(?:9|10|11)\.\{'),
    ]
    for py_file in BACKEND_APP_DIR.rglob("*.py"):
        src = py_file.read_text(encoding="utf-8")
        for pat in forbidden_patterns:
            assert not pat.search(src), f"Forbidden legacy version pattern `{pat.pattern}` found in {py_file}"

    # Verify frontend 1-Click card + cross-platform clipboard + collapsed advanced accordion
    card_tsx = (FRONTEND_SRC_DIR / "components" / "test" / "OneClickTestCommandCard.tsx").read_text(encoding="utf-8")
    assert "navigator.clipboard" in card_tsx
    assert 'document.execCommand("copy")' in card_tsx
    assert "TEK TIKLA EĞİT, KÖR TESTİ BAŞLAT" in card_tsx
    assert "SON DURUM RAPORUNU KOPYALA" in card_tsx
    assert "Rapor Kopyalandı!" in card_tsx

    lab_tsx = (FRONTEND_SRC_DIR / "components" / "test" / "BacktestLabView.tsx").read_text(encoding="utf-8")
    assert "<OneClickTestCommandCard" in lab_tsx
    assert "Gelişmiş Test" in lab_tsx


@pytest.mark.asyncio
async def test_db_version_auto_sync_and_api_version_unity(tmp_path: Path) -> None:
    db_file = tmp_path / "test_ssot_brain.db"

    # Seed an outdated SQLite row with `"version": "v9"` to prove startup auto-sync overwrites stale DB labels
    conn = sqlite3.connect(str(db_file))
    conn.execute(
        """
        CREATE TABLE ai_brain_state (
            id INTEGER PRIMARY KEY,
            brain_version INTEGER NOT NULL DEFAULT 1,
            cumulative_profit_gain REAL NOT NULL DEFAULT 0.0,
            total_lessons INTEGER NOT NULL DEFAULT 0,
            active_champion_id TEXT NOT NULL DEFAULT 'champ-v1',
            total_promotions INTEGER NOT NULL DEFAULT 0,
            last_saved_at TEXT NOT NULL,
            payload_json TEXT NOT NULL DEFAULT '{}'
        )
        """
    )
    conn.execute(
        """
        INSERT INTO ai_brain_state (id, brain_version, last_saved_at, payload_json)
        VALUES (1, 9, '2026-01-01T00:00:00Z', ?)
        """,
        (json.dumps({"version": "v9", "engine_version": "v9", "brain_generation": 4}),),
    )
    conn.commit()
    conn.close()

    isolated_storage = BrainStorage(db_path=str(db_file), database_url="")
    await isolated_storage.init()
    loaded = await isolated_storage.load_brain_state()
    assert loaded is not None
    assert loaded["version"] == ENGINE_VERSION
    assert loaded["engine_version"] == ENGINE_VERSION

    # Also verify raw SQLite row was physically migrated on init()
    raw_conn = sqlite3.connect(str(db_file))
    raw_row = raw_conn.execute("SELECT payload_json FROM ai_brain_state WHERE id = 1").fetchone()
    raw_conn.close()
    assert raw_row is not None
    assert json.loads(raw_row[0])["version"] == ENGINE_VERSION

    orig_storage = brain_service.storage
    try:
        brain_service.storage = isolated_storage
        await brain_service.ensure_v9_startup_ready()

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            r_ver = await client.get("/api/system/version")
            r_evo = await client.get("/api/evolution/status")
            r_sim = await client.get("/api/simulation/state")
            r_rep = await client.get("/api/test-hub/latest-report")

        assert r_ver.status_code == 200
        assert r_evo.status_code == 200
        assert r_sim.status_code == 200
        assert r_rep.status_code == 200

        assert r_ver.json()["version"] == ENGINE_VERSION
        assert r_evo.json()["version"] == ENGINE_VERSION
        assert r_sim.json()["version"] == ENGINE_VERSION
        assert r_rep.json()["version"] == ENGINE_VERSION
    finally:
        await isolated_storage._close_shared_sqlite()
        brain_service.storage = orig_storage


@pytest.mark.asyncio
async def test_one_click_pipeline_zero_lookahead_and_copyable_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.backtest.one_click_pipeline as ocp

    db_file = tmp_path / "test_one_click_pipeline.db"
    isolated_storage = BrainStorage(db_path=str(db_file), database_url="")
    await isolated_storage.init()

    async def _fake_load_candles(
        symbol: str,
        timeframe: str = "15m",
        lookback_days: int = 30,
        allow_network: bool = False,
        window_offset_days: int = 0,
    ) -> tuple[list[dict[str, Any]], str]:
        base = 2650.0 if "XAU" in symbol else 68000.0
        return _make_trending_candles(base_price=base, count=360), "TEST_VAULT"

    monkeypatch.setattr(ocp, "load_historical_candles_for_backtest", _fake_load_candles)

    orig_storage = brain_service.storage
    prev_gen = int(getattr(brain_service, "brain_generation", 1))
    try:
        brain_service.storage = isolated_storage
        await brain_service.ensure_v9_startup_ready()

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            resp = await client.post(
                "/api/test-hub/one-click-run?wait=true",
                json={
                    "scope_preset": "CUSTOM",
                    "symbols": ["XAUUSD", "BTC/USDT"],
                    "selected_symbol": "XAUUSD",
                    "timeframe": "15m",
                    "lookback_days": 14,
                    "starting_capital_usd": 100.0,
                },
            )
            assert resp.status_code == 200
            data = resp.json()

            assert data["status"] == "COMPLETED"
            assert data["has_report"] is True
            assert data["version"] == ENGINE_VERSION
            assert data["engine_version"] == ENGINE_VERSION
            assert str(data["job_id"]).startswith(f"bt-{ENGINE_VERSION.replace('.', '_')}-")
            assert data["zero_lookahead_verified"] is True
            assert int(data["generation"]) >= 1

            # Zero-lookahead OOS proof: every blind test trade must enter at or after `t_oos_cutoff`
            t_cutoff = int(data["t_oos_cutoff"])
            assert t_cutoff > 0
            for tr in data.get("trades") or []:
                assert int(tr["entry_time"]) >= t_cutoff

            report_txt = data["copyable_report_text"]
            assert "QUANTUM EDGE — TEK TIK EĞİTİM & KÖR TEST RAPORU" in report_txt
            assert f"Motor Sürümü : {ENGINE_VERSION} | Eğitim Turu: #" in report_txt
            assert "[1] AI EĞİTİM DURUMU" in report_txt
            assert "[2] KÖR TEST SONUCU ($100.00 Başlangıç)" in report_txt
            assert "[3] EN İYİ PARİTELER & AI TEŞHİSİ" in report_txt

            # Verify SQLite persistence on reload via GET /api/test-hub/latest-report
            latest_resp = await client.get("/api/test-hub/latest-report")
            assert latest_resp.status_code == 200
            latest = latest_resp.json()
            assert latest["has_report"] is True
            assert latest["version"] == ENGINE_VERSION
            assert latest["copyable_report_text"] == report_txt
    finally:
        await isolated_storage._close_shared_sqlite()
        brain_service.storage = orig_storage
        brain_service.brain_generation = prev_gen
