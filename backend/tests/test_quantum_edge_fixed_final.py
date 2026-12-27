"""Regression tests for the QUANTUM_EDGE_FIXED_FINAL audit fixes.

Each test pins one root cause found by the end-to-end audit so it can never silently return.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock

import aiosqlite
import pytest

from app.config import settings


# --------------------------------------------------------------------------- 1. Zero-502 DB self-heal
@pytest.mark.asyncio
async def test_get_setting_self_heals_fresh_database_without_init(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A request reaching a brand-new DB before `init_db()` must not raise `no such table` (HTTP 500)."""
    from app import database

    monkeypatch.setattr(settings, "database_path", str(tmp_path / "fresh_edge.db"))
    assert await database.get_setting("guardrails", {"x": 1}) is not None  # seeded by self-heal
    await database.set_setting("probe_key", {"ok": True})
    assert await database.get_setting("probe_key") == {"ok": True}

    # Volume Guard recycled the file mid-run -> next access heals again
    for suffix in ("", "-wal", "-shm"):
        Path(f"{tmp_path / 'fresh_edge.db'}{suffix}").unlink(missing_ok=True)
    assert await database.get_setting("probe_key", "gone") == "gone"


@pytest.mark.asyncio
async def test_brain_storage_self_heals_missing_schema(tmp_path: Path) -> None:
    from app.brain.storage import BrainStorage

    st = BrainStorage(db_path=str(tmp_path / "never_initialised_brain.db"), database_url="")
    # no `await st.init()` on purpose
    assert await st.load_lessons(limit=5) == []
    assert await st.reset_test_workspace_trades() == 0
    await st.close()


# --------------------------------------------------------------------------- 2. Brain DB path resolution
def test_auxiliary_tables_live_in_the_real_brain_db(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """With DATA_DIR unset, `Path(settings.data_dir)` was `Path('')` -> CWD/quantum_brain.db (lost on redeploy)."""
    from app.autopilot.service import autopilot_controller
    from app.market import signal_ledger

    monkeypatch.setattr(settings, "data_dir", "")
    monkeypatch.setattr(settings, "database_path", str(tmp_path / "vol" / "quantum_edge.db"))
    expected = Path(settings.brain_db_path)
    assert expected == tmp_path / "vol" / "quantum_brain.db"
    # OHLCV cache moved out of the brain DB into the dedicated candles DB (`resolve_ephemeral_candles_db_path`)
    assert signal_ledger._brain_db_path() == expected
    assert autopilot_controller._brain_db_path() == expected


# --------------------------------------------------------------------------- 3. MAE sign convention
@pytest.mark.asyncio
async def test_closed_test_trade_lesson_stores_positive_mae_magnitude(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.brain.meta_learner import brain_service
    from app.brain.storage import BrainStorage

    st = BrainStorage(db_path=str(tmp_path / "mae_brain.db"), database_url="")
    await st.init()
    old_storage = brain_service.storage
    brain_service.storage = st
    monkeypatch.setattr(brain_service, "_spawn_bg_task", lambda *a, **k: None)
    try:
        await brain_service.ingest_closed_test_trade(
            {
                "id": "mae-probe-1",
                "symbol": "XAUUSD",
                "direction": "BUY",
                "strategy_source": "AI_TRADER",
                "leverage": 3,
                "margin_used": 25.0,
                "realized_pnl": -1.0,
                "initial_risk_usd": 1.0,
                "mfe_r": 0.6,
                "mae_r": -1.05,  # signed excursion as sent by /test & 72H books
            },
            entry_ctx={"style": "INTRADAY", "regime": "STRONG_TREND", "confluence_score": 70.0},
            pathology="STOP_LOSS_HIT",
        )
        lessons = await st.load_lessons(limit=10)
        lsn = next(x for x in lessons if str(x["id"]).endswith("mae-probe-1") or "mae-probe-1" in str(x["id"]))
        # Pruner stop-hunt detector uses `mae_r >= 0.85` -> must be a POSITIVE magnitude
        assert float(lsn["mae_r"]) == pytest.approx(1.05, abs=1e-6)
    finally:
        brain_service.storage = old_storage
        await st.close()


# --------------------------------------------------------------------------- 4. Sim training queue never drops trades
@pytest.mark.asyncio
async def test_sim_training_queue_retries_instead_of_dropping(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.brain.meta_learner import brain_service
    from app.market.instruments import get_instrument
    from app.simulation.engine import SimulationEngine
    from app.simulation.news_sync import neutral_decision

    from app.database import ring_store

    saved_bars = list(ring_store.get_candles("BTC/USDT", "15m"))
    ring_store.set_candles(
        "BTC/USDT",
        "15m",
        [
            {"time": 1_790_000_000 + i * 900, "open": 92000.0 + i, "high": 92060.0 + i, "low": 91940.0 + i,
             "close": 92010.0 + i, "volume": 100.0}
            for i in range(120)
        ],
    )
    sim = SimulationEngine()
    spec = get_instrument("BTC/USDT")
    try:
        await sim.open_position(
            "TRIAL", spec, "BUY", 92000.0, 92000.0, 91100.0, 93500.0, 94400.0, 95600.0, 80, 80,
            neutral_decision("BTC/USDT", "BUY"),
        )
    finally:
        ring_store.set_candles("BTC/USDT", "15m", saved_bars)
    sim.close_position(sim.books["TRIAL"], sim.books["TRIAL"].positions[0], 91000.0, "STOP_LOSS", "STOP")
    assert sim.pending_lessons and sim.pending_lessons[-1]["trade_source"] == "SHADOW_LIVE"
    assert sim.pending_lessons[-1]["mae_r"] >= 0.0

    failing = AsyncMock(side_effect=RuntimeError("database is locked"))
    monkeypatch.setattr(brain_service, "ingest_closed_test_trade", failing)
    assert await sim.flush_closed_training_queue() == 0
    assert len(sim.pending_closed_positions) == 1  # still queued for the next tick

    ok = AsyncMock(return_value={"ai_lesson_tr": "ders", "lesson_id": "L1"})
    monkeypatch.setattr(brain_service, "ingest_closed_test_trade", ok)
    assert await sim.flush_closed_training_queue() == 1
    assert sim.pending_closed_positions == []
    sent = ok.await_args.args[0]
    assert sent["mae_r"] >= 0.0


# --------------------------------------------------------------------------- 5. Synthetic bars are display-only
@pytest.mark.asyncio
async def test_synthetic_history_bars_never_persist_to_cache_or_ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.market import history, signal_ledger

    monkeypatch.setattr(settings, "data_dir", str(tmp_path))
    monkeypatch.setattr(history, "_cache_table_ready_path", None)
    monkeypatch.setattr(signal_ledger, "_ledger_ready_path", None)

    async def _offline(*_a, **_k):
        return []

    monkeypatch.setattr(history, "_fetch_binance_paginated", _offline)
    monkeypatch.setattr(history, "_fetch_yahoo_deep", _offline)

    pack = await history.load_deep_chart_history("BTC/USDT", "15m", "1H", allow_network=True)
    assert pack["synthetic_bar_count"] > 0
    assert "sentetik" in (pack["resolution_note_tr"] or "")

    db = Path(settings.brain_db_path)
    # The OHLCV cache lives in the dedicated candles DB (not the brain DB)
    async with aiosqlite.connect(str(history._candles_db_path())) as conn:
        cur = await conn.execute("SELECT COUNT(*) FROM ohlcv_cache")
        assert (await cur.fetchone())[0] == 0  # nothing fake was cached

    res = await signal_ledger.get_immutable_signals_history(symbol="BTC/USDT", timeframe="15m", range_key="1H", mode="PRO")
    assert all(s.get("synthetic") for s in res["signals"])
    await signal_ledger.ensure_signal_ledger_table()
    async with aiosqlite.connect(str(db)) as conn:
        cur = await conn.execute("SELECT COUNT(*) FROM signal_history_ledger")
        assert (await cur.fetchone())[0] == 0  # nothing fake frozen in the immutable ledger


@pytest.mark.asyncio
async def test_one_time_purge_synthetic_ledger_v1_then_immutable_forever(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.market import history, signal_ledger

    monkeypatch.setattr(settings, "data_dir", str(tmp_path))
    monkeypatch.setattr(history, "_cache_table_ready_path", None)
    monkeypatch.setattr(signal_ledger, "_ledger_ready_path", None)

    db = Path(settings.brain_db_path)
    async with aiosqlite.connect(str(db)) as conn:
        await conn.execute(
            """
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
                outcome TEXT NOT NULL DEFAULT 'OPEN',
                realized_r REAL NOT NULL DEFAULT 0.0,
                resolved_ts INTEGER,
                created_at TEXT NOT NULL,
                UNIQUE(symbol, timeframe, mode, bar_ts)
            )
            """
        )
        await conn.execute(
            """
            INSERT INTO signal_history_ledger
            (id, symbol, timeframe, mode, bar_ts, direction, entry_price, sl_price, tp1_price, tp2_price, score, combo_label_tr, outcome, realized_r, resolved_ts, created_at)
            VALUES ('legacy-fake-1', 'BTC/USDT', '15m', 'PRO', 1700000000, 'BUY', 90000, 89500, 90800, 91500, 70, 'Eski Sentetik', 'OPEN', 0.0, NULL, '2026-01-01T00:00:00Z')
            """
        )
        await conn.commit()

    # First initialization runs `purge_synthetic_ledger_v1` once -> legacy pre-fix fake row is wiped
    await signal_ledger.ensure_signal_ledger_table()
    async with aiosqlite.connect(str(db)) as conn:
        cur = await conn.execute("SELECT COUNT(*) FROM signal_history_ledger")
        assert (await cur.fetchone())[0] == 0
        await conn.execute(
            """
            INSERT INTO signal_history_ledger
            (id, symbol, timeframe, mode, bar_ts, direction, entry_price, sl_price, tp1_price, tp2_price, score, combo_label_tr, outcome, realized_r, resolved_ts, created_at)
            VALUES ('real-immutable-1', 'BTC/USDT', '15m', 'PRO', 1700000900, 'SELL', 90100, 90600, 89300, 88600, 78, 'Gerçek Mum Sinyali', 'SL_HIT', -1.0, 1700001800, '2026-01-01T00:15:00Z')
            """
        )
        await conn.commit()

    # Subsequent restarts NEVER delete from `signal_history_ledger` (100% append-only & immutable forever)
    monkeypatch.setattr(history, "_cache_table_ready_path", None)
    monkeypatch.setattr(signal_ledger, "_ledger_ready_path", None)
    await history.ensure_ohlcv_cache_table()
    await signal_ledger.ensure_signal_ledger_table()
    async with aiosqlite.connect(str(db)) as conn:
        cur = await conn.execute("SELECT id, outcome FROM signal_history_ledger")
        rows = await cur.fetchall()
        assert rows == [("real-immutable-1", "SL_HIT")]


# --------------------------------------------------------------------------- 6. Turkish user-facing errors
def test_feed_disconnected_error_is_turkish() -> None:
    from app.database import ring_store
    from app.market.feed import FeedUnavailableError, market_feed

    saved = market_feed.quotes.pop("GBPJPY", None)
    saved_rings = {tf: list(ring_store.get_candles("GBPJPY", tf) or []) for tf in ("1m", "5m", "15m", "30m", "1h", "4h")}
    for tf in saved_rings:
        ring_store.set_candles("GBPJPY", tf, [])
    try:
        with pytest.raises(FeedUnavailableError) as exc:
            market_feed._tick("GBPJPY")
        assert "VERİ AKIŞI BAĞLI DEĞİL" in str(exc.value)
        assert "no real quote" not in str(exc.value)
    finally:
        for tf, bars in saved_rings.items():
            if bars:
                ring_store.set_candles("GBPJPY", tf, bars)
        if saved is not None:
            market_feed.quotes["GBPJPY"] = saved
