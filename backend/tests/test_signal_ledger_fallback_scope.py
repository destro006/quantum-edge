"""The immutable signal ledger feeds learning; only a real disk failure may move it to the throw-away /tmp DB."""

from __future__ import annotations

from pathlib import Path
import sqlite3

import pytest

from app.config import settings
import app.market.signal_ledger as sl


def _signal(bar_ts: int) -> dict:
    return {
        "id": f"BTC/USDT|15m|PRO|{bar_ts}", "symbol": "BTC/USDT", "timeframe": "15m", "mode": "PRO",
        "outcome": "OPEN", "realized_r": 0.0, "resolved_ts": None,
        "bar_ts": bar_ts, "direction": "LONG", "entry_price": 100.0, "sl_price": 99.0,
        "tp1_price": 101.0, "tp2_price": 102.0, "score": 70.0, "combo_label_tr": "t",
    }


@pytest.mark.asyncio
async def test_transient_error_does_not_move_ledger_to_tmp(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(settings, "data_dir", str(tmp_path))
    monkeypatch.setattr(sl, "_ledger_tmp_fallback_path", None)
    monkeypatch.setattr(sl, "_ledger_ready_path", None)

    real_ensure = sl.ensure_signal_ledger_table
    calls = {"n": 0}

    async def flaky_ensure() -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            raise sqlite3.OperationalError("database is locked")
        await real_ensure()

    monkeypatch.setattr(sl, "ensure_signal_ledger_table", flaky_ensure)
    await sl.persist_and_merge_immutable_ledger("BTC/USDT", "15m", "PRO", 0, [_signal(1_700_000_000)])

    assert sl._ledger_tmp_fallback_path is None
    assert sl._brain_db_path() == Path(settings.brain_db_path)


@pytest.mark.asyncio
async def test_disk_full_error_still_falls_back_to_tmp(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(settings, "data_dir", str(tmp_path))
    monkeypatch.setattr(sl, "_ledger_tmp_fallback_path", None)
    monkeypatch.setattr(sl, "_ledger_ready_path", None)

    real_ensure = sl.ensure_signal_ledger_table
    calls = {"n": 0}

    async def full_then_ok() -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            raise sqlite3.OperationalError("database or disk is full")
        await real_ensure()

    monkeypatch.setattr(sl, "ensure_signal_ledger_table", full_then_ok)
    rows = await sl.persist_and_merge_immutable_ledger("BTC/USDT", "15m", "PRO", 0, [_signal(1_700_000_000)])

    assert sl._ledger_tmp_fallback_path is not None
    assert len(rows) == 1
