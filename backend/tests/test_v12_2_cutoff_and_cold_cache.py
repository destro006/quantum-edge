"""NOVA V12.2: per-cell ledger pruning (no cross-cell eviction of post-cutoff replay), kept slots keep their true
calibration cutoff, the two degraded V6 swaps are reverted, and the cold-start snapshot cache."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest

import app.nova.ledger as L
from app.nova import signal_snapshot as S

ROOT = Path(__file__).resolve().parents[2]
REG = ROOT / "backend" / "app" / "nova" / "nova_registry.json"


def _sig(sym: str, tf: str, bar_ts: int, outcome: str = "TP_HIT", r: float = 1.0) -> dict[str, Any]:
    return {
        "id": f"t-{sym}-{tf}-{bar_ts}", "symbol": sym, "timeframe": tf, "bar_ts": bar_ts, "entry_ts": bar_ts + 60,
        "direction": "BUY", "entry_price": 100.0, "sl_price": 99.0, "tp1_price": 101.0, "tp2_price": 102.5,
        "score": 80.0, "quality_grade": "A", "specialist": "S", "specialist_label_tr": "S", "outcome": outcome,
        "outcome_label_tr": "Kapandı", "realized_r": r, "exit_reason": outcome, "resolved_ts": bar_ts + 600,
        "reason_tr": "t",
    }


def test_dense_cells_never_evict_another_cells_post_cutoff_replay(tmp_path: Path, monkeypatch: Any) -> None:
    db = tmp_path / "l.db"
    monkeypatch.setattr(L, "MAX_NOVA_REPLAY_ROWS_PER_CELL", 50)
    slow = [_sig("BTC/USDT", "1h", 1_790_000_000 + 3600 * k) for k in range(42)]  # an old 1h winner's replay
    L.sync_and_read_nova_ledger_sync("BTC/USDT", "1h", slow, db_path=db)
    for sym in ("ETH/USDT", "SOL/USDT", "XRP/USDT"):  # dense, newer 1m replay floods the ledger
        L.sync_and_read_nova_ledger_sync(sym, "1m", [_sig(sym, "1m", 1_798_000_000 + 60 * k) for k in range(400)], db_path=db)
    rows = L.sync_and_read_nova_ledger_sync("BTC/USDT", "1h", slow, db_path=db)
    assert len(rows) == 42  # untouched: the 1h cell's replay is pruned only against its own cap
    conn = sqlite3.connect(str(db))
    try:
        dense = conn.execute("SELECT COUNT(*) FROM nova_signal_ledger WHERE symbol='ETH/USDT'").fetchone()[0]
        newest = conn.execute("SELECT MAX(bar_ts) FROM nova_signal_ledger WHERE symbol='ETH/USDT'").fetchone()[0]
    finally:
        conn.close()
    assert dense <= 50 + 100 and newest == 1_798_000_000 + 60 * 399  # a dense cell keeps its newest rows


def test_snapshot_is_served_only_for_the_active_slot_and_while_fresh(tmp_path: Path) -> None:
    db = tmp_path / "s.db"
    payload = {"symbol": "BTC/USDT", "signals": [{"bar_ts": 1, "direction": "BUY"}], "stats": {"count": 3}}
    assert S.save_snapshot_sync("BTC/USDT", "1h", "1H", "fpA", payload, db_path=db, now_ts=1000.0)
    assert not S.save_snapshot_sync("BTC/USDT", "1h", "1H", "fpA", payload, db_path=db, now_ts=1010.0)  # throttled
    got = S.load_snapshot_sync("BTC/USDT", "1h", "1H", "fpA", db_path=db, now_ts=1030.0)
    assert got and got["signals"] == payload["signals"] and got["served_from_snapshot"] is True
    assert got["snapshot_age_sec"] == 30.0
    assert S.load_snapshot_sync("BTC/USDT", "1h", "1H", "fpB", db_path=db, now_ts=1030.0) is None  # other config
    assert S.load_snapshot_sync("BTC/USDT", "1h", "1H", "fpA", db_path=db, now_ts=1000.0 + S.SNAPSHOT_MAX_AGE_SEC + 1) is None
    assert S.load_snapshot_sync("BTC/USDT", "4h", "1H", "fpA", db_path=db, now_ts=1030.0) is None


def test_cold_start_endpoint_answers_from_snapshot_and_refreshes_behind(tmp_path: Path, monkeypatch: Any) -> None:
    import app.nova.router as R

    db = tmp_path / "s.db"
    monkeypatch.setattr(S, "snapshot_db_path", lambda: db)
    monkeypatch.setattr(R, "load_snapshot_sync", lambda *a, **k: S.load_snapshot_sync(*a, db_path=db, **k))
    monkeypatch.setattr(R, "active_slot_fingerprint", lambda *a, **k: "fpLIVE")
    monkeypatch.setattr(R, "in_boot_window", lambda *a, **k: True)
    S.save_snapshot_sync("ETH/USDT", "1h", "1H", "fpLIVE", {"symbol": "ETH/USDT", "signals": [], "stats": {}}, db_path=db, force=True)
    refreshed: list[tuple[str, str]] = []

    async def slow_compute(spec: Any, tf: str, *a: Any, **k: Any) -> dict[str, Any]:
        refreshed.append((spec.symbol, tf))
        await asyncio.sleep(0.05)
        raise RuntimeError("background only")

    monkeypatch.setattr(R, "_compute_full_nova_slot_async", slow_compute)
    R._NOVA_EVAL_CACHE.pop(("ETH/USDT", "1h"), None)

    async def run() -> dict[str, Any]:
        t0 = time.perf_counter()
        out = await R.get_nova_signals(symbol="ETH/USDT", timeframe="1h", range_key="1H")
        assert time.perf_counter() - t0 < 2.0
        await asyncio.sleep(0.15)  # the refresh runs behind the answer
        return out

    out = asyncio.run(run())
    assert out["served_from_snapshot"] is True and refreshed == [("ETH/USDT", "1h")]


def test_degraded_v6_swaps_are_reverted_to_their_previous_slots() -> None:
    reg = json.loads(REG.read_text(encoding="utf-8"))
    prev = json.loads(subprocess.check_output(
        ["git", "show", "e24be5a:backend/app/nova/nova_registry.json"], cwd=ROOT))
    for key in ("ETH/USDT|1m", "SOL/USDT|15m"):
        assert reg["pair_slots"][key] == prev["pair_slots"][key], key
    summ = reg["summary"]["v12_1_piecewise"]
    assert "ETH/USDT|1m" not in summ["adopted_v6"] and "SOL/USDT|15m" not in summ["adopted_v6"]
    assert set(summ["reverted_v12_2"]) == {"ETH/USDT|1m", "SOL/USDT|15m"}


@pytest.mark.parametrize("key,cutoff", [("BTC/USDT|1h", 1793476800), ("ETH/USDT|1h", 1793476800), ("XAUUSD|4h", 1789545600)])
def test_untouched_locked_winners_keep_their_original_cutoff(key: str, cutoff: int) -> None:
    reg = json.loads(REG.read_text(encoding="utf-8"))
    assert int(reg["pair_slots"][key]["calibration_cutoff_ts"]) == cutoff


def test_a_kept_gold_slot_is_never_given_a_new_cutoff(monkeypatch: Any, tmp_path: Path) -> None:
    import sys

    sys.path.insert(0, str(ROOT / "tools"))
    import nova_v12_gold_tournament as T
    from app.nova import engine as EN
    from app.nova.gold_engine import v6_slot_for
    from app.nova.anti_gravity_v6 import ANTI_GRAVITY_V6

    slot = {**v6_slot_for("5m"), "engine": ANTI_GRAVITY_V6, "use_pair_override": True, "calibration_cutoff_ts": 111}
    reg_path = tmp_path / "reg.json"
    reg_path.write_text(json.dumps({"pair_slots": {"XAUUSD|5m": slot}, "summary": {}}))
    monkeypatch.setattr(EN, "REGISTRY_PATH", reg_path)
    oos = {"count": 69, "win_rate_pct": 66.7, "profit_factor": 1.77, "net_r": 13.9, "expectancy_r": 0.2}
    T.write_registry([{"key": "XAUUSD|5m", "tf": "5m", "selected": "B", "first_ts": 1, "last_ts": 3, "cut_ts": 999,
                       "A": {"oos": oos}, "B": {"oos": oos, "slot": dict(slot)}, "C": {"oos": {}}, "reason_tr": "x"}])
    out = json.loads(reg_path.read_text())["pair_slots"]["XAUUSD|5m"]
    assert out["calibration_cutoff_ts"] == 111
