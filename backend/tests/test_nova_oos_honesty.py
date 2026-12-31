"""
Phase 2A (measurement honesty) for NOVA:
  - a signal is live-forward evidence only when recorded OPEN, promptly after its bar closed, after the start;
  - older engine versions' forward rows stay in the ledger (never deleted, version-tagged); the row cap never drops forward rows;
  - the chart badge shows out-of-sample results only (live forward, then post-cutoff replay), never the in-sample
    replay or the registry's calibration evidence;
  - /api/nova/state never waits for the paper-trade backfill;
  - parallel first opens of a fresh ledger database do not race the schema migration.
"""

from __future__ import annotations

import asyncio
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from app.nova import NOVA_ENGINE_VERSION
from app.nova import ledger as L


def _sig(bar_ts: int, outcome: str = "OPEN", r: float = 0.0, tf: str = "5m") -> dict[str, Any]:
    return {
        "id": f"t-{tf}-{bar_ts}", "symbol": "BTC/USDT", "timeframe": tf, "bar_ts": bar_ts, "entry_ts": bar_ts + 300,
        "direction": "BUY", "entry_price": 100.0, "sl_price": 99.0, "tp1_price": 101.0, "tp2_price": 102.5,
        "tp1_r": 1.0, "tp2_r": 2.5, "score": 80.0, "quality_grade": "A", "exit_profile": "TREND",
        "specialist": "HULL", "specialist_label_tr": "Hull", "is_consensus": False, "htf_aligned": True,
        "flow_aligned": True, "adaptive_weight": 1.0, "tp1_hit": r > 0, "mfe_r": max(r, 0.0), "mae_r": 0.2,
        "pathology": "", "pathology_tr": "", "outcome": outcome,
        "outcome_label_tr": "Açık" if outcome == "OPEN" else "Kapandı", "realized_r": r,
        "exit_reason": outcome, "resolved_ts": None if outcome == "OPEN" else bar_ts + 900, "reason_tr": "test",
        "cost_r": 0.08, "mfe_before_sl_r": 0.6, "bars_held": 4, "dna_cell": "BTC/USDT|5m|CRYPTO_MAJOR",
    }


def test_forward_record_requires_open_prompt_and_after_start() -> None:
    now = 2_000_000_000.0
    start = 1_999_000_000
    fresh = int(now) - 300 - 60  # 5m bar closed 60 s ago
    assert L.is_forward_record(_sig(fresh), "5m", start, now)
    assert not L.is_forward_record(_sig(fresh, "TP_HIT", 1.2), "5m", start, now)  # outcome already known
    assert not L.is_forward_record(_sig(int(now) - 300 - 7200), "5m", start, now)  # replayed 2 h late
    assert not L.is_forward_record(_sig(start - 300), "5m", start, now)  # before the forward start
    assert not L.is_forward_record(_sig(fresh), "5m", 0, now)  # no start, no forward evidence
    assert not L.is_forward_record(_sig(int(now) + 600), "5m", start, now)  # bar not closed yet / future stamp


def test_new_ledger_fields_persist_and_late_replay_is_in_sample(tmp_path: Path) -> None:
    db = tmp_path / "l.db"
    now = time.time()
    fresh = int(now // 300) * 300 - 300  # last closed 5m bar
    late = fresh - 300 * 40
    rows = L.sync_and_read_nova_ledger_sync(
        "BTC/USDT", "5m", [_sig(late, "SL_HIT", -1.0), _sig(fresh)], registered_forward_ts=1, db_path=db
    )
    by_ts = {r["bar_ts"]: r for r in rows}
    # the engine version went live just now (fresh database): only the fresh OPEN signal can be forward
    assert by_ts[fresh]["is_live_forward"] is (fresh >= L.forward_start_ts_sync(1, db))
    assert by_ts[late]["is_live_forward"] is False
    assert by_ts[late]["cost_r"] == 0.08 and by_ts[late]["bars_held"] == 4
    assert by_ts[late]["mfe_before_sl_r"] == 0.6 and by_ts[late]["dna_cell"] == "BTC/USDT|5m|CRYPTO_MAJOR"


def test_old_version_forward_rows_survive_a_version_change(tmp_path: Path) -> None:
    db = tmp_path / "old.db"
    conn = L._connect_ledger_sync(db)
    conn.execute(
        "INSERT INTO nova_signal_ledger (id, engine_version, symbol, timeframe, bar_ts, entry_ts, direction, entry_price,"
        " sl_price, tp1_price, tp2_price, score, specialist, specialist_label_tr, outcome, outcome_label_tr, realized_r,"
        " exit_reason, reason_tr, is_live_forward, created_at) VALUES"
        " ('old-fwd','NOVA_OLD','BTC/USDT','5m',1000,1300,'BUY',1,0.9,1.1,1.2,80,'HULL','Hull','TP_HIT','K',1.1,'TP2','x',1,'t'),"
        " ('old-hist','NOVA_OLD','BTC/USDT','5m',2000,2300,'BUY',1,0.9,1.1,1.2,80,'HULL','Hull','SL_HIT','S',-1,'SL','x',0,'t')"
    )
    conn.commit()
    conn.close()
    L._SCHEMA_VERIFIED_PATHS.discard(str(db))  # simulate the next boot of a new version
    conn = L._connect_ledger_sync(db)
    try:
        live = conn.execute("SELECT id, engine_version FROM nova_signal_ledger").fetchall()
    finally:
        conn.close()
    # forward evidence stays in the ledger with its own version tag (learning memory); the stale replay is rebuilt
    assert [tuple(a) for a in live] == [("old-fwd", "NOVA_OLD")]


def test_row_cap_never_drops_forward_rows(tmp_path: Path, monkeypatch: Any) -> None:
    db = tmp_path / "cap.db"
    monkeypatch.setattr(L, "MAX_NOVA_LEDGER_ROWS", 5)
    monkeypatch.setattr(L, "MAX_NOVA_REPLAY_ROWS_PER_CELL", 5)
    conn = L._connect_ledger_sync(db)
    for i in range(3):  # 3 old forward rows
        conn.execute(
            "INSERT INTO nova_signal_ledger (id, engine_version, symbol, timeframe, bar_ts, entry_ts, direction,"
            " entry_price, sl_price, tp1_price, tp2_price, score, specialist, specialist_label_tr, outcome,"
            " outcome_label_tr, realized_r, exit_reason, reason_tr, is_live_forward, created_at)"
            " VALUES (?, ?, 'BTC/USDT', '5m', ?, ?, 'BUY', 1, 0.9, 1.1, 1.2, 80, 'HULL', 'Hull', 'TP_HIT', 'K', 1.0,"
            " 'TP2', 'x', 1, 't')",
            (f"f{i}", NOVA_ENGINE_VERSION, 100 + i, 400 + i),
        )
    conn.commit()
    conn.close()
    many = [_sig(1_000_000 + 300 * k, "SL_HIT", -1.0) for k in range(300)]  # newer in-sample replay rows
    L.sync_and_read_nova_ledger_sync("BTC/USDT", "5m", many, db_path=db)
    conn = sqlite3.connect(str(db))
    try:
        fwd = conn.execute("SELECT COUNT(*) FROM nova_signal_ledger WHERE is_live_forward = 1").fetchone()[0]
    finally:
        conn.close()
    assert fwd == 3


def test_parallel_first_open_does_not_race_the_schema(tmp_path: Path) -> None:
    db = tmp_path / "race.db"
    errors: list[BaseException] = []

    def _open() -> None:
        try:
            L._connect_ledger_sync(db).close()
        except BaseException as exc:  # noqa: BLE001 - surfaced by the assertion below
            errors.append(exc)

    threads = [threading.Thread(target=_open) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []


def _payload(signals: list[dict[str, Any]], cutoff_ts: int) -> dict[str, Any]:
    from app.market.instruments import get_instrument
    from app.nova import router as R

    pack = {
        "res": {"slot_evidence": {"oos": {"n": 788, "wr": 55.8, "pf": 0.98}}, "xray": {}},
        "all_sigs": signals, "persisted_all": signals, "ai_cortex": {}, "paper_outcomes_applied": 0,
        "forward_start_ts": 0, "calibration_cutoff_ts": cutoff_ts,
    }
    return R._format_nova_signals_payload(
        spec=get_instrument("BTC/USDT"), requested_timeframe="5m", nova_tf="5m", is_projected=False,
        projection_note_tr=None, range_key="1H", window_start_ts=0, cfg={}, eval_pack=pack,
    )


def test_badge_never_shows_in_sample_or_registry_evidence() -> None:
    sigs = [{**_sig(1000 + 300 * k, "TP_HIT", 1.5), "is_live_forward": False} for k in range(10)]
    p = _payload(sigs, cutoff_ts=10_000_000)  # every bar before the cutoff: in-sample
    assert p["accuracy_pct"] is None and p["profit_factor"] is None
    assert p["stats_in_sample"]["count"] == 10 and "Ölçülüyor" in p["accuracy_scope_tr"]
    assert "788" not in p["status_tr"]  # the registry's calibration evidence is not this chart's accuracy


def test_badge_prefers_live_forward_then_post_cutoff_replay() -> None:
    cut = 5000
    replay = [{**_sig(cut + 300 * k, "TP_HIT" if k % 2 else "SL_HIT", 1.5 if k % 2 else -1.0), "is_live_forward": False}
              for k in range(6)]
    p = _payload(replay, cutoff_ts=cut)
    # V13.3 sample hygiene: n=6 (< MIN_DISPLAY_ACCURACY_SAMPLE=8 on 5m) withholds `accuracy_pct` while exposing `raw_sample_accuracy_pct`
    assert p["accuracy_scope_tr"].startswith("Kalibrasyon Sonrası (OOS")
    assert p["accuracy_pct"] is None and p["raw_sample_accuracy_pct"] == 50.0
    assert p["display_badge_tr"] == "⏳ Kalibre (6/8)"
    assert p["low_sample"] is True and "düşük örneklem" in p["accuracy_scope_tr"]
    assert all(s["is_oos"] for s in p["signals"])
    # V8: 3 fresh live trades no longer replace the post-cutoff sample (the old "100% [3]" / "0% [3]" distortion);
    # the badge pools live-forward + post-cutoff replay until live-forward alone has FORWARD_PRIMARY_MIN results.
    live = [{**_sig(cut + 300 * (10 + k), "TP_HIT", 1.2), "is_live_forward": True} for k in range(3)]
    p2 = _payload(replay + live, cutoff_ts=cut)
    assert p2["accuracy_scope_tr"].startswith("Kalibrasyon Sonrası (OOS · canlı 3 + tekrar 6)")
    assert p2["resolved_count"] == 9 and p2["accuracy_pct"] == round(100 * 6 / 9, 1) and p2["low_sample"] is True
    live20 = [{**_sig(cut + 300 * (20 + k), "TP_HIT" if k % 4 else "SL_HIT", 1.2 if k % 4 else -1.0), "is_live_forward": True}
              for k in range(20)]
    p3 = _payload(replay + live20, cutoff_ts=cut)
    assert p3["accuracy_scope_tr"].startswith("Canlı İleri Test") and p3["resolved_count"] == 20
    assert p3["low_sample"] is False


def test_state_does_not_wait_for_paper_backfill(monkeypatch: Any) -> None:
    from app.nova import router as R

    async def _slow(now_ts: float) -> dict[str, Any]:
        await asyncio.sleep(3.0)
        return {"scanned": 0}

    monkeypatch.setattr(R, "_ensure_verified_paper_backfill", _slow)
    monkeypatch.setattr(R, "_BACKFILL_TASK", None)

    async def _go() -> float:
        t0 = time.perf_counter()
        await R.get_nova_state()
        dt = time.perf_counter() - t0
        if R._BACKFILL_TASK is not None:
            R._BACKFILL_TASK.cancel()
        return dt

    assert asyncio.run(_go()) < 2.0


def test_state_serves_snapshot_when_aggregates_are_slow(monkeypatch: Any) -> None:
    from app.nova import router as R

    def _slow_summary() -> dict[str, Any]:
        time.sleep(1.5)
        return {"forward_stats": {"count": 7}, "all_recorded_stats": {"count": 9}, "recent_signals": []}

    monkeypatch.setattr(R, "forward_ledger_summary_sync", _slow_summary)
    monkeypatch.setattr(R, "_STATE_PARTS", {"ts": 0.0, "ledger": None, "weights": None, "ai": None, "paper": None})
    monkeypatch.setattr(R, "_STATE_PARTS_TASK", None)

    async def _go() -> tuple[float, dict[str, Any], dict[str, Any]]:
        t0 = time.perf_counter()
        cold = await R.get_nova_state()
        dt = time.perf_counter() - t0
        await R._STATE_PARTS_TASK  # background refresh completes
        warm = await R.get_nova_state()
        return dt, cold, warm

    dt, cold, warm = asyncio.run(_go())
    assert dt < 1.0 and cold["state_parts_pending"] is True and cold["forward_stats"]["count"] == 0
    assert warm["state_parts_pending"] is False and warm["forward_stats"]["count"] == 7


def test_history_never_invents_a_synthetic_tail(monkeypatch: Any, tmp_path: Path) -> None:
    from app.config import settings
    from app.market import history

    sched = history.evaluate_market_schedule("XAUUSD")
    now = float(sched.closed_since_ts) if (not sched.market_open and sched.closed_since_ts > 0) else time.time()
    real = [{"time": int(now // 900) * 900 - 900 * (40 - k) - 900 * 12, "open": 100.0, "high": 101.0, "low": 99.0,
             "close": 100.5, "volume": 10.0} for k in range(40)]  # real bars stop 3 hours ago

    async def _yahoo(*_a: Any, **_k: Any) -> list[dict[str, Any]]:
        return real

    monkeypatch.setattr(settings, "data_dir", str(tmp_path))
    monkeypatch.setattr(history, "_candles_db_path", lambda: tmp_path / "qe_candles.db")
    monkeypatch.setattr(history, "_cache_table_ready_path", None)
    monkeypatch.setattr(history, "_fetch_yahoo_deep", _yahoo)
    from app.database import ring_store

    # isolate from bars other tests left in the shared in-memory ring (on a closed-market day such as 25 Dec those
    # stale bars looked "complete" and the network fetch under test never ran)
    saved = list(ring_store.get_candles("XAUUSD", "15m") or [])
    ring_store.set_candles("XAUUSD", "15m", [])
    try:
        pack = asyncio.run(history.load_deep_chart_history("XAUUSD", "15m", "1G", allow_network=True))
    finally:
        ring_store.set_candles("XAUUSD", "15m", saved)
    # Other tests may have left real bars in the shared ring/cache; what matters is that nothing synthetic
    # is ever appended after the newest real bar.
    last_real = max(int(b["time"]) for b in pack["_all_with_warmup"] if not b.get("synthetic"))
    assert last_real >= max(b["time"] for b in real)
    assert not any(b.get("synthetic") and int(b["time"]) > last_real for b in pack["_all_with_warmup"])


def test_forming_bar_after_a_gap_opens_at_the_first_real_tick() -> None:
    from app.database import ring_store
    from app.market.feed import market_feed
    from app.market.providers.base import Quote

    sym = "XAUUSD"
    saved = list(ring_store.get_candles(sym, "15m") or [])
    t0 = 1_797_000_000 // 900 * 900
    ring_store.set_candles(sym, "15m", [{"time": t0, "open": 3590.0, "high": 3591.0, "low": 3589.0, "close": 3590.5, "volume": 1.0}])
    try:
        q = Quote(symbol=sym, price=3624.0, bid=None, ask=None, change_pct=None, volume_24h=None,
                  quote_ts=float(t0 + 900 * 3 + 5), received_ts=float(t0 + 900 * 3 + 5), provider="spot",
                  provider_label="TEST", provider_symbol=sym)  # 3 bars later
        market_feed._apply_price_to_candles(q)
        bar = ring_store.get_candles(sym, "15m")[-1]
        assert bar["time"] == t0 + 900 * 3 and bar["open"] == 3624.0 and bar["low"] == 3624.0
    finally:
        ring_store.set_candles(sym, "15m", saved)
