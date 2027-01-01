"""
NOVA V10.1 — daily all-pairs x all-7-timeframes accuracy governor (AI brain loop).

Once a day (03:15 TSİ = 00:15 UTC) every active instrument in INSTRUMENTS is measured on every NOVA timeframe
(1m, 5m, 10m, 15m, 30m, 1h, 4h). Pairs are processed in chunks of 5; the CPU work runs in worker threads so the event
loop keeps serving requests.

Per cell and window (24 h / 7 d / 30 d by resolution time, out-of-sample only: signal bar >= the slot's calibration
cutoff): n, WR, PF, net R, avg win R, avg loss R. Status from the 30 d window (fallback: all OOS) with n >= 8:
  ACİL_İYİLEŞTİRME  WR < 60 %
  HEDEF_70          60 % <= WR < 70 %
  HEDEF_TUTTU       WR >= 70 %
  YETERSİZ_VERİ     fewer than 8 resolved OOS signals

Every ACİL_İYİLEŞTİRME / HEDEF_70 cell is fed to the AI brain (skipped when the SHA-1 digest of its resolved OOS signals
is unchanged since the last feed):
  * the evaluation itself runs the self-healing ParityBrainStore hook (post-mortem + blind-gated remediation);
  * V10 Tier-1 evolution (ADWIN / payoff trap / Thompson-ranked mutations, blind validator v2) via evolve_cell_sync;
  * precision meta gate: p_min chosen on the older 70 % of the cell's resolved signals (causal probabilities), tested
    once on the newest 30 %; a pass is stored and applied to signals from its activation time onward (lookahead = 0).
Everything is persisted in the NOVA SQLite database with bounded retention (60 days, row caps).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Awaitable, Callable, Optional, Sequence

import numpy as np

from app.nova.config_state import (
    _INITIALIZED_WAL_PATHS,
    ensure_wal_once_sync,
    open_ro_conn_sync,
)

logger = logging.getLogger(__name__)

NOVA_TFS: tuple[str, ...] = ("1m", "5m", "10m", "15m", "30m", "1h", "4h")
CHUNK_PAIRS = 4
POOL80_CHUNK_SLEEP_SEC = 1.2
RUN_HOUR_UTC, RUN_MINUTE_UTC = 0, 15  # 03:15 TSİ (UTC+3)
TSI_OFFSET_SEC = 3 * 3600
RETENTION_DAYS = 60
MAX_ROWS = 60_000
MIN_N = 8
WINDOWS: tuple[tuple[str, int], ...] = (("24s", 86400), ("7g", 7 * 86400), ("30g", 30 * 86400))
META_GRID: tuple[float, ...] = (0.50, 0.55, 0.60)
MAX_CORE_SEARCHES_PER_RUN = 16  # V12.6: raised from 6 -> 16 across 80-pair universe, prioritized by bleed volume
INTRADAY_INTERVAL_SEC = 4 * 3600
INTRADAY_FWD_MIN_TRADES = 12
INTRADAY_BLEED_MAX_WR = 48.0
INTRADAY_BLEED_MAX_PF = 0.85
INTRADAY_CELL_COOLDOWN_SEC = 3 * 3600
INTRADAY_MAX_CORE_SEARCHES = 8  # V12.6: raised from 4 -> 8
SHIELD_MIN_TRADES = 12
SHIELD_DEFAULT_MIN_CONFLUENCE = 2
SHIELD_DEFAULT_P_MIN = 0.64
PRECISION_SHIELD_PUBLIC_TR = "Yapay Zekâ Keskin Nişancı Koruması (Yüksek Seçicilik Aktif)"
ENGINE_TR = {"ANTI_GRAVITY_V6": "Anti-Gravity V6 (1d31f59) parça motoru", "UNIFIED_AI_CORE": "Birleşik AI Çekirdeği", "UNIFIED_AI_CORE_OVERRIDE": "Birleşik AI Çekirdeği (günlük kör test)",
             "LEGACY": "Klasik konsey"}
STATUS_TR = {
    "ACİL_İYİLEŞTİRME": "Acil iyileştirme (isabet %60 altı)",
    "HEDEF_70": "Hedef %70 (isabet %60–69.9)",
    "HEDEF_TUTTU": "Hedef tuttu (isabet %70+)",
    "YETERSİZ_VERİ": "Yetersiz veri (8'den az sonuçlanmış OOS sinyal)",
    "VERİ_YOK": "Veri alınamadı",
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS v101_daily_runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_ts INTEGER NOT NULL,
    finished_ts INTEGER,
    day_tsi TEXT NOT NULL,
    trigger TEXT NOT NULL,
    summary_json TEXT
);
CREATE TABLE IF NOT EXISTS v101_daily_accuracy (
    run_id INTEGER NOT NULL,
    cell TEXT NOT NULL,
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    status TEXT NOT NULL,
    stats_json TEXT NOT NULL,
    fed INTEGER NOT NULL DEFAULT 0,
    feed_json TEXT,
    created_ts INTEGER NOT NULL,
    PRIMARY KEY (run_id, cell)
);
CREATE TABLE IF NOT EXISTS v101_feed_digest (
    cell TEXT PRIMARY KEY,
    digest TEXT NOT NULL,
    fed_ts INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS v101_meta_gate (
    cell TEXT NOT NULL,
    activated_ts INTEGER NOT NULL,
    p_min REAL NOT NULL,
    evidence_json TEXT NOT NULL,
    PRIMARY KEY (cell, activated_ts)
);
CREATE TABLE IF NOT EXISTS v126_precision_shield (
    cell TEXT PRIMARY KEY,
    activated_ts INTEGER NOT NULL,
    min_confluence INTEGER NOT NULL,
    p_min REAL NOT NULL,
    strict_entry INTEGER NOT NULL,
    reason_tr TEXT NOT NULL,
    stats_json TEXT NOT NULL,
    active INTEGER NOT NULL DEFAULT 1
);
"""


def window_stats(rs: Sequence[float]) -> dict[str, Any]:
    a = [float(r) for r in rs]
    n = len(a)
    wins = [r for r in a if r > 0]
    losses = [-r for r in a if r <= 0]
    gw, gl = float(sum(wins)), float(sum(losses))
    return {
        "count": n,
        "win_rate_pct": round(100.0 * len(wins) / n, 1) if n else 0.0,
        "profit_factor": round(gw / gl, 2) if gl > 1e-9 else (99.0 if gw > 0 else 0.0),
        "net_r": round(float(sum(a)), 2),
        "avg_win_r": round(gw / len(wins), 3) if wins else 0.0,
        "avg_loss_r": round(gl / len(losses), 3) if losses else 0.0,
    }


def classify(stats: dict[str, Any]) -> str:
    n = int(stats.get("count") or 0)
    if n < MIN_N:
        return "YETERSİZ_VERİ"
    wr = float(stats.get("win_rate_pct") or 0.0)
    if wr < 60.0:
        return "ACİL_İYİLEŞTİRME"
    if wr < 70.0:
        return "HEDEF_70"
    return "HEDEF_TUTTU"


def _resolved_oos(signals: Sequence[dict[str, Any]], cutoff_ts: int) -> list[dict[str, Any]]:
    return [s for s in signals if s.get("outcome") in ("TP_HIT", "SL_HIT") and int(s.get("bar_ts") or 0) >= int(cutoff_ts)
            and s.get("resolved_ts")]


def _r(s: dict[str, Any]) -> float:
    return float(s.get("realized_r", s.get("net_r", 0.0)) or 0.0)


def measure_cell(signals: Sequence[dict[str, Any]], cutoff_ts: int, now_ts: float) -> dict[str, Any]:
    """Rolling OOS windows by resolution time; status from 30 d (fallback: all OOS)."""
    oos = _resolved_oos(signals, cutoff_ts)
    out: dict[str, Any] = {}
    for name, span in WINDOWS:
        out[name] = window_stats([_r(s) for s in oos if int(s["resolved_ts"]) > now_ts - span])
    out["oos_tum"] = window_stats([_r(s) for s in oos])
    basis = "30g" if out["30g"]["count"] >= MIN_N else "oos_tum"
    out["status_basis"] = basis
    out["status"] = classify(out[basis])
    out["status_tr"] = STATUS_TR[out["status"]]
    return out


def signals_digest(signals: Sequence[dict[str, Any]], cutoff_ts: int) -> str:
    rows = sorted((int(s.get("bar_ts") or 0), str(s.get("direction")), str(s.get("outcome")), round(_r(s), 4))
                  for s in _resolved_oos(signals, cutoff_ts))
    return hashlib.sha1(json.dumps(rows).encode()).hexdigest()


def active_slot_info(symbol: str, asset_class: str, tf: str) -> dict[str, Any]:
    """Which decision path the cell runs right now (the report measures exactly this slot's full OOS window)."""
    try:
        from app.nova.core_override import active_engine_label, apply_core_override
        from app.nova.engine import get_slot_config, resolve_asset_group

        slot = apply_core_override(get_slot_config(symbol, resolve_asset_group(symbol, asset_class), tf), symbol, tf)
        label = active_engine_label(slot)
        src = str((slot.get("evidence") or {}).get("source") or (slot.get("core_override") or {}).get("source") or "")
        return {"active_engine": label, "active_engine_tr": ENGINE_TR[label], "active_source": src[:80],
                "one_open_per_side": bool(slot.get("one_open_per_side")) or label not in ("LEGACY", "ANTI_GRAVITY_V6")}
    except Exception as exc:  # never blocks the sweep
        return {"active_engine": "BİLİNMİYOR", "active_engine_tr": "Bilinmiyor", "active_source": str(exc)[:80]}


def registry_fingerprint() -> str:
    """Changes whenever a walk-forward rewrites the registry (new core slots / locks)."""
    try:
        from app.nova.engine import load_nova_registry

        from app.nova.ledger import slot_fingerprint

        reg = load_nova_registry()
        # V12.1: every decision-relevant slot field (engine, books, core, entry / exit policy, one-open), plus group slots
        rows = sorted((k, slot_fingerprint(v), str((v.get("evidence") or {}).get("source") or ""))
                      for k, v in (reg.get("pair_slots") or {}).items())
        rows.append(("__group__", slot_fingerprint(reg.get("slots") or {}), ""))
        return hashlib.sha1(json.dumps(rows).encode()).hexdigest()[:16]
    except Exception:
        return ""


def tsi_day(ts: float) -> str:
    return time.strftime("%Y-%m-%d", time.gmtime(ts + TSI_OFFSET_SEC))


def next_run_ts(now: float) -> float:
    day0 = int(now // 86400) * 86400
    t = day0 + RUN_HOUR_UTC * 3600 + RUN_MINUTE_UTC * 60
    return float(t if t > now else t + 86400)


_MIGRATED_V134_SHIELD_PATHS: set[str] = set()


def _migrate_v126_precision_shield_v134_sync(conn: sqlite3.Connection, db_path: Path) -> int:
    """One-time idempotent startup migration upgrading all active `v126_precision_shield` rows to `full_window_quarantine=True` and `aplus_only=True`."""
    p_key = str(db_path.resolve()) if db_path else ""
    if p_key and p_key in _MIGRATED_V134_SHIELD_PATHS:
        return 0
    upgraded = 0
    try:
        has_sh = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='v126_precision_shield'"
        ).fetchone()
        if not has_sh:
            if p_key:
                _MIGRATED_V134_SHIELD_PATHS.add(p_key)
            return 0
        rows = conn.execute("SELECT cell, stats_json FROM v126_precision_shield WHERE active = 1").fetchall()
        for r in rows:
            cell_k = str(r[0] or "")
            try:
                st = json.loads(str(r[1] or "{}")) if r[1] else {}
            except Exception:
                st = {}
            if not isinstance(st, dict):
                st = {}
            if st.get("full_window_quarantine") is not True or st.get("aplus_only") is not True:
                st["full_window_quarantine"] = True
                st["aplus_only"] = True
                conn.execute(
                    "UPDATE v126_precision_shield SET stats_json = ? WHERE cell = ?",
                    (json.dumps(st, ensure_ascii=False, default=str), cell_k),
                )
                upgraded += 1
        if upgraded > 0:
            conn.commit()
        if p_key:
            _MIGRATED_V134_SHIELD_PATHS.add(p_key)
    except sqlite3.Error:
        pass
    return upgraded


class GovernorStore:
    def __init__(self, db_path: Optional[Path] = None) -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._ready = False
        self._shield_cache: dict[str, tuple[float, Optional[dict[str, Any]]]] = {}
        try:
            if self._resolve_path().exists():
                self._ensure_v134_shield_migrated_once()
        except Exception:
            pass

    def _resolve_path(self) -> Path:
        if self._db_path is not None:
            return Path(self._db_path)
        from app.nova.config_state import nova_db_path

        return nova_db_path()

    def _ensure_v134_shield_migrated_once(self) -> None:
        p = self._resolve_path()
        p_key = str(p.resolve())
        if p_key in _MIGRATED_V134_SHIELD_PATHS or not p.exists():
            return
        try:
            with self._lock, self._conn() as c:
                _migrate_v126_precision_shield_v134_sync(c, p)
        except Exception:
            pass

    def _ro_conn(self) -> Optional[sqlite3.Connection]:
        return open_ro_conn_sync(self._resolve_path())

    def _conn(self) -> sqlite3.Connection:
        p = self._resolve_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        c = sqlite3.connect(str(p), timeout=15.0)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA busy_timeout=15000;")
        c.execute("PRAGMA synchronous=NORMAL;")
        c.execute("PRAGMA temp_store=MEMORY;")
        ensure_wal_once_sync(c, p)
        if not self._ready:
            has_sh = c.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='v126_precision_shield'"
            ).fetchone()
            if not has_sh:
                c.executescript(SCHEMA)
            _migrate_v126_precision_shield_v134_sync(c, p)
            self._ready = True
        elif str(p.resolve()) not in _MIGRATED_V134_SHIELD_PATHS:
            _migrate_v126_precision_shield_v134_sync(c, p)
        return c

    def start_run(self, trigger: str, now: float) -> int:
        with self._lock, self._conn() as c:
            cur = c.execute("INSERT INTO v101_daily_runs (started_ts, day_tsi, trigger) VALUES (?,?,?)", (int(now), tsi_day(now), trigger))
            return int(cur.lastrowid)

    def finish_run(self, run_id: int, summary: dict[str, Any]) -> None:
        with self._lock, self._conn() as c:
            c.execute("UPDATE v101_daily_runs SET finished_ts = ?, summary_json = ? WHERE run_id = ?",
                      (int(time.time()), json.dumps(summary, ensure_ascii=False), run_id))

    def put_cell(self, run_id: int, cell: str, symbol: str, tf: str, stats: dict[str, Any], fed: bool, feed: Optional[dict[str, Any]]) -> None:
        with self._lock, self._conn() as c:
            c.execute("INSERT OR REPLACE INTO v101_daily_accuracy (run_id, cell, symbol, timeframe, status, stats_json, fed, feed_json, created_ts) "
                      "VALUES (?,?,?,?,?,?,?,?,?)", (run_id, cell, symbol, tf, stats.get("status", "VERİ_YOK"),
                                                    json.dumps(stats, ensure_ascii=False), 1 if fed else 0,
                                                    json.dumps(feed, ensure_ascii=False, default=str) if feed else None, int(time.time())))

    def digest(self, cell: str) -> Optional[str]:
        ro = self._ro_conn()
        if ro is None:
            return None
        try:
            r = ro.execute("SELECT digest FROM v101_feed_digest WHERE cell = ?", (cell,)).fetchone()
        except sqlite3.Error:
            return None
        finally:
            ro.close()
        return str(r["digest"]) if r else None

    def set_digest(self, cell: str, digest: str) -> None:
        with self._lock, self._conn() as c:
            c.execute("INSERT OR REPLACE INTO v101_feed_digest (cell, digest, fed_ts) VALUES (?,?,?)", (cell, digest, int(time.time())))

    def activate_meta_gate(self, cell: str, p_min: float, evidence: dict[str, Any], ts: Optional[int] = None) -> None:
        with self._lock, self._conn() as c:
            c.execute("INSERT OR REPLACE INTO v101_meta_gate (cell, activated_ts, p_min, evidence_json) VALUES (?,?,?,?)",
                      (cell, int(ts or time.time()), float(p_min), json.dumps(evidence, ensure_ascii=False, default=str)))

    def live_meta_gate(self, cell: str) -> Optional[dict[str, Any]]:
        ro = self._ro_conn()
        if ro is None:
            return None
        try:
            r = ro.execute("SELECT activated_ts, p_min FROM v101_meta_gate WHERE cell = ? ORDER BY activated_ts DESC LIMIT 1", (cell,)).fetchone()
        except sqlite3.Error:
            return None
        finally:
            ro.close()
        return {"p_min": float(r["p_min"]), "activated_ts": int(r["activated_ts"])} if r else None

    def activate_precision_shield(
        self,
        cell: str,
        stats: dict[str, Any],
        *,
        ts: Optional[int] = None,
        min_confluence: int = SHIELD_DEFAULT_MIN_CONFLUENCE,
        p_min: float = SHIELD_DEFAULT_P_MIN,
        strict_entry: bool = True,
        reason_tr: str = PRECISION_SHIELD_PUBLIC_TR,
    ) -> dict[str, Any]:
        act_ts = int(ts if ts is not None else time.time())
        stats_payload = {
            **(stats or {}),
            "aplus_only": True,
            "full_window_quarantine": True,
        }
        with self._lock, self._conn() as c:
            prev = c.execute(
                "SELECT activated_ts, active FROM v126_precision_shield WHERE cell = ?",
                (cell,),
            ).fetchone()
            if prev is not None and int(prev["active"] or 0) == 1 and int(prev["activated_ts"] or 0) > 0:
                # Preserve original causal activation timestamp when already active so historical cut never shifts forward
                act_ts = min(act_ts, int(prev["activated_ts"]))
            c.execute(
                """
                INSERT INTO v126_precision_shield (
                    cell, activated_ts, min_confluence, p_min, strict_entry, reason_tr, stats_json, active
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 1)
                ON CONFLICT(cell) DO UPDATE SET
                    activated_ts = excluded.activated_ts,
                    min_confluence = excluded.min_confluence,
                    p_min = excluded.p_min,
                    strict_entry = excluded.strict_entry,
                    reason_tr = excluded.reason_tr,
                    stats_json = excluded.stats_json,
                    active = 1
                """,
                (
                    cell,
                    act_ts,
                    int(min_confluence),
                    float(p_min),
                    1 if strict_entry else 0,
                    str(reason_tr),
                    json.dumps(stats_payload, ensure_ascii=False, default=str),
                ),
            )
            val = {
                "cell": cell,
                "active": True,
                "activated_ts": act_ts,
                "min_confluence": int(min_confluence),
                "p_min": float(p_min),
                "strict_entry": bool(strict_entry),
                "aplus_only": True,
                "exclude_from_sim": bool(stats_payload.get("exclude_from_sim", True)),
                "full_window_quarantine": True,
                "retest_after_ts": int(stats_payload.get("retest_after_ts") or 0),
                "reason_tr": str(reason_tr),
                "status_tr": PRECISION_SHIELD_PUBLIC_TR,
            }
            self._shield_cache[cell] = (time.time(), val)
            return val

    def deactivate_precision_shield(self, cell: str) -> bool:
        with self._lock, self._conn() as c:
            cur = c.execute("UPDATE v126_precision_shield SET active = 0 WHERE cell = ? AND active = 1", (cell,))
            self._shield_cache[cell] = (time.time(), None)
            return int(cur.rowcount or 0) > 0

    def live_precision_shield(self, cell: str) -> Optional[dict[str, Any]]:
        now = time.time()
        hit = self._shield_cache.get(cell)
        if hit is not None and (now - hit[0]) < 30.0:
            return hit[1]
        ro = self._ro_conn()
        if ro is None:
            return None
        try:
            r = ro.execute(
                """
                SELECT activated_ts, min_confluence, p_min, strict_entry, reason_tr, stats_json
                FROM v126_precision_shield
                WHERE cell = ? AND active = 1
                """,
                (cell,),
            ).fetchone()
        except sqlite3.Error:
            return None
        finally:
            ro.close()
        st_meta = json.loads(r["stats_json"] or "{}") if (r is not None and r["stats_json"]) else {}
        val = (
            {
                "cell": cell,
                "active": True,
                "activated_ts": int(r["activated_ts"]),
                "min_confluence": int(r["min_confluence"]),
                "p_min": float(r["p_min"]),
                "strict_entry": bool(r["strict_entry"]),
                "aplus_only": True,
                "exclude_from_sim": bool(st_meta.get("exclude_from_sim", True)),
                "full_window_quarantine": True,
                "retest_after_ts": int(st_meta.get("retest_after_ts") or 0),
                "reason_tr": str(r["reason_tr"]),
                "status_tr": PRECISION_SHIELD_PUBLIC_TR,
            }
            if r is not None
            else None
        )
        self._shield_cache[cell] = (now, val)
        return val

    def latest_report(self) -> dict[str, Any]:
        ro = self._ro_conn()
        if ro is None:
            return {"run": None, "cells": [], "summary": None}
        try:
            run = ro.execute("SELECT * FROM v101_daily_runs WHERE finished_ts IS NOT NULL ORDER BY run_id DESC LIMIT 1").fetchone()
            if run is None:
                running = ro.execute("SELECT * FROM v101_daily_runs ORDER BY run_id DESC LIMIT 1").fetchone()
                return {"run": dict(running) if running else None, "cells": [], "summary": None}
            rows = ro.execute("SELECT * FROM v101_daily_accuracy WHERE run_id = ? ORDER BY symbol, timeframe", (run["run_id"],)).fetchall()
        except sqlite3.Error:
            return {"run": None, "cells": [], "summary": None}
        finally:
            ro.close()
        cells = [{"cell": r["cell"], "symbol": r["symbol"], "timeframe": r["timeframe"], "status": r["status"],
                  "stats": json.loads(r["stats_json"]), "fed": bool(r["fed"]), "feed": json.loads(r["feed_json"]) if r["feed_json"] else None}
                 for r in rows]
        return {"run": {k: run[k] for k in ("run_id", "started_ts", "finished_ts", "day_tsi", "trigger")},
                "summary": json.loads(run["summary_json"] or "{}"), "cells": cells}

    def last_finished_ts(self) -> int:
        with self._lock, self._conn() as c:
            r = c.execute("SELECT MAX(finished_ts) AS t FROM v101_daily_runs").fetchone()
        return int(r["t"] or 0) if r else 0

    def prune(self, now: float) -> None:
        cut = int(now - RETENTION_DAYS * 86400)
        with self._lock, self._conn() as c:
            old = [r["run_id"] for r in c.execute("SELECT run_id FROM v101_daily_runs WHERE started_ts < ?", (cut,)).fetchall()]
            for rid in old:
                c.execute("DELETE FROM v101_daily_accuracy WHERE run_id = ?", (rid,))
                c.execute("DELETE FROM v101_daily_runs WHERE run_id = ?", (rid,))
            n = int(c.execute("SELECT COUNT(*) FROM v101_daily_accuracy").fetchone()[0])
            if n > MAX_ROWS:
                c.execute("DELETE FROM v101_daily_accuracy WHERE run_id IN (SELECT run_id FROM v101_daily_runs ORDER BY run_id ASC LIMIT ?)",
                          (max(1, (n - MAX_ROWS) // 120 + 1),))


_STORE: Optional[GovernorStore] = None
_STORE_LOCK = threading.Lock()


def get_governor_store() -> GovernorStore:
    global _STORE
    with _STORE_LOCK:
        if _STORE is None:
            _STORE = GovernorStore()
        return _STORE


def reset_governor_store_for_tests(db_path: Optional[Path] = None) -> GovernorStore:
    global _STORE
    with _STORE_LOCK:
        if db_path is not None:
            _MIGRATED_V134_SHIELD_PATHS.discard(str(Path(db_path).resolve()))
        _STORE = GovernorStore(db_path)
        return _STORE


def all_80_governor_instruments() -> list[Any]:
    """Tier-1 17 core `INSTRUMENTS` first, followed by the remaining 63 `POOL_80_INSTRUMENTS` (total 80 pairs)."""
    from app.market.instruments import INSTRUMENTS, POOL_80_INSTRUMENTS

    return list(INSTRUMENTS.values()) + [sp for s, sp in POOL_80_INSTRUMENTS.items() if s not in INSTRUMENTS]


def resolve_any_80_instrument(symbol: str) -> Any:
    from app.market.instruments import resolve_any_80_instrument as _resolve_80

    return _resolve_80(symbol)


def is_bleeding_for_precision_shield(st: Optional[dict[str, Any]]) -> bool:
    """True when a cell has `n >= 12` resolved trades with `WR < 48.0%` or (`WR < 52.0%` and `PF < 0.85`)."""
    if not isinstance(st, dict):
        return False
    n = int(st.get("count") or 0)
    if n < SHIELD_MIN_TRADES:
        return False
    wr = float(st.get("win_rate_pct") or 0.0)
    pf = float(st.get("profit_factor") or 0.0)
    return bool(wr < 48.0 or (wr < 52.0 and pf < 0.85))


def select_bleeding_shield_basis(stats: dict[str, Any], cell: str) -> Optional[dict[str, Any]]:
    """Checks both the cell's active OOS window and active-slot live-forward ledger health."""
    basis_key = str(stats.get("status_basis") or "oos_tum")
    cand_oos = stats.get(basis_key) if isinstance(stats.get(basis_key), dict) else stats.get("oos_tum")
    if is_bleeding_for_precision_shield(cand_oos):
        return {"basis": basis_key, **(cand_oos or {})}
    if is_bleeding_for_precision_shield(stats.get("oos_tum")):
        return {"basis": "oos_tum", **(stats.get("oos_tum") or {})}
    try:
        from app.nova.evolution_v10 import live_forward_cell_health_sync

        lf = live_forward_cell_health_sync(cell)
        if is_bleeding_for_precision_shield(lf):
            return {"basis": "live_forward", **lf}
    except Exception:
        pass
    return None


def live_precision_shield_for(symbol: str, tf: str) -> Optional[dict[str, Any]]:
    """Active causal precision quarantine shield for `(symbol, tf)` (None on XAUUSD 5m/10m, healthy locked winners, or active core overrides)."""
    sym_u = str(symbol or "").strip().upper()
    if not sym_u or (sym_u == "XAUUSD" and tf in ("5m", "10m")):
        return None
    cell = f"{sym_u}|{tf}"
    try:
        from app.nova.core_override import is_override_locked, live_core_override_for

        if is_override_locked(cell):
            return None
        if live_core_override_for(sym_u, tf) is not None:
            return None
        return get_governor_store().live_precision_shield(cell)
    except Exception:
        return None


def live_meta_gate_for(symbol: str, tf: str) -> Optional[dict[str, Any]]:
    """Promoted online meta gate for a cell (None for healthy locked winners or when none was promoted)."""
    from app.nova.core_override import is_override_locked

    cell = f"{symbol}|{tf}"
    if is_override_locked(cell):
        return None
    try:
        return get_governor_store().live_meta_gate(cell)
    except Exception:
        return None


def meta_gate_trial(signals: Sequence[dict[str, Any]], x: dict[str, np.ndarray], *, tf_sec: int, cutoff_ts: int = 0) -> dict[str, Any]:
    """
    Causal meta gate trial: probabilities from precision_meta_gate (each decided only from earlier resolved trades);
    p_min chosen on the older 70 % of resolved signals, then tested once on the newest 30 %.
    """
    from app.nova.evolution_v10 import is_payoff_trap
    from app.nova.precision_meta_gate import score_candidates

    sigs = sorted([s for s in signals if s.get("outcome") in ("TP_HIT", "SL_HIT")], key=lambda s: int(s.get("bar_ts") or 0))
    if len(sigs) < 40:
        return {"promote": False, "reason_tr": "meta filtre için yeterli sonuçlanmış sinyal yok", "n": len(sigs)}
    probs = score_candidates(sigs, x, tf_sec=tf_sec)
    k = int(0.7 * len(sigs))
    calib, hold = list(zip(sigs[:k], probs[:k])), list(zip(sigs[k:], probs[k:]))

    def st(rows: list[tuple[dict[str, Any], Optional[float]]], p: float) -> dict[str, Any]:
        out = window_stats([_r(s) for s, q in rows if q is None or q >= p])
        out["n"] = out["count"]
        out["payoff"] = round(out["avg_win_r"] / out["avg_loss_r"], 3) if out["avg_loss_r"] > 0 else 0.0
        return out

    base_c = st(calib, 0.0)
    best_p, best_score = 0.0, None
    for p in META_GRID:
        c = st(calib, p)
        if c["count"] < max(MIN_N, int(0.5 * base_c["count"])) or c["net_r"] <= 0:
            continue
        score = (c["win_rate_pct"] - 50.0) / 10.0 + c["net_r"] / max(np.sqrt(c["count"]), 1.0)
        if best_score is None or score > best_score:
            best_p, best_score = p, score
    if best_p <= 0:
        return {"promote": False, "reason_tr": "kalibrasyon bölümünde pozitif meta eşiği bulunamadı", "calib_base": base_c}
    b, c = st(hold, 0.0), st(hold, best_p)
    ok = (c["count"] >= max(MIN_N, int(0.4 * b["count"])) and c["net_r"] > 0 and c["net_r"] > b["net_r"]
          and c["profit_factor"] > b["profit_factor"] and not is_payoff_trap(c))
    return {"promote": bool(ok), "p_min": best_p, "holdout_base": b, "holdout_meta": c, "calib_base": base_c,
            "reason_tr": "kör test geçildi" if ok else "kör test bölümünde temel slotu geçemedi"}


EvalFn = Callable[[Any, str], Awaitable[Optional[dict[str, Any]]]]


class DailyNovaAccuracyGovernor:
    def __init__(self, store: Optional[GovernorStore] = None) -> None:
        self.store = store or get_governor_store()
        self.running = False

    async def run_once(self, evaluate: EvalFn, *, specs: Optional[Sequence[Any]] = None, trigger: str = "schedule",
                       feed: bool = True, now: Optional[float] = None,
                       load_x: Optional[Callable[[Any, str], Awaitable[Optional[dict[str, Any]]]]] = None) -> dict[str, Any]:
        """
        evaluate(spec, tf) -> {"signals": [...], "calibration_cutoff_ts": int} or None.
        load_x(spec, tf) -> {"x": indicators, "tf_sec": int, "cost_rate": float, "decimals": int, "regime": str} (feeding).
        """
        if self.running:
            return {"ok": False, "message_tr": "Günlük isabet ölçümü zaten çalışıyor."}
        self.running = True
        t0 = time.time()
        now_ts = float(now or t0)
        using_default_80_universe = specs is None
        if specs is None:
            specs = all_80_governor_instruments()
        from app.market.instruments import INSTRUMENTS
        from app.nova.core_override import is_override_locked, live_core_override_for

        async def _yield_to_foreground() -> None:
            try:
                from app.nova.router import wait_for_foreground_idle

                await wait_for_foreground_idle()
            except Exception:
                await asyncio.sleep(0)

        run_id = await asyncio.to_thread(self.store.start_run, trigger, now_ts)
        counts: dict[str, int] = {}
        engine_counts: dict[str, int] = {}
        engine_status: dict[str, dict[str, int]] = {}
        fed_cells: list[str] = []
        promoted: list[dict[str, Any]] = []
        shielded_cells: list[str] = []
        core_searches = 0
        # Deferred core-search candidates across all 80 pairs ranked by `n * max(0, 55.0 - wr)` DESC
        core_candidates: list[tuple[float, Any, str, str, list[dict[str, Any]], int, dict[str, Any], dict[str, Any]]] = []
        try:
            for c0 in range(0, len(specs), CHUNK_PAIRS):
                await _yield_to_foreground()
                chunk_specs = specs[c0 : c0 + CHUNK_PAIRS]
                is_pool80_tail_chunk = using_default_80_universe and any(sp.symbol not in INSTRUMENTS for sp in chunk_specs)
                for spec in chunk_specs:
                    for tf in NOVA_TFS:
                        await _yield_to_foreground()
                        cell = f"{spec.symbol}|{tf}"
                        try:
                            ev = await evaluate(spec, tf)
                        except Exception as exc:  # one failing feed never stops the sweep
                            logger.warning("[GOVERNOR] %s eval failed: %s", cell, exc)
                            ev = None
                        if not ev:
                            stats = {"status": "VERİ_YOK", "status_tr": STATUS_TR["VERİ_YOK"]}
                            await asyncio.to_thread(self.store.put_cell, run_id, cell, spec.symbol, tf, stats, False, None)
                            counts["VERİ_YOK"] = counts.get("VERİ_YOK", 0) + 1
                            continue
                        sigs = ev.get("signals") or []
                        cut = int(ev.get("calibration_cutoff_ts") or 0)
                        stats = await asyncio.to_thread(measure_cell, sigs, cut, now_ts)
                        stats.update(await asyncio.to_thread(active_slot_info, spec.symbol, str(getattr(spec, "asset_class", "") or ""), tf))
                        counts[stats["status"]] = counts.get(stats["status"], 0) + 1
                        eng = str(stats.get("active_engine"))
                        engine_counts[eng] = engine_counts.get(eng, 0) + 1
                        engine_status.setdefault(eng, {})[stats["status"]] = engine_status.setdefault(eng, {}).get(stats["status"], 0) + 1
                        fed, feed_out = False, None
                        from app.nova.core_override import is_healthy_winner_immune

                        basis_st = stats.get(str(stats.get("status_basis") or "oos_tum")) or {}
                        n_basis = int(basis_st.get("count") or 0)
                        wr_basis = float(basis_st.get("win_rate_pct") or 0.0)
                        pf_basis = float(basis_st.get("profit_factor") or 0.0)
                        cell_locked = await asyncio.to_thread(is_healthy_winner_immune, spec.symbol, tf, stats=basis_st)
                        bleed_priority = float(n_basis) * max(0.0, 60.0 - wr_basis)

                        if feed and stats["status"] in ("ACİL_İYİLEŞTİRME", "HEDEF_70"):
                            # V13: Always enqueue `< 60%` (`ACİL_İYİLEŞTİRME`) non-immune cells into ReactiveBrainTrainer
                            # (zero SHA-1 freeze, zero 16/day cap; ReactiveBrainTrainer uses deep 1800-3000 bar synthesis).
                            if not cell_locked and stats["status"] == "ACİL_İYİLEŞTİRME":
                                try:
                                    from app.nova.reactive_brain import compute_discomfort_score, get_reactive_brain_trainer

                                    get_reactive_brain_trainer().store.enqueue_cell(
                                        spec.symbol,
                                        tf,
                                        trigger_code="SUB_60_ACCURACY_GAP",
                                        discomfort_score=compute_discomfort_score(wr_basis, pf_basis, 0),
                                        now_ts=now_ts,
                                    )
                                except Exception:
                                    pass
                            digest = await asyncio.to_thread(signals_digest, sigs, cut)
                            if digest != await asyncio.to_thread(self.store.digest, cell):
                                feed_out = await self._feed(spec, tf, sigs, cut, load_x, core_search=False)
                                await asyncio.to_thread(self.store.set_digest, cell, digest)
                                fed = True
                                fed_cells.append(cell)
                                if feed_out and feed_out.get("meta_gate", {}).get("promote"):
                                    promoted.append({"cell": cell, "kind": "META_GATE", "p_min": feed_out["meta_gate"]["p_min"]})
                                if feed_out and (feed_out.get("evolution") or {}).get("status") == "PROMOTED":
                                    promoted.append({"cell": cell, "kind": "TIER1_RULE"})
                                if not cell_locked and stats["status"] == "ACİL_İYİLEŞTİRME" and load_x is not None:
                                    core_candidates.append(
                                        (bleed_priority, spec, tf, cell, list(sigs), cut, stats, dict(feed_out or {}))
                                    )
                            else:
                                feed_out = {"skipped_tr": "sinyal kümesi değişmedi; V13 öz-eğitim kuyruğu aktif"}

                        # If this cell already has a promoted core override, ensure any prior shield is auto-released
                        if not cell_locked and await asyncio.to_thread(live_core_override_for, spec.symbol, tf) is not None:
                            await asyncio.to_thread(self.store.deactivate_precision_shield, cell)
                        elif not cell_locked and not any(c_item[3] == cell for c_item in core_candidates):
                            bleed_st = await asyncio.to_thread(select_bleeding_shield_basis, stats, cell)
                            if bleed_st is not None:
                                sh_info = await asyncio.to_thread(
                                    self.store.activate_precision_shield,
                                    cell,
                                    bleed_st,
                                    ts=int(now_ts),
                                )
                                shielded_cells.append(cell)
                                feed_out = {**(feed_out or {}), "precision_shield": sh_info}

                        await asyncio.to_thread(self.store.put_cell, run_id, cell, spec.symbol, tf, stats, fed, feed_out)
                        await asyncio.sleep(0)
                if using_default_80_universe:
                    await asyncio.sleep(POOL80_CHUNK_SLEEP_SEC if is_pool80_tail_chunk else 0.5)
                else:
                    await asyncio.sleep(0.05)

            # V13: No artificial 16/day cap — evaluate core_candidates cooperatively (yielding to foreground HTTP traffic)
            # across all eligible `< 60%` cells (Legacy, V6, drifted Core, and non-locked `< 60%` XAUUSD via GoldCellTrainer).
            if core_candidates:
                core_candidates.sort(key=lambda item: -item[0])
                for _prio, c_spec, c_tf, c_cell, c_sigs, _c_cut, c_stats, c_feed in core_candidates:
                    await _yield_to_foreground()
                    core_res: Optional[dict[str, Any]] = None
                    if load_x is not None:
                        core_searches += 1
                        ctx_c = await load_x(c_spec, c_tf)
                        if ctx_c:
                            core_res = await self._core_search(c_spec, c_tf, c_sigs, ctx_c)
                            c_feed["core_override"] = core_res
                    if core_res and core_res.get("promote"):
                        await asyncio.to_thread(self.store.deactivate_precision_shield, c_cell)
                        promoted.append(
                            {
                                "cell": c_cell,
                                "kind": "UNIFIED_AI_CORE",
                                "holdout": core_res.get("holdout"),
                            }
                        )
                    else:
                        bleed_st = await asyncio.to_thread(select_bleeding_shield_basis, c_stats, c_cell)
                        if bleed_st is not None:
                            sh_info = await asyncio.to_thread(
                                self.store.activate_precision_shield,
                                c_cell,
                                bleed_st,
                                ts=int(now_ts),
                            )
                            shielded_cells.append(c_cell)
                            c_feed["precision_shield"] = sh_info
                    await asyncio.to_thread(self.store.put_cell, run_id, c_cell, c_spec.symbol, c_tf, c_stats, True, c_feed)

            summary = {"cells": sum(counts.values()), "status_counts": counts, "fed_cells": fed_cells, "promotions": promoted,
                       "shielded_cells": sorted(set(shielded_cells)),
                       "secs": round(time.time() - t0, 1), "pairs": len(specs), "timeframes": list(NOVA_TFS),
                       # V11.2: the report measures each cell's ACTIVE slot over its full OOS window
                       "engine_counts": engine_counts, "engine_status_counts": engine_status,
                       "core_searches": core_searches, "registry_fp": await asyncio.to_thread(registry_fingerprint)}
            await asyncio.to_thread(self.store.finish_run, run_id, summary)
            await asyncio.to_thread(self.store.prune, now_ts)
            return {"ok": True, "run_id": run_id, **summary}
        finally:
            self.running = False

    async def _feed(self, spec: Any, tf: str, sigs: Sequence[dict[str, Any]], cut: int,
                    load_x: Optional[Callable[[Any, str], Awaitable[Optional[dict[str, Any]]]]],
                    core_search: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {"self_healing": "değerlendirme sırasında öz-iyileşme beyni beslendi"}
        if load_x is None:
            return out
        try:
            ctx = await load_x(spec, tf)
        except Exception as exc:
            return {**out, "error": str(exc)[:200]}
        if not ctx:
            return out
        from app.nova.core_override import is_override_locked
        from app.nova.evolution_v10 import evolve_cell_sync

        cell = f"{spec.symbol}|{tf}"
        if await asyncio.to_thread(is_override_locked, cell):
            return {**out, "locked": True}
        try:
            evo = await asyncio.to_thread(evolve_cell_sync, spec.symbol, tf, list(sigs), ctx["x"], tf_sec=int(ctx["tf_sec"]),
                                          cost_rate=float(ctx["cost_rate"]), decimals=int(ctx["decimals"]), regime=str(ctx.get("regime") or "TREND"))
            out["evolution"] = {k: evo.get(k) for k in ("status", "causes")}
        except Exception as exc:
            out["evolution"] = {"status": "ERROR", "error": str(exc)[:200]}
        try:
            mg = await asyncio.to_thread(meta_gate_trial, list(sigs), ctx["x"], tf_sec=int(ctx["tf_sec"]), cutoff_ts=cut)
            if mg.get("promote") and not self.store.live_meta_gate(cell):
                await asyncio.to_thread(self.store.activate_meta_gate, cell, float(mg["p_min"]), mg)
            out["meta_gate"] = {k: mg.get(k) for k in ("promote", "p_min", "reason_tr", "holdout_base", "holdout_meta")}
        except Exception as exc:
            out["meta_gate"] = {"promote": False, "error": str(exc)[:200]}
        if core_search:
            out["core_override"] = await self._core_search(spec, tf, sigs, ctx)
        return out

    async def _core_search(self, spec: Any, tf: str, sigs: Sequence[dict[str, Any]], ctx: dict[str, Any]) -> dict[str, Any]:
        """V13: per-(pair x timeframe) blind-validated algorithm synthesis (`GRADUATED_60_PLUS` + `STEPPING_STONE_UPGRADE`)."""
        from app.nova.core_override import get_core_override_store, is_override_locked, search_core_override_sync

        cell = f"{spec.symbol}|{tf}"
        if await asyncio.to_thread(is_override_locked, cell):
            return {"promote": False, "reason_tr": "kilitli kazanan"}
        if isinstance(ctx.get("bars"), list) and len(ctx["bars"]) >= 300:
            try:
                from app.nova.per_cell_trainer import apply_training_outcome_sync, train_cell_sync

                res_v13 = await asyncio.to_thread(
                    train_cell_sync,
                    ctx["bars"],
                    symbol=spec.symbol,
                    asset_class=spec.asset_class,
                    nova_tf=tf,
                    decimals=int(ctx["decimals"]),
                    base_signals=list(sigs),
                )
                await asyncio.to_thread(apply_training_outcome_sync, spec.symbol, tf, res_v13)
                return {
                    k: res_v13.get(k)
                    for k in ("promote", "outcome_tier", "reason_tr", "holdout", "holdout_base", "calibration", "secs")
                }
            except Exception as exc:
                return {"promote": False, "error": str(exc)[:200]}
        try:
            res = await asyncio.to_thread(search_core_override_sync, ctx["x"], symbol=spec.symbol, asset_class=spec.asset_class,
                                          tf=tf, decimals=int(ctx["decimals"]), base_signals=list(sigs))
        except Exception as exc:
            return {"promote": False, "error": str(exc)[:200]}
        if res.get("promote"):
            evidence = {k: res.get(k) for k in ("calibration", "holdout", "holdout_base", "cut_ts", "reason_tr", "lookahead_violations")}
            await asyncio.to_thread(get_core_override_store().activate, cell, res["core"], evidence)
            await asyncio.to_thread(self.store.deactivate_precision_shield, cell)
        return {k: res.get(k) for k in ("promote", "reason_tr", "holdout", "holdout_base", "calibration", "secs")}

    async def heal_bleeding_cell_intraday(
        self,
        spec: Any,
        tf: str,
        evaluate: EvalFn,
        load_x: Optional[Callable[[Any, str], Awaitable[Optional[dict[str, Any]]]]],
        *,
        now: Optional[float] = None,
    ) -> dict[str, Any]:
        """
        Lightweight intraday circuit-breaker for a single non-locked (or broken-lock) cell whose active slot has accumulated
        `>= 12` resolved live-forward / OOS signals with `WR < 48%` or (`WR < 52%` and `PF < 0.85`).
        Runs Tier-1 evolution + causal meta-gate trial + compact Unified AI Core override search, and activates
        `v126_precision_shield` at `activated_ts = int(now_ts)` (`lookahead = 0`) if core promotion fails.
        """
        from app.nova.core_override import is_override_locked

        cell = f"{spec.symbol}|{tf}"
        if (str(spec.symbol).upper() == "XAUUSD" and tf in ("5m", "10m")) or await asyncio.to_thread(is_override_locked, cell):
            return {"ok": False, "cell": cell, "skipped": "locked_or_gold_isolated"}
        now_ts = float(now or time.time())
        last_map = getattr(self, "_intraday_last_check", None)
        if last_map is None:
            last_map = {}
            self._intraday_last_check = last_map
        if now_ts - float(last_map.get(cell, 0.0)) < INTRADAY_CELL_COOLDOWN_SEC:
            return {"ok": False, "cell": cell, "skipped": "cooldown"}
        last_map[cell] = now_ts

        ev = await evaluate(spec, tf)
        if not ev:
            return {"ok": False, "cell": cell, "skipped": "no_eval"}
        sigs = ev.get("signals") or []
        cut = int(ev.get("calibration_cutoff_ts") or 0)
        stats = await asyncio.to_thread(measure_cell, sigs, cut, now_ts)
        stats.update(await asyncio.to_thread(active_slot_info, spec.symbol, str(getattr(spec, "asset_class", "") or ""), tf))
        oos_st = stats.get("30g") if int((stats.get("30g") or {}).get("count") or 0) >= MIN_N else (stats.get("oos_tum") or {})
        want_core = float(oos_st.get("win_rate_pct") or 0.0) < 60.0
        feed_out = dict(await self._feed(spec, tf, sigs, cut, load_x, core_search=want_core) or {})
        promoted_kinds: list[str] = []
        if (feed_out.get("evolution") or {}).get("status") == "PROMOTED":
            promoted_kinds.append("TIER1_RULE")
        if (feed_out.get("meta_gate") or {}).get("promote"):
            promoted_kinds.append("META_GATE")
        if (feed_out.get("core_override") or {}).get("promote"):
            promoted_kinds.append("UNIFIED_AI_CORE")
            await asyncio.to_thread(self.store.deactivate_precision_shield, cell)
        else:
            bleed_st = await asyncio.to_thread(select_bleeding_shield_basis, stats, cell)
            if bleed_st is not None:
                sh_info = await asyncio.to_thread(
                    self.store.activate_precision_shield,
                    cell,
                    bleed_st,
                    ts=int(now_ts),
                )
                feed_out["precision_shield"] = sh_info
                promoted_kinds.append("PRECISION_QUARANTINE_SHIELD")

        run_id = await asyncio.to_thread(self.store.start_run, f"intraday_heal:{cell}", now_ts)
        await asyncio.to_thread(self.store.put_cell, run_id, cell, spec.symbol, tf, stats, True, feed_out)
        await asyncio.to_thread(
            self.store.finish_run,
            run_id,
            {"trigger": "intraday_circuit_breaker", "cell": cell, "promoted": promoted_kinds},
        )
        return {"ok": True, "cell": cell, "promoted": promoted_kinds, "feed": feed_out}

    async def run_intraday_bleeding_sweep(
        self,
        evaluate: EvalFn,
        load_x: Optional[Callable[[Any, str], Awaitable[Optional[dict[str, Any]]]]],
        *,
        now: Optional[float] = None,
    ) -> dict[str, Any]:
        """Scans active-slot live-forward ledger every 4h across all 80 pairs for bleeding non-locked cells (`n>=12, WR<48%` or `WR<52% & PF<0.85`)."""
        from app.nova.core_override import is_override_locked
        from app.nova.ledger import _connect_ledger_sync, active_slot_fingerprint

        if self.running:
            return {"ok": False, "skipped": "daily_governor_running"}
        now_ts = float(now or time.time())

        def _find_bleeding_sync() -> list[tuple[str, str, int, float, float]]:
            conn = _connect_ledger_sync()
            try:
                rows = conn.execute(
                    """
                    SELECT symbol, timeframe, slot_fp, realized_r
                    FROM nova_signal_ledger
                    WHERE is_live_forward = 1 AND outcome IN ('TP_HIT', 'SL_HIT')
                    """
                ).fetchall()
            finally:
                conn.close()
            by_cell: dict[tuple[str, str], list[tuple[str, float]]] = {}
            for r in rows:
                by_cell.setdefault((str(r["symbol"]), str(r["timeframe"])), []).append(
                    (str(r["slot_fp"] or ""), float(r["realized_r"] or 0.0))
                )
            bleeding: list[tuple[float, float, str, str, int, float, float]] = []
            for (sym, tf), evs in by_cell.items():
                cell = f"{sym}|{tf}"
                if sym.upper() == "XAUUSD" or is_override_locked(cell):
                    continue
                try:
                    spec = resolve_any_80_instrument(sym)
                except Exception:
                    continue
                act_fp = active_slot_fingerprint(spec.symbol, spec.asset_class, tf)
                from app.nova.core_override import live_core_override_for

                strict_cell = (
                    live_core_override_for(spec.symbol, tf) is not None
                    or get_governor_store().live_precision_shield(cell) is not None
                )
                rs = [rv for fp, rv in evs if not act_fp or (fp == act_fp if strict_cell else fp in ("", act_fp))]
                if len(rs) < INTRADAY_FWD_MIN_TRADES:
                    continue
                st = window_stats(rs)
                if is_bleeding_for_precision_shield(st):
                    prio = float(st["count"]) * max(0.0, 55.0 - float(st["win_rate_pct"]))
                    bleeding.append(
                        (-prio, float(st["net_r"]), spec.symbol, tf, int(st["count"]), float(st["win_rate_pct"]), float(st["profit_factor"]))
                    )
            bleeding.sort(key=lambda z: (z[0], z[1]))
            return [(s, t, n, wr, pf) for _pr, _nr, s, t, n, wr, pf in bleeding[:INTRADAY_MAX_CORE_SEARCHES]]

        targets = await asyncio.to_thread(_find_bleeding_sync)
        healed: list[dict[str, Any]] = []
        for sym, tf, n_f, wr_f, pf_f in targets:
            try:
                from app.nova.router import wait_for_foreground_idle

                await wait_for_foreground_idle()
            except Exception:
                pass
            try:
                spec = resolve_any_80_instrument(sym)
                res = await self.heal_bleeding_cell_intraday(spec, tf, evaluate, load_x, now=now_ts)
                healed.append({"symbol": sym, "timeframe": tf, "fwd_n": n_f, "fwd_wr": wr_f, "fwd_pf": pf_f, **res})
            except Exception as exc:
                logger.warning("[GOVERNOR-INTRADAY] %s|%s failed: %s", sym, tf, exc)
            await asyncio.sleep(0.1)
        return {"ok": True, "checked": len(targets), "results": healed}


GOVERNOR = DailyNovaAccuracyGovernor.__new__(DailyNovaAccuracyGovernor)
_GOV_LOCK = threading.Lock()


def get_governor() -> DailyNovaAccuracyGovernor:
    global GOVERNOR
    with _GOV_LOCK:
        if not hasattr(GOVERNOR, "store"):
            GOVERNOR = DailyNovaAccuracyGovernor()
        return GOVERNOR
