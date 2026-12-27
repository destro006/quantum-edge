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

logger = logging.getLogger(__name__)

NOVA_TFS: tuple[str, ...] = ("1m", "5m", "10m", "15m", "30m", "1h", "4h")
CHUNK_PAIRS = 5
RUN_HOUR_UTC, RUN_MINUTE_UTC = 0, 15  # 03:15 TSİ (UTC+3)
TSI_OFFSET_SEC = 3 * 3600
RETENTION_DAYS = 60
MAX_ROWS = 60_000
MIN_N = 8
WINDOWS: tuple[tuple[str, int], ...] = (("24s", 86400), ("7g", 7 * 86400), ("30g", 30 * 86400))
META_GRID: tuple[float, ...] = (0.50, 0.55, 0.60)
MAX_CORE_SEARCHES_PER_RUN = 6  # V11.2: compact Unified AI Core searches per sweep (CPU budget on the live server)
INTRADAY_INTERVAL_SEC = 4 * 3600
INTRADAY_FWD_MIN_TRADES = 12
INTRADAY_BLEED_MAX_WR = 48.0
INTRADAY_BLEED_MAX_PF = 0.85
INTRADAY_CELL_COOLDOWN_SEC = 3 * 3600
INTRADAY_MAX_CORE_SEARCHES = 4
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


class GovernorStore:
    def __init__(self, db_path: Optional[Path] = None) -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._ready = False

    def _conn(self) -> sqlite3.Connection:
        if self._db_path is not None:
            p = Path(self._db_path)
        else:
            from app.nova.config_state import nova_db_path

            p = nova_db_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        c = sqlite3.connect(str(p), timeout=15.0)
        c.row_factory = sqlite3.Row
        if not self._ready:
            c.executescript(SCHEMA)
            self._ready = True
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
        with self._lock, self._conn() as c:
            r = c.execute("SELECT digest FROM v101_feed_digest WHERE cell = ?", (cell,)).fetchone()
        return str(r["digest"]) if r else None

    def set_digest(self, cell: str, digest: str) -> None:
        with self._lock, self._conn() as c:
            c.execute("INSERT OR REPLACE INTO v101_feed_digest (cell, digest, fed_ts) VALUES (?,?,?)", (cell, digest, int(time.time())))

    def activate_meta_gate(self, cell: str, p_min: float, evidence: dict[str, Any], ts: Optional[int] = None) -> None:
        with self._lock, self._conn() as c:
            c.execute("INSERT OR REPLACE INTO v101_meta_gate (cell, activated_ts, p_min, evidence_json) VALUES (?,?,?,?)",
                      (cell, int(ts or time.time()), float(p_min), json.dumps(evidence, ensure_ascii=False, default=str)))

    def live_meta_gate(self, cell: str) -> Optional[dict[str, Any]]:
        with self._lock, self._conn() as c:
            r = c.execute("SELECT activated_ts, p_min FROM v101_meta_gate WHERE cell = ? ORDER BY activated_ts DESC LIMIT 1", (cell,)).fetchone()
        return {"p_min": float(r["p_min"]), "activated_ts": int(r["activated_ts"])} if r else None

    def latest_report(self) -> dict[str, Any]:
        with self._lock, self._conn() as c:
            run = c.execute("SELECT * FROM v101_daily_runs WHERE finished_ts IS NOT NULL ORDER BY run_id DESC LIMIT 1").fetchone()
            if run is None:
                running = c.execute("SELECT * FROM v101_daily_runs ORDER BY run_id DESC LIMIT 1").fetchone()
                return {"run": dict(running) if running else None, "cells": [], "summary": None}
            rows = c.execute("SELECT * FROM v101_daily_accuracy WHERE run_id = ? ORDER BY symbol, timeframe", (run["run_id"],)).fetchall()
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


def live_meta_gate_for(symbol: str, tf: str) -> Optional[dict[str, Any]]:
    """Promoted online meta gate for a cell (None for locked winners or when none was promoted)."""
    from app.nova.evolution_v10 import LOCKED_CELLS

    cell = f"{symbol}|{tf}"
    if cell in LOCKED_CELLS:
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
        if specs is None:
            from app.market.instruments import list_instruments

            specs = list_instruments()
        run_id = await asyncio.to_thread(self.store.start_run, trigger, now_ts)
        counts: dict[str, int] = {}
        engine_counts: dict[str, int] = {}
        engine_status: dict[str, dict[str, int]] = {}
        fed_cells: list[str] = []
        promoted: list[dict[str, Any]] = []
        core_searches = 0
        try:
            for c0 in range(0, len(specs), CHUNK_PAIRS):
                for spec in specs[c0 : c0 + CHUNK_PAIRS]:
                    for tf in NOVA_TFS:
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
                        if feed and stats["status"] in ("ACİL_İYİLEŞTİRME", "HEDEF_70"):
                            digest = await asyncio.to_thread(signals_digest, sigs, cut)
                            if digest != await asyncio.to_thread(self.store.digest, cell):
                                want_core = (stats["status"] == "ACİL_İYİLEŞTİRME" and stats.get("active_engine") == "LEGACY"
                                             and core_searches < MAX_CORE_SEARCHES_PER_RUN)
                                core_searches += 1 if want_core else 0
                                feed_out = await self._feed(spec, tf, sigs, cut, load_x, core_search=want_core)
                                await asyncio.to_thread(self.store.set_digest, cell, digest)
                                fed = True
                                fed_cells.append(cell)
                                if feed_out and feed_out.get("meta_gate", {}).get("promote"):
                                    promoted.append({"cell": cell, "kind": "META_GATE", "p_min": feed_out["meta_gate"]["p_min"]})
                                if feed_out and (feed_out.get("evolution") or {}).get("status") == "PROMOTED":
                                    promoted.append({"cell": cell, "kind": "TIER1_RULE"})
                                if feed_out and (feed_out.get("core_override") or {}).get("promote"):
                                    promoted.append({"cell": cell, "kind": "UNIFIED_AI_CORE",
                                                     "holdout": feed_out["core_override"].get("holdout")})
                            else:
                                feed_out = {"skipped_tr": "sinyal kümesi değişmedi (SHA-1 aynı)"}
                        await asyncio.to_thread(self.store.put_cell, run_id, cell, spec.symbol, tf, stats, fed, feed_out)
                        await asyncio.sleep(0)
                await asyncio.sleep(0.5)  # breathe between chunks
            summary = {"cells": sum(counts.values()), "status_counts": counts, "fed_cells": fed_cells, "promotions": promoted,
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
        from app.nova.evolution_v10 import LOCKED_CELLS, evolve_cell_sync

        cell = f"{spec.symbol}|{tf}"
        if cell in LOCKED_CELLS:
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
        """V11.2: compact blind-validated Unified AI Core search for a < 60 % legacy cell; promoted into SQLite."""
        from app.nova.core_override import get_core_override_store, locked_cells, search_core_override_sync

        cell = f"{spec.symbol}|{tf}"
        if cell in locked_cells():
            return {"promote": False, "reason_tr": "kilitli kazanan"}
        try:
            res = await asyncio.to_thread(search_core_override_sync, ctx["x"], symbol=spec.symbol, asset_class=spec.asset_class,
                                          tf=tf, decimals=int(ctx["decimals"]), base_signals=list(sigs))
        except Exception as exc:
            return {"promote": False, "error": str(exc)[:200]}
        if res.get("promote"):
            evidence = {k: res.get(k) for k in ("calibration", "holdout", "holdout_base", "cut_ts", "reason_tr", "lookahead_violations")}
            await asyncio.to_thread(get_core_override_store().activate, cell, res["core"], evidence)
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
        Lightweight intraday circuit-breaker for a single non-locked cell whose active slot has accumulated
        `>= 12` resolved live-forward signals with `WR < 48%` and `PF < 0.85`.
        Runs Tier-1 evolution + causal meta-gate trial + (if still < 55% WR) compact Unified AI Core override search.
        """
        from app.nova.core_override import locked_cells
        from app.nova.evolution_v10 import LOCKED_CELLS

        cell = f"{spec.symbol}|{tf}"
        if str(spec.symbol).upper() == "XAUUSD" or cell in LOCKED_CELLS or cell in locked_cells():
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
        want_core = float(oos_st.get("win_rate_pct") or 0.0) < 55.0 and stats.get("active_engine") == "LEGACY"
        feed_out = await self._feed(spec, tf, sigs, cut, load_x, core_search=want_core)
        run_id = await asyncio.to_thread(self.store.start_run, f"intraday_heal:{cell}", now_ts)
        await asyncio.to_thread(self.store.put_cell, run_id, cell, spec.symbol, tf, stats, True, feed_out)
        promoted_kinds: list[str] = []
        if (feed_out.get("evolution") or {}).get("status") == "PROMOTED":
            promoted_kinds.append("TIER1_RULE")
        if (feed_out.get("meta_gate") or {}).get("promote"):
            promoted_kinds.append("META_GATE")
        if (feed_out.get("core_override") or {}).get("promote"):
            promoted_kinds.append("UNIFIED_AI_CORE")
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
        """Scans active-slot live-forward ledger every 4h for bleeding non-locked cells (`n>=12, WR<48%, PF<0.85`)."""
        from app.market.instruments import get_instrument
        from app.nova.core_override import locked_cells
        from app.nova.evolution_v10 import LOCKED_CELLS
        from app.nova.ledger import _connect_ledger_sync
        from app.nova.slot_fingerprint import active_slot_fingerprint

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
            bleeding: list[tuple[str, str, int, float, float, float]] = []
            for (sym, tf), evs in by_cell.items():
                cell = f"{sym}|{tf}"
                if sym.upper() == "XAUUSD" or cell in LOCKED_CELLS or cell in locked_cells():
                    continue
                try:
                    spec = get_instrument(sym)
                except Exception:
                    continue
                act_fp = active_slot_fingerprint(spec.symbol, spec.asset_class, tf)
                rs = [rv for fp, rv in evs if not act_fp or fp in ("", act_fp)]
                if len(rs) < INTRADAY_FWD_MIN_TRADES:
                    continue
                st = window_stats(rs)
                if float(st["win_rate_pct"]) < INTRADAY_BLEED_MAX_WR and float(st["profit_factor"]) < INTRADAY_BLEED_MAX_PF:
                    bleeding.append((spec.symbol, tf, int(st["count"]), float(st["win_rate_pct"]), float(st["profit_factor"]), float(st["net_r"])))
            bleeding.sort(key=lambda z: (z[5], z[3]))
            return [(s, t, n, wr, pf) for s, t, n, wr, pf, _nr in bleeding[:INTRADAY_MAX_CORE_SEARCHES]]

        targets = await asyncio.to_thread(_find_bleeding_sync)
        healed: list[dict[str, Any]] = []
        for sym, tf, n_f, wr_f, pf_f in targets:
            try:
                spec = get_instrument(sym)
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
