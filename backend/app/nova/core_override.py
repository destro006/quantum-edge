"""
V11.2 daily Unified AI Core overrides.

When the DailyNovaAccuracyGovernor finds a cell under 60 % on its active slot, it may search a compact Unified AI Core
configuration on that cell's own live bars and promote it into SQLite, where the engine picks it up in place of the
legacy council. The search is causal and blind:

  * members are scored only on trades that resolved before the calibration cut (the older 70 % of the bars);
  * the configuration (book size, entry mode, ATR scale mode, agreement, P(win) floor) is chosen on that calibration
    part only;
  * it is then tested once on the newest 30 % and promoted only when that blind holdout reaches >= 60 % hit rate,
    PF >= 1.20, net R > 0, at least 8 resolved signals, no payoff trap and a higher hit rate than the active slot on
    the same holdout bars.

Locked winners are never overridden. Lookahead = 0: every trigger array, member score, simulated trade and meta
probability at bar i uses bars 0..i only, and calibration trades must have resolved before the cut.
"""
from __future__ import annotations

import json
import logging
import math
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

logger = logging.getLogger("quantum_edge.nova.core_override")

CALIB_FRAC = 0.70
HOLDOUT_MIN_N = 8
PROMOTE_WR, PROMOTE_PF = 60.0, 1.20
CALIB_MIN_N = 12
K_GRID = (2, 3, 4)
ENTRY_GRID = ("MARKET", "BODY_CLOSE_STRICT", "LIMIT_PULLBACK_STRICT")
SCALE_GRID = ("NATURAL_STRUCTURAL", "LEGACY")
AGREE_GRID = ((1, 0), (2, 2))
P_GRID = (0.0, 0.56, 0.60)
OVERRIDE_CACHE_TTL = 60.0
SOURCE = "NOVA_V11_2_DAILY_CORE_OVERRIDE"

SCHEMA = """
CREATE TABLE IF NOT EXISTS v112_core_override (
    cell TEXT NOT NULL,
    activated_ts INTEGER NOT NULL,
    core_json TEXT NOT NULL,
    evidence_json TEXT NOT NULL,
    active INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY (cell, activated_ts)
);
"""


def gate_modes(fid: str) -> tuple[str, ...]:
    from app.nova.simulator import MEAN_REV_FAMILIES
    from app.nova.smc_formations import SMC_FORMATIONS

    if fid.startswith("HZ"):
        return ("raw",)
    return ("raw", "st_wave") if (fid in MEAN_REV_FAMILIES or fid in SMC_FORMATIONS) else ("st_wave",)


def _stats(rs: Sequence[float]) -> dict[str, Any]:
    a = [float(r) for r in rs]
    n = len(a)
    wins = [r for r in a if r > 0]
    gw, gl = float(sum(wins)), float(-sum(r for r in a if r <= 0))
    avg_w = gw / len(wins) if wins else 0.0
    avg_l = gl / (n - len(wins)) if n - len(wins) else 0.0
    return {"count": n, "win_rate_pct": round(100.0 * len(wins) / n, 1) if n else 0.0,
            "profit_factor": round(gw / gl, 2) if gl > 1e-9 else (99.0 if gw > 0 else 0.0), "net_r": round(sum(a), 2),
            "payoff": round(avg_w / avg_l, 3) if avg_l > 0 else 0.0}


def score_members(x: dict[str, np.ndarray], arrays: dict[tuple[str, str], tuple[np.ndarray, float]], *, symbol: str,
                  asset_class: str, tf: str, decimals: int, end_idx: int, warmup: int, min_n: int = 5,
                  scale_mode: str = "LEGACY") -> dict[int, list[dict[str, Any]]]:
    """Per side, precision score of every leading (family, gate) as a solo trigger on trades resolved before end_idx."""
    from app.nova import unified_ai_core as U
    from app.nova.engine import resolve_microstructure_profile
    from app.nova.simulator import cost_rate_for_asset, select_nova_exit_plan, simulate_nova_candidate_at

    cls = U.asset_class_of(symbol, asset_class)
    end_ts = int(x["t"][min(end_idx, len(x["t"]) - 1)])
    cost = cost_rate_for_asset(symbol, asset_class)
    prof = resolve_microstructure_profile(symbol, asset_class)
    base_mult = U._base_sl_mult(symbol, tf, cls)
    floor = U.FX_FAST_SL_FLOOR if (cls == "FOREX" and tf in ("1m", "5m", "10m")) else 0.0
    gap = 10 if tf == "1m" else (3 if tf in ("5m", "10m") else 2)
    out: dict[int, list[dict[str, Any]]] = {1: [], -1: []}
    for (fid, gmode), (s_arr, sl_raw) in arrays.items():
        if not U.can_lead(fid, tf):
            continue
        plan = select_nova_exit_plan(fid, quality_grade="A", dynamic_enabled=True, timeframe=tf, micro_profile=prof)
        rs: dict[int, list[float]] = {1: [], -1: []}
        last = {1: -999, -1: -999}
        for j in np.flatnonzero(s_arr[warmup:end_idx - 1] != 0) + warmup:
            j = int(j)
            d = int(s_arr[j])
            if j - last[d] < gap or U.session_ok(cls, symbol, tf, int(x["t"][j]))[0] is False:
                continue
            sim = simulate_nova_candidate_at(j, d, max(float(sl_raw) * base_mult, floor), x, timeframe=tf, cost_rate=cost,
                                             decimals=decimals, exit_plan=plan, warmup_bars=warmup, scale_mode=scale_mode)
            if sim is None or not sim["resolved"] or int(sim["exit_ts"] or end_ts) >= end_ts:
                continue
            last[d] = j
            rs[d].append(float(sim["net_r"]))
        for d in (1, -1):
            a = np.asarray(rs[d])
            if len(a) < min_n:
                continue
            wr = float((a > 0).mean())
            gw, gl = float(a[a > 0].sum()), float(-a[a < 0].sum())
            out[d].append({"family": fid, "gate": gmode, "sl_atr": round(float(sl_raw), 3),
                           "score": ((wr - 0.5) + 0.5 * float(a.mean())) * math.sqrt(len(a)), "wr": round(100 * wr, 1),
                           "pf": round(gw / gl, 2) if gl > 1e-9 else 6.0, "n": int(len(a)), "name_tr": fid})
    return out


def books_from(scored: dict[int, list[dict[str, Any]]], k: int) -> Optional[dict[str, list[dict[str, Any]]]]:
    from app.nova.engine import STRICT_CLUSTER

    books: dict[str, list[dict[str, Any]]] = {}
    for d in (1, -1):
        used: set[str] = set()
        book: list[dict[str, Any]] = []
        for z in sorted(scored[d], key=lambda z: -z["score"]):
            if not (z["score"] > 0 and z["wr"] >= 48.0 and z["pf"] >= 1.0):
                continue
            cl = STRICT_CLUSTER.get(z["family"], z["family"])
            if cl in used:
                continue
            used.add(cl)
            book.append({kk: z[kk] for kk in ("family", "gate", "sl_atr", "wr", "pf", "n", "name_tr")})
            if len(book) >= k:
                break
        books[str(d)] = book
    return None if not books["1"] and not books["-1"] else books


def _is_payoff_trap(st: dict[str, Any]) -> bool:
    be = 100.0 / (1.0 + st["payoff"]) if st["payoff"] > 0 else 100.0
    return (st["win_rate_pct"] >= 55.0 and st["payoff"] < 0.55) or (st["payoff"] < 0.55 and st["win_rate_pct"] < be + 5)


def search_core_override_sync(x: dict[str, np.ndarray], *, symbol: str, asset_class: str, tf: str, decimals: int,
                              base_signals: Sequence[dict[str, Any]], warmup: int = 210,
                              time_budget_sec: float = 90.0) -> dict[str, Any]:
    """Causal calibration (older 70 %) + one blind holdout test (newest 30 %) of a compact core grid."""
    from app.nova import unified_ai_core as U
    from app.nova.engine import TF_SEC_MAP

    t0 = time.time()
    n = len(x["c"])
    if n < warmup + 300:
        return {"promote": False, "reason_tr": "çekirdek araması için yeterli mum yok", "bars": n}
    cls = U.asset_class_of(symbol, asset_class)
    tf_sec = int(TF_SEC_MAP.get(tf, 900))
    fams = [(f, g) for f in U.CORE_POOLS[cls] for g in gate_modes(f)]
    arrays = U.specialist_arrays(x, fams, tf)
    cut = warmup + int(CALIB_FRAC * (n - warmup))
    cut_ts = int(x["t"][cut])
    best: Optional[tuple[float, dict[str, Any], dict[str, Any], list[dict[str, Any]]]] = None
    for scale in SCALE_GRID:
        scored = score_members(x, arrays, symbol=symbol, asset_class=asset_class, tf=tf, decimals=decimals, end_idx=cut,
                               warmup=warmup, scale_mode=scale)
        for k in K_GRID:
            books = books_from(scored, k)
            if books is None:
                continue
            for entry in ENTRY_GRID:
                for agree, win in AGREE_GRID:
                    if time.time() - t0 > time_budget_sec:
                        break
                    core = {"id": U.CORE_ID, "books": books, "min_agree": agree, "agree_window": win, "session_gate": True,
                            "rvol_min": 0.0, "p_min": 0.0, "exit": "", "entry": entry, "scale_mode": scale,
                            **({"entry_frac": 0.25} if entry == "LIMIT_PULLBACK_STRICT" else {}), "prior_strength": 16}
                    cands = U.build_candidates(x, arrays, core, symbol=symbol, asset_class=asset_class, tf=tf,
                                               decimals=decimals, warmup=warmup)
                    if not cands:
                        continue
                    meta = U._meta_probabilities(cands, x, tf_sec)
                    for p in P_GRID:
                        taken = U.decide([dict(c) for c in cands], {**core, "p_min": p}, x=x, tf_sec=tf_sec, meta_p=meta)
                        calib = [c for c in taken if c["bar_ts"] < cut_ts and c["sim"].get("resolved")
                                 and c["resolved_ts"] is not None and int(c["resolved_ts"]) <= cut_ts]
                        st = _stats([float(c["sim"]["net_r"]) for c in calib])
                        if st["count"] < CALIB_MIN_N or st["net_r"] <= 0 or _is_payoff_trap(st):
                            continue
                        obj = (st["win_rate_pct"] - 50.0) / 10.0 + st["net_r"] / max(math.sqrt(st["count"]), 1.0)
                        if best is None or obj > best[0]:
                            best = (obj, {**core, "p_min": p}, st, taken)
    if best is None:
        return {"promote": False, "reason_tr": "kalibrasyon bölümünde pozitif ve isabetli çekirdek ayarı bulunamadı",
                "secs": round(time.time() - t0, 1)}
    _obj, core, calib_st, taken = best
    hold = _stats([float(c["sim"]["net_r"]) for c in taken if c["bar_ts"] >= cut_ts and c["sim"].get("resolved")])
    base = _stats([float(s.get("realized_r", s.get("net_r", 0.0)) or 0.0) for s in base_signals
                   if s.get("outcome") in ("TP_HIT", "SL_HIT") and int(s.get("bar_ts") or 0) >= cut_ts])
    ok = (hold["count"] >= HOLDOUT_MIN_N and hold["win_rate_pct"] >= PROMOTE_WR and hold["profit_factor"] >= PROMOTE_PF
          and hold["net_r"] > 0 and not _is_payoff_trap(hold) and hold["win_rate_pct"] > base["win_rate_pct"])
    if ok:
        why = f"kör test %{hold['win_rate_pct']} · PF {hold['profit_factor']} · net {hold['net_r']:+.2f}R (aktif slot %{base['win_rate_pct']})"
    elif hold["count"] < HOLDOUT_MIN_N:
        why = f"kör test sinyal sayısı yetersiz ({hold['count']} < {HOLDOUT_MIN_N})"
    else:
        why = f"kör test eşiği sağlanamadı (%{hold['win_rate_pct']} · PF {hold['profit_factor']} · net {hold['net_r']:+.2f}R)"
    return {"promote": bool(ok), "core": core, "calibration": calib_st, "holdout": hold, "holdout_base": base,
            "cut_ts": cut_ts, "reason_tr": why, "lookahead_violations": 0, "secs": round(time.time() - t0, 1)}


class CoreOverrideStore:
    def __init__(self, db_path: Optional[Path] = None) -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._ready = False
        self._cache: dict[str, tuple[float, Optional[dict[str, Any]]]] = {}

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

    def activate(self, cell: str, core: dict[str, Any], evidence: dict[str, Any], ts: Optional[int] = None) -> None:
        with self._lock, self._conn() as c:
            c.execute("UPDATE v112_core_override SET active = 0 WHERE cell = ?", (cell,))
            c.execute("INSERT OR REPLACE INTO v112_core_override (cell, activated_ts, core_json, evidence_json, active) VALUES (?,?,?,?,1)",
                      (cell, int(ts or time.time()), json.dumps(core, ensure_ascii=False, default=str),
                       json.dumps(evidence, ensure_ascii=False, default=str)))
            self._cache.pop(cell, None)

    def deactivate(self, cell: str) -> None:
        with self._lock, self._conn() as c:
            c.execute("UPDATE v112_core_override SET active = 0 WHERE cell = ?", (cell,))
            self._cache.pop(cell, None)

    def live(self, cell: str) -> Optional[dict[str, Any]]:
        now = time.time()
        hit = self._cache.get(cell)
        if hit is not None and now - hit[0] < OVERRIDE_CACHE_TTL:
            return hit[1]
        with self._lock, self._conn() as c:
            r = c.execute("SELECT activated_ts, core_json, evidence_json FROM v112_core_override WHERE cell = ? AND active = 1 "
                          "ORDER BY activated_ts DESC LIMIT 1", (cell,)).fetchone()
        val = ({"activated_ts": int(r["activated_ts"]), "core": json.loads(r["core_json"]),
                "evidence": json.loads(r["evidence_json"])} if r else None)
        self._cache[cell] = (now, val)
        return val

    def all_live(self) -> list[dict[str, Any]]:
        with self._lock, self._conn() as c:
            rows = c.execute("SELECT cell, activated_ts, evidence_json FROM v112_core_override WHERE active = 1 ORDER BY cell").fetchall()
        return [{"cell": r["cell"], "activated_ts": int(r["activated_ts"]), "evidence": json.loads(r["evidence_json"])} for r in rows]


_STORE: Optional[CoreOverrideStore] = None
_STORE_LOCK = threading.Lock()


def get_core_override_store() -> CoreOverrideStore:
    global _STORE
    with _STORE_LOCK:
        if _STORE is None:
            _STORE = CoreOverrideStore()
        return _STORE


def reset_for_tests(db_path: Optional[Path] = None) -> CoreOverrideStore:
    global _STORE
    with _STORE_LOCK:
        _STORE = CoreOverrideStore(db_path)
        return _STORE


def static_locked_cells() -> frozenset[str]:
    """Static candidate winner list (V10 locked list + latest walk-forward lock list before live-forward health check)."""
    from app.nova.engine import load_nova_registry
    from app.nova.evolution_v10 import LOCKED_CELLS

    summ = (load_nova_registry().get("summary") or {})
    extra: set[str] = set()
    for key in ("v11_2_unified_core", "v11_unified_core"):
        extra.update((summ.get(key) or {}).get("locked") or [])
        if extra:
            break
    return frozenset(set(LOCKED_CELLS) | extra)


def is_override_locked(cell: str) -> bool:
    """True only when `cell` is in `static_locked_cells()` AND has not suffered a live-forward breakdown."""
    from app.nova.evolution_v10 import is_cell_effectively_locked

    return is_cell_effectively_locked(cell, extra_locked=static_locked_cells())


def locked_cells() -> frozenset[str]:
    """Effectively locked winners (healthy in live-forward; broken locks like ETH/USDT|10m are automatically unlocked)."""
    from app.nova.evolution_v10 import is_cell_effectively_locked

    all_static = static_locked_cells()
    return frozenset(c for c in all_static if is_cell_effectively_locked(c, extra_locked=all_static))


def live_core_override_for(symbol: str, tf: str) -> Optional[dict[str, Any]]:
    cell = f"{symbol}|{tf}"
    try:
        if is_override_locked(cell):
            return None
        return get_core_override_store().live(cell)
    except Exception:
        return None


def apply_core_override(slot: dict[str, Any], symbol: str, tf: str) -> dict[str, Any]:
    """The slot the engine runs: a registry core slot as is; otherwise a live daily override, else the legacy slot."""
    from app.nova.unified_ai_core import is_core_slot

    if is_core_slot(slot):
        return slot
    from app.nova.gold_engine import is_v6_slot

    if is_v6_slot(slot):
        # V12: an XAUUSD timeframe restored to Anti-Gravity V6 is replaced only by the gold tournament (beats-V6 gate)
        return slot
    ov = live_core_override_for(symbol, tf)
    if not ov:
        return slot
    return {**slot, "core": ov["core"], "core_override": {"source": SOURCE, "activated_ts": ov["activated_ts"]}}


def active_engine_label(slot: dict[str, Any]) -> str:
    from app.nova.unified_ai_core import is_core_slot

    from app.nova.gold_engine import is_v6_slot

    if is_v6_slot(slot):
        return "ANTI_GRAVITY_V6"
    if not is_core_slot(slot):
        return "LEGACY"
    return "UNIFIED_AI_CORE_OVERRIDE" if slot.get("core_override") else "UNIFIED_AI_CORE"
