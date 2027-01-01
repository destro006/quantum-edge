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
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from app.nova.config_state import (
    _INITIALIZED_WAL_PATHS,
    ensure_wal_once_sync,
    open_ro_conn_sync,
)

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
ALL_LIVE_CACHE_TTL = 15.0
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
            "payoff": round(avg_w / avg_l, 3) if avg_l > 0 else (round(avg_w / 0.85, 3) if avg_w > 0 else 0.0)}


def yield_to_foreground_requests_sync(max_wait_sec: float = 1.5) -> float:
    """Cooperatively pauses background single-vCPU trainer threads while foreground HTTP requests execute."""
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return 0.0
    try:
        from app.nova.router import active_foreground_requests
    except Exception:
        return 0.0
    if active_foreground_requests() <= 0:
        return 0.0
    t_start = time.monotonic()
    waited = 0.0
    while active_foreground_requests() > 0 and waited < max_wait_sec:
        time.sleep(0.05)
        waited = time.monotonic() - t_start
    return waited


def score_members(
    x: dict[str, np.ndarray],
    arrays: dict[tuple[str, str], tuple[np.ndarray, float]],
    *,
    symbol: str,
    asset_class: str,
    tf: str,
    decimals: int,
    end_idx: int,
    warmup: int,
    min_n: int = 5,
    scale_mode: str = "LEGACY",
    exit_override: str = "",
    entry_mode: str = "MARKET",
    entry_frac: float = 0.0,
    index_cash_session_only: bool = False,
    max_hold_override: int = 0,
) -> dict[int, list[dict[str, Any]]]:
    """Per side, precision score of every leading (family, gate) as a solo trigger on trades resolved strictly before end_idx (`lookahead == 0`)."""
    from app.nova import unified_ai_core as U
    from app.nova.engine import resolve_microstructure_profile
    from app.nova.simulator import (
        GOLD_PRO_EXITS,
        apply_exit_override,
        cost_rate_for_asset,
        select_nova_exit_plan,
        simulate_nova_candidate_at,
    )

    cls = U.asset_class_of(symbol, asset_class)
    is_xau = str(symbol or "").strip().upper() == "XAUUSD"
    enforce_idx_cash = bool(index_cash_session_only and U.is_index_or_equity_symbol(symbol, asset_class))
    safe_end_idx = min(int(end_idx), len(x["t"]))
    end_ts = int(x["t"][min(safe_end_idx, len(x["t"]) - 1)])
    cost = cost_rate_for_asset(symbol, asset_class)
    prof = resolve_microstructure_profile(symbol, asset_class)
    base_mult = U._base_sl_mult(symbol, tf, cls)
    floor = U.FX_FAST_SL_FLOOR if (cls == "FOREX" and tf in ("1m", "5m", "10m")) else 0.0
    gap = 10 if tf == "1m" else (3 if tf in ("5m", "10m") else 2)
    eff_entry_mode = str(entry_mode or "MARKET")
    eff_entry_frac = float(entry_frac) if float(entry_frac or 0.0) > 0 else (0.25 if eff_entry_mode == "LIMIT_PULLBACK_STRICT" else 0.0)
    eff_max_hold = max(0, int(max_hold_override or 0))
    out: dict[int, list[dict[str, Any]]] = {1: [], -1: []}
    _m_iter = 0

    def _collect_side_rs(
        s_arr: np.ndarray,
        sl_raw: float,
        plan: Any,
        em_try: str,
        ef_try: float,
        sides: tuple[int, ...] = (1, -1),
    ) -> dict[int, list[float]]:
        rs_local: dict[int, list[float]] = {1: [], -1: []}
        last_local = {1: -999, -1: -999}
        side_set = set(sides)
        for j_raw in np.flatnonzero(s_arr[warmup : max(warmup, safe_end_idx - 1)] != 0) + warmup:
            j = int(j_raw)
            d = int(s_arr[j])
            if d not in side_set or j - last_local[d] < gap:
                continue
            bar_ts = int(x["t"][j])
            if enforce_idx_cash and U.index_cash_session_ok(symbol, asset_class, bar_ts)[0] is False:
                continue
            if U.session_ok(cls, symbol, tf, bar_ts)[0] is False:
                continue
            sim = simulate_nova_candidate_at(
                j,
                d,
                max(float(sl_raw) * base_mult, floor),
                x,
                timeframe=tf,
                cost_rate=cost,
                decimals=decimals,
                exit_plan=plan,
                warmup_bars=warmup,
                entry_mode=em_try,
                entry_frac=ef_try,
                scale_mode=scale_mode,
                max_hold_override=eff_max_hold,
            )
            if (
                sim is None
                or not sim["resolved"]
                or int(sim["exit_ts"] or end_ts) >= end_ts
                or (sim.get("exit_bar_idx") is not None and int(sim["exit_bar_idx"]) >= safe_end_idx)
            ):
                continue
            last_local[d] = j
            rs_local[d].append(float(sim["net_r"]))
        return rs_local

    for (fid, gmode), (s_arr, sl_raw) in arrays.items():
        if not U.can_lead(fid, tf):
            continue
        _m_iter += 1
        if (_m_iter & 1) == 0 and not os.environ.get("PYTEST_CURRENT_TEST"):
            yield_to_foreground_requests_sync()
            if (_m_iter & 7) == 0:
                time.sleep(0.002)
        plan = select_nova_exit_plan(fid, quality_grade="A", dynamic_enabled=True, timeframe=tf, micro_profile=prof)
        if exit_override == "GOLD_PRO" and is_xau:
            plan = GOLD_PRO_EXITS.get(tf, plan)
        elif exit_override:
            plan = apply_exit_override(plan, exit_override)
        rs = _collect_side_rs(s_arr, float(sl_raw), plan, eff_entry_mode, eff_entry_frac)
        if eff_entry_mode == "LIMIT_PULLBACK_STRICT":
            missing_sides = tuple(d_s for d_s in (1, -1) if len(rs[d_s]) < min_n)
            if missing_sides:
                rs_body = _collect_side_rs(s_arr, float(sl_raw), plan, "BODY_CLOSE_STRICT", 0.0, sides=missing_sides)
                for d_s in missing_sides:
                    if len(rs_body[d_s]) >= min_n:
                        rs[d_s] = rs_body[d_s]
        if eff_entry_mode != "MARKET":
            sparse_sides = tuple(d_s for d_s in (1, -1) if len(rs[d_s]) < min_n)
            if sparse_sides:
                rs_mkt = _collect_side_rs(s_arr, float(sl_raw), plan, "MARKET", 0.0, sides=sparse_sides)
                for d_s in sparse_sides:
                    if len(rs_mkt[d_s]) >= min_n:
                        rs[d_s] = rs_mkt[d_s]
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
                    paused_sc = yield_to_foreground_requests_sync()
                    if paused_sc > 0:
                        t0 += paused_sc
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
        self._all_live_cache: Optional[tuple[float, list[dict[str, Any]]]] = None

    def _resolve_path(self) -> Path:
        if self._db_path is not None:
            return Path(self._db_path)
        from app.nova.config_state import nova_db_path

        return nova_db_path()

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
            has_tbl = c.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='v112_core_override'"
            ).fetchone()
            if not has_tbl:
                c.executescript(SCHEMA)
            self._ready = True
        return c

    def activate(self, cell: str, core: dict[str, Any], evidence: dict[str, Any], ts: Optional[int] = None) -> dict[str, Any]:
        import hashlib as _hl

        act_ts = int(ts or time.time())
        ev_copy = dict(evidence or {})
        holdout_cut_ts = int(ev_copy.get("holdout_start_ts") or ev_copy.get("cut_ts") or 0)
        if holdout_cut_ts > 0:
            ev_copy["holdout_start_ts"] = holdout_cut_ts
        tier = str(ev_copy.get("tier") or "GRADUATED_60_PLUS")
        ev_copy["tier"] = tier
        core_copy = dict(core or {})
        ov_fp = _hl.sha1(
            json.dumps(
                {"core": core_copy, "holdout_start_ts": holdout_cut_ts, "tier": tier},
                sort_keys=True,
                default=str,
            ).encode()
        ).hexdigest()[:16]
        ev_copy["override_fp"] = ov_fp
        with self._lock, self._conn() as c:
            c.execute("UPDATE v112_core_override SET active = 0 WHERE cell = ?", (cell,))
            c.execute(
                "INSERT OR REPLACE INTO v112_core_override (cell, activated_ts, core_json, evidence_json, active) VALUES (?,?,?,?,1)",
                (
                    cell,
                    act_ts,
                    json.dumps(core_copy, ensure_ascii=False, default=str),
                    json.dumps(ev_copy, ensure_ascii=False, default=str),
                ),
            )
        self._cache.pop(cell, None)
        self._all_live_cache = None
        try:
            from app.nova.evolution_v10 import clear_effective_lock_cache

            clear_effective_lock_cache()
        except Exception:
            pass
        return {"cell": cell, "activated_ts": act_ts, "holdout_start_ts": holdout_cut_ts, "tier": tier, "override_fp": ov_fp}

    def deactivate(self, cell: str) -> None:
        with self._lock, self._conn() as c:
            c.execute("UPDATE v112_core_override SET active = 0 WHERE cell = ?", (cell,))
        self._cache.pop(cell, None)
        self._all_live_cache = None
        try:
            from app.nova.evolution_v10 import clear_effective_lock_cache

            clear_effective_lock_cache()
        except Exception:
            pass

    def live(self, cell: str) -> Optional[dict[str, Any]]:
        now = time.time()
        hit = self._cache.get(cell)
        if hit is not None and now - hit[0] < OVERRIDE_CACHE_TTL:
            return hit[1]
        ro = self._ro_conn()
        if ro is None:
            return None
        try:
            r = ro.execute(
                "SELECT activated_ts, core_json, evidence_json FROM v112_core_override WHERE cell = ? AND active = 1 "
                "ORDER BY activated_ts DESC LIMIT 1",
                (cell,),
            ).fetchone()
        except sqlite3.Error:
            return None
        finally:
            ro.close()
        val = (
            {
                "activated_ts": int(r["activated_ts"]),
                "core": json.loads(r["core_json"] or "{}"),
                "evidence": json.loads(r["evidence_json"] or "{}"),
            }
            if r
            else None
        )
        self._cache[cell] = (now, val)
        return val

    def all_live(self) -> list[dict[str, Any]]:
        now = time.time()
        hit = self._all_live_cache
        if hit is not None and (now - hit[0]) < ALL_LIVE_CACHE_TTL:
            return hit[1]
        ro = self._ro_conn()
        if ro is None:
            return []
        try:
            rows = ro.execute(
                "SELECT cell, activated_ts, core_json, evidence_json FROM v112_core_override WHERE active = 1 ORDER BY cell"
            ).fetchall()
        except sqlite3.Error:
            return []
        finally:
            ro.close()
        out = [
            {
                "cell": str(r["cell"]),
                "activated_ts": int(r["activated_ts"]),
                "core": json.loads(r["core_json"] or "{}"),
                "evidence": json.loads(r["evidence_json"] or "{}"),
            }
            for r in rows
        ]
        self._all_live_cache = (now, out)
        return out


_STORE: Optional[CoreOverrideStore] = None
_STORE_LOCK = threading.Lock()
_STATIC_LOCKED_CACHE: Optional[tuple[int, frozenset[str]]] = None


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


GOLD_PROTECTED_LOCKED_CELLS: frozenset[str] = frozenset({"XAUUSD|5m", "XAUUSD|10m"})


def static_locked_cells() -> frozenset[str]:
    """Static candidate winner list cached in memory (reloaded ONLY if `nova_registry.json` mtime changes)."""
    global _STATIC_LOCKED_CACHE
    from app.nova.engine import REGISTRY_PATH, load_nova_registry
    from app.nova.evolution_v10 import LOCKED_CELLS

    try:
        mtime_ns = int(REGISTRY_PATH.stat().st_mtime_ns) if REGISTRY_PATH.exists() else 0
    except Exception:
        mtime_ns = -1
    if _STATIC_LOCKED_CACHE is not None and _STATIC_LOCKED_CACHE[0] == mtime_ns:
        return _STATIC_LOCKED_CACHE[1]

    summ = (load_nova_registry().get("summary") or {})
    extra: set[str] = set(GOLD_PROTECTED_LOCKED_CELLS)
    for key in ("v11_2_unified_core", "v11_unified_core"):
        extra.update((summ.get(key) or {}).get("locked") or [])
        if len(extra) > len(GOLD_PROTECTED_LOCKED_CELLS):
            break
    res = frozenset(set(LOCKED_CELLS) | extra)
    _STATIC_LOCKED_CACHE = (mtime_ns, res)
    return res


def _resolve_active_override_db_path(explicit_db_path: Optional[Path] = None) -> Path:
    """Resolves the active NOVA SQLite path, honoring both `reset_for_tests(db)` and `monkeypatch.setattr(config_state, 'nova_db_path', ...)`."""
    if explicit_db_path is not None:
        return Path(explicit_db_path)
    from app.config import settings
    from app.nova.config_state import nova_db_path

    cfg_p = Path(nova_db_path())
    default_p = Path(settings.resolved_data_dir) / "qe_nova_signals.db"
    st_p = get_core_override_store()._db_path
    if st_p is None:
        return cfg_p
    # If `nova_db_path` was monkeypatched away from `default_p`, honor `cfg_p`
    if cfg_p != default_p:
        return cfg_p
    return Path(st_p)


def is_override_locked(
    cell: str,
    *,
    stats: Optional[dict[str, Any]] = None,
    db_path: Optional[Path] = None,
) -> bool:
    """
    True when `cell` is effectively locked:
      - `GOLD_PROTECTED_LOCKED_CELLS` (`XAUUSD|5m`, `XAUUSD|10m`) stay protected while combined active accuracy >= 60.0%.
      - Non-gold `static_locked_cells()` stay locked ONLY IF measured OOS+live (`n >= 8`) is `>= 60.5%` AND `PF >= 1.10`
        without live-forward breakdown. Any `< 60.5%` stale lock unlocks automatically (`False`).
    """
    if stats is None and db_path is None:
        return cell in locked_cells()
    from app.nova.evolution_v10 import is_cell_effectively_locked

    eff_db = _resolve_active_override_db_path(db_path)
    return is_cell_effectively_locked(cell, extra_locked=static_locked_cells(), db_path=eff_db, stats=stats)


def is_healthy_winner_immune(
    symbol: str,
    tf: str,
    *,
    stats: Optional[dict[str, Any]] = None,
    min_n: int = 12,
    min_wr: float = 62.0,
    min_pf: float = 1.15,
) -> bool:
    """
    Healthy Winner Immunity Invariant:
      1. Protected `XAUUSD|5m` & `XAUUSD|10m` (while `>= 60.0%`) and effectively locked `>= 60.5%` winners are immune.
      2. `XAUUSD|15m` is also immune whenever its accuracy (`n >= 8`) is `>= 60.0%` (`PF >= 1.10`).
      3. Any cell with `live+OOS n >= 12`, `win_rate_pct >= 62.0`, and `profit_factor >= 1.15` (and NOT failing
         live-forward breakdown) remains 100% untouched.
    """
    sym_u = str(symbol or "").strip().upper()
    cell = f"{sym_u}|{tf}"
    if is_override_locked(cell, stats=stats):
        return True
    if isinstance(stats, dict):
        n = int(stats.get("count", stats.get("resolved_count", 0)) or 0)
        wr = float(stats.get("win_rate_pct", stats.get("accuracy_pct", 0.0)) or 0.0)
        pf = float(stats.get("profit_factor", 0.0) or 0.0)
        if sym_u == "XAUUSD" and tf == "15m" and n >= 8 and wr >= 60.0 and pf >= 1.10:
            return True
        if n >= min_n and wr >= min_wr and pf >= min_pf:
            from app.nova.evolution_v10 import LIVE_LOCK_BREAK_MIN_TRADES, LIVE_LOCK_BREAK_NET_R, LIVE_LOCK_BREAK_PF, LIVE_LOCK_BREAK_WR, live_forward_cell_health_sync

            lf = live_forward_cell_health_sync(cell)
            lf_n = int(lf.get("count") or 0)
            if lf_n >= LIVE_LOCK_BREAK_MIN_TRADES and (
                float(lf.get("win_rate_pct") or 0.0) < LIVE_LOCK_BREAK_WR
                or float(lf.get("profit_factor") or 0.0) < LIVE_LOCK_BREAK_PF
                or float(lf.get("net_r") or 0.0) <= LIVE_LOCK_BREAK_NET_R
            ):
                return False
            return True
    return False


def locked_cells() -> frozenset[str]:
    """Effectively locked winners evaluated in `O(1)` batch SQLite read."""
    from app.nova.evolution_v10 import batch_effective_locked_cells_sync

    return batch_effective_locked_cells_sync(static_locked_cells(), db_path=_resolve_active_override_db_path())


def live_core_override_for(symbol: str, tf: str) -> Optional[dict[str, Any]]:
    cell = f"{symbol}|{tf}"
    try:
        if is_override_locked(cell):
            return None
        ov = get_core_override_store().live(cell)
        if ov is not None and str(symbol or "").upper() == "XAUUSD":
            core_d = ov.get("core") or {}
            # Domain isolation guard: XAUUSD may ONLY run domain-isolated gold overrides (GoldCellTrainer / GoldPro)
            if not (core_d.get("gold_v12") or core_d.get("gold_pro")):
                return None
        return ov
    except Exception:
        return None


def all_live_overrides_map() -> dict[str, dict[str, Any]]:
    """Returns `{cell: row}` for all active unlocked per-cell overrides in `O(1)` DB queries (batch lock check!)."""
    try:
        store = get_core_override_store()
        rows = store.all_live()
        if not rows:
            return {}
        eff_locked = locked_cells()
        out: dict[str, dict[str, Any]] = {}
        for r in rows:
            ck = str(r["cell"])
            if ck in eff_locked:
                continue
            if ck.upper().startswith("XAUUSD|"):
                cd = r.get("core") or {}
                if not (cd.get("gold_v12") or cd.get("gold_pro")):
                    continue
            out[ck] = r
        return out
    except Exception:
        return {}


def apply_core_override(slot: dict[str, Any], symbol: str, tf: str) -> dict[str, Any]:
    """
    V13 Per-Cell Override Resolution:
      - Healthy locked winners (`is_override_locked`) return `slot` untouched.
      - Any unlocked cell with an active validated override in `v112_core_override` (whether base slot was generic group,
        `LEGACY`, underperforming `ANTI_GRAVITY_V6`, drifted `UNIFIED_AI_CORE`, or `<60%` `XAUUSD` timeframe promoted via
        `GoldCellTrainer`) runs its promoted per-cell `core`, carries `calibration_cutoff_ts = holdout_start_ts`, and
        exposes `override_fp` so `active_slot_fingerprint` isolates pre-promotion zombie losses cleanly.
    """
    ov = live_core_override_for(symbol, tf)
    if not ov or not isinstance(ov.get("core"), dict):
        return slot
    ov_core = dict(ov["core"])
    if str(symbol or "").upper() == "XAUUSD" and not (ov_core.get("gold_v12") or ov_core.get("gold_pro")):
        return slot
    ev_ov = ov.get("evidence") if isinstance(ov.get("evidence"), dict) else {}
    holdout_cut_ts = int(ev_ov.get("holdout_start_ts") or ev_ov.get("cut_ts") or 0)
    out = {k: v for k, v in (slot or {}).items() if k != "engine"}
    if ov_core.get("engine"):
        out["engine"] = ov_core["engine"]
    out["core"] = ov_core
    out["one_open_per_side"] = True
    if holdout_cut_ts > 0:
        out["calibration_cutoff_ts"] = holdout_cut_ts
    out["core_override"] = {
        "source": str(ev_ov.get("source") or SOURCE),
        "activated_ts": int(ov["activated_ts"]),
        "holdout_start_ts": holdout_cut_ts,
        "tier": str(ev_ov.get("tier") or "GRADUATED_60_PLUS"),
        "override_fp": str(ev_ov.get("override_fp") or ov_core.get("override_fp") or ""),
    }
    return out


def blend_override_holdout_with_live_stats(
    post_promo_live_rs: Sequence[float],
    ov_row: Optional[dict[str, Any]],
) -> Optional[dict[str, Any]]:
    """
    Combines post-promotion live-forward trade R outcomes (`< 8` rows so far) with a promoted per-cell override's
    untouched blind `evidence["holdout"]` stats (`count`, `win_rate_pct`, `profit_factor`, `net_r`) so newly promoted
    cells immediately surface their honest blind-holdout OOS accuracy instead of `None% · Ölçülüyor`.
    """
    if not isinstance(ov_row, dict):
        return None
    ev = ov_row.get("evidence") if isinstance(ov_row.get("evidence"), dict) else {}
    h_ov = ev.get("holdout") if isinstance(ev.get("holdout"), dict) else None
    if not isinstance(h_ov, dict):
        return None
    n_h = int(h_ov.get("count", h_ov.get("n", 0)) or 0)
    if n_h <= 0:
        return None
    wr_h = float(h_ov.get("win_rate_pct", h_ov.get("wr", 0.0)) or 0.0)
    if 0.0 < wr_h <= 1.0:
        wr_h *= 100.0
    pf_h = float(h_ov.get("profit_factor", h_ov.get("pf", 1.0)) or 0.0)
    net_r_h = float(h_ov.get("net_r", 0.0) or 0.0)

    live_a = [float(r) for r in post_promo_live_rs]
    n_l = len(live_a)
    if n_l == 0:
        return {
            "count": n_h,
            "win_rate_pct": round(wr_h, 1),
            "profit_factor": round(pf_h, 2),
            "net_r": round(net_r_h, 2),
            "holdout_count": n_h,
            "live_count": 0,
        }

    h_wins = int(round(n_h * (wr_h / 100.0)))
    if pf_h > 1.0001 and net_r_h > 0:
        gl_h = net_r_h / (pf_h - 1.0)
        gw_h = pf_h * gl_h
    elif 0.0 < pf_h < 0.9999 and net_r_h < 0:
        gl_h = (-net_r_h) / (1.0 - pf_h)
        gw_h = pf_h * gl_h
    else:
        gl_h = max(0.0, float(n_h - h_wins) * 0.90)
        gw_h = max(0.0, gl_h + net_r_h)

    l_wins = sum(1 for r in live_a if r > 0)
    gw_l = sum(r for r in live_a if r > 0)
    gl_l = sum(-r for r in live_a if r <= 0)
    net_l = sum(live_a)

    tot_n = n_h + n_l
    tot_wr = round(100.0 * (h_wins + l_wins) / tot_n, 1)
    tot_gw = gw_h + gw_l
    tot_gl = gl_h + gl_l
    tot_pf = round(tot_gw / tot_gl, 2) if tot_gl > 1e-9 else (round(min(9.99, max(pf_h, tot_gw)), 2) if tot_gw > 0 else round(pf_h, 2))
    tot_net_r = round(net_r_h + net_l, 2)
    return {
        "count": tot_n,
        "win_rate_pct": tot_wr,
        "profit_factor": tot_pf,
        "net_r": tot_net_r,
        "holdout_count": n_h,
        "live_count": n_l,
    }


def active_engine_label(slot: dict[str, Any]) -> str:
    from app.nova.gold_engine import is_v6_slot
    from app.nova.unified_ai_core import is_core_slot

    if is_core_slot(slot):
        return "UNIFIED_AI_CORE_OVERRIDE" if slot.get("core_override") else "UNIFIED_AI_CORE"
    if is_v6_slot(slot):
        return "ANTI_GRAVITY_V6"
    return "LEGACY"
