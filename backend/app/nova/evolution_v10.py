"""
NOVA V10 — online 3-tier self-evolution loop per (pair x timeframe), honest by construction.

Detect     ADWIN over NON-OVERLAPPING resolved trade R (a trade counts only if it opened after the previous counted
           trade closed, so one market move is never counted twice), plus violation causes:
             PAYOFF_ASYMMETRY_TRAP   high hit rate but net R <= 0 / average win far below average loss
             BELOW_TARGET            WR < 70 % or PF < 1.30 or net R <= 0 on a healthy sample
             DRIFT                   ADWIN cut in the R stream
Propose    Tier 1 rule mutations (entry plan, stop buffer, exit geometry), ranked by a contextual Thompson sampler
           (Beta posteriors per context x arm, context = own-TF regime, ATR percentile, session, recent sweep rate,
           wick/body ratio). Tier 2 (formation swap) and Tier 3 (sub-engine weights) proposals are produced by the
           offline walk-forward tool and the self-healing router respectively; all of them pass the same gate.
Validate   BlindShadowValidatorV2 replays every candidate with the REAL simulator (costs inside the barrier,
           stop-first bars, i+1 fills) on a purged + embargoed holdout of resolved signals only.
Promote    only if net R improves AND (PF improves OR PF >= 1.35 with a higher WR) AND net R > 0 AND n is not starved
           AND the payoff-trap blocker is clear. Every PROMOTED / REJECTED decision is logged in SQLite.
Locked winners are monitored only.
"""

from __future__ import annotations

import json
import math
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from app.nova.adaptive_weights import AdwinDetector
from app.nova.config_state import (
    _INITIALIZED_WAL_PATHS,
    ensure_wal_once_sync,
    open_ro_conn_sync,
)

TARGET_WR = 70.0
TARGET_PF = 1.30
MIN_HEALTHY_N = 20
# V10.1: only genuine winners (OOS WR >= 63 % and PF >= 1.50) stay locked; weak former locks are open to evolution
LOCKED_CELLS = frozenset({
    "BTC/USDT|1h", "BTC/USDT|30m", "XRP/USDT|1h", "XRP/USDT|30m", "SOL/USDT|1h", "DOGE/USDT|30m",
    "ETH/USDT|1h", "ETH/USDT|10m", "ETH/USDT|30m", "DOGE/USDT|4h",
})
LIVE_LOCK_BREAK_MIN_TRADES = 14
LIVE_LOCK_KEEP_MIN_WR = 53.0
LIVE_LOCK_KEEP_MIN_PF = 1.05
LIVE_LOCK_KEEP_MIN_NET_R = -5.0
LIVE_LOCK_BREAK_WR = 50.0
LIVE_LOCK_BREAK_PF = 0.88
LIVE_LOCK_BREAK_NET_R = -6.0
LOCK_MIN_MEASURED_N = 8
LOCK_KEEP_OOS_MIN_WR = 60.5
LOCK_KEEP_OOS_MIN_PF = 1.10
GOLD_LOCK_KEEP_MIN_WR = 60.0
EFFECTIVE_LOCK_TTL_SEC = 60.0
_EFFECTIVE_LOCK_CACHE: dict[tuple[str, str], tuple[float, bool]] = {}
_BATCH_LOCK_HEALTH_CACHE: dict[str, tuple[float, dict[str, dict[str, Any]]]] = {}
_REGISTRY_OOS_LOCK_CACHE: Optional[tuple[int, dict[str, tuple[int, float, float]], int]] = None
_EFFECTIVE_LOCK_MUTEX = threading.RLock()


def clear_effective_lock_cache() -> None:
    with _EFFECTIVE_LOCK_MUTEX:
        _EFFECTIVE_LOCK_CACHE.clear()
        _BATCH_LOCK_HEALTH_CACHE.clear()


def _registry_pair_slot_oos_map() -> tuple[dict[str, tuple[int, float, float]], int]:
    """Cached map `{cell: (n, wr_pct, pf)}` + `reg_cutoff` from `nova_registry.json` pair_slots (invalidated only on mtime change)."""
    global _REGISTRY_OOS_LOCK_CACHE
    try:
        from app.nova.engine import REGISTRY_PATH, load_nova_registry

        mtime_ns = int(REGISTRY_PATH.stat().st_mtime_ns) if REGISTRY_PATH.exists() else 0
    except Exception:
        mtime_ns = -1
    if _REGISTRY_OOS_LOCK_CACHE is not None and _REGISTRY_OOS_LOCK_CACHE[0] == mtime_ns:
        return _REGISTRY_OOS_LOCK_CACHE[1], _REGISTRY_OOS_LOCK_CACHE[2]
    out: dict[str, tuple[int, float, float]] = {}
    reg_cutoff = 0
    try:
        from app.nova.engine import load_nova_registry

        reg = load_nova_registry() or {}
        reg_cutoff = int(reg.get("calibration_cutoff_ts") or 0)
        for cell_k, sl in (reg.get("pair_slots") or {}).items():
            if not isinstance(sl, dict):
                continue
            ev = sl.get("evidence") if isinstance(sl.get("evidence"), dict) else {}
            ev_oos = (
                ev.get("oos")
                or ev.get("oos_15pct")
                or ev.get("oos_30pct")
                or (sl.get("oos") if isinstance(sl.get("oos"), dict) else None)
            )
            if isinstance(ev_oos, dict):
                n_ev = int(ev_oos.get("n", ev_oos.get("count", 0)) or 0)
                wr_raw = ev_oos.get("wr", ev_oos.get("win_rate_pct"))
                if n_ev >= 1 and wr_raw is not None:
                    wr_f = float(wr_raw)
                    if 0.0 < wr_f <= 1.0:
                        wr_f *= 100.0
                    pf_f = float(ev_oos.get("pf", ev_oos.get("profit_factor", 1.0)) or 1.0)
                    out[str(cell_k)] = (n_ev, round(wr_f, 1), round(pf_f, 2))
    except Exception:
        pass
    _REGISTRY_OOS_LOCK_CACHE = (mtime_ns, out, reg_cutoff)
    return out, reg_cutoff


def _batch_read_lock_health_sync(
    candidate_cells: frozenset[str],
    db_path: Optional[Path] = None,
) -> dict[str, dict[str, Any]]:
    """
    Batch-reads live-forward AND combined post-cutoff OOS+live health across ALL `candidate_cells` in ONE single
    read-only SQLite query cached for `60s` (`O(1)` DB queries even when 300+ overrides exist!).
    """
    from app.nova.config_state import nova_db_path

    p = Path(db_path) if db_path is not None else nova_db_path()
    try:
        db_key = str(p.resolve())
    except Exception:
        db_key = str(p)
    now = time.time()
    with _EFFECTIVE_LOCK_MUTEX:
        hit = _BATCH_LOCK_HEALTH_CACHE.get(db_key)
        if hit is not None and (now - hit[0]) < EFFECTIVE_LOCK_TTL_SEC:
            cached_map = hit[1]
            if candidate_cells.issubset(cached_map.keys()):
                return cached_map

    empty_entry = {
        "lf": {"count": 0, "win_rate_pct": 0.0, "profit_factor": 0.0, "net_r": 0.0},
        "oos": {"count": 0, "win_rate_pct": 0.0, "profit_factor": 0.0, "net_r": 0.0},
        "has_active_override": False,
    }
    health_map: dict[str, dict[str, Any]] = {
        c: {"lf": dict(empty_entry["lf"]), "oos": dict(empty_entry["oos"]), "has_active_override": False}
        for c in candidate_cells
    }
    ro = open_ro_conn_sync(p)
    if ro is None:
        with _EFFECTIVE_LOCK_MUTEX:
            _BATCH_LOCK_HEALTH_CACHE[db_key] = (now, health_map)
        return health_map

    _, reg_cutoff = _registry_pair_slot_oos_map()
    slot_cut_by_cell: dict[str, int] = {}
    slot_fp_by_cell: dict[str, str] = {}
    try:
        from app.nova.engine import load_nova_registry
        from app.nova.ledger import _augment_runtime_gold_slot, slot_fingerprint

        reg = load_nova_registry() or {}
        pair_slots = reg.get("pair_slots") or {}
        for ck in candidate_cells:
            if "|" not in ck:
                continue
            s_c, t_c = ck.split("|", 1)
            sl = pair_slots.get(ck)
            if isinstance(sl, dict):
                eff_sl = _augment_runtime_gold_slot(s_c, t_c, sl)
                slot_cut_by_cell[ck] = int(eff_sl.get("calibration_cutoff_ts") or reg_cutoff or 0)
                slot_fp_by_cell[ck] = slot_fingerprint(eff_sl)
            else:
                slot_cut_by_cell[ck] = reg_cutoff
    except Exception:
        pass

    syms = sorted({c.split("|", 1)[0] for c in candidate_cells if "|" in c})
    lf_rs_by_cell: dict[str, list[float]] = {}
    oos_rs_by_cell: dict[str, list[float]] = {}
    try:
        if syms:
            ph = ",".join("?" for _ in syms)
            try:
                rows = ro.execute(
                    f"""
                    SELECT symbol, timeframe, bar_ts, slot_fp, is_live_forward, realized_r
                    FROM nova_signal_ledger
                    WHERE symbol IN ({ph}) AND outcome IN ('TP_HIT', 'SL_HIT')
                    """,
                    tuple(syms),
                ).fetchall()
            except sqlite3.Error:
                rows = []
            from app.nova.core_override import GOLD_PROTECTED_LOCKED_CELLS

            active_ov_set: set[str] = set()
            active_sh_set: set[str] = set()
            try:
                active_ov_set = {
                    str(r[0])
                    for r in ro.execute("SELECT cell FROM v112_core_override WHERE active = 1").fetchall()
                }
            except sqlite3.Error:
                pass
            try:
                active_sh_set = {
                    str(r[0])
                    for r in ro.execute("SELECT cell FROM v126_precision_shield WHERE active = 1").fetchall()
                }
            except sqlite3.Error:
                pass

            for r in rows:
                ck = f"{r['symbol']}|{r['timeframe']}"
                if ck not in health_map:
                    continue
                act_fp = slot_fp_by_cell.get(ck, "")
                r_fp = str(r["slot_fp"] or "")
                is_lf = int(r["is_live_forward"] or 0) == 1
                strict_fp = (
                    ck in GOLD_PROTECTED_LOCKED_CELLS
                    or ck in active_ov_set
                    or ck in active_sh_set
                    or (not is_lf)
                )
                rv = float(r["realized_r"] or 0.0)
                fp_ok = (not act_fp) or (r_fp == act_fp if strict_fp else r_fp in ("", act_fp))
                if is_lf:
                    if fp_ok:
                        lf_rs_by_cell.setdefault(ck, []).append(rv)
                        oos_rs_by_cell.setdefault(ck, []).append(rv)
                else:
                    cut_c = slot_cut_by_cell.get(ck, reg_cutoff)
                    if fp_ok and (cut_c <= 0 or int(r["bar_ts"] or 0) >= cut_c):
                        oos_rs_by_cell.setdefault(ck, []).append(rv)

            # Fallback to latest finished governor snapshot per cell (`v101_daily_accuracy`)
            # so a 1-cell intraday heal never wipes the 560-cell matrix!
            try:
                c_ph = ",".join("?" for _ in candidate_cells)
                g_rows = ro.execute(
                    f"""
                    SELECT da.cell, da.stats_json
                    FROM v101_daily_accuracy da
                    JOIN v101_daily_runs dr ON dr.run_id = da.run_id
                    WHERE dr.finished_ts IS NOT NULL AND da.cell IN ({c_ph})
                    ORDER BY da.run_id ASC
                    """,
                    tuple(sorted(candidate_cells)),
                ).fetchall()
                for gr in g_rows:
                    ck = str(gr["cell"])
                    if len(oos_rs_by_cell.get(ck, ())) >= LOCK_MIN_MEASURED_N:
                        continue
                    st_j = json.loads(gr["stats_json"] or "{}") if gr["stats_json"] else {}
                    g30 = st_j.get("30g") if isinstance(st_j.get("30g"), dict) else {}
                    gall = st_j.get("oos_tum") if isinstance(st_j.get("oos_tum"), dict) else {}
                    gpick = g30 if int(g30.get("count") or 0) >= LOCK_MIN_MEASURED_N else gall
                    if isinstance(gpick, dict) and int(gpick.get("count") or 0) >= 1:
                        health_map[ck]["oos"] = {
                            "count": int(gpick.get("count") or 0),
                            "win_rate_pct": float(gpick.get("win_rate_pct") or 0.0),
                            "profit_factor": float(gpick.get("profit_factor") or 0.0),
                            "net_r": float(gpick.get("net_r") or 0.0),
                        }
            except sqlite3.Error:
                pass

            # Reuse `active_ov_set` queried above: any non-Gold-protected cell with an active `v112_core_override`
            # must NEVER silently re-lock across container reboots when base-slot rows < 8.
            for ck_ov in active_ov_set:
                if ck_ov in health_map and ck_ov not in GOLD_PROTECTED_LOCKED_CELLS:
                    health_map[ck_ov]["has_active_override"] = True
    finally:
        ro.close()

    for ck, rs_lf in lf_rs_by_cell.items():
        st = r_stats(rs_lf)
        health_map[ck]["lf"] = {
            "count": int(st["n"]),
            "win_rate_pct": float(st["win_rate_pct"]),
            "profit_factor": float(st["profit_factor"]),
            "net_r": float(st["net_r"]),
        }
    for ck, rs_oos in oos_rs_by_cell.items():
        st = r_stats(rs_oos)
        health_map[ck]["oos"] = {
            "count": int(st["n"]),
            "win_rate_pct": float(st["win_rate_pct"]),
            "profit_factor": float(st["profit_factor"]),
            "net_r": float(st["net_r"]),
        }

    # Also merge warm in-memory `_NOVA_EVAL_CACHE` if DB hasn't persisted replay rows yet
    if db_path is None:
        try:
            from app.nova.router import _NOVA_EVAL_CACHE
            from app.nova.simulator import summarize_nova_signals

            for ck in candidate_cells:
                if int(health_map[ck]["oos"]["count"]) >= LOCK_MIN_MEASURED_N or "|" not in ck:
                    continue
                s_c, t_c = ck.split("|", 1)
                m_hit = _NOVA_EVAL_CACHE.get((s_c, t_c))
                if m_hit is not None:
                    exp_fp = slot_fp_by_cell.get(ck, "")
                    hit_fp = str(m_hit.get("slot_fp") or "")
                    if exp_fp and hit_fp and hit_fp != exp_fp:
                        continue
                    p_rows = m_hit.get("persisted_active") or m_hit.get("persisted_all") or m_hit.get("all_sigs") or []
                    eff_c = int(m_hit.get("calibration_cutoff_ts") or slot_cut_by_cell.get(ck, reg_cutoff) or 0)
                    oos_r = [
                        s
                        for s in p_rows
                        if s.get("is_live_forward") or (eff_c <= 0 or int(s.get("bar_ts") or 0) >= eff_c)
                    ]
                    st_m = summarize_nova_signals(oos_r)
                    if int(st_m.get("count") or 0) > int(health_map[ck]["oos"]["count"]):
                        health_map[ck]["oos"] = {
                            "count": int(st_m["count"]),
                            "win_rate_pct": float(st_m["win_rate_pct"]),
                            "profit_factor": float(st_m["profit_factor"]),
                            "net_r": float(st_m["net_r"]),
                        }
        except Exception:
            pass

    with _EFFECTIVE_LOCK_MUTEX:
        _BATCH_LOCK_HEALTH_CACHE[db_key] = (now, health_map)
    return health_map


def live_forward_cell_health_sync(cell: str, db_path: Optional[Path] = None) -> dict[str, Any]:
    """Reads active-slot `is_live_forward = 1` resolved trades for `SYMBOL|TF` from `nova_signal_ledger`."""
    if "|" not in str(cell or ""):
        return {"count": 0, "win_rate_pct": 0.0, "profit_factor": 0.0, "net_r": 0.0}
    try:
        from app.nova.core_override import static_locked_cells

        cands = static_locked_cells() | frozenset({str(cell)})
    except Exception:
        cands = LOCKED_CELLS | frozenset({str(cell)})
    h_map = _batch_read_lock_health_sync(cands, db_path=db_path)
    return dict((h_map.get(str(cell)) or {}).get("lf") or {"count": 0, "win_rate_pct": 0.0, "profit_factor": 0.0, "net_r": 0.0})


def _decide_cell_lock_from_health(
    cell: str,
    entry: Optional[dict[str, Any]],
    reg_oos_map: dict[str, tuple[int, float, float]],
    *,
    stats: Optional[dict[str, Any]] = None,
) -> bool:
    from app.nova.core_override import GOLD_PROTECTED_LOCKED_CELLS

    is_gold_protected = cell in GOLD_PROTECTED_LOCKED_CELLS
    lf = (entry or {}).get("lf") or {"count": 0, "win_rate_pct": 0.0, "profit_factor": 0.0, "net_r": 0.0}
    db_oos = (entry or {}).get("oos") or {"count": 0, "win_rate_pct": 0.0, "profit_factor": 0.0, "net_r": 0.0}

    # Explicit caller `stats` (if `n >= 8`) takes highest priority, followed by DB OOS+live (`n >= 8`), then registry OOS
    st_n = int((stats or {}).get("count", (stats or {}).get("resolved_count", 0)) or 0) if isinstance(stats, dict) else 0
    if st_n >= LOCK_MIN_MEASURED_N:
        m_n = st_n
        m_wr = float((stats or {}).get("win_rate_pct", (stats or {}).get("accuracy_pct", 0.0)) or 0.0)
        m_pf = float((stats or {}).get("profit_factor", 1.15) or 0.0)
    elif int(db_oos.get("count") or 0) >= LOCK_MIN_MEASURED_N:
        m_n = int(db_oos["count"])
        m_wr = float(db_oos["win_rate_pct"])
        m_pf = float(db_oos["profit_factor"])
    elif (not is_gold_protected) and cell in reg_oos_map and reg_oos_map[cell][0] >= LOCK_MIN_MEASURED_N:
        m_n, m_wr, m_pf = reg_oos_map[cell]
    else:
        m_n, m_wr, m_pf = 0, 0.0, 0.0

    # 1. Protected Gold cells (`XAUUSD|5m`, `XAUUSD|10m`) stay protected while combined active accuracy >= 60.0% (or unmeasured)
    if is_gold_protected:
        if m_n >= LOCK_MIN_MEASURED_N and m_wr < GOLD_LOCK_KEEP_MIN_WR:
            return False
        return True

    # 1b. V13.5 Anti-Relock Guard: non-Gold-protected cells with an active `v112_core_override` (e.g. `DOGE/USDT|4h`)
    #     remain unlocked so their graduated override stays live across reboots.
    if bool((entry or {}).get("has_active_override")):
        return False

    # 2. Live-forward breakdown circuit breaker (`ETH/USDT|10m` regime-shift protection)
    lf_count = int(lf.get("count") or 0)
    lf_wr = float(lf.get("win_rate_pct") or 0.0)
    lf_pf = float(lf.get("profit_factor") or 0.0)
    lf_net_r = float(lf.get("net_r") or 0.0)
    if lf_count >= LIVE_LOCK_BREAK_MIN_TRADES:
        if lf_wr < LIVE_LOCK_BREAK_WR or lf_pf < LIVE_LOCK_BREAK_PF or lf_net_r <= LIVE_LOCK_BREAK_NET_R:
            return False
        if not (
            lf_wr >= LIVE_LOCK_KEEP_MIN_WR
            and lf_pf >= LIVE_LOCK_KEEP_MIN_PF
            and lf_net_r > LIVE_LOCK_KEEP_MIN_NET_R
        ):
            return False

    # 3. V13.1 Sub-60% Stale Lock Auto-Unlock: non-gold locked cells stay locked ONLY IF measured OOS+live (`n >= 8`)
    #    achieves `WR >= 60.5%` AND `PF >= 1.10`. Any `< 60.5%` cell unlocks immediately for ReactiveBrainTrainer!
    if m_n >= LOCK_MIN_MEASURED_N:
        return bool(m_wr >= LOCK_KEEP_OOS_MIN_WR and m_pf >= LOCK_KEEP_OOS_MIN_PF)

    return True


def batch_effective_locked_cells_sync(
    candidate_cells: Optional[frozenset[str]] = None,
    *,
    db_path: Optional[Path] = None,
) -> frozenset[str]:
    """Evaluates effective locks for all `candidate_cells` in `O(1)` DB queries (single batch WAL read)."""
    if candidate_cells is None:
        try:
            from app.nova.core_override import static_locked_cells

            cands = static_locked_cells()
        except Exception:
            cands = LOCKED_CELLS
    else:
        cands = LOCKED_CELLS | candidate_cells
    h_map = _batch_read_lock_health_sync(cands, db_path=db_path)
    reg_oos_map, _ = _registry_pair_slot_oos_map()
    return frozenset(
        c for c in cands if _decide_cell_lock_from_health(c, h_map.get(c), reg_oos_map)
    )


def is_cell_effectively_locked(
    cell: str,
    *,
    extra_locked: Optional[frozenset[str]] = None,
    db_path: Optional[Path] = None,
    stats: Optional[dict[str, Any]] = None,
) -> bool:
    """
    Dynamic OOS + live-forward accuracy gate for `LOCKED_CELLS` / `static_locked_cells()`:
      - `GOLD_PROTECTED_LOCKED_CELLS` (`XAUUSD|5m`, `XAUUSD|10m`) remain protected while combined active accuracy >= 60.0%.
      - All other cells remain locked ONLY IF measured OOS+live accuracy (`n >= 8`) is `>= 60.5%` AND `PF >= 1.10`
        and live-forward trading has not broken down. Sub-60% stale locks unlock automatically!
    """
    base = LOCKED_CELLS if extra_locked is None else (LOCKED_CELLS | extra_locked)
    if cell not in base:
        return False
    if stats is not None:
        h_map = _batch_read_lock_health_sync(base, db_path=db_path)
        reg_oos_map, _ = _registry_pair_slot_oos_map()
        return _decide_cell_lock_from_health(cell, h_map.get(cell), reg_oos_map, stats=stats)

    try:
        from app.nova.config_state import nova_db_path

        p = Path(db_path) if db_path is not None else nova_db_path()
        db_key = str(p.resolve())
    except Exception:
        db_key = str(db_path or "")
    cache_key = (db_key, cell)
    now = time.time()
    with _EFFECTIVE_LOCK_MUTEX:
        hit = _EFFECTIVE_LOCK_CACHE.get(cache_key)
        if hit is not None and (now - hit[0]) < EFFECTIVE_LOCK_TTL_SEC:
            return hit[1]

    h_map = _batch_read_lock_health_sync(base, db_path=db_path)
    reg_oos_map, _ = _registry_pair_slot_oos_map()
    locked = _decide_cell_lock_from_health(cell, h_map.get(cell), reg_oos_map)

    with _EFFECTIVE_LOCK_MUTEX:
        _EFFECTIVE_LOCK_CACHE[cache_key] = (now, locked)
    return locked
TIER1_ARMS: dict[str, dict[str, Any]] = {
    # V10.1: confirmation / pullback arms use the strict plans (cancel / expire, never a late market chase)
    "ENTRY_CONFIRM": {"mode": "BODY_CLOSE_STRICT", "wait": 3},
    "ENTRY_LIMIT_30": {"mode": "LIMIT_PULLBACK_STRICT", "frac": 0.30, "wait": 3},
    "SL_BUFFER_25": {"sl_buffer_atr": 0.25},
    "WIDE_RUNNER": {"exit_override": "WIDE_RUNNER"},
    "NO_EARLY_BE": {"exit_override": "NO_EARLY_BE"},
    "PRECISION_BALANCED": {"exit_override": "PRECISION_BALANCED"},
    "PRECISION_65_SCALP": {"exit_override": "PRECISION_65_SCALP"},
}
ARM_LABEL_TR = {
    "ENTRY_CONFIRM": "Kesin gövde kapanışı onaylı giriş",
    "ENTRY_LIMIT_30": "Kesin limit geri çekilme girişi (%30)",
    "PRECISION_BALANCED": "Hassas dengeli çıkış (TP1 0.95R)",
    "PRECISION_65_SCALP": "Hassas %65 scalp çıkışı (TP1 0.85R)",
    "SL_BUFFER_25": "Stop tamponu +0.25 ATR",
    "WIDE_RUNNER": "Geniş koşucu çıkışı (TP1 ≥ 1R, koşucu ≥ 3R)",
    "NO_EARLY_BE": "Erken başabaş kapalı",
}


# ---------------------------------------------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------------------------------------------
def r_stats(rs: Sequence[float]) -> dict[str, Any]:
    a = np.asarray([float(r) for r in rs], dtype=float)
    n = int(a.size)
    if n == 0:
        return {"n": 0, "win_rate_pct": 0.0, "profit_factor": 0.0, "net_r": 0.0, "avg_win_r": 0.0, "avg_loss_r": 0.0,
                "break_even_wr_pct": 0.0}
    w, lo = a[a > 0], a[a <= 0]
    gw, gl = float(w.sum()), float(-lo.sum())
    aw = float(w.mean()) if w.size else 0.0
    al = float(-lo.mean()) if lo.size else 0.0
    be = 100.0 * al / (aw + al) if (aw + al) > 0 else 0.0
    return {"n": n, "win_rate_pct": round(100.0 * w.size / n, 2), "profit_factor": round(gw / gl, 3) if gl > 0 else (99.0 if gw > 0 else 0.0),
            "net_r": round(float(a.sum()), 3), "avg_win_r": round(aw, 3), "avg_loss_r": round(al, 3), "break_even_wr_pct": round(be, 2)}


def is_payoff_trap(st: dict[str, Any]) -> bool:
    """High hit rate that still loses money, or wins so small that the hit rate barely clears break-even."""
    if st["n"] < 8:
        return False
    if st["win_rate_pct"] >= 55.0 and st["net_r"] <= 0:
        return True
    if st["avg_loss_r"] > 0 and st["avg_win_r"] / st["avg_loss_r"] < 0.55 and st["win_rate_pct"] < st["break_even_wr_pct"] + 5.0:
        return True
    return False


def non_overlapping(signals: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Resolved trades in entry order, keeping a trade only if it opened after the previously kept one closed."""
    res = sorted((s for s in signals if s.get("outcome") in ("TP_HIT", "SL_HIT") and s.get("realized_r") is not None),
                 key=lambda s: int(s.get("entry_ts") or s.get("bar_ts") or 0))
    out: list[dict[str, Any]] = []
    busy_until = -1
    for s in res:
        ent = int(s.get("entry_ts") or s.get("bar_ts") or 0)
        if ent < busy_until:
            continue
        out.append(s)
        busy_until = int(s.get("resolved_ts") or ent)
    return out


def adwin_drift(signals: Sequence[dict[str, Any]], delta: float = 0.05) -> dict[str, Any]:
    trades = non_overlapping(signals)
    det = AdwinDetector(delta=delta)
    cuts: list[int] = []
    for s in trades:
        if det.update(float(s["realized_r"])):
            cuts.append(int(s.get("resolved_ts") or s.get("bar_ts") or 0))
    return {"n_non_overlapping": len(trades), "drift": bool(cuts), "last_cut_ts": cuts[-1] if cuts else None, "cuts": len(cuts)}


def violation_causes(signals: Sequence[dict[str, Any]]) -> tuple[list[str], dict[str, Any]]:
    trades = non_overlapping(signals)
    st = r_stats([s["realized_r"] for s in trades])
    causes: list[str] = []
    if is_payoff_trap(st):
        causes.append("PAYOFF_ASYMMETRY_TRAP")
    if st["n"] >= MIN_HEALTHY_N and (st["win_rate_pct"] < TARGET_WR or st["profit_factor"] < TARGET_PF or st["net_r"] <= 0):
        causes.append("BELOW_TARGET")
    dr = adwin_drift(signals)
    if dr["drift"]:
        causes.append("DRIFT")
    return causes, {**st, "drift": dr}


# ---------------------------------------------------------------------------------------------------------------
# contextual Thompson sampling (proposal ranking)
# ---------------------------------------------------------------------------------------------------------------
def context_key(x: dict[str, np.ndarray], i: int, regime: str) -> str:
    atr = np.nan_to_num(x["atr"][: i + 1], nan=0.0)
    vp = float((atr[-200:] <= atr[-1]).mean()) if atr.size else 0.5
    hour = int((int(x["t"][i]) // 3600) % 24)
    sess = "ASYA" if hour < 7 else ("LONDRA" if hour < 13 else ("NY" if hour < 21 else "GECE"))
    h, lo, o, c = x["h"][max(0, i - 49): i + 1], x["lo"][max(0, i - 49): i + 1], x["o"][max(0, i - 49): i + 1], x["c"][max(0, i - 49): i + 1]
    rng = np.maximum(h - lo, 1e-12)
    wick_body = float(np.median((rng - np.abs(c - o)) / rng)) if rng.size else 0.5
    prev_hi = np.maximum.accumulate(h)[:-1] if h.size > 1 else h
    sweep = float(np.mean((h[1:] > prev_hi) & (c[1:] < prev_hi))) if h.size > 1 else 0.0
    return f"{regime}|v{min(int(vp * 3), 2)}|{sess}|s{int(sweep > 0.08)}|w{int(wick_body > 0.55)}"


class ContextualThompson:
    def __init__(self, seed: int = 7) -> None:
        self.post: dict[str, dict[str, list[float]]] = {}
        self.rng = np.random.default_rng(seed)

    def update(self, ctx: str, arm: str, won: bool) -> None:
        ab = self.post.setdefault(ctx, {}).setdefault(arm, [1.0, 1.0])
        ab[0 if won else 1] += 1.0

    def rank(self, ctx: str, arms: Sequence[str]) -> list[str]:
        draws = {a: float(self.rng.beta(*self.post.get(ctx, {}).get(a, [1.0, 1.0]))) for a in arms}
        return sorted(arms, key=lambda a: -draws[a])

    def to_json(self) -> str:
        return json.dumps(self.post)

    @classmethod
    def from_json(cls, raw: str) -> "ContextualThompson":
        t = cls()
        try:
            t.post = json.loads(raw) or {}
        except Exception:
            t.post = {}
        return t


# ---------------------------------------------------------------------------------------------------------------
# blind shadow validator v2 (real simulator, purged + embargoed holdout)
# ---------------------------------------------------------------------------------------------------------------
def holdout_split(signals: Sequence[dict[str, Any]], tf_sec: int, frac: float = 0.4, embargo_bars: int = 3,
                  min_n: int = 12) -> list[dict[str, Any]]:
    """Most recent `frac` of resolved signals, minus an embargo after the split and any trade still open at the end."""
    res = sorted((s for s in signals if s.get("outcome") in ("TP_HIT", "SL_HIT") and isinstance(s.get("sim_ctx"), dict)),
                 key=lambda s: int(s["bar_ts"]))
    if len(res) < min_n:
        return []
    k = int(len(res) * (1.0 - frac))
    split_ts = int(res[k]["bar_ts"]) if k < len(res) else int(res[-1]["bar_ts"])
    # purge: the training side's trades that are still open at the split leak into the holdout -> push the start
    train_busy = max([int(s.get("resolved_ts") or 0) for s in res[:k]] or [0])
    start = max(split_ts, train_busy) + embargo_bars * tf_sec
    return [s for s in res if int(s["bar_ts"]) >= start]


def replay(signals: Sequence[dict[str, Any]], x: dict[str, np.ndarray], *, timeframe: str, cost_rate: float, decimals: int,
           plan: Optional[dict[str, Any]]) -> list[float]:
    from app.nova.simulator import NovaExitPlan, apply_exit_override, exit_override_sl_floor, simulate_nova_candidate_at

    t = x["t"].astype(np.int64)
    idx_of = {int(v): i for i, v in enumerate(t)}
    p = plan or {}
    out: list[float] = []
    for s in signals:
        ctx = s.get("sim_ctx") or {}
        i = idx_of.get(int(s["bar_ts"]))
        if i is None:
            continue
        ep = apply_exit_override(NovaExitPlan(**ctx["exit_plan"]), p.get("exit_override"))
        sl_mult = max(float(ctx["sl_atr_mult"]), exit_override_sl_floor(p.get("exit_override"), timeframe))
        sim = simulate_nova_candidate_at(
            i, 1 if s["direction"] == "BUY" else -1, sl_mult, x, timeframe=timeframe, cost_rate=cost_rate,
            decimals=decimals, exit_plan=ep, warmup_bars=int(ctx.get("warmup", 210)), entry_mode=str(p.get("mode", "MARKET")),
            entry_frac=float(p.get("frac", 0.0)), entry_wait_bars=int(p.get("wait", 3)), sl_buffer_atr=float(p.get("sl_buffer_atr", 0.0)),
        )
        if sim and sim.get("resolved"):
            out.append(float(sim["net_r"]))
    return out


def gate_v2(cand: dict[str, Any], base: dict[str, Any], min_ratio: float = 0.6) -> tuple[bool, str]:
    if cand["n"] < max(10, int(min_ratio * base["n"])):
        return False, f"sinyal sayısı yetersiz ({cand['n']})"
    if is_payoff_trap(cand):
        return False, "kazanç/kayıp asimetrisi tuzağı (yüksek isabet, zayıf R)"
    if cand["net_r"] <= 0:
        return False, f"net R pozitif değil ({cand['net_r']})"
    if not cand["net_r"] > base["net_r"]:
        return False, f"net R iyileşmedi ({cand['net_r']} ≤ {base['net_r']})"
    if not (cand["profit_factor"] > base["profit_factor"] or (cand["profit_factor"] >= 1.35 and cand["win_rate_pct"] > base["win_rate_pct"])):
        return False, f"PF iyileşmedi ({cand['profit_factor']} ≤ {base['profit_factor']})"
    return True, "kapı geçildi"


class BlindShadowValidatorV2:
    def evaluate(self, signals: Sequence[dict[str, Any]], x: dict[str, np.ndarray], plan: dict[str, Any], *, timeframe: str,
                 tf_sec: int, cost_rate: float, decimals: int) -> dict[str, Any]:
        hold = holdout_split(signals, tf_sec)
        if not hold:
            return {"promote": False, "reason_tr": "yeterli çözülmüş holdout sinyali yok", "n_holdout": 0}
        base = r_stats(replay(hold, x, timeframe=timeframe, cost_rate=cost_rate, decimals=decimals, plan=None))
        cand = r_stats(replay(hold, x, timeframe=timeframe, cost_rate=cost_rate, decimals=decimals, plan=plan))
        ok, why = gate_v2(cand, base)
        return {"promote": ok, "reason_tr": why, "baseline": base, "candidate": cand, "n_holdout": len(hold)}


# ---------------------------------------------------------------------------------------------------------------
# persistence + orchestration
# ---------------------------------------------------------------------------------------------------------------
DDL = """
CREATE TABLE IF NOT EXISTS v10_evolution_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    cell TEXT NOT NULL,
    tier TEXT NOT NULL,
    arm TEXT NOT NULL,
    decision TEXT NOT NULL,
    causes_json TEXT NOT NULL,
    result_json TEXT NOT NULL,
    created_ts INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_v10_log_cell ON v10_evolution_log (cell, id);
CREATE TABLE IF NOT EXISTS v10_cell_policy (
    cell TEXT NOT NULL,
    activated_ts INTEGER NOT NULL,
    plan_json TEXT NOT NULL,
    PRIMARY KEY (cell, activated_ts)
);
CREATE TABLE IF NOT EXISTS v10_bandit (
    cell TEXT PRIMARY KEY,
    post_json TEXT NOT NULL,
    last_attempt_ts INTEGER NOT NULL
);
"""
ATTEMPT_COOLDOWN_SEC = 6 * 3600


class EvolutionStore:
    def __init__(self, db_path: Optional[Path] = None) -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._ready: Optional[str] = None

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
        if self._ready != str(p):
            has_tbl = c.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='v10_evolution_log'"
            ).fetchone()
            if not has_tbl:
                c.executescript(DDL)
                c.commit()
            self._ready = str(p)
        return c

    def log(self, cell: str, tier: str, arm: str, decision: str, causes: list[str], result: dict[str, Any]) -> None:
        with self._lock, self._conn() as c:
            c.execute("INSERT INTO v10_evolution_log (cell, tier, arm, decision, causes_json, result_json, created_ts) VALUES (?,?,?,?,?,?,?)",
                      (cell, tier, arm, decision, json.dumps(causes), json.dumps(result, ensure_ascii=False, default=str), int(time.time())))

    def recent_log(self, cell: Optional[str] = None, limit: int = 30) -> list[dict[str, Any]]:
        ro = self._ro_conn()
        if ro is None:
            return []
        q, a = "SELECT * FROM v10_evolution_log", []
        if cell:
            q, a = q + " WHERE cell=?", [cell]
        try:
            rows = ro.execute(q + " ORDER BY id DESC LIMIT ?", (*a, int(limit))).fetchall()
        except sqlite3.Error:
            return []
        finally:
            ro.close()
        return [{"cell": r["cell"], "tier": r["tier"], "arm": r["arm"], "decision": r["decision"], "causes": json.loads(r["causes_json"]),
                 "result": json.loads(r["result_json"]), "created_ts": int(r["created_ts"])} for r in rows]

    def activate(self, cell: str, plan: dict[str, Any], ts: Optional[int] = None) -> None:
        with self._lock, self._conn() as c:
            c.execute("INSERT OR REPLACE INTO v10_cell_policy (cell, activated_ts, plan_json) VALUES (?,?,?)",
                      (cell, int(ts or time.time()), json.dumps(plan)))

    def timeline(self, cell: str) -> list[tuple[int, dict[str, Any]]]:
        ro = self._ro_conn()
        if ro is None:
            return []
        try:
            rows = ro.execute("SELECT activated_ts, plan_json FROM v10_cell_policy WHERE cell=? ORDER BY activated_ts", (cell,)).fetchall()
        except sqlite3.Error:
            return []
        finally:
            ro.close()
        return [(int(r["activated_ts"]), json.loads(r["plan_json"])) for r in rows]

    def bandit(self, cell: str) -> tuple[ContextualThompson, int]:
        ro = self._ro_conn()
        if ro is None:
            return ContextualThompson(), 0
        try:
            r = ro.execute("SELECT post_json, last_attempt_ts FROM v10_bandit WHERE cell=?", (cell,)).fetchone()
        except sqlite3.Error:
            return ContextualThompson(), 0
        finally:
            ro.close()
        if r is None:
            return ContextualThompson(), 0
        return ContextualThompson.from_json(r["post_json"]), int(r["last_attempt_ts"])

    def save_bandit(self, cell: str, b: ContextualThompson, ts: int) -> None:
        with self._lock, self._conn() as c:
            c.execute("INSERT INTO v10_bandit (cell, post_json, last_attempt_ts) VALUES (?,?,?) ON CONFLICT(cell) DO UPDATE SET "
                      "post_json=excluded.post_json, last_attempt_ts=excluded.last_attempt_ts", (cell, b.to_json(), int(ts)))


_store: Optional[EvolutionStore] = None
_last_sched: dict[str, float] = {}
_global_lock = threading.Lock()


def get_store() -> EvolutionStore:
    global _store
    if _store is None:
        _store = EvolutionStore()
    return _store


def combined_live_timeline(symbol: str, asset_class: str, tf: str) -> list[tuple[int, dict[str, Any]]]:
    """Self-healing checkpoints (brain x TF) + V10 promoted cell plans, by activation time; none for healthy locked winners."""
    if is_cell_effectively_locked(f"{symbol}|{tf}"):
        return []
    out: list[tuple[int, dict[str, Any]]] = []
    try:
        from app.nova import self_healing as _sh

        out += _sh.get_router().store.timeline(_sh.brain_key_for(symbol, asset_class), tf)
    except Exception:
        pass
    out += live_timeline(symbol, tf)
    return sorted(out, key=lambda z: z[0])


def live_timeline(symbol: str, tf: str) -> list[tuple[int, dict[str, Any]]]:
    """Promoted online plans for a cell as [(activated_ts, {regime: {sub_engine: plan}})], empty for healthy locked winners."""
    cell = f"{symbol}|{tf}"
    if is_cell_effectively_locked(cell):
        return []
    try:
        from app.nova.self_healing import REGIMES, SUB_ENGINES

        out = []
        for ts, plan in get_store().timeline(cell):
            cellp = {"entry_mode": plan.get("mode", "MARKET"), "retest_frac": plan.get("frac", 0.0),
                     "sl_buffer_atr": plan.get("sl_buffer_atr", 0.0), "exit_override": plan.get("exit_override"), "w": 0.25}
            out.append((ts, {r: {e: dict(cellp) for e in SUB_ENGINES} for r in REGIMES}))
        return out
    except Exception:
        return []


def evolve_cell_sync(symbol: str, tf: str, signals: Sequence[dict[str, Any]], x: dict[str, np.ndarray], *, tf_sec: int,
                     cost_rate: float, decimals: int, regime: str = "TREND", now: Optional[float] = None,
                     store: Optional[EvolutionStore] = None) -> dict[str, Any]:
    """One rate-limited attempt: detect -> propose (Thompson-ranked Tier 1 arms) -> validate v2 -> promote / reject + log."""
    st = store or get_store()
    cell = f"{symbol}|{tf}"
    now_i = int(now or time.time())
    causes, stats = violation_causes(signals)
    if is_cell_effectively_locked(cell):
        return {"cell": cell, "status": "LOCKED_MONITOR", "causes": causes, "stats": stats}
    if not causes:
        return {"cell": cell, "status": "HEALTHY", "causes": [], "stats": stats}
    bandit, last = st.bandit(cell)
    if now_i - last < ATTEMPT_COOLDOWN_SEC:
        return {"cell": cell, "status": "COOLDOWN", "causes": causes, "stats": stats}
    if not _global_lock.acquire(blocking=False):
        return {"cell": cell, "status": "BUSY", "causes": causes, "stats": stats}
    try:
        n = len(x["t"])
        ctx = context_key(x, n - 1, regime)
        val = BlindShadowValidatorV2()
        tried = []
        for arm in bandit.rank(ctx, list(TIER1_ARMS))[:3]:
            res = val.evaluate(signals, x, TIER1_ARMS[arm], timeframe=tf, tf_sec=tf_sec, cost_rate=cost_rate, decimals=decimals)
            if res.get("n_holdout", 0) == 0:
                st.save_bandit(cell, bandit, now_i)
                return {"cell": cell, "status": "INSUFFICIENT_HOLDOUT", "causes": causes, "stats": stats}
            bandit.update(ctx, arm, bool(res["promote"]))
            st.log(cell, "TIER1_RULE", arm, "PROMOTED" if res["promote"] else "REJECTED", causes, res)
            tried.append({"arm": arm, "label_tr": ARM_LABEL_TR[arm], **res})
            if res["promote"]:
                st.activate(cell, TIER1_ARMS[arm], now_i)
                break
        st.save_bandit(cell, bandit, now_i)
        promoted = next((t for t in tried if t["promote"]), None)
        return {"cell": cell, "status": "PROMOTED" if promoted else "REJECTED", "causes": causes, "stats": stats, "tried": tried,
                "context": ctx}
    finally:
        _global_lock.release()


def schedule_evolution(symbol: str, tf: str, signals: Sequence[dict[str, Any]], bars: Sequence[dict[str, Any]], *, tf_sec: int,
                       cost_rate: float, decimals: int) -> bool:
    """Fire-and-forget background attempt (never blocks the request path)."""
    import asyncio

    cell = f"{symbol}|{tf}"
    if is_cell_effectively_locked(cell) or len(bars) < 300:
        return False
    now = time.time()
    if now - _last_sched.get(cell, 0.0) < 600:
        return False
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return False
    _last_sched[cell] = now

    def _job() -> None:
        try:
            if time.time() - get_store().bandit(cell)[1] < ATTEMPT_COOLDOWN_SEC:
                return
            from app.nova import self_healing as _sh
            from app.quant.engine_lab import indicators

            x = indicators(list(bars))
            a = {"t": x["t"].astype(np.int64), "o": x["o"], "h": x["h"], "l": x["lo"], "c": x["c"]}
            regime, _, _ = _sh.classify_regime(a, len(bars))
            evolve_cell_sync(symbol, tf, list(signals), x, tf_sec=tf_sec, cost_rate=cost_rate, decimals=decimals, regime=regime)
        except Exception:
            pass

    loop.run_in_executor(None, _job)
    return True


def math_ok(v: Any) -> bool:
    try:
        return math.isfinite(float(v))
    except Exception:
        return False
