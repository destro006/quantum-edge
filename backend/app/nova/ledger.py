"""Append-only immutable SQLite signal ledger for NOVA (`qe_nova_signals.db`).

Learning memory survives deploys: live-forward rows are never deleted on an engine version change (each row keeps the
`engine_version` that produced it, for telemetry). Only replayed history rows (`is_live_forward = 0`) of a cell whose
council or replay semantics changed are refreshed, because `INSERT OR IGNORE` would otherwise keep showing the old
council's replay at the same bar.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import hashlib
import json
import time
from pathlib import Path
import sqlite3
import threading
from typing import Any, Optional, Sequence

from app.nova import NOVA_ENGINE_VERSION, compatible_versions
from app.nova.config_state import (
    _INITIALIZED_WAL_PATHS,
    ensure_wal_once_sync,
    nova_db_path,
    open_ro_conn_sync,
)

MAX_NOVA_LEDGER_ROWS = 5000  # legacy name (kept for imports); pruning is per cell since V12.2
MAX_NOVA_REPLAY_ROWS_PER_CELL = 1200
# Bump when the replay semantics change without a council change (simulator / exit math), so every cell's replayed
# history (`is_live_forward = 0`) is rebuilt once. Live-forward rows are never touched.
LEDGER_REPLAY_EPOCH = "V11_1"

# A signal counts as live forward evidence only when it was recorded while still OPEN, soon after its bar closed,
# and after both the registry was fixed and this engine version went live. A chart opened hours later replays
# signals whose outcomes are already known: those are history (in-sample), never forward evidence.
FORWARD_MAX_RECORD_LAG_SEC = 600
_VERSION_ACTIVATED_TS: dict[str, int] = {}
# Parallel evaluations (bundle) may open a fresh database at the same time: schema setup runs once, under a lock.
_SCHEMA_LOCK = threading.Lock()

DDL_META = """
CREATE TABLE IF NOT EXISTS nova_engine_versions (
    engine_version TEXT PRIMARY KEY,
    activated_ts INTEGER NOT NULL
);
"""

# In-memory sync fingerprint cache: avoids redundant SQLite INSERT/UPDATE/DELETE locks on fast timeframe clicks
_LAST_LEDGER_SYNC_SIG: dict[tuple[str, str, str], tuple[int, int, int, int]] = {}
_SCHEMA_VERIFIED_PATHS: set[str] = set()

DDL_LEDGER = """
CREATE TABLE IF NOT EXISTS nova_signal_ledger (
    id TEXT PRIMARY KEY,
    engine_version TEXT NOT NULL DEFAULT 'NOVA_CORTEX_V4',
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    bar_ts INTEGER NOT NULL,
    entry_ts INTEGER NOT NULL,
    direction TEXT NOT NULL,
    entry_price REAL NOT NULL,
    sl_price REAL NOT NULL,
    tp1_price REAL NOT NULL,
    tp2_price REAL NOT NULL,
    tp1_r REAL NOT NULL DEFAULT 0.95,
    tp2_r REAL NOT NULL DEFAULT 2.45,
    score REAL NOT NULL,
    quality_grade TEXT NOT NULL DEFAULT 'A',
    exit_profile TEXT NOT NULL DEFAULT 'TREND',
    specialist TEXT NOT NULL,
    specialist_label_tr TEXT NOT NULL,
    is_consensus INTEGER NOT NULL DEFAULT 0,
    htf_aligned INTEGER NOT NULL DEFAULT 0,
    flow_aligned INTEGER NOT NULL DEFAULT 0,
    adaptive_weight REAL NOT NULL DEFAULT 1.0,
    tp1_hit INTEGER NOT NULL DEFAULT 0,
    mfe_r REAL NOT NULL DEFAULT 0.0,
    mae_r REAL NOT NULL DEFAULT 0.0,
    pathology TEXT NOT NULL DEFAULT '',
    pathology_tr TEXT NOT NULL DEFAULT '',
    outcome TEXT NOT NULL DEFAULT 'OPEN',
    outcome_label_tr TEXT NOT NULL DEFAULT '',
    realized_r REAL NOT NULL DEFAULT 0.0,
    exit_reason TEXT NOT NULL DEFAULT 'OPEN',
    resolved_ts INTEGER,
    reason_tr TEXT NOT NULL,
    is_live_forward INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    UNIQUE(symbol, timeframe, bar_ts)
);
CREATE INDEX IF NOT EXISTS idx_nova_ledger_sym_tf_ts ON nova_signal_ledger(symbol, timeframe, bar_ts);
"""

_MIGRATION_COLUMNS: tuple[tuple[str, str], ...] = (
    ("engine_version", "TEXT NOT NULL DEFAULT 'NOVA_OMEGA_V2'"),
    ("tp1_r", "REAL NOT NULL DEFAULT 0.95"),
    ("tp2_r", "REAL NOT NULL DEFAULT 2.45"),
    ("quality_grade", "TEXT NOT NULL DEFAULT 'A'"),
    ("exit_profile", "TEXT NOT NULL DEFAULT 'TREND'"),
    ("htf_aligned", "INTEGER NOT NULL DEFAULT 0"),
    ("flow_aligned", "INTEGER NOT NULL DEFAULT 0"),
    ("adaptive_weight", "REAL NOT NULL DEFAULT 1.0"),
    ("mfe_r", "REAL NOT NULL DEFAULT 0.0"),
    ("mae_r", "REAL NOT NULL DEFAULT 0.0"),
    ("pathology", "TEXT NOT NULL DEFAULT ''"),
    ("pathology_tr", "TEXT NOT NULL DEFAULT ''"),
    ("cost_r", "REAL NOT NULL DEFAULT 0.0"),
    ("mfe_before_sl_r", "REAL NOT NULL DEFAULT 0.0"),
    ("bars_held", "INTEGER NOT NULL DEFAULT 0"),
    ("dna_cell", "TEXT NOT NULL DEFAULT ''"),
    ("slot_fp", "TEXT NOT NULL DEFAULT ''"),
)


DDL_REPLAY_FP = """
CREATE TABLE IF NOT EXISTS nova_cell_replay_fingerprint (
    cell TEXT PRIMARY KEY,
    fp TEXT NOT NULL,
    updated_ts INTEGER NOT NULL
);
"""
_GROUP_CELL = "__group__"


def _augment_runtime_gold_slot(symbol: str, timeframe: str, slot: dict[str, Any]) -> dict[str, Any]:
    """Includes V12.5 runtime XAUUSD intraday non-overlap / stop-clamp geometry in the slot fingerprint
    (leaving XAUUSD|5m GoldProEngine, XAUUSD|1h/4h, and all non-gold cells 100% unchanged)."""
    if str(symbol or "").upper() != "XAUUSD" or not isinstance(slot, dict):
        return slot
    try:
        from app.nova.gold_engine import (
            GOLD_10M_15M_POST_SL_COOLDOWN_BARS,
            GOLD_INTRADAY_ONE_OPEN_TFS,
            GOLD_OWN_ATR_CLAMP_TFS,
            gold_own_atr_sl_bounds_for,
            is_v6_slot,
        )

        if not is_v6_slot(slot):
            return slot
        changed = False
        out = dict(slot)
        if timeframe in GOLD_INTRADAY_ONE_OPEN_TFS:
            out["one_open_per_side"] = True
            changed = True
        if timeframe in GOLD_OWN_ATR_CLAMP_TFS:
            out["post_sl_cooldown_bars"] = int(GOLD_10M_15M_POST_SL_COOLDOWN_BARS)
            bnds = gold_own_atr_sl_bounds_for(timeframe)
            if bnds is not None:
                out["own_atr_sl_bounds"] = [float(x) for x in bnds]
            changed = True
        return out if changed else slot
    except Exception:
        return slot


def _merge_override_dict_pure(slot: dict[str, Any], symbol: str, ov: Optional[dict[str, Any]]) -> dict[str, Any]:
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
        "source": str(ev_ov.get("source") or "NOVA_V11_2_DAILY_CORE_OVERRIDE"),
        "activated_ts": int(ov.get("activated_ts") or 0),
        "holdout_start_ts": holdout_cut_ts,
        "tier": str(ev_ov.get("tier") or "GRADUATED_60_PLUS"),
        "override_fp": str(ev_ov.get("override_fp") or ov_core.get("override_fp") or ""),
    }
    return out


def _read_active_overrides_on_conn(conn: sqlite3.Connection) -> dict[str, dict[str, Any]]:
    """Reads active `v112_core_override` rows directly on an already-open `conn` (zero nested connection / zero lock!)."""
    out: dict[str, dict[str, Any]] = {}
    try:
        has_tbl = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='v112_core_override'"
        ).fetchone()
        if not has_tbl:
            return out
        rows = conn.execute(
            "SELECT cell, activated_ts, core_json, evidence_json FROM v112_core_override WHERE active = 1 ORDER BY activated_ts ASC"
        ).fetchall()
        for r in rows:
            out[str(r[0])] = {
                "activated_ts": int(r[1] or 0),
                "core": json.loads(r[2] or "{}"),
                "evidence": json.loads(r[3] or "{}"),
            }
    except Exception:
        return {}
    return out


def _read_active_quarantine_shields_on_conn(conn: Optional[sqlite3.Connection]) -> dict[str, dict[str, Any]]:
    """Reads active `full_window_quarantine` precision shields from `v126_precision_shield` on `conn` (or via GovernorStore)."""
    out: dict[str, dict[str, Any]] = {}
    if conn is not None:
        try:
            has_tbl = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='v126_precision_shield'"
            ).fetchone()
            if not has_tbl:
                return {}
            rows = conn.execute(
                "SELECT cell, min_confluence, p_min, strict_entry, stats_json FROM v126_precision_shield WHERE active = 1"
            ).fetchall()
            for r in rows:
                st_j = json.loads(r[4] or "{}") if r[4] else {}
                if isinstance(st_j, dict) and bool(st_j.get("full_window_quarantine", False)):
                    out[str(r[0])] = {
                        "quarantine": True,
                        "min_confluence": int(r[1] or 2),
                        "p_min": round(float(r[2] or 0.64), 3),
                        "strict_entry": bool(r[3]),
                        "aplus_only": bool(st_j.get("aplus_only", True)),
                    }
        except Exception:
            return {}
        return out
    try:
        from app.nova.config_state import nova_db_path, open_ro_conn_sync

        ro = open_ro_conn_sync(nova_db_path())
        if ro is None:
            return {}
        try:
            return _read_active_quarantine_shields_on_conn(ro)
        finally:
            ro.close()
    except Exception:
        return {}


def _attach_quarantine_shield_fp(slot: dict[str, Any], shield_meta: Optional[dict[str, Any]]) -> dict[str, Any]:
    if not shield_meta or not isinstance(slot, dict):
        return slot
    return {**slot, "precision_shield_quarantine": shield_meta}


def _replay_fingerprints(conn: Optional[sqlite3.Connection] = None) -> dict[str, str]:
    """`SYMBOL|TF -> fingerprint` of the council that replays that cell (pair slot + active core override + quarantine shield), plus group councils."""
    ov_map: dict[str, dict[str, Any]] = _read_active_overrides_on_conn(conn) if conn is not None else {}
    sh_map: dict[str, dict[str, Any]] = _read_active_quarantine_shields_on_conn(conn)
    if conn is None:
        try:
            from app.nova.core_override import all_live_overrides_map, live_core_override_for

            for ck in all_live_overrides_map():
                if "|" in ck:
                    s_c, t_c = ck.split("|", 1)
                    lv = live_core_override_for(s_c, t_c)
                    if lv is not None:
                        ov_map[ck] = lv
        except Exception:
            ov_map = {}
    try:
        from app.nova.engine import get_slot_config, load_nova_registry

        reg = load_nova_registry() or {}
    except Exception:
        reg = {}
        get_slot_config = None  # type: ignore[assignment]
    base = f"{NOVA_ENGINE_VERSION}|{LEDGER_REPLAY_EPOCH}|"

    def _fp(obj: Any) -> str:
        return hashlib.sha1((base + json.dumps(obj, sort_keys=True, default=str)).encode()).hexdigest()[:20]

    out: dict[str, str] = {}
    for k, v in (reg.get("pair_slots") or {}).items():
        if "|" in k and isinstance(v, dict):
            sym_k, tf_k = k.split("|", 1)
            eff_v = _augment_runtime_gold_slot(sym_k, tf_k, _merge_override_dict_pure(v, sym_k, ov_map.get(k)))
            if k not in ov_map and k in sh_map:
                eff_v = _attach_quarantine_shield_fp(eff_v, sh_map[k])
            out[k] = _fp(eff_v)
        else:
            out[k] = _fp(v)
    if get_slot_config is not None:
        for tf_g in ("10m", "15m"):
            gk = f"XAUUSD|{tf_g}"
            if gk not in out:
                try:
                    g_slot = get_slot_config("XAUUSD", "GOLD_METALS", tf_g)
                    eff_g = _augment_runtime_gold_slot("XAUUSD", tf_g, _merge_override_dict_pure(g_slot, "XAUUSD", ov_map.get(gk)))
                    if gk not in ov_map and gk in sh_map:
                        eff_g = _attach_quarantine_shield_fp(eff_g, sh_map[gk])
                    out[gk] = _fp(eff_g)
                except Exception:
                    pass
        extra_cells = set(ov_map.keys()) | set(sh_map.keys())
        if extra_cells:
            try:
                from app.market.instruments import POOL_80_INSTRUMENTS, get_instrument
                from app.nova.engine import resolve_asset_group

                for cell_k in extra_cells:
                    if cell_k not in out and "|" in cell_k:
                        sym_o, tf_o = cell_k.split("|", 1)
                        try:
                            sp_o = POOL_80_INSTRUMENTS.get(sym_o) or get_instrument(sym_o)
                            grp_o = resolve_asset_group(sp_o.symbol, sp_o.asset_class)
                        except Exception:
                            grp_o = "CRYPTO" if "/USDT" in sym_o else "FOREX"
                        base_o = get_slot_config(sym_o, grp_o, tf_o)
                        eff_o = _augment_runtime_gold_slot(sym_o, tf_o, _merge_override_dict_pure(base_o, sym_o, ov_map.get(cell_k)))
                        if cell_k not in ov_map and cell_k in sh_map:
                            eff_o = _attach_quarantine_shield_fp(eff_o, sh_map[cell_k])
                        out[cell_k] = _fp(eff_o)
            except Exception:
                pass
    out[_GROUP_CELL] = _fp(reg.get("slots") or {})
    return out


_SLOT_FP_VOLATILE_KEYS = frozenset({"evidence", "calibration_cutoff_ts", "council_title_tr", "updated_ts"})


def slot_fingerprint(slot: dict[str, Any]) -> str:
    """Fingerprint of the decision-relevant slot config (books, core, engine, entry / exit policy). Evidence, labels and
    the calibration cut do not change which trades the slot takes, so they are left out."""
    clean = {k: v for k, v in (slot or {}).items() if k not in _SLOT_FP_VOLATILE_KEYS}
    return hashlib.sha1(json.dumps(clean, sort_keys=True, default=str).encode()).hexdigest()[:20]


def active_slot_fingerprint(symbol: str, asset_class: str, timeframe: str) -> str:
    """Fingerprint of the slot that actually runs the cell now (pair / group slot plus a governor core override or quarantine shield)."""
    try:
        from app.nova.core_override import apply_core_override
        from app.nova.daily_accuracy_governor import live_precision_shield_for
        from app.nova.engine import get_slot_config, resolve_asset_group

        slot = get_slot_config(symbol, resolve_asset_group(symbol, asset_class), timeframe)
        eff = _augment_runtime_gold_slot(symbol, timeframe, apply_core_override(slot, symbol, timeframe))
        if "core_override" not in eff:
            sh = live_precision_shield_for(symbol, timeframe)
            if isinstance(sh, dict) and bool(sh.get("active", True)) and bool(sh.get("full_window_quarantine", False)):
                eff = _attach_quarantine_shield_fp(
                    eff,
                    {
                        "quarantine": True,
                        "min_confluence": int(sh.get("min_confluence") or 2),
                        "p_min": round(float(sh.get("p_min") or 0.64), 3),
                        "strict_entry": bool(sh.get("strict_entry", True)),
                        "aplus_only": bool(sh.get("aplus_only", True)),
                    },
                )
        return slot_fingerprint(eff)
    except Exception:
        return ""


def _same_trade(a: dict[str, Any], b: dict[str, Any]) -> bool:
    if str(a.get("direction")) != str(b.get("direction")):
        return False
    tol = max(abs(float(a.get("entry_price") or 0.0) - float(a.get("sl_price") or 0.0)) * 0.02, 1e-9)
    return (abs(float(a.get("entry_price") or 0.0) - float(b.get("entry_price") or 0.0)) <= tol
            and abs(float(a.get("sl_price") or 0.0) - float(b.get("sl_price") or 0.0)) <= tol)


def split_active_slot_rows(
    persisted: Sequence[dict[str, Any]],
    computed: Sequence[dict[str, Any]],
    active_fp: str,
    *,
    enforce_one_open_per_side: bool = False,
) -> tuple[list[dict[str, Any]], int]:
    """Ledger rows as the ACTIVE slot sees them, plus how many superseded live rows were set aside.

    A live-forward row counts for the active slot's badge only when it was recorded under that slot (`slot_fp`) or the
    active slot reproduces the same trade at that bar. A live row of an earlier, discarded config ("zombie") stays in
    the ledger and archive as learning memory, but on this view its bar shows the active slot's own replayed signal
    (if it has one there), so an old config's live losses never pollute the current slot's accuracy."""
    by_bar = {int(c["bar_ts"]): c for c in computed}
    out: list[dict[str, Any]] = []
    superseded = 0
    for r in persisted:
        if not r.get("is_live_forward"):
            r_fp = str(r.get("slot_fp") or "")
            if active_fp and r_fp and r_fp != active_fp:
                continue
            if computed and str(r.get("outcome") or "").upper() == "OPEN" and int(r.get("bar_ts") or 0) not in by_bar:
                continue
            out.append(r)
            continue
        cur = by_bar.get(int(r["bar_ts"]))
        if (active_fp and str(r.get("slot_fp") or "") == active_fp) or (cur is not None and _same_trade(r, cur)):
            out.append(r)
            continue
        superseded += 1
        if cur is not None:
            out.append({**cur, "is_live_forward": False, "superseded_live_row": True})

    if enforce_one_open_per_side and len(out) > 1:
        ordered = sorted(out, key=lambda row: int(row.get("bar_ts") or 0))
        causal_chain: list[dict[str, Any]] = []
        side_busy_until: dict[str, int] = {"BUY": -1, "SELL": -1}
        side_has_open: dict[str, bool] = {"BUY": False, "SELL": False}
        for row in ordered:
            d_side = "SELL" if str(row.get("direction") or "BUY").upper() == "SELL" else "BUY"
            b_ts = int(row.get("bar_ts") or 0)
            if side_has_open[d_side] or (side_busy_until[d_side] > 0 and b_ts < side_busy_until[d_side]):
                if row.get("is_live_forward"):
                    superseded += 1
                continue
            causal_chain.append(row)
            res_ts = row.get("resolved_ts")
            if str(row.get("outcome") or "").upper() == "OPEN" or not res_ts:
                side_has_open[d_side] = True
            else:
                side_busy_until[d_side] = int(res_ts)
        return causal_chain, superseded

    return out, superseded


def _refresh_changed_cell_replays(conn: sqlite3.Connection) -> int:
    """Deletes replayed history rows only for cells whose council / replay fingerprint changed. Returns rows deleted."""
    conn.executescript(DDL_REPLAY_FP)
    fps = _replay_fingerprints(conn)
    stored = {str(r[0]): str(r[1]) for r in conn.execute("SELECT cell, fp FROM nova_cell_replay_fingerprint").fetchall()}
    cells = conn.execute(
        "SELECT DISTINCT symbol, timeframe FROM nova_signal_ledger WHERE is_live_forward = 0"
    ).fetchall()
    now = int(time.time())
    # replayed history of another engine version is never learning memory (the current engine replays it again)
    deleted = int(conn.execute(
        "DELETE FROM nova_signal_ledger WHERE is_live_forward = 0 AND engine_version != ?", (NOVA_ENGINE_VERSION,)
    ).rowcount or 0)
    for sym, tf in cells:
        key = f"{sym}|{tf}"
        fp = fps.get(key) or fps[_GROUP_CELL]
        if stored.get(key) != fp:
            cur = conn.execute(
                "DELETE FROM nova_signal_ledger WHERE symbol = ? AND timeframe = ? AND is_live_forward = 0", (sym, tf)
            )
            deleted += int(cur.rowcount or 0)
    conn.executemany(
        "INSERT INTO nova_cell_replay_fingerprint (cell, fp, updated_ts) VALUES (?, ?, ?)"
        " ON CONFLICT(cell) DO UPDATE SET fp = excluded.fp, updated_ts = excluded.updated_ts",
        [(k, v, now) for k, v in fps.items()],
    )
    return deleted


def _ensure_schema_and_version_isolation(conn: sqlite3.Connection, db_key: str) -> None:
    if db_key in _SCHEMA_VERIFIED_PATHS:
        return
    existing = {str(r[1]) for r in conn.execute("PRAGMA table_info(nova_signal_ledger)").fetchall()}
    for col_name, col_def in _MIGRATION_COLUMNS:
        if col_name not in existing:
            conn.execute(f"ALTER TABLE nova_signal_ledger ADD COLUMN {col_name} {col_def}")
    conn.executescript(DDL_META)
    conn.execute(
        "INSERT OR IGNORE INTO nova_engine_versions (engine_version, activated_ts) VALUES (?, ?)",
        (NOVA_ENGINE_VERSION, int(time.time())),
    )
    row = conn.execute(
        "SELECT activated_ts FROM nova_engine_versions WHERE engine_version = ?", (NOVA_ENGINE_VERSION,)
    ).fetchone()
    _VERSION_ACTIVATED_TS[db_key] = int(row[0]) if row else int(time.time())
    # Learning memory: live-forward rows of every engine version stay in the ledger (never deleted). Rows that an
    # earlier release moved to the archive table come back once, so the AI does not restart from zero samples.
    conn.execute(
        "CREATE TABLE IF NOT EXISTS nova_signal_ledger_archive AS SELECT * FROM nova_signal_ledger WHERE 0"
    )
    has_arch_fwd = conn.execute(
        "SELECT 1 FROM nova_signal_ledger_archive WHERE is_live_forward = 1 LIMIT 1"
    ).fetchone()
    if has_arch_fwd:
        cols_live = [str(r[1]) for r in conn.execute("PRAGMA table_info(nova_signal_ledger)").fetchall()]
        cols_arch = {str(r[1]) for r in conn.execute("PRAGMA table_info(nova_signal_ledger_archive)").fetchall()}
        common = [c for c in cols_live if c in cols_arch]
        if common and "engine_version" in common:
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_nova_arch_sym_tf_ts "
                "ON nova_signal_ledger_archive(symbol, timeframe, bar_ts)"
            )
            lineage = json.dumps(list(compatible_versions(NOVA_ENGINE_VERSION)))
            arch_where = "a.is_live_forward = 1 AND a.engine_version IN (SELECT value FROM json_each(?))"
            # a real forward record outranks a replayed history row at the same bar
            conn.execute(
                "DELETE FROM nova_signal_ledger WHERE is_live_forward = 0 AND EXISTS (SELECT 1 FROM nova_signal_ledger_archive a"
                f" WHERE {arch_where} AND a.symbol = nova_signal_ledger.symbol AND a.timeframe = nova_signal_ledger.timeframe"
                " AND a.bar_ts = nova_signal_ledger.bar_ts)",
                (lineage,),
            )
            col_list = ", ".join(common)
            conn.execute(
                f"INSERT OR IGNORE INTO nova_signal_ledger ({col_list}) SELECT {', '.join('a.' + c for c in common)}"
                f" FROM nova_signal_ledger_archive a WHERE {arch_where}",
                (lineage,),
            )
    _refresh_changed_cell_replays(conn)
    conn.commit()
    _SCHEMA_VERIFIED_PATHS.add(db_key)


def _ro_conn(db_path: Optional[Path] = None) -> Optional[sqlite3.Connection]:
    return open_ro_conn_sync(db_path or nova_db_path())


def _connect_ledger_sync(db_path: Optional[Path] = None) -> sqlite3.Connection:
    from app.core.volume_guard import is_sqlite_disk_full_error, resolve_tmp_fallback_db_path

    target = db_path or nova_db_path()
    try:
        conn = sqlite3.connect(str(target), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=15000")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA temp_store=MEMORY")
        ensure_wal_once_sync(conn, target)
        if str(target) not in _SCHEMA_VERIFIED_PATHS:
            with _SCHEMA_LOCK:
                if str(target) not in _SCHEMA_VERIFIED_PATHS:
                    conn.executescript(DDL_LEDGER)
                    _ensure_schema_and_version_isolation(conn, str(target))
        return conn
    except Exception as exc:
        if is_sqlite_disk_full_error(exc):
            tmp_p = resolve_tmp_fallback_db_path("qe_nova_signals_fallback.db")
            conn = sqlite3.connect(str(tmp_p), timeout=12.0)
            conn.row_factory = sqlite3.Row
            ensure_wal_once_sync(conn, tmp_p)
            with _SCHEMA_LOCK:
                conn.executescript(DDL_LEDGER)
                _ensure_schema_and_version_isolation(conn, str(tmp_p))
            return conn
        raise


def _resolve_orphaned_open_rows_against_bars(
    conn: sqlite3.Connection,
    symbol: str,
    timeframe: str,
    closed_bars: Sequence[dict[str, Any]],
    computed_bar_ts_set: set[int],
) -> None:
    """
    Resolves historical `outcome='OPEN'` rows that are no longer in `computed_signals` (e.g. after online weight
    shifts by 1 bar) causally against subsequent closed bars (pessimistic SL-first), preventing stuck `⏳` badges.
    """
    if len(closed_bars) < 3:
        return
    from app.market.instruments import get_instrument
    from app.nova.simulator import TIMEFRAME_MAX_HOLD, cost_rate_for_asset

    open_rows = conn.execute(
        "SELECT id, bar_ts, direction, entry_price, sl_price, tp1_price, tp2_price, tp1_r, tp2_r FROM nova_signal_ledger WHERE symbol=? AND timeframe=? AND outcome='OPEN'",
        (symbol, timeframe),
    ).fetchall()
    if not open_rows:
        return

    spec = get_instrument(symbol)
    cost_rate = cost_rate_for_asset(spec.symbol, spec.asset_class)
    max_hold = TIMEFRAME_MAX_HOLD.get(timeframe, 44)
    last_closed_ts = int(closed_bars[-1]["time"])
    bars_after_map = sorted((int(b["time"]), b) for b in closed_bars if not b.get("synthetic"))
    ts_list = [t for t, _ in bars_after_map]
    import bisect

    orphan_updates: list[tuple[Any, ...]] = []
    for r in open_rows:
        b_ts = int(r["bar_ts"])
        if b_ts in computed_bar_ts_set or b_ts >= last_closed_ts:
            continue
        pos = bisect.bisect_right(ts_list, b_ts)
        if pos >= len(bars_after_map):
            continue
        d = 1 if str(r["direction"]) == "BUY" else -1
        entry_px = float(r["entry_price"])
        sl_px = float(r["sl_price"])
        risk = abs(entry_px - sl_px)
        if risk <= 1e-12:
            continue
        tp1_r = float(r["tp1_r"] or 0.92)
        tp2_r = float(r["tp2_r"] or 2.48)
        cost_r = (cost_rate * entry_px) / risk
        sl_cur = sl_px
        part_done = False
        banked = 0.0
        rem = 1.0
        exit_r: Optional[float] = None
        exit_reason = "OPEN"
        res_ts: Optional[int] = None
        max_mfe = 0.0
        max_mae = 0.0
        k_end = min(len(bars_after_map) - 1, pos + max_hold)

        for k in range(pos, k_end + 1):
            tk, bk = bars_after_map[k]
            ok, hk, lk = float(bk["open"]), float(bk["high"]), float(bk["low"])
            adv = lk if d == 1 else hk
            max_mae = max(max_mae, max(0.0, (entry_px - adv) * d / risk))
            if (d == 1 and lk <= sl_cur) or (d == -1 and hk >= sl_cur):
                fill = (min(ok, sl_cur) if d == 1 else max(ok, sl_cur)) if k > pos else sl_cur
                exit_r = (fill - entry_px) * d / risk
                exit_reason = "TRAIL_LOCK_HIT" if part_done else "SL_HIT"
                res_ts = tk
                break
            fav = hk if d == 1 else lk
            mfe = max(0.0, (fav - entry_px) * d / risk)
            max_mfe = max(max_mfe, mfe)
            if mfe >= tp2_r:
                if not part_done:
                    banked = 0.64 * tp1_r
                    rem = 0.36
                    part_done = True
                exit_r = tp2_r
                exit_reason = "TP2_HIT"
                res_ts = tk
                break
            if not part_done and mfe >= tp1_r:
                part_done = True
                banked = 0.64 * tp1_r
                rem = 0.36
                lock_sl = entry_px + d * 0.18 * risk
                sl_cur = max(sl_cur, lock_sl) if d == 1 else min(sl_cur, lock_sl)

        if exit_r is None and (pos + max_hold) <= (len(bars_after_map) - 1):
            tk_e, bk_e = bars_after_map[k_end]
            exit_r = (float(bk_e["close"]) - entry_px) * d / risk
            exit_reason = "TIME_EXIT"
            res_ts = tk_e

        if exit_r is not None:
            net_r = round((banked + rem * exit_r) - cost_r, 4)
            outcome = "TP_HIT" if net_r > 0 else "SL_HIT"
            oc_tr = f"✅ Kazandı ({net_r:+.2f}R net)" if outcome == "TP_HIT" else f"❌ Stop ({net_r:+.2f}R net)"
            orphan_updates.append(
                (
                    1 if part_done else 0,
                    round(max_mfe, 3),
                    round(max_mae, 3),
                    outcome,
                    oc_tr,
                    net_r,
                    exit_reason,
                    res_ts,
                    str(r["id"]),
                )
            )

    if orphan_updates:
        conn.executemany(
            """
            UPDATE nova_signal_ledger
            SET tp1_hit=?, mfe_r=?, mae_r=?, outcome=?, outcome_label_tr=?, realized_r=?, exit_reason=?, resolved_ts=?
            WHERE id=? AND outcome='OPEN'
            """,
            orphan_updates,
        )


def forward_start_ts_sync(registered_forward_ts: int = 0, db_path: Optional[Path] = None) -> int:
    """First bar time that can count as live forward evidence for the running engine version."""
    key = str(db_path or nova_db_path())
    if key not in _VERSION_ACTIVATED_TS:
        _connect_ledger_sync(db_path).close()
    return max(int(registered_forward_ts or 0), int(_VERSION_ACTIVATED_TS.get(key, 0)))


def is_forward_record(
    signal: dict[str, Any], timeframe: str, forward_start_ts: int, now_ts: Optional[float] = None
) -> bool:
    """Recorded while still OPEN, within FORWARD_MAX_RECORD_LAG_SEC (or 2 bars) of its bar close, after the start."""
    from app.nova.engine import TF_SEC_MAP

    if forward_start_ts <= 0:
        return False
    bar_ts = int(signal["bar_ts"])
    if bar_ts < forward_start_ts or str(signal.get("outcome") or "OPEN") != "OPEN":
        return False
    tf_sec = int(TF_SEC_MAP.get(timeframe, 900))
    now = float(time.time() if now_ts is None else now_ts)
    lag = now - (bar_ts + tf_sec)
    return -5.0 <= lag <= max(FORWARD_MAX_RECORD_LAG_SEC, 2 * tf_sec)  # bar must have closed (small clock skew)


def sync_and_read_nova_ledger_sync(
    symbol: str,
    timeframe: str,
    computed_signals: Sequence[dict[str, Any]],
    *,
    registered_forward_ts: int = 0,
    window_start_ts: int = 0,
    aplus_only: bool = False,
    db_path: Optional[Path] = None,
    closed_bars: Optional[Sequence[dict[str, Any]]] = None,
    slot_fp: str = "",
) -> list[dict[str, Any]]:
    """
    Version-scoped append-only `INSERT OR IGNORE` persistence: once anchored at `(symbol, timeframe, bar_ts)`
    under `NOVA_CORTEX_V5`, entry/SL/TP/direction never mutate; only `OPEN -> TP_HIT | SL_HIT` outcomes resolve forward.
    """
    db_key = str(db_path or nova_db_path())
    last_bar_ts = int(computed_signals[-1]["bar_ts"]) if computed_signals else 0
    resolved_cnt = sum(1 for s in computed_signals if s.get("outcome") in ("TP_HIT", "SL_HIT"))
    last_closed_bar_ts = int(closed_bars[-1]["time"]) if closed_bars else 0
    cur_sig = (len(computed_signals), last_bar_ts, resolved_cnt, last_closed_bar_ts, str(slot_fp))
    sig_key = (db_key, symbol, timeframe)
    needs_write = _LAST_LEDGER_SYNC_SIG.get(sig_key) != cur_sig

    now_iso = datetime.now(timezone.utc).isoformat()
    conn = _connect_ledger_sync(db_path)
    fwd_start = forward_start_ts_sync(registered_forward_ts, db_path)
    now_rec = time.time()
    try:
        if needs_write and (computed_signals or closed_bars or slot_fp):
            if slot_fp:
                conn.execute(
                    "DELETE FROM nova_signal_ledger WHERE symbol=? AND timeframe=? AND is_live_forward=0 AND slot_fp<>?",
                    (symbol, timeframe, str(slot_fp)),
                )
            if (computed_signals or closed_bars) and slot_fp:
                # V12.3 + V12.5: replayed history is what the CURRENT evaluation of this slot computes.
                # Replay rows of this slot inside the evaluated span that the current chain does not contain
                # (including trailing ghost rows when computed_signals is empty or ends earlier) are removed.
                # Live-forward rows (is_live_forward = 1) are never touched.
                span_lo_candidates = [int(s["bar_ts"]) for s in computed_signals] + (
                    [int(closed_bars[0]["time"])] if closed_bars else []
                )
                span_hi_candidates = [int(s["bar_ts"]) for s in computed_signals] + (
                    [int(closed_bars[-1]["time"])] if closed_bars else []
                )
                lo_ts = min(span_lo_candidates)
                hi_ts = max(span_hi_candidates)
                cur = {int(s["bar_ts"]): (str(s["direction"]), round(float(s["entry_price"]), 6)) for s in computed_signals}
                stale = [
                    (row[0],)
                    for row in conn.execute(
                        "SELECT id, bar_ts, direction, entry_price FROM nova_signal_ledger WHERE symbol=? AND timeframe=? "
                        "AND slot_fp=? AND is_live_forward=0 AND bar_ts BETWEEN ? AND ?",
                        (symbol, timeframe, str(slot_fp), lo_ts, hi_ts),
                    ).fetchall()
                    if cur.get(int(row[1])) != (str(row[2]), round(float(row[3]), 6))
                ]
                if stale:
                    conn.executemany("DELETE FROM nova_signal_ledger WHERE id=? AND is_live_forward=0", stale)

            if computed_signals:
                conn.executemany(
                    """
                    INSERT OR IGNORE INTO nova_signal_ledger (
                        id, engine_version, symbol, timeframe, bar_ts, entry_ts, direction,
                        entry_price, sl_price, tp1_price, tp2_price, tp1_r, tp2_r,
                        score, quality_grade, exit_profile,
                        specialist, specialist_label_tr, is_consensus,
                        htf_aligned, flow_aligned, adaptive_weight, tp1_hit,
                        mfe_r, mae_r, pathology, pathology_tr,
                        outcome, outcome_label_tr, realized_r, exit_reason, resolved_ts,
                        reason_tr, is_live_forward, created_at,
                        cost_r, mfe_before_sl_r, bars_held, dna_cell, slot_fp
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            str(s["id"]),
                            NOVA_ENGINE_VERSION,
                            str(s["symbol"]),
                            str(s["timeframe"]),
                            int(s["bar_ts"]),
                            int(s["entry_ts"]),
                            str(s["direction"]),
                            float(s["entry_price"]),
                            float(s["sl_price"]),
                            float(s["tp1_price"]),
                            float(s["tp2_price"]),
                            float(s.get("tp1_r", 0.95)),
                            float(s.get("tp2_r", 2.45)),
                            float(s["score"]),
                            str(s.get("quality_grade") or "A"),
                            str(s.get("exit_profile") or "TREND"),
                            str(s["specialist"]),
                            str(s["specialist_label_tr"]),
                            1 if s.get("is_consensus") else 0,
                            1 if s.get("htf_aligned") else 0,
                            1 if s.get("flow_aligned") else 0,
                            float(s.get("adaptive_weight", 1.0)),
                            1 if s.get("tp1_hit") else 0,
                            float(s.get("mfe_r", 0.0)),
                            float(s.get("mae_r", 0.0)),
                            str(s.get("pathology") or ""),
                            str(s.get("pathology_tr") or ""),
                            str(s["outcome"]),
                            str(s["outcome_label_tr"]),
                            float(s["realized_r"]),
                            str(s.get("exit_reason") or "OPEN"),
                            int(s["resolved_ts"]) if s.get("resolved_ts") is not None else None,
                            str(s["reason_tr"])[:950],
                            1 if is_forward_record(s, timeframe, fwd_start, now_rec) else 0,
                            now_iso,
                            float(s.get("cost_r", 0.0) or 0.0),
                            float(s.get("mfe_before_sl_r", 0.0) or 0.0),
                            int(s.get("bars_held", 0) or 0),
                            str(s.get("dna_cell") or ""),
                            str(slot_fp or ""),
                        )
                        for s in computed_signals
                    ],
                )
                updates = [
                    (
                        1 if s.get("tp1_hit") else 0,
                        float(s.get("mfe_r", 0.0)),
                        float(s.get("mae_r", 0.0)),
                        str(s.get("pathology") or ""),
                        str(s.get("pathology_tr") or ""),
                        str(s["outcome"]),
                        str(s["outcome_label_tr"]),
                        float(s["realized_r"]),
                        str(s.get("exit_reason") or s["outcome"]),
                        int(s["resolved_ts"]) if s.get("resolved_ts") is not None else None,
                        float(s.get("mfe_before_sl_r", 0.0) or 0.0),
                        int(s.get("bars_held", 0) or 0),
                        str(s["symbol"]),
                        str(s["timeframe"]),
                        int(s["bar_ts"]),
                    )
                    for s in computed_signals
                    if s.get("outcome") in ("TP_HIT", "SL_HIT")
                ]
                if updates:
                    conn.executemany(
                        """
                        UPDATE nova_signal_ledger
                        SET tp1_hit=?, mfe_r=?, mae_r=?, pathology=?, pathology_tr=?,
                            outcome=?, outcome_label_tr=?, realized_r=?, exit_reason=?, resolved_ts=?,
                            mfe_before_sl_r=?, bars_held=?
                        WHERE symbol=? AND timeframe=? AND bar_ts=? AND outcome='OPEN'
                        """,
                        updates,
                    )

            if computed_signals and slot_fp:
                # V12.3: rows of the same slot config carry the real fill bar (a confirmation / limit entry fills
                # bars after the signal bar); only this display timestamp is corrected, never prices or outcomes
                conn.executemany(
                    "UPDATE nova_signal_ledger SET entry_ts=? WHERE symbol=? AND timeframe=? AND bar_ts=? AND slot_fp=? AND entry_ts<>?",
                    [
                        (int(s["entry_ts"]), str(s["symbol"]), str(s["timeframe"]), int(s["bar_ts"]), str(slot_fp), int(s["entry_ts"]))
                        for s in computed_signals
                        if s.get("outcome") in ("TP_HIT", "SL_HIT") and s.get("entry_ts") is not None
                    ],
                )

            if closed_bars:
                _resolve_orphaned_open_rows_against_bars(
                    conn,
                    symbol,
                    timeframe,
                    closed_bars,
                    {int(s["bar_ts"]) for s in computed_signals},
                )

            # V12.2: replay history is capped PER CELL (newest kept). The old global cap evicted the oldest replay
            # rows of every cell at once, so a sweep of dense 1m / 5m cells deleted the post-cutoff replay of
            # 1h / 4h winners (BTC 1h 42 -> 4 OOS results on the badge) although their cutoff never moved.
            cell_cnt_row = conn.execute(
                "SELECT COUNT(*) FROM nova_signal_ledger WHERE symbol=? AND timeframe=? AND is_live_forward=0",
                (symbol, timeframe),
            ).fetchone()
            if cell_cnt_row and int(cell_cnt_row[0]) > MAX_NOVA_REPLAY_ROWS_PER_CELL + 100:
                conn.execute(
                    """
                    DELETE FROM nova_signal_ledger
                    WHERE symbol = ? AND timeframe = ? AND is_live_forward = 0 AND id NOT IN (
                        SELECT id FROM nova_signal_ledger
                        WHERE symbol = ? AND timeframe = ? AND is_live_forward = 0
                        ORDER BY bar_ts DESC
                        LIMIT ?
                    )
                    """,
                    (symbol, timeframe, symbol, timeframe, int(MAX_NOVA_REPLAY_ROWS_PER_CELL)),
                )
            conn.commit()
            _LAST_LEDGER_SYNC_SIG[sig_key] = cur_sig

        rows = conn.execute(
            """
            SELECT * FROM nova_signal_ledger
            WHERE symbol=? AND timeframe=? AND bar_ts >= ?
            ORDER BY bar_ts ASC
            """,
            (symbol, timeframe, int(window_start_ts)),
        ).fetchall()
    finally:
        conn.close()

    out = [_row_to_signal_dict(r) for r in rows]
    if needs_write and out:
        try:
            from app.nova.reactive_brain import get_reactive_brain_trainer

            active_scoped = [
                s for s in out if (not slot_fp) or (not s.get("is_live_forward")) or (str(s.get("slot_fp") or "") in ("", str(slot_fp)))
            ]
            if active_scoped:
                get_reactive_brain_trainer().notify_signals_evaluated(symbol, timeframe, active_scoped)
        except Exception:
            pass
    if aplus_only:
        out = [s for s in out if s.get("quality_grade") == "A+"]
    return out


def forward_ledger_summary_sync(db_path: Optional[Path] = None, limit: int = 25) -> dict[str, Any]:
    from app.nova.simulator import summarize_nova_signals

    ro = _ro_conn(db_path)
    if ro is None:
        empty = summarize_nova_signals([])
        return {"forward_stats": empty, "all_recorded_stats": empty, "recent_signals": []}
    try:
        light = ro.execute(
            "SELECT outcome, realized_r, quality_grade, direction, tp1_hit, is_live_forward"
            " FROM nova_signal_ledger ORDER BY bar_ts ASC"
        ).fetchall()
        recent = [_row_to_signal_dict(r) for r in ro.execute(
            "SELECT * FROM nova_signal_ledger ORDER BY bar_ts DESC LIMIT ?", (int(limit),)
        ).fetchall()]
    except sqlite3.Error:
        empty = summarize_nova_signals([])
        return {"forward_stats": empty, "all_recorded_stats": empty, "recent_signals": []}
    finally:
        ro.close()

    rows = [
        {"outcome": r[0], "realized_r": float(r[1] or 0.0), "quality_grade": r[2], "direction": r[3],
         "tp1_hit": bool(r[4]), "is_live_forward": bool(r[5])}
        for r in light
    ]
    fwd_rows = [r for r in rows if r["is_live_forward"]]
    return {
        "forward_stats": summarize_nova_signals(fwd_rows),
        "all_recorded_stats": summarize_nova_signals(rows),
        "recent_signals": recent,
    }


def resolved_live_forward_rows_sync(since_ts: int, db_path: Optional[Path] = None, limit: int = 2000) -> list[dict[str, Any]]:
    """
    Resolved NOVA signals that were live-forward (first seen after registration, never replayed), from the current
    ledger and the archive of earlier engine versions, oldest first. Feeds the brain's 14-day forward scorecard.
    """
    ro = _ro_conn(db_path)
    if ro is None:
        return []
    out: list[dict[str, Any]] = []
    try:
        for table in ("nova_signal_ledger", "nova_signal_ledger_archive"):
            try:
                rows = ro.execute(
                    f"SELECT symbol, timeframe, bar_ts, direction, outcome, realized_r, resolved_ts, engine_version, cost_r "
                    f"FROM {table} WHERE is_live_forward = 1 AND outcome IN ('TP_HIT', 'SL_HIT') "
                    f"AND resolved_ts IS NOT NULL AND resolved_ts >= ? ORDER BY resolved_ts ASC LIMIT ?",
                    (int(since_ts), int(limit)),
                ).fetchall()
            except sqlite3.Error:
                continue
            out.extend(dict(r) for r in rows)
    finally:
        ro.close()
    seen: set[tuple[str, str, int]] = set()
    uniq = []
    for r in sorted(out, key=lambda z: int(z["resolved_ts"])):
        k = (str(r["symbol"]), str(r["timeframe"]), int(r["bar_ts"]))
        if k not in seen:
            seen.add(k)
            uniq.append(r)
    return uniq[-int(limit):]


def _row_to_signal_dict(r: sqlite3.Row) -> dict[str, Any]:
    from app.nova.engine import TF_LABELS_TR

    tf = str(r["timeframe"])
    keys = r.keys()
    grade = str(r["quality_grade"]) if "quality_grade" in keys and r["quality_grade"] else ("A+" if r["is_consensus"] else "A")
    return {
        "id": str(r["id"]),
        "symbol": str(r["symbol"]),
        "timeframe": tf,
        "timeframe_label_tr": TF_LABELS_TR.get(tf, tf),
        "bar_ts": int(r["bar_ts"]),
        "entry_ts": int(r["entry_ts"]),
        "direction": str(r["direction"]),
        "entry_price": float(r["entry_price"]),
        "sl_price": float(r["sl_price"]),
        "tp1_price": float(r["tp1_price"]),
        "tp2_price": float(r["tp2_price"]),
        "tp1_r": float(r["tp1_r"]) if "tp1_r" in keys and r["tp1_r"] is not None else 0.95,
        "tp2_r": float(r["tp2_r"]) if "tp2_r" in keys and r["tp2_r"] is not None else 2.45,
        "score": float(r["score"]),
        "quality_grade": grade,
        "exit_profile": str(r["exit_profile"]) if "exit_profile" in keys and r["exit_profile"] else "TREND",
        "specialist": str(r["specialist"]),
        "specialist_label_tr": str(r["specialist_label_tr"]),
        "confirmed_specialists": [str(r["specialist_label_tr"])],
        "is_consensus": bool(r["is_consensus"]),
        "htf_aligned": bool(r["htf_aligned"]) if "htf_aligned" in keys else False,
        "flow_aligned": bool(r["flow_aligned"]) if "flow_aligned" in keys else False,
        "adaptive_weight": float(r["adaptive_weight"]) if "adaptive_weight" in keys and r["adaptive_weight"] is not None else 1.0,
        "tp1_hit": bool(r["tp1_hit"]),
        "mfe_r": float(r["mfe_r"]) if "mfe_r" in keys and r["mfe_r"] is not None else 0.0,
        "mae_r": float(r["mae_r"]) if "mae_r" in keys and r["mae_r"] is not None else 0.0,
        "pathology": str(r["pathology"]) if "pathology" in keys and r["pathology"] else "",
        "pathology_tr": str(r["pathology_tr"]) if "pathology_tr" in keys and r["pathology_tr"] else "",
        "outcome": str(r["outcome"]),
        "outcome_label_tr": str(r["outcome_label_tr"]),
        "realized_r": float(r["realized_r"]),
        "exit_reason": str(r["exit_reason"]),
        "resolved_ts": int(r["resolved_ts"]) if r["resolved_ts"] is not None else None,
        "reason_tr": str(r["reason_tr"]),
        "is_live_forward": bool(r["is_live_forward"]),
        "cost_r": float(r["cost_r"]) if "cost_r" in keys and r["cost_r"] is not None else 0.0,
        "mfe_before_sl_r": float(r["mfe_before_sl_r"]) if "mfe_before_sl_r" in keys and r["mfe_before_sl_r"] is not None else 0.0,
        "bars_held": int(r["bars_held"]) if "bars_held" in keys and r["bars_held"] is not None else 0,
        "dna_cell": str(r["dna_cell"]) if "dna_cell" in keys and r["dna_cell"] else "",
        "slot_fp": str(r["slot_fp"]) if "slot_fp" in keys and r["slot_fp"] else "",
    }


async def sync_and_read_nova_ledger(
    symbol: str,
    timeframe: str,
    computed_signals: Sequence[dict[str, Any]],
    *,
    registered_forward_ts: int = 0,
    window_start_ts: int = 0,
    aplus_only: bool = False,
    db_path: Optional[Path] = None,
    closed_bars: Optional[Sequence[dict[str, Any]]] = None,
    slot_fp: str = "",
) -> list[dict[str, Any]]:
    return await asyncio.to_thread(
        sync_and_read_nova_ledger_sync,
        symbol,
        timeframe,
        computed_signals,
        registered_forward_ts=registered_forward_ts,
        window_start_ts=window_start_ts,
        aplus_only=aplus_only,
        db_path=db_path,
        closed_bars=closed_bars,
        slot_fp=slot_fp,
    )
