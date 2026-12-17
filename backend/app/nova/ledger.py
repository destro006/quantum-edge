"""Append-only version-scoped immutable SQLite signal ledger for NOVA (`qe_nova_signals.db`)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Any, Optional, Sequence

from app.nova import NOVA_ENGINE_VERSION
from app.nova.config_state import nova_db_path

MAX_NOVA_LEDGER_ROWS = 5000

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
)


def _ensure_schema_and_version_isolation(conn: sqlite3.Connection) -> None:
    existing = {str(r[1]) for r in conn.execute("PRAGMA table_info(nova_signal_ledger)").fetchall()}
    for col_name, col_def in _MIGRATION_COLUMNS:
        if col_name not in existing:
            conn.execute(f"ALTER TABLE nova_signal_ledger ADD COLUMN {col_name} {col_def}")
    # Purge stale rows from older engine versions so V1/V2/V3 rows never mix on the chart
    conn.execute("DELETE FROM nova_signal_ledger WHERE engine_version != ?", (NOVA_ENGINE_VERSION,))
    conn.commit()


def _connect_ledger_sync(db_path: Optional[Path] = None) -> sqlite3.Connection:
    from app.core.volume_guard import is_sqlite_disk_full_error, resolve_tmp_fallback_db_path

    target = db_path or nova_db_path()
    try:
        conn = sqlite3.connect(str(target), timeout=12.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA temp_store=MEMORY")
        conn.executescript(DDL_LEDGER)
        _ensure_schema_and_version_isolation(conn)
        return conn
    except Exception as exc:
        if is_sqlite_disk_full_error(exc):
            tmp_p = resolve_tmp_fallback_db_path("qe_nova_signals_fallback.db")
            conn = sqlite3.connect(str(tmp_p), timeout=12.0)
            conn.row_factory = sqlite3.Row
            conn.executescript(DDL_LEDGER)
            _ensure_schema_and_version_isolation(conn)
            return conn
        raise


def sync_and_read_nova_ledger_sync(
    symbol: str,
    timeframe: str,
    computed_signals: Sequence[dict[str, Any]],
    *,
    registered_forward_ts: int = 0,
    window_start_ts: int = 0,
    aplus_only: bool = False,
    db_path: Optional[Path] = None,
) -> list[dict[str, Any]]:
    """
    Version-scoped append-only `INSERT OR IGNORE` persistence: once anchored at `(symbol, timeframe, bar_ts)`
    under `NOVA_CORTEX_V4`, entry/SL/TP/direction never mutate; only `OPEN -> TP_HIT | SL_HIT` outcomes resolve forward.
    """
    now_iso = datetime.now(timezone.utc).isoformat()
    conn = _connect_ledger_sync(db_path)
    try:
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
                    reason_tr, is_live_forward, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                        1 if (registered_forward_ts > 0 and int(s["bar_ts"]) >= registered_forward_ts) else 0,
                        now_iso,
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
                        outcome=?, outcome_label_tr=?, realized_r=?, exit_reason=?, resolved_ts=?
                    WHERE symbol=? AND timeframe=? AND bar_ts=? AND outcome='OPEN'
                    """,
                    updates,
                )
            conn.execute(
                """
                DELETE FROM nova_signal_ledger
                WHERE id NOT IN (
                    SELECT id FROM nova_signal_ledger
                    ORDER BY bar_ts DESC
                    LIMIT ?
                )
                """,
                (int(MAX_NOVA_LEDGER_ROWS),),
            )
            conn.commit()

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
    if aplus_only:
        out = [s for s in out if s.get("quality_grade") == "A+"]
    return out


def forward_ledger_summary_sync(db_path: Optional[Path] = None, limit: int = 25) -> dict[str, Any]:
    from app.nova.simulator import summarize_nova_signals

    conn = _connect_ledger_sync(db_path)
    try:
        rows = [_row_to_signal_dict(r) for r in conn.execute("SELECT * FROM nova_signal_ledger ORDER BY bar_ts DESC").fetchall()]
    finally:
        conn.close()

    fwd_rows = [r for r in rows if r.get("is_live_forward")]
    return {
        "forward_stats": summarize_nova_signals(fwd_rows),
        "all_recorded_stats": summarize_nova_signals(rows),
        "recent_signals": rows[:limit],
    }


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
    )
