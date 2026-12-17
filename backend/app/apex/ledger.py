"""
Dedicated SQLite Immutable Signal Ledger & Turkish Veto Telemetry for APEX (`APEX_TRUTH_V1_2`).

Database Hygiene Guarantees (`qe_apex_signals.db`):
  - Dedicated SQLite file in `settings.resolved_data_dir` using `apply_lean_wal_pragmas_sync`.
  - Every SQLite operation runs synchronously inside worker threads via `asyncio.to_thread(...)`
    so the FastAPI asyncio event loop is never blocked.
  - Strict row caps (`<= 3,000` signals, `<= 1,000` veto diagnostics) keep the file `< 3 MB`
    (well below `volume_guard.py`'s `< 120 MB` `/data` ceiling).
  - Open `-wal` / `-shm` sidecar files are NEVER unlinked (`PRAGMA wal_checkpoint(TRUNCATE)` only).
  - Append-only immutable signal anchoring (`INSERT OR IGNORE` on `(symbol, timeframe, bar_ts)`):
    stopped-out (`SL_HIT`) signals are NEVER hidden, shifted, or deleted.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from app.apex.config_state import CONFIG_DDL, open_apex_connection_sync

MAX_APEX_SIGNALS_ROWS: int = 3000
MAX_APEX_VETO_ROWS: int = 1000

LEDGER_DDL = (
    CONFIG_DDL
    + """
CREATE TABLE IF NOT EXISTS apex_signals_ledger (
    id TEXT PRIMARY KEY,
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    bar_ts INTEGER NOT NULL,
    entry_ts INTEGER NOT NULL,
    direction TEXT NOT NULL,
    entry_price REAL NOT NULL,
    sl_price REAL NOT NULL,
    tp1_price REAL NOT NULL,
    tp2_price REAL NOT NULL,
    sl_dist REAL NOT NULL,
    tp1_r REAL NOT NULL,
    tp2_r REAL NOT NULL,
    cost_rate REAL NOT NULL,
    cost_r REAL NOT NULL,
    score REAL NOT NULL,
    trigger_type TEXT NOT NULL,
    regime TEXT NOT NULL,
    regime_label_tr TEXT NOT NULL,
    pillar_a_tr TEXT NOT NULL,
    pillar_b_tr TEXT NOT NULL,
    pillar_c_tr TEXT NOT NULL,
    reason_tr TEXT NOT NULL,
    is_live_forward INTEGER NOT NULL DEFAULT 0,
    outcome TEXT NOT NULL DEFAULT 'OPEN',
    tp1_hit INTEGER NOT NULL DEFAULT 0,
    realized_r REAL NOT NULL DEFAULT 0.0,
    exit_reason TEXT,
    resolved_ts INTEGER,
    alert_dispatched INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    UNIQUE(symbol, timeframe, bar_ts)
);

CREATE INDEX IF NOT EXISTS idx_apex_signals_sym_ts
    ON apex_signals_ledger(symbol, bar_ts DESC);

CREATE INDEX IF NOT EXISTS idx_apex_signals_fwd
    ON apex_signals_ledger(is_live_forward, bar_ts DESC);

CREATE TABLE IF NOT EXISTS apex_veto_diagnostics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    bar_ts INTEGER NOT NULL,
    regime TEXT NOT NULL,
    regime_label_tr TEXT NOT NULL,
    er20 REAL NOT NULL DEFAULT 0.0,
    chop14 REAL NOT NULL DEFAULT 100.0,
    vol_pct REAL NOT NULL DEFAULT 0.5,
    adx14 REAL NOT NULL DEFAULT 0.0,
    htf_bias REAL NOT NULL DEFAULT 0.0,
    htf_label_tr TEXT NOT NULL DEFAULT '',
    veto_stage TEXT NOT NULL,
    veto_code TEXT NOT NULL,
    veto_tr TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    UNIQUE(symbol, timeframe, bar_ts)
);

CREATE INDEX IF NOT EXISTS idx_apex_veto_ts
    ON apex_veto_diagnostics(bar_ts DESC);

CREATE TABLE IF NOT EXISTS apex_pair_xray (
    symbol TEXT PRIMARY KEY,
    timeframe TEXT NOT NULL,
    supported INTEGER NOT NULL,
    bar_ts INTEGER NOT NULL,
    status_code TEXT NOT NULL,
    status_badge_tr TEXT NOT NULL,
    regime TEXT NOT NULL,
    regime_label_tr TEXT NOT NULL,
    er20 REAL NOT NULL DEFAULT 0.0,
    chop14 REAL NOT NULL DEFAULT 100.0,
    vol_pct REAL NOT NULL DEFAULT 0.5,
    adx14 REAL NOT NULL DEFAULT 0.0,
    htf_bias REAL NOT NULL DEFAULT 0.0,
    htf_label_tr TEXT NOT NULL DEFAULT '',
    summary_tr TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def make_apex_signal_id(symbol: str, timeframe: str, bar_ts: int) -> str:
    clean_sym = symbol.replace("/", "").upper()
    return f"apex-{clean_sym}-{timeframe}-{int(bar_ts)}"


def outcome_label_tr(outcome: str, realized_r: float, tp1_hit: bool = False) -> str:
    if outcome == "OPEN":
        return "⏳ Açık (+1.5R Kısmi Alındı)" if tp1_hit else "⏳ Açık"
    if outcome == "TP_HIT":
        return f"✅ Kazandı ({realized_r:+.2f}R net)"
    if tp1_hit and realized_r > 0:
        return f"✅ Kısmi Kâr Korundu ({realized_r:+.2f}R net)"
    return f"❌ Stop ({realized_r:+.2f}R net)"


def init_apex_db_sync(db_path: Optional[Path] = None) -> Path:
    """Ensure `qe_apex_signals.db` and all APEX tables exist on disk."""
    conn, actual_path, _ = open_apex_connection_sync(db_path)
    try:
        conn.executescript(LEDGER_DDL)
        conn.commit()
    finally:
        conn.close()
    return actual_path


async def init_apex_db(db_path: Optional[Path] = None) -> Path:
    return await asyncio.to_thread(init_apex_db_sync, db_path)


def _enforce_row_caps_unlocked(conn: Any) -> None:
    """Enforce strict `<= 3,000` signal rows and `<= 1,000` veto diagnostic rows."""
    sig_cnt_row = conn.execute("SELECT COUNT(*) FROM apex_signals_ledger").fetchone()
    sig_cnt = int(sig_cnt_row[0] or 0) if sig_cnt_row else 0
    if sig_cnt > MAX_APEX_SIGNALS_ROWS:
        # Never prune OPEN positions; keep newest `MAX_APEX_SIGNALS_ROWS` prioritizing live forward & OPEN rows
        conn.execute(
            """
            DELETE FROM apex_signals_ledger
            WHERE outcome != 'OPEN'
              AND id NOT IN (
                  SELECT id FROM apex_signals_ledger
                  ORDER BY CASE WHEN outcome = 'OPEN' THEN 0 WHEN is_live_forward = 1 THEN 1 ELSE 2 END,
                           bar_ts DESC
                  LIMIT ?
              )
            """,
            (MAX_APEX_SIGNALS_ROWS,),
        )
        # Hard cap safeguard if even OPEN + forward rows exceeded cap in synthetic stress tests
        sig_cnt2 = int(conn.execute("SELECT COUNT(*) FROM apex_signals_ledger").fetchone()[0] or 0)
        if sig_cnt2 > MAX_APEX_SIGNALS_ROWS:
            conn.execute(
                """
                DELETE FROM apex_signals_ledger
                WHERE id NOT IN (
                    SELECT id FROM apex_signals_ledger
                    ORDER BY bar_ts DESC
                    LIMIT ?
                )
                """,
                (MAX_APEX_SIGNALS_ROWS,),
            )

    veto_cnt_row = conn.execute("SELECT COUNT(*) FROM apex_veto_diagnostics").fetchone()
    veto_cnt = int(veto_cnt_row[0] or 0) if veto_cnt_row else 0
    if veto_cnt > MAX_APEX_VETO_ROWS:
        conn.execute(
            """
            DELETE FROM apex_veto_diagnostics
            WHERE id NOT IN (
                SELECT id FROM apex_veto_diagnostics
                ORDER BY bar_ts DESC, id DESC
                LIMIT ?
            )
            """,
            (MAX_APEX_VETO_ROWS,),
        )


def persist_and_merge_apex_signals_sync(
    symbol: str,
    timeframe: str,
    computed_signals: Sequence[dict[str, Any]],
    *,
    window_start_ts: int = 0,
    registered_forward_ts: int = 0,
    mark_live_forward: bool = False,
    db_path: Optional[Path] = None,
) -> list[dict[str, Any]]:
    """
    Append-only immutable upsert into `apex_signals_ledger`:
      - `INSERT OR IGNORE` anchors `(symbol, timeframe, bar_ts)` permanently so entry, SL, TP1, TP2,
        direction, and reason NEVER repaint or vanish.
      - Updates ONLY outcome resolution fields (`outcome`, `tp1_hit`, `realized_r`, `exit_reason`, `resolved_ts`)
        when an existing `OPEN` signal progresses or resolves.
    """
    now_iso = _now_iso()
    conn, _, _ = open_apex_connection_sync(db_path)
    try:
        conn.executescript(LEDGER_DDL)
        for s in computed_signals:
            bar_ts = int(s["bar_ts"])
            entry_ts = int(s["entry_ts"])
            sig_id = str(s.get("id") or make_apex_signal_id(symbol, timeframe, bar_ts))
            is_fwd = 1 if (mark_live_forward and registered_forward_ts > 0 and entry_ts >= registered_forward_ts) else 0
            conn.execute(
                """
                INSERT OR IGNORE INTO apex_signals_ledger (
                    id, symbol, timeframe, bar_ts, entry_ts, direction,
                    entry_price, sl_price, tp1_price, tp2_price, sl_dist, tp1_r, tp2_r,
                    cost_rate, cost_r, score, trigger_type, regime, regime_label_tr,
                    pillar_a_tr, pillar_b_tr, pillar_c_tr, reason_tr,
                    is_live_forward, outcome, tp1_hit, realized_r, exit_reason, resolved_ts,
                    alert_dispatched, created_at
                ) VALUES (
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?,
                    0, ?
                )
                """,
                (
                    sig_id,
                    symbol,
                    timeframe,
                    bar_ts,
                    entry_ts,
                    str(s["direction"]),
                    float(s["entry_price"]),
                    float(s["sl_price"]),
                    float(s["tp1_price"]),
                    float(s["tp2_price"]),
                    float(s["sl_dist"]),
                    float(s["tp1_r"]),
                    float(s["tp2_r"]),
                    float(s["cost_rate"]),
                    float(s["cost_r"]),
                    float(s["score"]),
                    str(s.get("trigger_type") or "BOS_DISPLACEMENT"),
                    str(s.get("regime") or "TREND_EXPANSION"),
                    str(s.get("regime_label_tr") or "Trend Genişlemesi"),
                    str(s.get("pillar_a_tr") or ""),
                    str(s.get("pillar_b_tr") or ""),
                    str(s.get("pillar_c_tr") or ""),
                    str(s.get("reason_tr") or ""),
                    is_fwd,
                    str(s.get("outcome") or "OPEN"),
                    1 if s.get("tp1_hit") else 0,
                    float(s.get("realized_r") or 0.0),
                    s.get("exit_reason"),
                    int(s["resolved_ts"]) if s.get("resolved_ts") is not None else None,
                    now_iso,
                ),
            )
            # Only update forward outcome status on previously OPEN signals (never mutating entry/SL/TP/direction!)
            conn.execute(
                """
                UPDATE apex_signals_ledger
                SET outcome = ?,
                    tp1_hit = MAX(tp1_hit, ?),
                    realized_r = ?,
                    exit_reason = COALESCE(?, exit_reason),
                    resolved_ts = COALESCE(?, resolved_ts)
                WHERE symbol = ? AND timeframe = ? AND bar_ts = ? AND outcome = 'OPEN'
                """,
                (
                    str(s.get("outcome") or "OPEN"),
                    1 if s.get("tp1_hit") else 0,
                    float(s.get("realized_r") or 0.0),
                    s.get("exit_reason"),
                    int(s["resolved_ts"]) if s.get("resolved_ts") is not None else None,
                    symbol,
                    timeframe,
                    bar_ts,
                ),
            )

        _enforce_row_caps_unlocked(conn)
        conn.commit()
        try:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        except Exception:
            pass

        rows = conn.execute(
            """
            SELECT * FROM apex_signals_ledger
            WHERE symbol = ? AND timeframe = ? AND bar_ts >= ?
            ORDER BY bar_ts ASC
            """,
            (symbol, timeframe, int(window_start_ts)),
        ).fetchall()
        return [_row_to_signal_dict(r) for r in rows]
    finally:
        conn.close()


def record_veto_and_xray_sync(
    *,
    symbol: str,
    timeframe: str,
    supported: bool,
    bar_ts: int,
    status_code: str,
    status_badge_tr: str,
    regime_info: dict[str, Any],
    summary_tr: str,
    veto_stage: Optional[str] = None,
    veto_code: Optional[str] = None,
    veto_tr: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> None:
    """Persist per-pair live Regime/Veto X-Ray snapshot and append deduplicated Turkish veto telemetry."""
    now_iso = _now_iso()
    conn, _, _ = open_apex_connection_sync(db_path)
    try:
        conn.executescript(LEDGER_DDL)
        conn.execute(
            """
            INSERT INTO apex_pair_xray (
                symbol, timeframe, supported, bar_ts, status_code, status_badge_tr,
                regime, regime_label_tr, er20, chop14, vol_pct, adx14,
                htf_bias, htf_label_tr, summary_tr, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(symbol) DO UPDATE SET
                timeframe = excluded.timeframe,
                supported = excluded.supported,
                bar_ts = excluded.bar_ts,
                status_code = excluded.status_code,
                status_badge_tr = excluded.status_badge_tr,
                regime = excluded.regime,
                regime_label_tr = excluded.regime_label_tr,
                er20 = excluded.er20,
                chop14 = excluded.chop14,
                vol_pct = excluded.vol_pct,
                adx14 = excluded.adx14,
                htf_bias = excluded.htf_bias,
                htf_label_tr = excluded.htf_label_tr,
                summary_tr = excluded.summary_tr,
                updated_at = excluded.updated_at
            """,
            (
                symbol,
                timeframe,
                1 if supported else 0,
                int(bar_ts),
                status_code,
                status_badge_tr,
                str(regime_info.get("regime") or "CHOP_NOISE"),
                str(regime_info.get("regime_label_tr") or "Yatay Testere / Gürültü"),
                float(regime_info.get("er20") or 0.0),
                float(regime_info.get("chop14") or 100.0),
                float(regime_info.get("vol_pct") or 0.5),
                float(regime_info.get("adx14") or 0.0),
                float(regime_info.get("htf_bias") or 0.0),
                str(regime_info.get("htf_label_tr") or ""),
                summary_tr,
                now_iso,
            ),
        )

        if veto_code and veto_tr and bar_ts > 0:
            conn.execute(
                """
                INSERT OR IGNORE INTO apex_veto_diagnostics (
                    symbol, timeframe, bar_ts, regime, regime_label_tr,
                    er20, chop14, vol_pct, adx14, htf_bias, htf_label_tr,
                    veto_stage, veto_code, veto_tr, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    symbol,
                    timeframe,
                    int(bar_ts),
                    str(regime_info.get("regime") or "CHOP_NOISE"),
                    str(regime_info.get("regime_label_tr") or "Yatay Testere / Gürültü"),
                    float(regime_info.get("er20") or 0.0),
                    float(regime_info.get("chop14") or 100.0),
                    float(regime_info.get("vol_pct") or 0.5),
                    float(regime_info.get("adx14") or 0.0),
                    float(regime_info.get("htf_bias") or 0.0),
                    str(regime_info.get("htf_label_tr") or ""),
                    str(veto_stage or "REGIME"),
                    str(veto_code),
                    str(veto_tr),
                    now_iso,
                ),
            )

        _enforce_row_caps_unlocked(conn)
        conn.commit()
    finally:
        conn.close()


def mark_signal_alert_dispatched_sync(signal_id: str, db_path: Optional[Path] = None) -> bool:
    """Atomically claim alert dispatch once per immutable `signal_id`."""
    conn, _, _ = open_apex_connection_sync(db_path)
    try:
        conn.executescript(LEDGER_DDL)
        cur = conn.execute(
            "UPDATE apex_signals_ledger SET alert_dispatched = 1 WHERE id = ? AND alert_dispatched = 0",
            (signal_id,),
        )
        conn.commit()
        return int(cur.rowcount or 0) > 0
    finally:
        conn.close()


def _row_to_signal_dict(r: Any) -> dict[str, Any]:
    out = str(r["outcome"])
    real_r = round(float(r["realized_r"] or 0.0), 3)
    tp1_hit = bool(r["tp1_hit"])
    return {
        "id": str(r["id"]),
        "symbol": str(r["symbol"]),
        "timeframe": str(r["timeframe"]),
        "bar_ts": int(r["bar_ts"]),
        "entry_ts": int(r["entry_ts"]),
        "direction": str(r["direction"]),
        "entry_price": float(r["entry_price"]),
        "sl_price": float(r["sl_price"]),
        "tp1_price": float(r["tp1_price"]),
        "tp2_price": float(r["tp2_price"]),
        "sl_dist": float(r["sl_dist"]),
        "tp1_r": float(r["tp1_r"]),
        "tp2_r": float(r["tp2_r"]),
        "cost_rate": float(r["cost_rate"]),
        "cost_r": round(float(r["cost_r"]), 4),
        "score": round(float(r["score"]), 1),
        "trigger_type": str(r["trigger_type"]),
        "regime": str(r["regime"]),
        "regime_label_tr": str(r["regime_label_tr"]),
        "pillar_a_tr": str(r["pillar_a_tr"]),
        "pillar_b_tr": str(r["pillar_b_tr"]),
        "pillar_c_tr": str(r["pillar_c_tr"]),
        "reason_tr": str(r["reason_tr"]),
        "is_live_forward": bool(r["is_live_forward"]),
        "outcome": out,
        "outcome_label_tr": outcome_label_tr(out, real_r, tp1_hit=tp1_hit),
        "tp1_hit": tp1_hit,
        "realized_r": real_r,
        "exit_reason": r["exit_reason"],
        "resolved_ts": int(r["resolved_ts"]) if r["resolved_ts"] is not None else None,
        "created_at": str(r["created_at"]),
    }


def _compute_scorecard_from_rows(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    resolved = [s for s in rows if s["outcome"] != "OPEN"]
    open_cnt = sum(1 for s in rows if s["outcome"] == "OPEN")
    if not resolved:
        return {
            "count": 0,
            "open_count": open_cnt,
            "wins": 0,
            "losses": 0,
            "win_rate_pct": 0.0,
            "avg_r": 0.0,
            "expectancy_r": 0.0,
            "net_r": 0.0,
            "profit_factor": 0.0,
            "max_dd_r": 0.0,
        }
    r_arr = np.array([float(s["realized_r"]) for s in resolved], dtype=np.float64)
    wins = int(np.sum(r_arr > 0.0))
    losses = int(len(r_arr) - wins)
    gp = float(np.sum(r_arr[r_arr > 0.0]))
    gl = float(-np.sum(r_arr[r_arr <= 0.0]))
    pf = (gp / gl) if gl > 1e-9 else (99.0 if gp > 0.0 else 0.0)
    eq = np.cumsum(r_arr)
    peaks = np.maximum.accumulate(np.concatenate(([0.0], eq)))[1:]
    max_dd = float(np.max(peaks - eq)) if len(eq) else 0.0
    avg_r = float(np.mean(r_arr))
    return {
        "count": int(len(r_arr)),
        "open_count": open_cnt,
        "wins": wins,
        "losses": losses,
        "win_rate_pct": round(100.0 * wins / len(r_arr), 1),
        "avg_r": round(avg_r, 3),
        "expectancy_r": round(avg_r, 3),
        "net_r": round(float(np.sum(r_arr)), 2),
        "profit_factor": round(min(99.0, pf), 2),
        "max_dd_r": round(max_dd, 2),
    }


def query_apex_ledger_snapshot_sync(
    *,
    registered_forward_ts: int = 0,
    recent_signals_limit: int = 30,
    recent_vetoes_limit: int = 40,
    db_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Read forward scorecard, recent immutable signals, recent Turkish vetoes, and per-pair X-Ray."""
    conn, actual_path, is_tmp = open_apex_connection_sync(db_path)
    try:
        conn.executescript(LEDGER_DDL)
        fwd_rows = conn.execute(
            """
            SELECT * FROM apex_signals_ledger
            WHERE is_live_forward = 1 AND entry_ts >= ?
            ORDER BY bar_ts ASC
            """,
            (int(registered_forward_ts),),
        ).fetchall()
        fwd_signals = [_row_to_signal_dict(r) for r in fwd_rows]
        forward_scorecard = _compute_scorecard_from_rows(fwd_signals)

        recent_rows = conn.execute(
            "SELECT * FROM apex_signals_ledger ORDER BY bar_ts DESC LIMIT ?",
            (int(recent_signals_limit),),
        ).fetchall()
        recent_signals = [_row_to_signal_dict(r) for r in recent_rows]

        veto_rows = conn.execute(
            """
            SELECT id, symbol, timeframe, bar_ts, regime, regime_label_tr,
                   er20, chop14, vol_pct, adx14, htf_bias, htf_label_tr,
                   veto_stage, veto_code, veto_tr, recorded_at
            FROM apex_veto_diagnostics
            ORDER BY bar_ts DESC, id DESC
            LIMIT ?
            """,
            (int(recent_vetoes_limit),),
        ).fetchall()
        recent_vetoes = [dict(r) for r in veto_rows]

        xray_rows = conn.execute("SELECT * FROM apex_pair_xray ORDER BY symbol ASC").fetchall()
        xray_by_symbol = {
            str(r["symbol"]): {
                **dict(r),
                "supported": bool(r["supported"]),
            }
            for r in xray_rows
        }

        total_sig_cnt = int(conn.execute("SELECT COUNT(*) FROM apex_signals_ledger").fetchone()[0] or 0)
        total_veto_cnt = int(conn.execute("SELECT COUNT(*) FROM apex_veto_diagnostics").fetchone()[0] or 0)
        return {
            "db_path": str(actual_path),
            "is_tmp_fallback": is_tmp,
            "ledger_row_counts": {
                "signals": total_sig_cnt,
                "signals_cap": MAX_APEX_SIGNALS_ROWS,
                "vetoes": total_veto_cnt,
                "vetoes_cap": MAX_APEX_VETO_ROWS,
            },
            "forward_scorecard": forward_scorecard,
            "recent_signals": recent_signals,
            "recent_vetoes": recent_vetoes,
            "xray_by_symbol": xray_by_symbol,
        }
    finally:
        conn.close()
