"""
Version-Scoped, Idempotent, Causal Paper-to-NOVA Learning Bridge (`backend/app/nova/paper_learning.py`).

Closes the missing `/test` paper-trade -> NOVA learning loop WITHOUT conflating:
  1. General Brain (`quantum_brain.db`: `QuantumMetaLearner` / `signal_learner` for Quant v9 / `NFI_V12`),
  2. NOVA Signal & Paper-Outcome Ledger (`qe_nova_signals.db`: `nova_signal_ledger` + `nova_paper_trade_outcomes`), and
  3. Per-Series Causal Dynamic Brain (`CausalDynamicBrain` in `dynamic_brain.py`).

Guarantees:
  * Stable ID & Idempotency: keyed by `trade_id` (`PRIMARY KEY`); reprocessing an already-recorded trade returns
    `status = "duplicate_noop"` with zero duplicate weight or SGD updates, while conflicting mutations are rejected.
  * Strict Causal Availability (`closed_ts`): every recorded outcome carries its verified completion timestamp
    `closed_ts` (`>= entry_ts >= signal_bar_ts`). Decisions evaluated at `ref_ts < closed_ts` NEVER see the outcome.
  * Version Scoping & Restart Durability: persisted in `qe_nova_signals.db -> nova_paper_trade_outcomes` tagged with
    `engine_version` so weights and brain priors survive restarts AND engine upgrades: outcomes of every version in the
    compatible lineage (`app.nova.compatible_versions`) stay learning evidence; incompatible pre-V5 schemas never mix in.
  * Sound Backfill Rules: `backfill_verified_nova_paper_trades_sync` imports historical closed `/test` trades ONLY when
    `engine == "NOVA"`, `engine_version` in the compatible lineage of `expected_version`, `synthetic` is false, specialist & timestamps are valid,
    and fills/risk are complete.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sqlite3
from typing import Any, Optional, Sequence

from app.nova import NOVA_ENGINE_VERSION, compatible_versions
from app.nova import config_state as _nova_cfg_state

DDL_PAPER_OUTCOMES = """
CREATE TABLE IF NOT EXISTS nova_paper_trade_outcomes (
    trade_id TEXT PRIMARY KEY,
    nova_signal_id TEXT NOT NULL DEFAULT '',
    engine_version TEXT NOT NULL,
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    direction TEXT NOT NULL,
    signal_bar_ts INTEGER NOT NULL,
    entry_ts INTEGER NOT NULL,
    closed_ts INTEGER NOT NULL,
    specialist TEXT NOT NULL,
    confirmed_specialists_json TEXT NOT NULL DEFAULT '[]',
    decision_features_json TEXT NOT NULL DEFAULT '[]',
    context_id INTEGER NOT NULL DEFAULT 0,
    recorded_profile_json TEXT NOT NULL DEFAULT '{}',
    signal_entry_price REAL NOT NULL,
    fill_entry_price REAL NOT NULL,
    fill_exit_price REAL NOT NULL,
    sl_price REAL NOT NULL,
    tp1_price REAL NOT NULL,
    tp2_price REAL NOT NULL,
    tp1_hit INTEGER NOT NULL DEFAULT 0,
    initial_risk_usd REAL NOT NULL,
    realized_pnl_usd REAL NOT NULL,
    fee_usd REAL NOT NULL DEFAULT 0.0,
    realized_r REAL NOT NULL,
    mfe_r REAL NOT NULL DEFAULT 0.0,
    mae_r REAL NOT NULL DEFAULT 0.0,
    close_reason TEXT NOT NULL,
    pathology TEXT NOT NULL DEFAULT '',
    provenance TEXT NOT NULL DEFAULT 'LIVE_PAPER_CLOSE',
    ingested_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_nova_paper_ver_sym_tf_closed
    ON nova_paper_trade_outcomes(engine_version, symbol, timeframe, closed_ts);
"""


from app.nova.config_state import ensure_wal_once_sync, open_ro_conn_sync

_PAPER_SCHEMA_READY_PATHS: set[str] = set()


def _connect_paper_outcomes_sync(db_path: Optional[Path] = None) -> sqlite3.Connection:
    from app.core.volume_guard import is_sqlite_disk_full_error, resolve_tmp_fallback_db_path

    target = Path(db_path or _nova_cfg_state.nova_db_path())
    target_key = str(target.resolve())
    try:
        conn = sqlite3.connect(str(target), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=15000;")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA temp_store=MEMORY")
        ensure_wal_once_sync(conn, target)
        if target_key not in _PAPER_SCHEMA_READY_PATHS:
            conn.executescript(DDL_PAPER_OUTCOMES)
            _PAPER_SCHEMA_READY_PATHS.add(target_key)
        else:
            has_tbl = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='nova_paper_trade_outcomes'"
            ).fetchone()
            if not has_tbl:
                conn.executescript(DDL_PAPER_OUTCOMES)
        return conn
    except Exception as exc:
        if is_sqlite_disk_full_error(exc):
            tmp_p = resolve_tmp_fallback_db_path("qe_nova_signals_fallback.db")
            conn = sqlite3.connect(str(tmp_p), timeout=12.0)
            conn.row_factory = sqlite3.Row
            conn.executescript(DDL_PAPER_OUTCOMES)
            return conn
        raise


def _parse_iso_to_ts(val: Any) -> Optional[int]:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return int(val) if math.isfinite(float(val)) and float(val) > 0 else None
    s = str(val).strip()
    if not s:
        return None
    try:
        return int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp())
    except ValueError:
        return None


def validate_and_normalize_closed_paper_trade(
    trade: dict[str, Any],
    *,
    expected_version: str = NOVA_ENGINE_VERSION,
    provenance: str = "LIVE_PAPER_CLOSE",
) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """
    Validates a closed `/test` paper trade for causal NOVA learning ingestion.
    Returns `(normalized_record, None)` on valid input, or `(None, rejection_reason_code)` otherwise.
    """
    if not isinstance(trade, dict):
        return None, "invalid_payload"
    trade_id = str(trade.get("id") or "").strip()
    if not trade_id:
        return None, "missing_trade_id"

    status = str(trade.get("status") or "").strip().upper()
    if status != "CLOSED":
        return None, "not_closed"

    ctx = trade.get("entry_context") if isinstance(trade.get("entry_context"), dict) else {}
    if bool(trade.get("synthetic")) or bool(ctx.get("synthetic")):
        return None, "synthetic_excluded"

    eng = str(ctx.get("engine") or trade.get("engine") or "").strip().upper()
    if eng != "NOVA":
        return None, "wrong_engine"

    ver = str(ctx.get("engine_version") or trade.get("engine_version") or "").strip()
    if not ver or ver not in compatible_versions(expected_version):
        return None, "version_mismatch"

    sym = str(trade.get("symbol") or "").strip()
    tf = str(ctx.get("timeframe") or trade.get("timeframe") or "").strip()
    direction = str(trade.get("direction") or "").strip().upper()
    if not sym or not tf or direction not in ("BUY", "SELL"):
        return None, "invalid_instrument_or_side"

    specialist = str(ctx.get("specialist") or trade.get("specialist") or "").strip().upper()
    if not specialist:
        return None, "missing_specialist"

    closed_ts = _parse_iso_to_ts(trade.get("closed_ts") or trade.get("closed_at"))
    opened_ts = _parse_iso_to_ts(trade.get("entry_ts") or trade.get("opened_at"))
    sig_bar_raw = ctx.get("signal_known_ts") if ctx.get("signal_known_ts") is not None else ctx.get("signal_bar_ts")
    sig_bar_ts = _parse_iso_to_ts(sig_bar_raw) or opened_ts

    if closed_ts is None or sig_bar_ts is None:
        return None, "missing_timestamps"
    entry_ts = opened_ts if opened_ts is not None else sig_bar_ts
    if closed_ts < entry_ts or closed_ts < sig_bar_ts:
        return None, "invalid_timing_future_or_inverted"

    try:
        fill_entry = float(trade.get("entry_price") or 0.0)
        fill_exit = float(trade.get("exit_price") if trade.get("exit_price") is not None else trade.get("current_price") or 0.0)
        sl_px = float(trade.get("initial_stop_loss") or trade.get("stop_loss") or 0.0)
        tp1_px = float(trade.get("tp1") or fill_entry)
        tp2_px = float(trade.get("tp2") or fill_entry)
        sig_entry = float(ctx.get("signal_entry_price") or fill_entry)
        init_risk_usd = float(trade.get("initial_risk_usd") or ctx.get("initial_risk_usd") or 0.0)
        realized_pnl_usd = float(trade.get("realized_pnl") if trade.get("realized_pnl") is not None else 0.0)
        fee_usd = float(trade.get("fee_usd") or 0.0)
    except (TypeError, ValueError):
        return None, "numeric_parse_error"

    if not (
        math.isfinite(fill_entry)
        and fill_entry > 0
        and math.isfinite(fill_exit)
        and fill_exit > 0
        and math.isfinite(sl_px)
        and sl_px > 0
        and math.isfinite(init_risk_usd)
        and init_risk_usd > 0
        and math.isfinite(realized_pnl_usd)
    ):
        return None, "incomplete_fill_or_risk"

    raw_r = realized_pnl_usd / init_risk_usd
    realized_r = round(max(-4.0, min(8.0, raw_r)), 4)
    mfe_r = round(max(0.0, float(trade.get("mfe_r") or 0.0), max(0.0, realized_r)), 4)
    # Strictly positive R magnitude (`mae_r >= 0.0`)
    mae_r = round(max(abs(float(trade.get("mae_r") or 0.0)), max(0.0, -realized_r)), 4)

    conf_raw = ctx.get("confirmed_specialists")
    if isinstance(conf_raw, (list, tuple)):
        confirmed_specs = [str(x).strip().upper() for x in conf_raw if str(x).strip()]
    else:
        confirmed_specs = [specialist]
    if specialist not in confirmed_specs:
        confirmed_specs.insert(0, specialist)

    feats_raw = ctx.get("decision_features")
    decision_features: list[float] = []
    if isinstance(feats_raw, (list, tuple)) and len(feats_raw) == 7:
        try:
            cand_f = [float(v) for v in feats_raw]
            if all(math.isfinite(v) for v in cand_f):
                decision_features = [round(v, 6) for v in cand_f]
        except (TypeError, ValueError):
            decision_features = []

    rec_prof = ctx.get("recorded_profile") if isinstance(ctx.get("recorded_profile"), dict) else {}
    ctx_id = int(ctx.get("context_id") or 0)
    if ctx_id not in (0, 1, 2):
        ctx_id = 0

    return (
        {
            "trade_id": trade_id,
            "nova_signal_id": str(ctx.get("nova_signal_id") or ""),
            "engine_version": ver,
            "symbol": sym,
            "timeframe": tf,
            "direction": direction,
            "signal_bar_ts": int(sig_bar_ts),
            "entry_ts": int(entry_ts),
            "closed_ts": int(closed_ts),
            "specialist": specialist,
            "confirmed_specialists": confirmed_specs,
            "decision_features": decision_features,
            "context_id": ctx_id,
            "recorded_profile": rec_prof,
            "signal_entry_price": sig_entry,
            "fill_entry_price": fill_entry,
            "fill_exit_price": fill_exit,
            "sl_price": sl_px,
            "tp1_price": tp1_px,
            "tp2_price": tp2_px,
            "tp1_hit": 1 if trade.get("tp1_hit") else 0,
            "initial_risk_usd": round(init_risk_usd, 6),
            "realized_pnl_usd": round(realized_pnl_usd, 4),
            "fee_usd": round(fee_usd, 4),
            "realized_r": realized_r,
            "mfe_r": mfe_r,
            "mae_r": mae_r,
            "close_reason": str(trade.get("close_reason") or "CLOSED").upper(),
            "pathology": str(trade.get("pathology") or ""),
            "provenance": provenance,
        },
        None,
    )


def record_closed_nova_paper_trade_sync(
    trade: dict[str, Any],
    *,
    expected_version: str = NOVA_ENGINE_VERSION,
    provenance: str = "LIVE_PAPER_CLOSE",
    db_path: Optional[Path] = None,
) -> dict[str, Any]:
    """
    Idempotently validates and records one closed `/test` NOVA trade into `qe_nova_signals.db`.
    Returns structured audit status: `inserted`, `duplicate_noop`, `conflict_rejected`, or `rejected`.
    """
    norm, err = validate_and_normalize_closed_paper_trade(
        trade, expected_version=expected_version, provenance=provenance
    )
    if norm is None:
        return {"ok": False, "inserted": False, "status": "rejected", "reason": err}

    conn = _connect_paper_outcomes_sync(db_path)
    try:
        existing = conn.execute(
            "SELECT symbol, timeframe, direction, realized_r, closed_ts FROM nova_paper_trade_outcomes WHERE trade_id = ?",
            (norm["trade_id"],),
        ).fetchone()
        if existing is not None:
            same = (
                str(existing["symbol"]) == norm["symbol"]
                and str(existing["timeframe"]) == norm["timeframe"]
                and str(existing["direction"]) == norm["direction"]
                and abs(float(existing["realized_r"]) - float(norm["realized_r"])) <= 1e-3
            )
            if same:
                return {
                    "ok": True,
                    "inserted": False,
                    "status": "duplicate_noop",
                    "trade_id": norm["trade_id"],
                    "closed_ts": int(existing["closed_ts"]),
                }
            return {
                "ok": False,
                "inserted": False,
                "status": "conflict_rejected",
                "reason": "immutable_outcome_conflict",
                "trade_id": norm["trade_id"],
            }

        now_iso = datetime.now(timezone.utc).isoformat()
        conn.execute(
            """
            INSERT INTO nova_paper_trade_outcomes (
                trade_id, nova_signal_id, engine_version, symbol, timeframe, direction,
                signal_bar_ts, entry_ts, closed_ts, specialist,
                confirmed_specialists_json, decision_features_json, context_id, recorded_profile_json,
                signal_entry_price, fill_entry_price, fill_exit_price, sl_price, tp1_price, tp2_price, tp1_hit,
                initial_risk_usd, realized_pnl_usd, fee_usd, realized_r, mfe_r, mae_r,
                close_reason, pathology, provenance, ingested_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                norm["trade_id"],
                norm["nova_signal_id"],
                norm["engine_version"],
                norm["symbol"],
                norm["timeframe"],
                norm["direction"],
                norm["signal_bar_ts"],
                norm["entry_ts"],
                norm["closed_ts"],
                norm["specialist"],
                json.dumps(norm["confirmed_specialists"], ensure_ascii=False),
                json.dumps(norm["decision_features"]),
                norm["context_id"],
                json.dumps(norm["recorded_profile"], ensure_ascii=False),
                norm["signal_entry_price"],
                norm["fill_entry_price"],
                norm["fill_exit_price"],
                norm["sl_price"],
                norm["tp1_price"],
                norm["tp2_price"],
                norm["tp1_hit"],
                norm["initial_risk_usd"],
                norm["realized_pnl_usd"],
                norm["fee_usd"],
                norm["realized_r"],
                norm["mfe_r"],
                norm["mae_r"],
                norm["close_reason"],
                norm["pathology"],
                norm["provenance"],
                now_iso,
            ),
        )
        conn.commit()
        return {
            "ok": True,
            "inserted": True,
            "status": "inserted",
            "trade_id": norm["trade_id"],
            "closed_ts": norm["closed_ts"],
            "realized_r": norm["realized_r"],
        }
    finally:
        conn.close()


async def record_closed_nova_paper_trade(
    trade: dict[str, Any],
    *,
    expected_version: str = NOVA_ENGINE_VERSION,
    provenance: str = "LIVE_PAPER_CLOSE",
    db_path: Optional[Path] = None,
) -> dict[str, Any]:
    return await asyncio.to_thread(
        record_closed_nova_paper_trade_sync,
        trade,
        expected_version=expected_version,
        provenance=provenance,
        db_path=db_path,
    )


def backfill_verified_nova_paper_trades_sync(
    closed_trades: Sequence[dict[str, Any]],
    *,
    expected_version: str = NOVA_ENGINE_VERSION,
    db_path: Optional[Path] = None,
) -> dict[str, Any]:
    """
    Audits historical closed `/test` trades and backfills ONLY records with sound provenance, version match,
    non-synthetic flag, valid specialist metadata, and causal timestamps.
    """
    inserted = 0
    duplicates = 0
    conflicts = 0
    rejected_by_reason: dict[str, int] = {}

    for tr in closed_trades:
        res = record_closed_nova_paper_trade_sync(
            tr,
            expected_version=expected_version,
            provenance="VERIFIED_BACKFILL",
            db_path=db_path,
        )
        st = res.get("status")
        if st == "inserted":
            inserted += 1
        elif st == "duplicate_noop":
            duplicates += 1
        elif st == "conflict_rejected":
            conflicts += 1
        else:
            rsn = str(res.get("reason") or "unknown")
            rejected_by_reason[rsn] = rejected_by_reason.get(rsn, 0) + 1

    return {
        "scanned": len(closed_trades),
        "inserted": inserted,
        "duplicates": duplicates,
        "conflicts": conflicts,
        "rejected_by_reason": rejected_by_reason,
    }


def _row_to_outcome_dict(r: sqlite3.Row) -> dict[str, Any]:
    return {
        "trade_id": str(r["trade_id"]),
        "nova_signal_id": str(r["nova_signal_id"]),
        "engine_version": str(r["engine_version"]),
        "symbol": str(r["symbol"]),
        "timeframe": str(r["timeframe"]),
        "direction": str(r["direction"]),
        "signal_bar_ts": int(r["signal_bar_ts"]),
        "entry_ts": int(r["entry_ts"]),
        "closed_ts": int(r["closed_ts"]),
        "specialist": str(r["specialist"]),
        "confirmed_specialists": json.loads(r["confirmed_specialists_json"] or "[]"),
        "decision_features": json.loads(r["decision_features_json"] or "[]"),
        "context_id": int(r["context_id"]),
        "recorded_profile": json.loads(r["recorded_profile_json"] or "{}"),
        "signal_entry_price": float(r["signal_entry_price"]),
        "fill_entry_price": float(r["fill_entry_price"]),
        "fill_exit_price": float(r["fill_exit_price"]),
        "sl_price": float(r["sl_price"]),
        "tp1_price": float(r["tp1_price"]),
        "tp2_price": float(r["tp2_price"]),
        "tp1_hit": bool(r["tp1_hit"]),
        "initial_risk_usd": float(r["initial_risk_usd"]),
        "realized_pnl_usd": float(r["realized_pnl_usd"]),
        "fee_usd": float(r["fee_usd"]),
        "realized_r": float(r["realized_r"]),
        "mfe_r": float(r["mfe_r"]),
        "mae_r": abs(float(r["mae_r"])),
        "close_reason": str(r["close_reason"]),
        "pathology": str(r["pathology"]),
        "provenance": str(r["provenance"]),
        "ingested_at": str(r["ingested_at"]),
    }


def load_causal_paper_outcomes_sync(
    *,
    symbol: Optional[str] = None,
    timeframe: Optional[str] = None,
    ref_ts: Optional[int] = None,
    engine_version: str = NOVA_ENGINE_VERSION,
    limit: int = 800,
    db_path: Optional[Path] = None,
) -> list[dict[str, Any]]:
    """
    Loads strictly completed, version-matched paper trade outcomes available at or before `ref_ts`
    (`closed_ts <= ref_ts`), ordered chronologically (`closed_ts ASC, trade_id ASC`) for deterministic replay.
    """
    target = Path(db_path or _nova_cfg_state.nova_db_path())
    conn = open_ro_conn_sync(target)
    if conn is None:
        return []
    try:
        sym_p = str(symbol) if symbol else None
        tf_p = str(timeframe) if timeframe else None
        ref_p = int(ref_ts) if ref_ts is not None else None
        rows = conn.execute(
            """
            SELECT * FROM (
                SELECT * FROM nova_paper_trade_outcomes
                WHERE engine_version IN (SELECT value FROM json_each(?))
                  AND (? IS NULL OR symbol = ?)
                  AND (? IS NULL OR timeframe = ?)
                  AND (? IS NULL OR closed_ts <= ?)
                ORDER BY closed_ts DESC, trade_id DESC
                LIMIT ?
            ) sub
            ORDER BY closed_ts ASC, trade_id ASC
            """,
            (json.dumps(list(compatible_versions(engine_version))), sym_p, sym_p, tf_p, tf_p, ref_p, ref_p, int(limit)),
        ).fetchall()
    except Exception:
        rows = []
    finally:
        conn.close()
    return [_row_to_outcome_dict(r) for r in rows]


def paper_learning_summary_sync(
    *,
    engine_version: str = NOVA_ENGINE_VERSION,
    db_path: Optional[Path] = None,
) -> dict[str, Any]:
    outcomes = load_causal_paper_outcomes_sync(engine_version=engine_version, limit=1000, db_path=db_path)
    n = len(outcomes)
    if n == 0:
        return {
            "engine_version": engine_version,
            "total_paper_outcomes": 0,
            "wins": 0,
            "losses": 0,
            "win_rate_pct": None,
            "net_r": 0.0,
            "expectancy_r": None,
            "last_closed_ts": None,
            "recent_outcomes": [],
        }
    wins = sum(1 for o in outcomes if float(o["realized_r"]) > 0.0)
    net_r = round(sum(float(o["realized_r"]) for o in outcomes), 3)
    return {
        "engine_version": engine_version,
        "total_paper_outcomes": n,
        "wins": wins,
        "losses": n - wins,
        "win_rate_pct": round(100.0 * wins / n, 1),
        "net_r": net_r,
        "expectancy_r": round(net_r / n, 3),
        "last_closed_ts": int(outcomes[-1]["closed_ts"]),
        "recent_outcomes": outcomes[-10:][::-1],
    }
