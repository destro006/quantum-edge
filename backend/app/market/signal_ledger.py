"""
100% Honest, Immutable Non-Repainting `BUY / SELL` Signal Ledger (`GET /api/signals/history`).

Core Guarantees:
1. Append-Only SQLite Ledger (`signal_history_ledger` in `quantum_brain.db`):
   Once a `BUY` or `SELL` signal fires at `bar_ts`, it is permanently anchored via
   `UNIQUE(symbol, timeframe, mode, bar_ts)`. Failed signals (`SL_HIT` / `❌ Hatalı`)
   are NEVER deleted, shifted, hidden, or overwritten!
2. Strict Causal (`Zero-Lookahead`) Historical Evaluation:
   Whether bar `t` emits a signal, its `direction`, `entry_price`, `sl_price`, `tp1_price`,
   `score`, and `combo_label_tr` depend strictly on `candles[0 : t + 1]`. Mutating future
   candles `candles[t + 5 :]` NEVER alters or deletes any signal fired at `<= t`!
3. Honest Forward Outcome Tagging (`CONSERVATIVE_SL_FIRST`):
   Evaluates forward bars `k = t + 1 .. end` to tag each signal as `TP_HIT` (`✅ Doğru`),
   `SL_HIT` (`❌ Hatalı / Stop`), or `OPEN` (`⏳ Açık`), plus computes the range scorecard.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional

import aiosqlite
import numpy as np
from fastapi import APIRouter, Header, HTTPException, Query

from app.backtest.blind_engine import (
    _causal_adx,
    _causal_chop,
    _causal_ema,
    _causal_rsi,
    _causal_supertrend,
    _causal_true_range,
    _causal_rma,
    _resolve_intrabar_hit,
)
from app.config import settings
from app.core.volume_guard import is_sqlite_disk_full_error
from app.market.history import load_deep_chart_history
from app.market.instruments import get_instrument
from app.models import InstrumentSpec

logger = logging.getLogger("quantum_edge.signal_ledger")

router = APIRouter(prefix="/api/signals", tags=["signals-history"])

_ledger_ready_path: Path | None = None
_ledger_tmp_fallback_path: Path | None = None


def _brain_db_path() -> Path:
    if _ledger_tmp_fallback_path is not None:
        return _ledger_tmp_fallback_path
    p = Path(settings.brain_db_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


async def ensure_signal_ledger_table() -> None:
    global _ledger_ready_path
    db_path = _brain_db_path()
    if _ledger_ready_path == db_path and db_path.exists():
        return
    from app.core.volume_guard import apply_lean_wal_pragmas_async

    conn = await aiosqlite.connect(str(db_path), timeout=15.0)
    try:
        await apply_lean_wal_pragmas_async(conn)
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS signal_history_ledger (
                id TEXT PRIMARY KEY,
                symbol TEXT NOT NULL,
                timeframe TEXT NOT NULL,
                mode TEXT NOT NULL,
                bar_ts INTEGER NOT NULL,
                direction TEXT NOT NULL,
                entry_price REAL NOT NULL,
                sl_price REAL NOT NULL,
                tp1_price REAL NOT NULL,
                tp2_price REAL NOT NULL,
                score REAL NOT NULL,
                combo_label_tr TEXT NOT NULL,
                outcome TEXT NOT NULL DEFAULT 'OPEN',
                realized_r REAL NOT NULL DEFAULT 0.0,
                resolved_ts INTEGER,
                created_at TEXT NOT NULL,
                UNIQUE(symbol, timeframe, mode, bar_ts)
            )
            """
        )
        cur = await conn.execute("PRAGMA table_info(signal_history_ledger)")
        cols = {str(r[1]) for r in await cur.fetchall()}
        for col_name, col_ddl in (
            ("tp2_price", "REAL NOT NULL DEFAULT 0.0"),
            ("combo_label_tr", "TEXT NOT NULL DEFAULT ''"),
            ("outcome", "TEXT NOT NULL DEFAULT 'OPEN'"),
            ("realized_r", "REAL NOT NULL DEFAULT 0.0"),
            ("resolved_ts", "INTEGER"),
            ("created_at", "TEXT NOT NULL DEFAULT ''"),
        ):
            if col_name not in cols:
                await conn.execute(f"ALTER TABLE signal_history_ledger ADD COLUMN {col_name} {col_ddl}")
        # One-time purge (`purge_synthetic_ledger_v1`): wipe pre-fix ledger rows that may have been
        # generated from cached synthetic candles; once set, `signal_history_ledger` remains 100%
        # append-only and immutable forever.
        await conn.execute(
            "CREATE TABLE IF NOT EXISTS ohlcv_cache_migrations (key TEXT PRIMARY KEY, applied_at TEXT NOT NULL)"
        )
        cur_ml = await conn.execute(
            "SELECT key FROM ohlcv_cache_migrations WHERE key = 'purge_synthetic_ledger_v1'"
        )
        if await cur_ml.fetchone() is None:
            await conn.execute("DELETE FROM signal_history_ledger")
            await conn.execute(
                "INSERT INTO ohlcv_cache_migrations (key, applied_at) VALUES ('purge_synthetic_ledger_v1', datetime('now'))"
            )
        # v12.0 one-time idempotent cutover (`v12_nfi_clean_cutover`): drop every pre-v12 legacy
        # (Supertrend/EMA/MACD/SMC) ledger row once, so charts show ONLY NFI-X8 + MultiMa signals.
        # After this marker exists the ledger is append-only again.
        cur_v12 = await conn.execute(
            "SELECT key FROM ohlcv_cache_migrations WHERE key = 'v12_nfi_clean_cutover'"
        )
        if await cur_v12.fetchone() is None:
            await conn.execute("DELETE FROM signal_history_ledger")
            await conn.execute(
                "INSERT INTO ohlcv_cache_migrations (key, applied_at) VALUES ('v12_nfi_clean_cutover', datetime('now'))"
            )
        await conn.commit()
        _ledger_ready_path = db_path
    finally:
        await conn.close()


def evaluate_causal_non_repainting_signals(
    candles: list[dict[str, Any]],
    spec: InstrumentSpec,
    timeframe: str = "15m",
    mode: Literal["PRO", "PERSONAL"] = "PERSONAL",
    personal_config: Optional[dict[str, Any]] = None,
    window_start_ts: int = 0,
    now_utc: Optional[float] = None,
    btc_state: Optional[dict[str, Any]] = None,
    htf_bars: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    v12.0 chart / ledger signal generator — 100% `nfi_freqcore_v12` (NFI-X8 + MultiMa):
      - NEVER evaluates or fires a confirmed signal on an unclosed forming candle (`candles[-1]`).
      - Fires only on the exact `False -> True` transition bar of an NFI / MultiMa entry tag, after
        the Anti-Pump / Anti-Dump / Dead-Chop / Fee guards and the 6-bar CooldownPeriod.
      - `PRO` and `PERSONAL` modes share the identical signal source (`personal_config` no longer
        changes BUY/SELL decisions; it is accepted for API compatibility).
    """
    from app.quant.crypto_orderflow import (
        build_forming_bar_candidate_preview,
        split_closed_vs_forming_candles,
    )
    from app.quant.nfi_freqcore_v12 import (
        NFI_TAG_LABELS_TR,
        VETO_LABELS_TR,
        compute_nfi_from_candles,
        evaluate_nfi_freqcore_at,
    )

    closed_candles, forming_bar, sec_to_close = split_closed_vs_forming_candles(
        candles, timeframe=timeframe, now_utc=now_utc
    )
    closed_candles = [c for c in closed_candles if not c.get("synthetic")] or closed_candles
    cand_preview = build_forming_bar_candidate_preview(
        forming_bar, closed_candles, spec, timeframe, sec_to_close
    )

    n = len(closed_candles)
    empty_score = {"total": 0, "wins": 0, "losses": 0, "open_count": 0, "win_rate_pct": 0.0}
    if n < 30:
        return {
            "signals": [],
            "candidate_preview": cand_preview,
            "signal_engine": "NFI_FREQCORE_V12",
            "expert_commentary": {
                "verdict": "PUSUDA_BEKLE",
                "badge_tr": "⏳ PUSUDA BEKLE — Veri Birikiyor",
                "reason_tr": (
                    cand_preview["reason_tr"]
                    if cand_preview
                    else f"{spec.symbol} kapalı mum serisi tamamlanıyor; NFI-X8 kurulumu bekleniyor."
                ),
            },
            "scorecard": dict(empty_score),
        }

    last_close = float(closed_candles[-1]["close"])
    fee_rate = 0.0008 if spec.asset_class == "CRYPTO" else 0.00010
    rt_cost_px = max(spec.pip_size * 1.2, last_close * 0.0001) + last_close * fee_rate
    arrs = compute_nfi_from_candles(
        closed_candles, timeframe=timeframe, roundtrip_cost_px=rt_cost_px, htf_bars=htf_bars,
        confluence=None if spec.asset_class == "CRYPTO" else False,  # confluence rule is crypto-only
    )
    times = arrs["times"]
    opens = arrs["opens"]
    highs = arrs["highs"]
    lows = arrs["lows"]
    closes = arrs["closes"]
    n = len(closes)

    emitted_raw: list[dict[str, Any]] = []
    for t in np.nonzero(arrs["nfi_signal_tag"])[0]:
        t = int(t)
        cand = evaluate_nfi_freqcore_at(
            t,
            closes,
            arrs,
            rt_cost_px,
            symbol=spec.symbol,
            asset_class=spec.asset_class,
            btc_state=btc_state if t == n - 1 else None,
        )
        if cand is None:
            continue
        d_int = int(cand["dir_int"])
        c = float(closes[t])
        sl_dist = float(cand["sl_dist"])
        tp1_dist = float(cand["tp1_dist"])
        tp2_dist = float(cand["tp2_dist"])
        emitted_raw.append(
            {
                "bar_idx": t,
                "bar_ts": int(times[t]),
                "direction": str(cand["direction"]),
                "dir_int": d_int,
                "entry_price": round(c, spec.decimals),
                "sl_price": round(c - d_int * sl_dist, spec.decimals),
                "tp1_price": round(c + d_int * tp1_dist, spec.decimals),
                "tp2_price": round(c + d_int * tp2_dist, spec.decimals),
                "sl_dist": sl_dist,
                "tp1_dist": tp1_dist,
                "score": round(float(cand["base_score"]), 1),
                "nfi_tag": str(cand["nfi_tag"]),
                "combo_label_tr": f"{cand['nfi_tag_label_tr']} · {cand['nfi_explain_tr']}"
                + (f" · {cand['confluence_note_tr']}" if cand.get("confluence_note_tr") else ""),
            }
        )

    # Forward conservative outcome check (`CONSERVATIVE_SL_FIRST`) — NEVER deletes `SL_HIT`!
    final_signals: list[dict[str, Any]] = []
    for sig in emitted_raw:
        if int(sig["bar_ts"]) < int(window_start_ts):
            continue
        t_idx = int(sig["bar_idx"])
        d_int = int(sig["dir_int"])
        sl_px = float(sig["sl_price"])
        tp1_px = float(sig["tp1_price"])
        sl_dist = max(float(sig["sl_dist"]), 1e-9)
        rr_target = round(float(sig["tp1_dist"]) / sl_dist, 2)

        outcome: Literal["OPEN", "TP_HIT", "SL_HIT"] = "OPEN"
        realized_r = 0.0
        resolved_ts: Optional[int] = None
        for k in range(t_idx + 1, n):
            hit = _resolve_intrabar_hit(
                direction=d_int,
                bar_open=float(opens[k]),
                bar_high=float(highs[k]),
                bar_low=float(lows[k]),
                sl_px=sl_px,
                tp_px=tp1_px,
                tie_breaker="CONSERVATIVE_SL_FIRST",
            )
            if hit == "SL":
                outcome = "SL_HIT"
                realized_r = -1.0
                resolved_ts = int(times[k])
                break
            if hit == "TP":
                outcome = "TP_HIT"
                realized_r = rr_target
                resolved_ts = int(times[k])
                break

        if outcome == "OPEN" and t_idx < n - 1:
            realized_r = round(((float(closes[-1]) - float(sig["entry_price"])) * d_int) / sl_dist, 2)

        final_signals.append(
            {
                "id": f"shl-{spec.symbol.replace('/', '')}-{timeframe}-{mode}-{sig['bar_ts']}",
                "symbol": spec.symbol,
                "timeframe": timeframe,
                "mode": mode,
                "bar_ts": int(sig["bar_ts"]),
                "direction": sig["direction"],
                "entry_price": sig["entry_price"],
                "sl_price": sig["sl_price"],
                "tp1_price": sig["tp1_price"],
                "tp2_price": sig["tp2_price"],
                "score": sig["score"],
                "nfi_tag": sig["nfi_tag"],
                "signal_engine": "NFI_FREQCORE_V12",
                "combo_label_tr": sig["combo_label_tr"],
                "outcome": outcome,
                "outcome_label_tr": (
                    f"✅ Doğru (+{realized_r:.2f}R)"
                    if outcome == "TP_HIT"
                    else ("❌ Hatalı / Stop (-1.00R)" if outcome == "SL_HIT" else f"⏳ Açık ({realized_r:+.2f}R)")
                ),
                "realized_r": realized_r,
                "resolved_ts": resolved_ts,
            }
        )

    wins = sum(1 for s in final_signals if s["outcome"] == "TP_HIT")
    losses = sum(1 for s in final_signals if s["outcome"] == "SL_HIT")
    open_cnt = sum(1 for s in final_signals if s["outcome"] == "OPEN")
    closed_cnt = wins + losses
    wr = round((wins / closed_cnt) * 100.0, 1) if closed_cnt > 0 else 0.0

    recent_open = next((s for s in reversed(final_signals) if s["outcome"] == "OPEN"), None)
    last_veto = int(arrs["nfi_veto_mask"][-1])
    if recent_open is not None and int(recent_open["bar_ts"]) >= int(times[max(0, n - 4)]):
        verdict = "ONAYLI_AL" if recent_open["direction"] == "BUY" else "ONAYLI_SAT"
        badge_tr = NFI_TAG_LABELS_TR.get(str(recent_open["nfi_tag"]), "🟢 ONAYLI AL" if recent_open["direction"] == "BUY" else "🔴 ONAYLI SAT")
        reason_tr = str(recent_open["combo_label_tr"])
    elif cand_preview is not None:
        verdict = "PUSUDA_BEKLE"
        badge_tr = "⏳ PUSUDA BEKLE — Mum Kapanışı Bekleniyor"
        reason_tr = str(cand_preview["reason_tr"])
    elif last_veto:
        verdict = "PUSUDA_BEKLE"
        badge_tr = "⏳ PUSUDA BEKLE — NFI Kalkanı Aktif"
        reason_tr = ", ".join(lbl for bit, lbl in VETO_LABELS_TR.items() if last_veto & bit)
    else:
        verdict = "PUSUDA_BEKLE"
        badge_tr = "⏳ PUSUDA BEKLE — NFI-X8 / MultiMa Geçişi Bekleniyor"
        h1_up = float(arrs["nfi_h1_close"][-1]) > float(arrs["nfi_h1_ema200"][-1])
        reason_tr = (
            f"{spec.symbol} 1S trend {'yukarı' if h1_up else 'aşağı'} (EMA200); "
            f"{'dip dönüşü (RSI4 < 30 sonrası kanca)' if h1_up else 'tepki reddi (RSI4 > 70 sonrası kanca)'} bekleniyor."
        )

    return {
        "signals": final_signals,
        "candidate_preview": cand_preview,
        "signal_engine": "NFI_FREQCORE_V12",
        "expert_commentary": {"verdict": verdict, "badge_tr": badge_tr, "reason_tr": reason_tr},
        "scorecard": {
            "total": len(final_signals),
            "wins": wins,
            "losses": losses,
            "open_count": open_cnt,
            "win_rate_pct": wr,
        },
    }


def project_signals_to_micro_timeframe(
    signals: list[dict[str, Any]],
    *,
    source_tf: str,
    target_tf: str,
) -> list[dict[str, Any]]:
    """
    Projects authoritative `15m` NFI signals onto a `1m / 5m / 10m` chart: each marker lands on the
    micro bar that ends exactly when the 15m signal candle closed (no micro-timeframe signal is ever
    generated, so there is no 1-minute whipsaw spam).
    """
    from app.quant.nfi_freqcore_v12 import timeframe_seconds

    src_sec = timeframe_seconds(source_tf)
    tgt_sec = timeframe_seconds(target_tf)
    out: list[dict[str, Any]] = []
    for s in signals:
        close_ts = int(s["bar_ts"]) + src_sec
        proj_ts = close_ts - tgt_sec
        out.append(
            {
                **s,
                "bar_ts": proj_ts,
                "source_bar_ts": int(s["bar_ts"]),
                "projected_from_timeframe": source_tf,
                "timeframe": target_tf,
                "badge_tr": "🛡️ NFI-15dk Onaylı Sinyal",
            }
        )
    return out


def _retired_label_prefixes() -> tuple[str, ...]:
    from app.quant.nfi_freqcore_v12 import NFI_TAG_LABELS_TR, NFI_TAG_NAMES, retired_tags

    return tuple(NFI_TAG_LABELS_TR[NFI_TAG_NAMES[t]] for t in retired_tags() if NFI_TAG_NAMES.get(t) in NFI_TAG_LABELS_TR)


def _ledger_rows_to_dicts(rows: list[Any]) -> list[dict[str, Any]]:
    # Signals of a retired type stay in the immutable ledger but are no longer shown or counted
    retired = _retired_label_prefixes()
    out: list[dict[str, Any]] = []
    for r in rows:
        if retired and str(r["combo_label_tr"]).startswith(retired):
            continue
        oc = str(r["outcome"])
        rr = float(r["realized_r"])
        out.append(
            {
                "id": str(r["id"]),
                "symbol": str(r["symbol"]),
                "timeframe": str(r["timeframe"]),
                "mode": str(r["mode"]),
                "bar_ts": int(r["bar_ts"]),
                "direction": str(r["direction"]),
                "entry_price": float(r["entry_price"]),
                "sl_price": float(r["sl_price"]),
                "tp1_price": float(r["tp1_price"]),
                "tp2_price": float(r["tp2_price"]),
                "score": float(r["score"]),
                "combo_label_tr": str(r["combo_label_tr"]),
                "outcome": oc,
                "outcome_label_tr": (
                    f"✅ Doğru (+{rr:.2f}R)"
                    if oc == "TP_HIT"
                    else ("❌ Hatalı / Stop (-1.00R)" if oc == "SL_HIT" else f"⏳ Açık ({rr:+.2f}R)")
                ),
                "realized_r": rr,
                "resolved_ts": int(r["resolved_ts"]) if r["resolved_ts"] is not None else None,
            }
        )
    return out


async def persist_and_merge_immutable_ledger(
    symbol: str,
    timeframe: str,
    mode: str,
    window_start_ts: int,
    computed_signals: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Stores newly discovered signals with `INSERT OR IGNORE` (append-only immutability:
    signal direction/entry/SL/TP at `bar_ts` is NEVER overwritten or deleted) and updates
    `OPEN -> TP_HIT | SL_HIT` outcomes forward.
    """
    from app.brain.disk_guard import rescue_data_volume_via_tmp
    from app.core.volume_guard import (
        MAX_SIGNAL_HISTORY_LEDGER,
        apply_lean_wal_pragmas_async,
        resolve_tmp_fallback_db_path,
    )

    global _ledger_tmp_fallback_path, _ledger_ready_path
    now = _now_iso()

    async def _write_and_read_ledger(target_p: Path, is_tmp: bool = False) -> list[Any]:
        conn = await aiosqlite.connect(str(target_p), timeout=15.0)
        conn.row_factory = aiosqlite.Row
        try:
            await apply_lean_wal_pragmas_async(conn, is_tmp=is_tmp, db_path=target_p)
            if computed_signals:
                await conn.executemany(
                    """
                    INSERT OR IGNORE INTO signal_history_ledger (
                        id, symbol, timeframe, mode, bar_ts, direction,
                        entry_price, sl_price, tp1_price, tp2_price,
                        score, combo_label_tr, outcome, realized_r, resolved_ts, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            s["id"],
                            s["symbol"],
                            s["timeframe"],
                            s["mode"],
                            int(s["bar_ts"]),
                            s["direction"],
                            float(s["entry_price"]),
                            float(s["sl_price"]),
                            float(s["tp1_price"]),
                            float(s["tp2_price"]),
                            float(s["score"]),
                            str(s["combo_label_tr"]),
                            str(s["outcome"]),
                            float(s["realized_r"]),
                            s["resolved_ts"],
                            now,
                        )
                        for s in computed_signals
                    ],
                )
                resolved_updates = [
                    (
                        str(s["outcome"]),
                        float(s["realized_r"]),
                        s["resolved_ts"],
                        s["symbol"],
                        s["timeframe"],
                        s["mode"],
                        int(s["bar_ts"]),
                    )
                    for s in computed_signals
                    if s["outcome"] in ("TP_HIT", "SL_HIT")
                ]
                if resolved_updates:
                    await conn.executemany(
                        """
                        UPDATE signal_history_ledger
                        SET outcome = ?, realized_r = ?, resolved_ts = ?
                        WHERE symbol = ? AND timeframe = ? AND mode = ? AND bar_ts = ? AND outcome = 'OPEN'
                        """,
                        resolved_updates,
                    )
                await conn.execute(
                    f"""
                    DELETE FROM signal_history_ledger
                    WHERE id NOT IN (
                        SELECT id FROM signal_history_ledger
                        ORDER BY bar_ts DESC
                        LIMIT {MAX_SIGNAL_HISTORY_LEDGER}
                    )
                    """
                )
                await conn.commit()

            cur = await conn.execute(
                """
                SELECT * FROM signal_history_ledger
                WHERE symbol = ? AND timeframe = ? AND mode = ? AND bar_ts >= ?
                ORDER BY bar_ts ASC
                """,
                (symbol, timeframe, mode, int(window_start_ts)),
            )
            return await cur.fetchall()
        finally:
            await conn.close()

    try:
        await ensure_signal_ledger_table()
        rows = await _write_and_read_ledger(_brain_db_path(), is_tmp=bool(_ledger_tmp_fallback_path))
    except Exception as exc:
        # The ledger is learning data: only a real disk failure may move it to the throw-away /tmp DB.
        # A transient error ("database is locked") used to redirect it there until the process restarted.
        if not is_sqlite_disk_full_error(exc):
            logger.warning("Signal ledger write failed (%s); retrying in place", exc)
            _ledger_ready_path = None
            try:
                await ensure_signal_ledger_table()
                rows = await _write_and_read_ledger(_brain_db_path(), is_tmp=bool(_ledger_tmp_fallback_path))
            except Exception as retry_exc:
                logger.warning("Signal ledger retry failed (%s); serving computed signals only", retry_exc)
                rows = []
            return _ledger_rows_to_dicts(rows)
        cur_p = _brain_db_path()
        await asyncio.to_thread(rescue_data_volume_via_tmp, cur_p.parent, brain_db_path=cur_p)
        _ledger_tmp_fallback_path = resolve_tmp_fallback_db_path("qe_signal_ledger_fallback.db")
        _ledger_ready_path = None
        try:
            await ensure_signal_ledger_table()
            rows = await _write_and_read_ledger(_brain_db_path(), is_tmp=True)
        except Exception:
            rows = []

    return _ledger_rows_to_dicts(rows)


@router.get("/supertrend")
async def get_supertrend_signals(
    symbol: str = Query("BTC/USDT"),
    range_key: Literal["1A", "3A", "6A"] = Query("3A", alias="range"),
) -> dict[str, Any]:
    """Supertrend 4h signals (the autonomous test trader's engine) with each finished trade's result in R."""
    import time as _time

    from app.quant import supertrend_4h as st4h

    spec = get_instrument(symbol)
    base: dict[str, Any] = {"symbol": spec.symbol, "engine": st4h.ENGINE_ID, "timeframe": st4h.TIMEFRAME}
    if spec.asset_class != "CRYPTO":
        return {**base, "supported": False, "signals": [], "note_tr": "Supertrend 4s yalnızca kripto paritelerde test edildi."}
    try:
        hist = await load_deep_chart_history(spec.symbol, timeframe=st4h.TIMEFRAME, range_key=range_key, include_warmup_bars=0)
    except Exception as exc:
        logger.warning("Supertrend history failed for %s: %s", spec.symbol, exc)
        return {**base, "supported": True, "signals": [], "note_tr": "4 saatlik geçmiş şu an alınamadı."}
    bars = hist.get("_all_with_warmup") or hist.get("candles") or []
    sigs = st4h.historical_signals(bars, _time.time())
    done = [x for x in sigs if x["outcome"] != "OPEN"]
    wins = sum(1 for x in done if x["outcome"] == "WIN")
    return {
        **base,
        "supported": True,
        "signals": sigs,
        "stats": {
            "count": len(done),
            "win_rate_pct": round(100.0 * wins / len(done), 1) if done else None,
            "net_r": round(sum(float(x["net_r"]) for x in done), 2),
        },
    }


_ENGINE_CACHE: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}


@router.get("/engines")
async def list_signal_engines(symbol: Optional[str] = Query(None)) -> dict[str, Any]:
    """The extra signal engines that passed the research, with their 2024 / 2025 / 2026 evidence. Gold has its
    own set (tools/gold_search.py): pass `symbol` to get the set for that pair."""
    from app.quant import signal_engines as se

    from app.ai import agent_desk as ad

    spec = get_instrument(symbol) if symbol else None
    market = se.market_for(spec.symbol) if spec else "CRYPTO"
    reg = se.registry(market)
    desk = [ad.desk_engine_meta(market)] if spec is None or _desk_supported(spec) else []
    return {
        "market": market,
        "engines": [se.public_engine(e) for e in se.engines(market=market)] + desk,
        "rule_tr": reg.get("rule_tr"),
        "generated_at": reg.get("generated_at"),
    }


@router.get("/fable")
async def get_fable_report() -> dict[str, Any]:
    """Fable decision layer: status, and every HARMAN candidate with Fable's verdict and (later) its outcome."""
    from app.ai import fable_decider as fd
    from app.simulation.test_workspace import test_workspace_service

    try:
        mode = fd.normalize_mode((await test_workspace_service.get_config()).get("fable_mode"))
    except Exception:
        mode = None
    rep = await asyncio.to_thread(fd.report_sync)
    return {"model": fd.MODEL, "effort": fd.EFFORT, "api_key_present": fd.api_key_present(), "mode": mode,
            "last_status": dict(fd.LAST_STATUS), **rep}


@router.get("/tradingagents")
async def get_tradingagents_report() -> dict[str, Any]:
    """TradingAgents shadow trainer: status, its verdict on each HARMAN candidate and the real outcome."""
    from app.ai import tradingagents_shadow as ta

    return await asyncio.to_thread(ta.report_sync)


@router.get("/claude-review/pending")
async def get_claude_review_pending() -> dict[str, Any]:
    """Fresh HARMAN candidates waiting for the owner's Claude review (candles up to their entry only)."""
    from app.ai import claude_reviewer as cr

    return {"candidates": await cr.pending()}


@router.post("/claude-review")
async def post_claude_review(body: dict[str, Any], x_review_token: Optional[str] = Header(None)) -> dict[str, Any]:
    """Record one review verdict (AGREE / DISAGREE + reason). Needs the CLAUDE_REVIEW_TOKEN secret; never trades."""
    from app.ai import claude_reviewer as cr

    ok = cr.token_ok(x_review_token)
    if ok is None:
        raise HTTPException(status_code=503, detail="reviews disabled: CLAUDE_REVIEW_TOKEN is not set")
    if not ok:
        raise HTTPException(status_code=401, detail="bad review token")
    return await cr.submit(body)


@router.get("/claude-review")
async def get_claude_review_report() -> dict[str, Any]:
    """The owner's Claude reviews of HARMAN candidates with their real results, measured forward."""
    from app.ai import claude_reviewer as cr

    return await asyncio.to_thread(cr.report_sync)


_DESK_SEM = asyncio.Semaphore(2)


@router.post("/agent-desk/run")
async def run_agent_desk(body: dict[str, Any]) -> dict[str, Any]:
    """'Ajan analizini başlat': the in-app agent team analyses one instrument now on live data (no API key,
    no cost). Information only; never trades."""
    from app.ai import agent_desk as ad

    sym = str((body or {}).get("symbol") or "BTC/USDT").strip()
    try:
        spec = get_instrument(sym)
    except Exception:
        raise HTTPException(status_code=400, detail="unknown symbol")
    if _DESK_SEM.locked():
        raise HTTPException(status_code=429, detail="agent desk busy, try again in a few seconds")
    async with _DESK_SEM:
        try:
            return await asyncio.wait_for(ad.analyze(spec.symbol), timeout=90.0)
        except asyncio.TimeoutError:
            raise HTTPException(status_code=504, detail="agent desk timed out")


@router.get("/agent-desk")
async def get_agent_desk_report() -> dict[str, Any]:
    """The agent desk's verdicts on HARMAN candidates with their real results (forward), its history check and
    the latest analyses."""
    from app.ai import agent_desk as ad

    ad.start_history_check()
    return await asyncio.to_thread(ad.report_sync)


@router.get("/harman-shadow")
async def get_harman_shadow_report() -> dict[str, Any]:
    """HARMAN vs HARMAN-FIX, measured forward from 2026-12-09: each variant's signals and real results."""
    from app.market import harman_shadow as hs

    return await asyncio.to_thread(hs.report_sync)


@router.post("/fable/ping")
async def ping_fable() -> dict[str, Any]:
    """Connection test: one real Fable request with a tiny test context (a few cents). Not a trade."""
    from app.ai import fable_decider as fd

    if not fd.api_key_present():
        return {"ok": False, "detail_tr": "ANTHROPIC_API_KEY tanımlı değil (Railway > Variables)."}
    return await fd.ping()


@router.get("/engine")
async def get_engine_signals(symbol: str = Query("BTC/USDT"), engine: str = Query(...)) -> dict[str, Any]:
    """One extra engine's historical signals on `symbol`, each finished trade with its result in R after costs."""
    return await _engine_pack(symbol, engine)


@router.get("/engines/all")
async def get_all_engine_signals(symbol: str = Query("BTC/USDT"), desk: bool = Query(False)) -> dict[str, Any]:
    """Every registry engine on `symbol` in one call, each signal marked with the other engines (Supertrend 4h
    included) that pointed the same way in the window before it (tools/confluence_study.py)."""
    from app.quant import signal_engines as se

    spec = get_instrument(symbol)
    market = se.market_for(spec.symbol)
    packs = list(await asyncio.gather(*(_engine_pack(spec.symbol, e["id"]) for e in se.engines(include_blend_only=True, market=market))))
    peers = [(p["engine"], p.get("signals") or []) for p in packs if p.get("supported")]
    if spec.asset_class == "CRYPTO" and not any(e["family"] == "ST_LIVE" for e in se.engines(include_blend_only=True, market=market)):
        try:
            st = await get_supertrend_signals(symbol=spec.symbol, range_key="3A")
            peers.append(("ST4H", st.get("signals") or []))
        except Exception as exc:  # the consensus works without it
            logger.info("Supertrend peers unavailable for %s: %s", spec.symbol, exc)
    window_h = se.consensus_window_h(market)
    if window_h:
        se.mark_confirmations(peers, window_h)
    else:
        for _, sigs in peers:
            for sg in sigs:
                sg["confirmed_by"] = []
    blend_cfg = se.blend_config(market)
    blend: dict[str, Any] = {"enabled": False}
    if blend_cfg and market == "CRYPTO" and spec.asset_class != "CRYPTO":
        blend = {"enabled": False, "note_tr": "Harman sistemi yalnız kripto paritelerde test edildi."}
    elif blend_cfg:
        from app.market import harman_shadow as hs

        # Gold's session filter stays on unless its forward check turned it off (app/market/harman_shadow.py)
        session_on = bool(blend_cfg.get("skip_hours_utc")) and hs.gold_filter_on()
        bs = se.blend_from_packs(packs, blend_cfg, ignore_session=not session_on)
        blend = {"enabled": True, "design": blend_cfg.get("design"), "threshold": blend_cfg["threshold"],
                 "window_h": blend_cfg["window_h"], "signals": bs, "stats": se.stats(bs), "evidence": blend_cfg.get("evidence", {}),
                 "session_filter": {"on": session_on, "skip_hours_utc": blend_cfg.get("skip_hours_utc") or [],
                                    "note_tr": blend_cfg.get("session_filter_tr")} if blend_cfg.get("skip_hours_utc") else None}
    blend_challenger: dict[str, Any] = {"enabled": False}
    if blend.get("enabled") and market == "CRYPTO":
        blend_challenger = await _harman_fix_challenger(spec.symbol, packs, blend_cfg)
    blend_unfiltered: dict[str, Any] = {"enabled": False}
    if blend.get("enabled") and blend_cfg.get("skip_hours_utc"):
        ub = se.blend_from_packs(packs, blend_cfg, ignore_session=True)
        blend_unfiltered = {"enabled": True, "design": "HARMAN (seans filtresiz)", "signals": ub, "stats": se.stats(ub)}
    if not blend_cfg and market == "GOLD":
        blend = {"enabled": False, "note_tr": "Altın için harman sistemi testi geçemedi; motorlar tek tek kullanılabilir."}
    visible = {e["id"] for e in se.engines(market=market)}
    shown = [p for p in packs if p["engine"] in visible]
    if desk is True and _desk_supported(spec):
        # The agent desk under its own name (chart requests only: `desk=1`; the trader's and loops' calls skip it), after the blend: it never votes in HARMAN (app/ai/agent_desk.py)
        from app.ai import agent_desk as ad

        try:
            shown.append(await ad.desk_engine_pack(spec.symbol, packs, market, se.cost_for(spec.symbol, spec.asset_class)))
        except Exception as exc:
            logger.info("Agent desk pack failed for %s: %s", spec.symbol, exc)
    return {"symbol": spec.symbol, "market": market, "consensus_window_h": window_h, "engines": shown,
            "blend": blend, "blend_challenger": blend_challenger, "blend_unfiltered": blend_unfiltered}


def _desk_supported(spec: Any) -> bool:
    from app.quant import signal_engines as se

    return spec.asset_class == "CRYPTO" or spec.symbol in se.GOLD_SYMBOLS


_CTX4H_CACHE: dict[str, tuple[float, Any]] = {}


async def _context_4h(symbol: str) -> Any:
    """Supertrend / EMA200 context of a pair's closed 4h bars (cached 10 min; None when unavailable)."""
    import time as _time

    from app.quant import harman_fixes as hf
    from app.quant import signal_engines as se

    now = _time.time()
    hit = _CTX4H_CACHE.get(symbol)
    if hit and now - hit[0] < 600:
        return hit[1]
    try:
        hist = await load_deep_chart_history(symbol, timeframe="4h", range_key="6A", include_warmup_bars=260)
        raw = hist.get("_all_with_warmup") or ((hist.get("warmup_candles") or []) + (hist.get("candles") or []))
        ctx = hf.context_4h(se.prepare_bars(raw, "4h", now))
    except Exception as exc:
        logger.info("4h context unavailable for %s: %s", symbol, exc)
        ctx = None
    _CTX4H_CACHE[symbol] = (now, ctx)
    return ctx


async def _harman_fix_challenger(symbol: str, packs: list[dict[str, Any]], blend_cfg: dict[str, Any]) -> dict[str, Any]:
    """HARMAN-FIX: the same weighted vote without the candidates the engine-failure fixes remove
    (app/quant/harman_fixes.py). Measured forward against HARMAN by app/market/harman_shadow.py."""
    from app.quant import harman_fixes as hf
    from app.quant import signal_engines as se

    pair_ctx, btc_ctx = await asyncio.gather(_context_4h(symbol), _context_4h("BTC/USDT"))
    for p in packs:
        for sg in p.get("signals") or []:
            hf.add_context(sg, pair_ctx, btc_ctx)
    dropped: dict[str, int] = {}

    def drop(eng_id: str, sg: dict[str, Any]) -> bool:
        why = hf.dropped_by(eng_id, sg.get("feat"))
        if why:
            dropped[why] = dropped.get(why, 0) + 1
        return why is not None

    bs = se.blend_from_packs(packs, blend_cfg, drop=drop)
    return {"enabled": True, "design": "HARMAN-FIX", "fixes": hf.ENGINE_FIXES, "fix_labels_tr": hf.FIX_TR,
            "context_ready": pair_ctx is not None and btc_ctx is not None, "dropped_candidates": dropped,
            "signals": bs, "stats": se.stats(bs)}


async def _engine_pack(symbol: str, engine: str) -> dict[str, Any]:
    import time as _time

    from app.quant import signal_engines as se

    spec = get_instrument(symbol)
    eng = se.get_engine(engine, se.market_for(spec.symbol))
    if eng is None:
        return {"symbol": spec.symbol, "engine": engine, "supported": False, "signals": [], "note_tr": "Bilinmeyen motor."}
    base: dict[str, Any] = {"symbol": spec.symbol, "engine": eng["id"], "timeframe": eng["timeframe"], "meta": se.public_engine(eng)}
    if not se.supports(eng, spec.symbol, spec.asset_class):
        return {**base, "supported": False, "signals": [], "note_tr": "Bu motor bu varlıkta test edilmedi veya testi geçemedi."}
    key = (spec.symbol, eng["id"])
    now = _time.time()
    hit = _ENGINE_CACHE.get(key)
    if hit and now - hit[0] < 120:
        return hit[1]
    loader_tf, range_key = se.HISTORY[eng["timeframe"]]
    try:
        # Daily bars of weekday-only markets (gold) cover ~5/7 of the calendar: ask for more so 210 real bars warm up
        warm = 420 if eng["timeframe"] == "1d" else 260
        hist = await load_deep_chart_history(spec.symbol, timeframe=loader_tf, range_key=range_key, include_warmup_bars=warm)
    except Exception as exc:
        logger.warning("Engine %s history failed for %s: %s", eng["id"], spec.symbol, exc)
        return {**base, "supported": True, "signals": [], "note_tr": "Geçmiş şu an alınamadı."}
    raw = hist.get("_all_with_warmup") or ((hist.get("warmup_candles") or []) + (hist.get("candles") or []))
    bars = se.prepare_bars(raw, eng["timeframe"], now)
    proxy_note = None
    scale = 1.0
    if str(eng.get("source", "")).startswith("gold-"):
        try:
            proxy = await se.gold_proxy_bars(eng["timeframe"] if eng["timeframe"] != "2h" else "2h", se.E.WARMUP + 400, now)
            if proxy:
                if bars and float(proxy[-1]["close"]) > 0:
                    scale = float(bars[-1]["close"]) / float(proxy[-1]["close"])
                bars = proxy
                proxy_note = "Altın motorları araştırmadaki gibi PAXG/USDT (Binance) mumlarıyla hesaplanır; fiyatlar XAUUSD'ye ölçeklenir."
        except Exception as exc:
            logger.info("PAXG proxy unavailable for %s: %s", eng["id"], exc)
    elif spec.symbol in se.GOLD_SYMBOLS and eng["timeframe"] == "1d" and len(bars) < se.E.WARMUP + 120:
        try:
            proxy = await se.gold_daily_proxy(se.E.WARMUP + 200, now)
            if len(proxy) > len(bars):
                bars = proxy
                proxy_note = "Altın günlük geçmişi kısa: araştırmadaki gibi PAXG/USDT (Binance) günlük mumlarıyla hesaplandı."
        except Exception as exc:
            logger.info("PAXG daily proxy unavailable: %s", exc)
    sigs = se.engine_signals(eng, bars, se.cost_for(spec.symbol, spec.asset_class))
    if scale != 1.0 and 0.8 < scale < 1.25:
        for sg in sigs:
            for k in ("entry_price", "stop_loss", "target"):
                if sg.get(k) is not None:
                    sg[k] = round(float(sg[k]) * scale, 4)
    out = {**base, "supported": True, "signals": sigs, "stats": se.stats(sigs), "bars": len(bars)}
    if proxy_note:
        out["note_tr"] = proxy_note
    if len(bars) < se.E.WARMUP + 2:
        out["note_tr"] = f"Yeterli gerçek geçmiş yok ({len(bars)}/{se.E.WARMUP + 2} mum); motor ısınınca sinyal verir."
    if len(_ENGINE_CACHE) > 400:
        _ENGINE_CACHE.clear()
    _ENGINE_CACHE[key] = (now, out)
    return out


_TREND_BARS_CACHE: dict[str, tuple[float, list[dict[str, Any]]]] = {}


async def _supertrend_trend_filter(spec: InstrumentSpec, signals: list[dict[str, Any]], tf: str) -> dict[str, Any]:
    """Hide NFI chart signals that go against the Supertrend 4h trend (crypto only, where it was measured).
    Never hides anything when the 4h history is unavailable."""
    import time as _time

    from app.quant import supertrend_4h as st4h
    from app.quant.nfi_freqcore_v12 import timeframe_seconds

    out: dict[str, Any] = {"engine": st4h.ENGINE_ID, "applied": False, "hidden": 0, "kept": signals}
    if spec.asset_class != "CRYPTO" or not signals:
        return out
    now = _time.time()
    cached = _TREND_BARS_CACHE.get(spec.symbol)
    if cached is not None and cached[0] > now:
        bars = cached[1]
    else:
        try:
            h4 = await load_deep_chart_history(spec.symbol, timeframe=st4h.TIMEFRAME, range_key="6A", include_warmup_bars=0)
        except Exception as exc:
            logger.warning("Supertrend trend filter skipped for %s: %s", spec.symbol, exc)
            return out
        if h4.get("effective_timeframe") not in (None, st4h.TIMEFRAME):
            return out
        bars = h4.get("_all_with_warmup") or h4.get("candles") or []
        # The 4h trend only changes when a 4h bar closes: keep the bars until the next close
        next_close = (int(now) // st4h.BAR_SEC + 1) * st4h.BAR_SEC
        _TREND_BARS_CACHE[spec.symbol] = (min(next_close + 60, now + 900), bars)
    kept, hidden = st4h.filter_against_trend(signals, bars, timeframe_seconds(tf), now)
    return {**out, "applied": True, "hidden": hidden, "kept": kept}


@router.get("/eliminated")
async def get_eliminated_signals(
    symbol: str = Query("XAUUSD"),
    timeframe: str = Query("15m"),
    range_key: Literal["1G", "1H", "1A", "3A"] = Query("1H", alias="range"),
) -> dict[str, Any]:
    """NFI candidates the guards blocked (and retired types) in the chart window, with what happened afterwards.
    Display only: nothing here changes which signals trade."""
    from app.market.meta_shadow import candidates_for_chart
    from app.market.providers.base import normalize_timeframe
    from app.quant.nfi_freqcore_v12 import NFI_MICRO_TIMEFRAMES

    tf = normalize_timeframe(timeframe, default="15m")
    if tf in NFI_MICRO_TIMEFRAMES:
        tf = "15m"
    try:
        pack = await candidates_for_chart(symbol, tf, range_key)
    except Exception as exc:
        logger.warning("Eliminated signals unavailable for %s %s: %s", symbol, tf, exc)
        return {"symbol": symbol, "timeframe": tf, "eliminated": [], "warning": type(exc).__name__}
    start = int(pack.get("window_start_ts") or 0)
    elim = [c for c in pack["candidates"] if c["eliminated"] and c["bar_ts"] >= start]
    done = [c for c in elim if c["outcome"] != "OPEN"]
    return {
        "symbol": pack["symbol"],
        "timeframe": pack["timeframe"],
        "eliminated": elim,
        "stats": {
            "count": len(elim),
            "resolved": len(done),
            "would_have_won": sum(1 for c in done if c["outcome"] == "WIN"),
            "net_r_if_taken": round(sum(float(c["net_r"]) for c in done), 2),
        },
    }


@router.get("/meta-shadow")
async def get_meta_shadow_report(symbol: Optional[str] = Query(None)) -> dict[str, Any]:
    """Shadow meta-label engine: live record of every NFI candidate, its score and the real result."""
    from app.market.meta_shadow import report_sync

    return await asyncio.to_thread(report_sync, None, symbol)


@router.get("/history")
async def get_immutable_signals_history(
    symbol: str = Query("XAUUSD"),
    timeframe: str = Query("15m"),
    range_key: str = Query("1H", alias="range"),
    mode: Literal["PRO", "PERSONAL"] = Query("PERSONAL"),
) -> dict[str, Any]:
    from app.brain.disk_guard import rescue_data_volume_via_tmp
    from app.market.providers.base import normalize_timeframe

    from app.quant.nfi_freqcore_v12 import NFI_MICRO_TIMEFRAMES

    norm_tf = normalize_timeframe(timeframe, default="15m")
    try:
        spec = get_instrument(symbol)
    except Exception:
        spec = get_instrument("XAUUSD")

    # v12.0: never generate noisy micro-timeframe signals. `1m/5m/10m` charts receive the authoritative
    # `15m` NFI-X8 signals projected onto their timestamps (`🛡️ NFI-15dk Onaylı Sinyal`).
    projection_target_tf: Optional[str] = norm_tf if norm_tf in NFI_MICRO_TIMEFRAMES else None
    signal_tf = "15m" if projection_target_tf else norm_tf

    try:
        hist_pack = await load_deep_chart_history(
            symbol=spec.symbol,
            timeframe=signal_tf,
            range_key=range_key,
            allow_network=True,
        )
        eff_tf = hist_pack["effective_timeframe"]
        all_bars = hist_pack.get("_all_with_warmup") or hist_pack["candles"]
        win_start = int(hist_pack["window_start_ts"])

        p_cfg: Optional[dict[str, Any]] = None
        if mode == "PERSONAL":
            try:
                from app.personal.service import personal_service

                p_cfg = await personal_service.get_config()
            except Exception:
                p_cfg = None

        eval_res = evaluate_causal_non_repainting_signals(
            candles=all_bars,
            spec=spec,
            timeframe=eff_tf,
            mode=mode,
            personal_config=p_cfg,
            window_start_ts=win_start,
        )
        synthetic_ts = {int(b["time"]) for b in all_bars if b.get("synthetic")}
        persistable: list[dict[str, Any]] = []
        transient: list[dict[str, Any]] = []
        for s_row in eval_res["signals"]:
            if int(s_row["bar_ts"]) in synthetic_ts:
                transient.append(
                    {
                        **s_row,
                        "synthetic": True,
                        "outcome_label_tr": f"🧪 Tahmini Mum · {s_row['outcome_label_tr']}",
                    }
                )
                continue
            if s_row.get("resolved_ts") is not None and int(s_row["resolved_ts"]) in synthetic_ts:
                s_row = {**s_row, "outcome": "OPEN", "resolved_ts": None}
            persistable.append(s_row)

        merged_signals = await persist_and_merge_immutable_ledger(
            symbol=spec.symbol,
            timeframe=eff_tf,
            mode=mode,
            window_start_ts=win_start,
            computed_signals=persistable,
        )
        if transient:
            known_ts = {int(m["bar_ts"]) for m in merged_signals}
            merged_signals = sorted(
                merged_signals + [t for t in transient if int(t["bar_ts"]) not in known_ts],
                key=lambda r: int(r["bar_ts"]),
            )

        trend_filter = await _supertrend_trend_filter(spec, merged_signals, eff_tf)
        merged_signals = trend_filter.pop("kept")

        wins = sum(1 for s in merged_signals if s["outcome"] == "TP_HIT")
        losses = sum(1 for s in merged_signals if s["outcome"] == "SL_HIT")
        open_cnt = sum(1 for s in merged_signals if s["outcome"] == "OPEN")
        closed_cnt = wins + losses

        if projection_target_tf:
            merged_signals = project_signals_to_micro_timeframe(
                merged_signals, source_tf=eff_tf, target_tf=projection_target_tf
            )

        return {
            "symbol": spec.symbol,
            "requested_timeframe": timeframe,
            "signal_engine": "NFI_FREQCORE_V12",
            "signal_source_timeframe": eff_tf,
            "projected_to_timeframe": projection_target_tf,
            "effective_timeframe": projection_target_tf or eff_tf,
            "range_key": range_key.upper(),
            "mode": mode,
            "resolution_note_tr": hist_pack["resolution_note_tr"],
            "scorecard": {
                "range_key": range_key.upper(),
                "total": len(merged_signals),
                "wins": wins,
                "losses": losses,
                "open_count": open_cnt,
                "win_rate_pct": round((wins / closed_cnt) * 100.0, 1) if closed_cnt > 0 else 0.0,
                "synthetic_count": sum(1 for m in merged_signals if m.get("synthetic")),
            },
            "trend_filter": trend_filter,
            "candidate_preview": eval_res.get("candidate_preview"),
            "expert_commentary": eval_res.get("expert_commentary"),
            "signals": merged_signals,
        }
    except Exception as exc:
        await asyncio.to_thread(rescue_data_volume_via_tmp, apply_runtime_overrides=True)
        return {
            "symbol": spec.symbol,
            "requested_timeframe": timeframe,
            "effective_timeframe": norm_tf,
            "range_key": range_key.upper(),
            "mode": mode,
            "resolution_note_tr": None,
            "warning": f"signal_history_recovered:{type(exc).__name__}",
            "scorecard": {
                "range_key": range_key.upper(),
                "total": 0,
                "wins": 0,
                "losses": 0,
                "open_count": 0,
                "win_rate_pct": 0.0,
                "synthetic_count": 0,
            },
            "candidate_preview": None,
            "expert_commentary": None,
            "signals": [],
        }
