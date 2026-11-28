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

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional

import aiosqlite
import numpy as np
from fastapi import APIRouter, Query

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
from app.market.history import load_deep_chart_history
from app.market.instruments import get_instrument
from app.models import InstrumentSpec

router = APIRouter(prefix="/api/signals", tags=["signals-history"])

_ledger_ready_path: Path | None = None


def _brain_db_path() -> Path:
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
    conn = await aiosqlite.connect(str(db_path), timeout=15.0)
    try:
        await conn.execute("PRAGMA busy_timeout=15000;")
        await conn.execute("PRAGMA journal_mode=WAL;")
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
) -> dict[str, Any]:
    """
    Pure causal (`Zero-Lookahead`) signal generator + forward conservative outcome resolver.
    GUARANTEE: Signal emission & levels at bar `t` depend ONLY on `candles[0 : t + 1]`.
    """
    n = len(candles)
    if n < 22:
        return {
            "signals": [],
            "scorecard": {
                "total": 0,
                "wins": 0,
                "losses": 0,
                "open_count": 0,
                "win_rate_pct": 0.0,
            },
        }

    times = np.array([int(c["time"]) for c in candles], dtype=np.int64)
    opens = np.array([float(c["open"]) for c in candles], dtype=np.float64)
    highs = np.array([float(c["high"]) for c in candles], dtype=np.float64)
    lows = np.array([float(c["low"]) for c in candles], dtype=np.float64)
    closes = np.array([float(c["close"]) for c in candles], dtype=np.float64)
    vols = np.array([max(float(c.get("volume", 1.0) or 1.0), 1e-6) for c in candles], dtype=np.float64)

    p_cfg = personal_config or {}
    bs = p_cfg.get("buy_sell_settings") or {}
    sp = p_cfg.get("strategy_params") or {}

    st_period = int(bs.get("supertrend_period", 10) or 10)
    st_mult = float(bs.get("supertrend_mult", 3.0) or 3.0)
    ema_fast_p = 9
    ema_slow_p = int(bs.get("ema_filter_period", 21) or 21)
    min_gap_bars = max(5, int(bs.get("min_signal_gap_bars", 8) or 8))
    sl_atr_mult = float(sp.get("sl_atr_mult", bs.get("sl_atr_mult", 1.35)) or 1.35)
    tp1_rr_mult = float(sp.get("tp1_rr_mult", bs.get("tp1_rr_mult", 1.65)) or 1.65)
    tp2_rr_mult = float(sp.get("tp2_rr_mult", bs.get("tp2_rr_mult", 2.65)) or 2.65)

    # Strictly forward-only causal indicator arrays
    tr = _causal_true_range(highs, lows, closes)
    atr14 = _causal_rma(tr, 14)
    atr_st = _causal_rma(tr, st_period)
    st_dir, _ = _causal_supertrend(highs, lows, closes, atr_st, st_mult)
    ema_fast = _causal_ema(closes, ema_fast_p)
    ema_slow = _causal_ema(closes, ema_slow_p)
    ema_macro = _causal_ema(closes, 55)
    rsi14 = _causal_rsi(closes, 14)
    adx14 = _causal_adx(highs, lows, tr, 14)
    chop14 = _causal_chop(highs, lows, tr, 14)
    macd_line = _causal_ema(closes, 12) - _causal_ema(closes, 26)
    macd_sig = _causal_ema(macd_line, 9)

    # Causal UTC Session VWAP
    vwap = np.empty(n, dtype=np.float64)
    cum_pv = 0.0
    cum_v = 0.0
    prev_d = -1
    for i in range(n):
        d_id = int(times[i]) // 86400
        if d_id != prev_d:
            cum_pv = 0.0
            cum_v = 0.0
            prev_d = d_id
        tp_v = (float(highs[i]) + float(lows[i]) + float(closes[i])) / 3.0
        cum_pv += tp_v * float(vols[i])
        cum_v += float(vols[i])
        vwap[i] = cum_pv / max(cum_v, 1e-9)

    emitted_raw: list[dict[str, Any]] = []
    last_signal_idx = -999
    last_dir = 0

    for t in range(20, n):
        if (t - last_signal_idx) < min_gap_bars:
            continue

        c = float(closes[t])
        sd = int(st_dir[t])
        sd_prev = int(st_dir[t - 1])
        ef = float(ema_fast[t])
        es = float(ema_slow[t])
        ef_prev = float(ema_fast[t - 1])
        es_prev = float(ema_slow[t - 1])
        r_v = float(rsi14[t])
        adx_v = float(adx14[t])
        chop_v = float(chop14[t])
        m_hist = float(macd_line[t] - macd_sig[t])
        m_hist_prev = float(macd_line[t - 1] - macd_sig[t - 1])

        chosen_dir: int = 0
        score = 0.0
        combo_label = ""

        if mode == "PRO":
            # Institutional Pro multi-pillar trigger (strictly causal at `t`)
            st_flip_up = sd == 1 and sd_prev == -1
            st_flip_dn = sd == -1 and sd_prev == 1
            ema_cross_up = ef > es and ef_prev <= es_prev
            ema_cross_dn = ef < es and ef_prev >= es_prev
            vwap_up = c >= float(vwap[t])
            vwap_dn = c <= float(vwap[t])

            if (st_flip_up or (ema_cross_up and sd == 1)) and adx_v >= 15.5 and chop_v <= 63.0 and r_v <= 74.0:
                chosen_dir = 1
                score = min(94.0, 60.0 + (8.0 if vwap_up else 0.0) + (7.0 if c >= float(ema_macro[t]) else 0.0) + min(12.0, (adx_v - 15.0) * 0.6))
                combo_label = "Pro Kurumsal: Supertrend + EMA Kırılımı + ADX/VWAP Onayı"
            elif (st_flip_dn or (ema_cross_dn and sd == -1)) and adx_v >= 15.5 and chop_v <= 63.0 and r_v >= 26.0:
                chosen_dir = -1
                score = min(94.0, 60.0 + (8.0 if vwap_dn else 0.0) + (7.0 if c <= float(ema_macro[t]) else 0.0) + min(12.0, (adx_v - 15.0) * 0.6))
                combo_label = "Pro Kurumsal: Supertrend + EMA Kırılımı + ADX/VWAP Onayı"
        else:
            # Personal Indicator Combination trigger (strictly causal at `t`)
            st_flip_up = sd == 1 and sd_prev == -1
            st_flip_dn = sd == -1 and sd_prev == 1
            macd_turn_up = m_hist > 0 and m_hist_prev <= 0 and sd == 1 and ef >= es
            macd_turn_dn = m_hist < 0 and m_hist_prev >= 0 and sd == -1 and ef <= es

            if (st_flip_up or macd_turn_up) and r_v <= 75.0 and chop_v <= 64.0:
                if st_flip_up or last_dir != 1 or (t - last_signal_idx) >= min_gap_bars * 2:
                    chosen_dir = 1
                    score = min(92.0, 58.0 + (9.0 if ef > es else 0.0) + (7.0 if r_v > 51.0 else 0.0) + (6.0 if adx_v >= 18.0 else 0.0))
                    combo_label = (
                        f"Supertrend ({st_period},{st_mult}) Dönüşü + EMA {ema_fast_p}/{ema_slow_p} + RSI ({r_v:.0f})"
                        if st_flip_up
                        else f"MACD Momentum Kesişimi + Supertrend + EMA {ema_fast_p}/{ema_slow_p}"
                    )
            elif (st_flip_dn or macd_turn_dn) and r_v >= 25.0 and chop_v <= 64.0:
                if st_flip_dn or last_dir != -1 or (t - last_signal_idx) >= min_gap_bars * 2:
                    chosen_dir = -1
                    score = min(92.0, 58.0 + (9.0 if ef < es else 0.0) + (7.0 if r_v < 49.0 else 0.0) + (6.0 if adx_v >= 18.0 else 0.0))
                    combo_label = (
                        f"Supertrend ({st_period},{st_mult}) Dönüşü + EMA {ema_fast_p}/{ema_slow_p} + RSI ({r_v:.0f})"
                        if st_flip_dn
                        else f"MACD Momentum Kesişimi + Supertrend + EMA {ema_fast_p}/{ema_slow_p}"
                    )

        if chosen_dir == 0:
            continue

        atr_v = max(float(atr14[t]), spec.pip_size * 4.0, c * 0.0007)
        sl_dist = atr_v * sl_atr_mult
        tp1_dist = sl_dist * tp1_rr_mult
        tp2_dist = sl_dist * tp2_rr_mult

        sl_px = round(c - chosen_dir * sl_dist, spec.decimals)
        tp1_px = round(c + chosen_dir * tp1_dist, spec.decimals)
        tp2_px = round(c + chosen_dir * tp2_dist, spec.decimals)

        emitted_raw.append(
            {
                "bar_idx": t,
                "bar_ts": int(times[t]),
                "direction": "BUY" if chosen_dir == 1 else "SELL",
                "dir_int": chosen_dir,
                "entry_price": round(c, spec.decimals),
                "sl_price": sl_px,
                "tp1_price": tp1_px,
                "tp2_price": tp2_px,
                "sl_dist": sl_dist,
                "tp1_dist": tp1_dist,
                "score": round(score, 1),
                "combo_label_tr": combo_label,
            }
        )
        last_signal_idx = t
        last_dir = chosen_dir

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
            cur_c = float(closes[-1])
            realized_r = round(((cur_c - float(sig["entry_price"])) * d_int) / sl_dist, 2)

        sig_id = f"shl-{spec.symbol.replace('/', '')}-{timeframe}-{mode}-{sig['bar_ts']}"
        final_signals.append(
            {
                "id": sig_id,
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

    return {
        "signals": final_signals,
        "scorecard": {
            "total": len(final_signals),
            "wins": wins,
            "losses": losses,
            "open_count": open_cnt,
            "win_rate_pct": wr,
        },
    }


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
    await ensure_signal_ledger_table()
    now = _now_iso()
    conn = await aiosqlite.connect(str(_brain_db_path()), timeout=15.0)
    conn.row_factory = aiosqlite.Row
    try:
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
            # Only transition OPEN rows to resolved TP_HIT / SL_HIT; never delete or alter entry/direction!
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
            await conn.commit()

        cur = await conn.execute(
            """
            SELECT * FROM signal_history_ledger
            WHERE symbol = ? AND timeframe = ? AND mode = ? AND bar_ts >= ?
            ORDER BY bar_ts ASC
            """,
            (symbol, timeframe, mode, int(window_start_ts)),
        )
        rows = await cur.fetchall()
    finally:
        await conn.close()

    out: list[dict[str, Any]] = []
    for r in rows:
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


@router.get("/history")
async def get_immutable_signals_history(
    symbol: str = Query("XAUUSD"),
    timeframe: str = Query("15m"),
    range_key: str = Query("1H", alias="range"),
    mode: Literal["PRO", "PERSONAL"] = Query("PERSONAL"),
) -> dict[str, Any]:
    from app.market.providers.base import normalize_timeframe

    norm_tf = normalize_timeframe(timeframe, default="15m")
    spec = get_instrument(symbol)
    hist_pack = await load_deep_chart_history(
        symbol=spec.symbol,
        timeframe=norm_tf,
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
    # Only signals fired AND resolved on REAL provider bars enter the append-only immutable ledger.
    # Signals on display-only synthetic continuity bars are returned flagged (`synthetic: True`) and
    # never persisted, so a later real-data load can never be contradicted by a frozen fake signal.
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
            # resolved on a synthetic bar -> keep it OPEN in the ledger until real bars resolve it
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

    wins = sum(1 for s in merged_signals if s["outcome"] == "TP_HIT")
    losses = sum(1 for s in merged_signals if s["outcome"] == "SL_HIT")
    open_cnt = sum(1 for s in merged_signals if s["outcome"] == "OPEN")
    closed_cnt = wins + losses

    return {
        "symbol": spec.symbol,
        "requested_timeframe": timeframe,
        "effective_timeframe": eff_tf,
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
        "signals": merged_signals,
    }
