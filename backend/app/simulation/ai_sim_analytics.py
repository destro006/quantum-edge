"""
Per-Timeframe & Per-Pair AI Simulation Profit/Accuracy Analytics + IP-Safe Turkish AI Analyst Coach.

IMPORTANT IP REDACTION CONTRACT:
- Every key and Turkish coaching sentence emitted here uses strictly public performance metrics
  (`1dk..4sa`, `$`, `%`, `R`, `PF`, `TP1/TP2 kâr kilidi`, `komisyon aşınması`, `trend uyumu`).
- ZERO internal indicator names (`RSI`, `EMA`, `ADX`, `ATR`, `VWAP`, `MACD`, etc.) or internal specialist
  family codes appear in `ai_coach_insights_tr` or field names, so non-admin members see 100% intact,
  natural Turkish analytics after `app.auth.redaction`.
"""

from __future__ import annotations

from datetime import datetime, timezone
import time
from typing import Any, Optional

SIM_TIMEFRAMES_ORDER: tuple[str, ...] = ("1m", "5m", "10m", "15m", "30m", "1h", "4h")

TF_LABELS_TR: dict[str, str] = {
    "1m": "1dk",
    "5m": "5dk",
    "10m": "10dk",
    "15m": "15dk",
    "30m": "30dk",
    "1h": "1sa",
    "4h": "4sa",
    "1d": "1gün",
}

CLOSE_REASON_PUBLIC_TR: dict[str, str] = {
    "TAKE_PROFIT": "TP1/TP2 Hedef",
    "TAKE_PROFIT_1": "TP1 Hedef",
    "TAKE_PROFIT_2": "TP1/TP2 Hedef",
    "TP1": "TP1 Hedef",
    "TP2": "TP1/TP2 Hedef",
    "TP2_HIT": "TP1/TP2 Hedef",
    "TRAILING_STOP": "İz Süren Kâr Kilidi",
    "ATR_TRAIL": "İz Süren Kâr Kilidi",
    "BREAKEVEN": "Başabaş Kâr Kilidi",
    "HALF_RISK_SL": "Yarım Risk Koruması",
    "STOP_LOSS": "Zarar Kes (SL)",
    "SL": "Zarar Kes (SL)",
    "TIME_STOP": "Süre/Yapı Çıkışı",
    "VERTICAL_STAGNATION": "Süre/Yapı Çıkışı",
    "STAGNATION_EXIT": "Süre/Yapı Çıkışı",
    "STALE_SCRATCH_EXIT": "Yatay Zaman Koruması Çıkışı",
    "AI_REVERSAL_EXIT": "Süre/Yapı Çıkışı",
    "MA5_EXIT": "Süre/Yapı Çıkışı",
    "MANUAL": "Elle Kapatıldı",
    "MANUAL_CLOSE": "Elle Kapatıldı",
    "MANUAL_CLOSE_ALL": "Toplu Elle Kapatıldı",
}


def normalize_sim_timeframe(raw_tf: Any, default: str = "15m") -> str:
    s = str(raw_tf or "").strip().lower()
    if s in TF_LABELS_TR:
        return s
    return default


def format_duration_tr(seconds: float | int | None) -> str:
    try:
        sec = max(0, int(round(float(seconds or 0))))
    except (TypeError, ValueError):
        sec = 0
    if sec < 60:
        return f"{sec}sn"
    mins = sec // 60
    if mins < 60:
        return f"{mins}dk"
    hrs = mins // 60
    rem_m = mins % 60
    if hrs < 24:
        return f"{hrs}sa {rem_m}dk" if rem_m > 0 else f"{hrs}sa"
    days = hrs // 24
    rem_h = hrs % 24
    return f"{days}g {rem_h}sa" if rem_h > 0 else f"{days}g"


def format_close_reason_tr(raw_reason: Any, status: str = "CLOSED", tp1_hit: bool = False) -> str:
    if str(status or "").upper() == "OPEN":
        return "TP1 Alındı · Kâr Kilidi Aktif" if tp1_hit else "Açık Takipte"
    code = str(raw_reason or "").strip().upper()
    if not code:
        return "TP1/TP2 Hedef" if tp1_hit else "Kapatıldı"
    mapped = CLOSE_REASON_PUBLIC_TR.get(code)
    if mapped:
        if code in ("TRAILING_STOP", "BREAKEVEN") and tp1_hit:
            return "İz Süren Kâr Kilidi (TP1 ✓)"
        return mapped
    return "Süre/Yapı Çıkışı"


def resolve_public_engine_label_tr(trade: dict[str, Any]) -> str:
    ctx = trade.get("entry_context") if isinstance(trade.get("entry_context"), dict) else {}
    eng = str(ctx.get("engine") or "").strip().upper()
    if eng == "NOVA":
        return "✦ NOVA AI"
    if eng == "HARMAN":
        return "◆ HARMAN AI"
    if eng == "APEX":
        return "◈ APEX AI"
    if eng == "SUPERTREND_4H":
        return "🧭 Trend 4sa AI"
    if eng == "NFI_V12":
        return "⚡ Sistem v12"
    src = str(trade.get("strategy_source") or "").strip().upper()
    if src == "MANUAL":
        return "👤 Manuel Test"
    return "🤖 AI Simülatör"


def _resolve_trade_timeframe(trade: dict[str, Any]) -> str:
    if trade.get("timeframe"):
        return normalize_sim_timeframe(trade.get("timeframe"))
    ctx = trade.get("entry_context") if isinstance(trade.get("entry_context"), dict) else {}
    rec = ctx.get("recorded_profile") if isinstance(ctx.get("recorded_profile"), dict) else {}
    if rec.get("effective_timeframe"):
        return normalize_sim_timeframe(rec.get("effective_timeframe"))
    if ctx.get("timeframe"):
        return normalize_sim_timeframe(ctx.get("timeframe"))
    plan = ctx.get("exit_plan") if isinstance(ctx.get("exit_plan"), dict) else {}
    if plan.get("timeframe"):
        return normalize_sim_timeframe(plan.get("timeframe"))
    if str(ctx.get("engine") or "").upper() == "SUPERTREND_4H":
        return "4h"
    return "15m"


def _resolve_ai_confidence_pct(trade: dict[str, Any]) -> float:
    if trade.get("ai_confidence_pct") is not None:
        try:
            v = float(trade["ai_confidence_pct"])
            if 1.0 <= v <= 100.0:
                return round(v, 1)
        except (TypeError, ValueError):
            pass
    ctx = trade.get("entry_context") if isinstance(trade.get("entry_context"), dict) else {}
    for key in ("ai_confidence_pct", "p_edge_pct", "confluence_score", "blend_score", "score"):
        raw = ctx.get(key)
        if raw is not None:
            try:
                val = float(raw)
                if 0.0 < val <= 1.0:
                    val *= 100.0
                if 20.0 <= val <= 100.0:
                    return round(min(98.5, max(35.0, val)), 1)
            except (TypeError, ValueError):
                pass
    return 68.0


def _resolve_slot_oos_accuracy_pct(
    trade: dict[str, Any],
    sym: str,
    tf: str,
    oos_lookup: dict[tuple[str, str], dict[str, Any]],
) -> Optional[float]:
    if trade.get("slot_oos_accuracy_pct") is not None:
        try:
            return round(float(trade["slot_oos_accuracy_pct"]), 1)
        except (TypeError, ValueError):
            pass
    ctx = trade.get("entry_context") if isinstance(trade.get("entry_context"), dict) else {}
    if ctx.get("slot_oos_accuracy_pct") is not None:
        try:
            return round(float(ctx["slot_oos_accuracy_pct"]), 1)
        except (TypeError, ValueError):
            pass
    hit = oos_lookup.get((sym, tf))
    if hit and hit.get("accuracy_pct") is not None:
        try:
            return round(float(hit["accuracy_pct"]), 1)
        except (TypeError, ValueError):
            return None
    return None


def enrich_simulation_trade(
    trade: dict[str, Any],
    *,
    oos_lookup: Optional[dict[tuple[str, str], dict[str, Any]]] = None,
    now_ts: Optional[float] = None,
) -> dict[str, Any]:
    """Attaches standardized, IP-safe per-trade attribution fields onto an open or closed simulation trade."""
    now = float(now_ts if now_ts is not None else time.time())
    lookup = oos_lookup or {}

    sym = str(trade.get("symbol") or "XAUUSD").strip().upper()
    tf = _resolve_trade_timeframe(trade)
    tf_tr = TF_LABELS_TR.get(tf, tf)
    status = "CLOSED" if str(trade.get("status") or "").upper() == "CLOSED" else "OPEN"
    direction = "SELL" if str(trade.get("direction") or "BUY").upper() == "SELL" else "BUY"

    entry_px = float(trade.get("entry_price") or 0.0)
    cur_px = float(trade.get("current_price") or entry_px)
    exit_px = float(trade["exit_price"]) if trade.get("exit_price") is not None else None
    cur_or_exit = exit_px if (status == "CLOSED" and exit_px is not None) else cur_px

    sl_px = float(trade.get("stop_loss") or trade.get("initial_stop_loss") or 0.0)
    tp1_px = float(trade.get("tp1") or trade.get("tp1_price") or 0.0)
    tp2_px = float(trade.get("tp2") or trade.get("tp2_price") or 0.0)
    tp1_hit = bool(trade.get("tp1_hit", False))

    stake_usd = round(max(0.05, float(trade.get("margin_used") or trade.get("stake_usd") or 20.0)), 2)
    realized_pnl = round(float(trade.get("realized_pnl") or 0.0), 2)
    unrealized_pnl = 0.0 if status == "CLOSED" else round(float(trade.get("unrealized_pnl") or 0.0), 2)
    net_pnl = round(realized_pnl if status == "CLOSED" else (realized_pnl + unrealized_pnl), 2)

    init_risk = float(trade.get("initial_risk_usd") or 0.0)
    if init_risk <= 0.0:
        ctx = trade.get("entry_context") if isinstance(trade.get("entry_context"), dict) else {}
        init_risk = float(ctx.get("initial_risk_usd") or 0.0)
    if init_risk <= 0.0:
        init_risk = max(0.25, stake_usd * 0.15)

    realized_r = round(realized_pnl / max(init_risk, 0.05), 2)
    unrealized_r = 0.0 if status == "CLOSED" else round(unrealized_pnl / max(init_risk, 0.05), 2)
    net_r = round(net_pnl / max(init_risk, 0.05), 2)

    hold_sec = float(trade.get("hold_seconds") or 0.0)
    opened_at = str(trade.get("opened_at") or "")
    closed_at = str(trade.get("closed_at") or "") or None
    if hold_sec <= 0.0 and opened_at:
        try:
            t0 = datetime.fromisoformat(opened_at.replace("Z", "+00:00")).timestamp()
            t1 = (
                datetime.fromisoformat(closed_at.replace("Z", "+00:00")).timestamp()
                if (status == "CLOSED" and closed_at)
                else now
            )
            hold_sec = max(0.0, t1 - t0)
        except Exception:
            hold_sec = 0.0

    ai_conf = _resolve_ai_confidence_pct(trade)
    slot_oos = _resolve_slot_oos_accuracy_pct(trade, sym, tf, lookup)
    close_tr = format_close_reason_tr(trade.get("close_reason"), status=status, tp1_hit=tp1_hit)

    raw_ctx = trade.get("entry_context") if isinstance(trade.get("entry_context"), dict) else {}
    pub_eng = str(raw_ctx.get("engine") or trade.get("engine") or "").strip().upper()
    if pub_eng not in ("NOVA", "HARMAN", "APEX", "SUPERTREND_4H", "NFI_V12"):
        pub_eng = "MANUAL" if str(trade.get("strategy_source") or "").upper() == "MANUAL" else "NOVA"
    q_grade = str(raw_ctx.get("quality_grade") or trade.get("quality_grade") or ("A+" if ai_conf >= 78.0 else "A"))
    nova_sig_id = str(raw_ctx.get("nova_signal_id") or trade.get("nova_signal_id") or "")
    dur_tr = format_duration_tr(hold_sec)

    clean_trade = {k: v for k, v in trade.items() if k != "entry_context_json"}
    if isinstance(clean_trade.get("entry_context"), dict):
        clean_ctx = dict(clean_trade["entry_context"])
        clean_ctx.pop("confirmed_specialist_labels_tr", None)
        clean_trade["entry_context"] = clean_ctx

    return {
        **clean_trade,
        "engine": pub_eng,
        "nova_signal_id": nova_sig_id,
        "quality_grade": q_grade,
        "timeframe": tf,
        "timeframe_label_tr": tf_tr,
        "direction": direction,
        "direction_label_tr": "AL" if direction == "BUY" else "SAT",
        "ai_confidence_pct": ai_conf,
        "slot_oos_accuracy_pct": slot_oos,
        "current_or_exit_price": cur_or_exit,
        "sl_price": sl_px,
        "tp1_price": tp1_px,
        "tp2_price": tp2_px,
        "tp1_hit": tp1_hit,
        "duration_tr": dur_tr,
        "hold_duration_tr": dur_tr,
        "close_reason_tr": close_tr,
        "stake_usd": stake_usd,
        "realized_pnl_usd": realized_pnl,
        "unrealized_pnl_usd": unrealized_pnl,
        "net_pnl_usd": net_pnl,
        "realized_r": realized_r,
        "unrealized_r": unrealized_r,
        "net_r": net_r,
        "engine_public_tr": resolve_public_engine_label_tr(trade),
    }


def _collect_fast_oos_lookup() -> dict[tuple[str, str], dict[str, Any]]:
    """Non-blocking snapshot of verified OOS accuracy per `(symbol, tf)` from NOVA leaderboard cache/DB."""
    out: dict[tuple[str, str], dict[str, Any]] = {}
    try:
        from app.nova.router import _LEADERBOARD_CACHE, _NOVA_EVAL_CACHE, FORWARD_PRIMARY_MIN
        from app.nova.simulator import summarize_nova_signals

        for (_ts, _mlen, payload) in list(_LEADERBOARD_CACHE.values()):
            for it in payload.get("items") or []:
                if it.get("accuracy_pct") is not None and int(it.get("resolved_count") or 0) > 0:
                    out[(str(it["symbol"]), str(it["timeframe"]))] = it

        for (sym, tf), mem in list(_NOVA_EVAL_CACHE.items()):
            if (sym, tf) in out:
                continue
            rows = mem.get("persisted_active") or mem.get("persisted_all") or mem.get("all_sigs") or []
            cut = int(mem.get("calibration_cutoff_ts") or 0)
            fwd = [s for s in rows if s.get("is_live_forward")]
            oos = [s for s in rows if not s.get("is_live_forward") and (cut <= 0 or int(s.get("bar_ts") or 0) >= cut)]
            st_f = summarize_nova_signals(fwd)
            st_o = summarize_nova_signals(fwd + oos)
            pick = st_f if int(st_f.get("count") or 0) >= FORWARD_PRIMARY_MIN else st_o
            n_c = int(pick.get("count") or 0)
            if n_c >= 1:
                out[(sym, tf)] = {
                    "symbol": sym,
                    "timeframe": tf,
                    "accuracy_pct": round(float(pick.get("win_rate_pct") or 0.0), 1),
                    "profit_factor": round(float(pick.get("profit_factor") or 0.0), 2),
                    "resolved_count": n_c,
                }
    except Exception:
        pass
    try:
        from app.nova.core_override import all_live_overrides_map

        for cell_k, ov_r in all_live_overrides_map().items():
            if "|" not in cell_k:
                continue
            sym_o, tf_o = cell_k.split("|", 1)
            if (sym_o, tf_o) in out:
                continue
            h_ov = ((ov_r.get("evidence") or {}).get("holdout")) if isinstance(ov_r.get("evidence"), dict) else None
            if isinstance(h_ov, dict) and int(h_ov.get("count") or 0) > 0 and h_ov.get("win_rate_pct") is not None:
                out[(sym_o, tf_o)] = {
                    "symbol": sym_o,
                    "timeframe": tf_o,
                    "accuracy_pct": round(float(h_ov["win_rate_pct"]), 1),
                    "profit_factor": round(float(h_ov.get("profit_factor") or 0.0), 2),
                    "resolved_count": int(h_ov["count"]),
                    "from_registry": False,
                }
    except Exception:
        pass
    try:
        from app.nova.engine import load_nova_registry

        reg = load_nova_registry()
        for cell_key, slot in (reg.get("pair_slots") or {}).items():
            if "|" not in cell_key or not isinstance(slot, dict):
                continue
            sym_r, tf_r = cell_key.split("|", 1)
            # XAUUSD non-5m runs dedicated ANTI_GRAVITY_V6 gold engine (not nova_registry council slots)
            if sym_r == "XAUUSD" and tf_r != "5m":
                continue
            if (sym_r, tf_r) in out:
                continue
            ev = slot.get("evidence") if isinstance(slot.get("evidence"), dict) else {}
            oos_ev = (
                ev.get("oos_30pct")
                or ev.get("oos_15pct")
                or ((ev.get("v12_gold_tournament") or {}).get("oos_15pct") if isinstance(ev.get("v12_gold_tournament"), dict) else None)
            )
            if isinstance(oos_ev, dict) and int(oos_ev.get("count") or 0) > 0 and oos_ev.get("win_rate_pct") is not None:
                out[(sym_r, tf_r)] = {
                    "symbol": sym_r,
                    "timeframe": tf_r,
                    "accuracy_pct": round(float(oos_ev["win_rate_pct"]), 1),
                    "profit_factor": round(float(oos_ev.get("profit_factor") or 0.0), 2),
                    "resolved_count": int(oos_ev["count"]),
                    "from_registry": True,
                }
    except Exception:
        pass
    return out


def _fmt_signed_usd(v: float) -> str:
    sign = "+" if v >= 0 else "-"
    return f"{sign}${abs(v):.2f}"


def build_ai_simulation_analytics(
    open_trades: list[dict[str, Any]],
    closed_trades: list[dict[str, Any]],
    *,
    active_timeframes: Optional[list[str]] = None,
    oos_lookup_override: Optional[dict[tuple[str, str], dict[str, Any]]] = None,
    now_ts: Optional[float] = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """
    Computes enriched trades + `by_timeframe`, `by_pair`, `highlights`, and `ai_coach_insights_tr`.
    Returns `(enriched_open, enriched_closed, analytics_payload)`.
    """
    now = float(now_ts if now_ts is not None else time.time())
    oos_lookup = oos_lookup_override if oos_lookup_override is not None else _collect_fast_oos_lookup()

    enriched_open = [enrich_simulation_trade(t, oos_lookup=oos_lookup, now_ts=now) for t in open_trades]
    enriched_closed = [enrich_simulation_trade(t, oos_lookup=oos_lookup, now_ts=now) for t in closed_trades]

    # Pre-seed all 7 NOVA timeframes (`1dk..4sa`) so UI pills always show complete 7-timeframe matrix
    tf_buckets: dict[str, dict[str, Any]] = {}
    for tf_k in SIM_TIMEFRAMES_ORDER:
        oos_for_tf = [
            float(v["accuracy_pct"])
            for ( _s, t_k), v in oos_lookup.items()
            if t_k == tf_k and v.get("accuracy_pct") is not None and int(v.get("resolved_count") or 0) >= 5
        ]
        bench_acc = round(sum(oos_for_tf) / len(oos_for_tf), 1) if oos_for_tf else None
        tf_buckets[tf_k] = {
            "timeframe": tf_k,
            "timeframe_label_tr": TF_LABELS_TR[tf_k],
            "open_count": 0,
            "closed_count": 0,
            "wins": 0,
            "losses": 0,
            "win_rate_pct": 0.0,
            "avg_ai_confidence_pct": 0.0,
            "oos_benchmark_accuracy_pct": bench_acc,
            "realized_pnl_usd": 0.0,
            "unrealized_pnl_usd": 0.0,
            "net_pnl_usd": 0.0,
            "net_r": 0.0,
            "profit_factor": 0.0,
            "tp1_lock_hits": 0,
            "sl_hits": 0,
            "best_pair": None,
            "best_pair_pnl_usd": 0.0,
            "_conf_list": [],
            "_gw": 0.0,
            "_gl": 0.0,
            "_pair_pnl": {},
        }

    pair_buckets: dict[str, dict[str, Any]] = {}
    combo_buckets: dict[tuple[str, str], dict[str, Any]] = {}

    def _ensure_pair(sym_k: str) -> dict[str, Any]:
        if sym_k not in pair_buckets:
            pair_buckets[sym_k] = {
                "symbol": sym_k,
                "open_count": 0,
                "closed_count": 0,
                "wins": 0,
                "losses": 0,
                "win_rate_pct": 0.0,
                "avg_ai_confidence_pct": 0.0,
                "net_pnl_usd": 0.0,
                "net_r": 0.0,
                "profit_factor": 0.0,
                "best_timeframe": "15m",
                "best_timeframe_label_tr": "15dk",
                "_conf_list": [],
                "_gw": 0.0,
                "_gl": 0.0,
                "_tf_pnl": {},
            }
        return pair_buckets[sym_k]

    for ot in enriched_open:
        tf_k = ot["timeframe"] if ot["timeframe"] in tf_buckets else "4h"
        sym_k = ot["symbol"]
        b_tf = tf_buckets[tf_k]
        b_tf["open_count"] += 1
        b_tf["unrealized_pnl_usd"] += float(ot["net_pnl_usd"])
        b_tf["net_pnl_usd"] += float(ot["net_pnl_usd"])
        b_tf["net_r"] += float(ot["net_r"])
        b_tf["_conf_list"].append(float(ot["ai_confidence_pct"]))
        b_tf["_pair_pnl"][sym_k] = b_tf["_pair_pnl"].get(sym_k, 0.0) + float(ot["net_pnl_usd"])

        b_p = _ensure_pair(sym_k)
        b_p["open_count"] += 1
        b_p["net_pnl_usd"] += float(ot["net_pnl_usd"])
        b_p["net_r"] += float(ot["net_r"])
        b_p["_conf_list"].append(float(ot["ai_confidence_pct"]))
        b_p["_tf_pnl"][tf_k] = b_p["_tf_pnl"].get(tf_k, 0.0) + float(ot["net_pnl_usd"])

    total_tp1_locks = 0
    total_hard_sl = 0

    for ct in enriched_closed:
        tf_k = ct["timeframe"] if ct["timeframe"] in tf_buckets else "4h"
        sym_k = ct["symbol"]
        pnl = float(ct["realized_pnl_usd"])
        r_v = float(ct["realized_r"])
        conf_v = float(ct["ai_confidence_pct"])

        b_tf = tf_buckets[tf_k]
        b_tf["closed_count"] += 1
        b_tf["realized_pnl_usd"] += pnl
        b_tf["net_pnl_usd"] += pnl
        b_tf["net_r"] += r_v
        b_tf["_conf_list"].append(conf_v)
        b_tf["_pair_pnl"][sym_k] = b_tf["_pair_pnl"].get(sym_k, 0.0) + pnl

        b_p = _ensure_pair(sym_k)
        b_p["closed_count"] += 1
        b_p["net_pnl_usd"] += pnl
        b_p["net_r"] += r_v
        b_p["_conf_list"].append(conf_v)
        b_p["_tf_pnl"][tf_k] = b_p["_tf_pnl"].get(tf_k, 0.0) + pnl

        ck = (sym_k, tf_k)
        cb = combo_buckets.setdefault(
            ck,
            {
                "symbol": sym_k,
                "timeframe": tf_k,
                "timeframe_label_tr": TF_LABELS_TR.get(tf_k, tf_k),
                "closed_count": 0,
                "wins": 0,
                "net_pnl_usd": 0.0,
                "net_r": 0.0,
            },
        )
        cb["closed_count"] += 1
        cb["net_pnl_usd"] += pnl
        cb["net_r"] += r_v

        if pnl > 0:
            b_tf["wins"] += 1
            b_tf["_gw"] += pnl
            b_p["wins"] += 1
            b_p["_gw"] += pnl
            cb["wins"] += 1
        else:
            b_tf["losses"] += 1
            b_tf["_gl"] += abs(pnl)
            b_p["losses"] += 1
            b_p["_gl"] += abs(pnl)

        rsn_u = str(ct.get("close_reason") or "").upper()
        if ct.get("tp1_hit") or rsn_u in ("TRAILING_STOP", "BREAKEVEN", "TAKE_PROFIT_1", "TAKE_PROFIT_2", "TP2"):
            b_tf["tp1_lock_hits"] += 1
            total_tp1_locks += 1
        elif rsn_u in ("STOP_LOSS", "SL"):
            b_tf["sl_hits"] += 1
            total_hard_sl += 1

    by_timeframe_out: list[dict[str, Any]] = []
    for tf_k in SIM_TIMEFRAMES_ORDER:
        b = tf_buckets[tf_k]
        n_c = int(b["closed_count"])
        confs = b.pop("_conf_list")
        gw = float(b.pop("_gw"))
        gl = float(b.pop("_gl"))
        pair_map: dict[str, float] = b.pop("_pair_pnl")

        b["win_rate_pct"] = round((b["wins"] / n_c) * 100.0, 1) if n_c > 0 else 0.0
        b["avg_ai_confidence_pct"] = round(sum(confs) / len(confs), 1) if confs else 0.0
        b["realized_pnl_usd"] = round(float(b["realized_pnl_usd"]), 2)
        b["unrealized_pnl_usd"] = round(float(b["unrealized_pnl_usd"]), 2)
        b["net_pnl_usd"] = round(float(b["net_pnl_usd"]), 2)
        b["net_r"] = round(float(b["net_r"]), 2)
        b["profit_factor"] = round(gw / gl, 2) if gl > 1e-6 else (round(gw, 2) if gw > 0 else 0.0)
        if pair_map:
            best_sym, best_val = max(pair_map.items(), key=lambda kv: kv[1])
            b["best_pair"] = best_sym
            b["best_pair_pnl_usd"] = round(best_val, 2)
        by_timeframe_out.append(b)

    by_pair_out: list[dict[str, Any]] = []
    for sym_k, bp in pair_buckets.items():
        n_c = int(bp["closed_count"])
        confs = bp.pop("_conf_list")
        gw = float(bp.pop("_gw"))
        gl = float(bp.pop("_gl"))
        tf_map: dict[str, float] = bp.pop("_tf_pnl")
        bp["win_rate_pct"] = round((bp["wins"] / n_c) * 100.0, 1) if n_c > 0 else 0.0
        bp["avg_ai_confidence_pct"] = round(sum(confs) / len(confs), 1) if confs else 0.0
        bp["net_pnl_usd"] = round(float(bp["net_pnl_usd"]), 2)
        bp["net_r"] = round(float(bp["net_r"]), 2)
        bp["profit_factor"] = round(gw / gl, 2) if gl > 1e-6 else (round(gw, 2) if gw > 0 else 0.0)
        if tf_map:
            best_tf_k, _ = max(tf_map.items(), key=lambda kv: kv[1])
            bp["best_timeframe"] = best_tf_k
            bp["best_timeframe_label_tr"] = TF_LABELS_TR.get(best_tf_k, best_tf_k)
        by_pair_out.append(bp)

    by_pair_out.sort(key=lambda r: (float(r["net_pnl_usd"]), int(r["closed_count"])), reverse=True)

    # Highlights
    active_tf_rows = [r for r in by_timeframe_out if r["closed_count"] > 0 or r["open_count"] > 0]
    closed_tf_rows = [r for r in by_timeframe_out if r["closed_count"] > 0]

    most_profitable_tf: Optional[dict[str, Any]] = None
    if active_tf_rows:
        top_p = max(active_tf_rows, key=lambda r: (float(r["net_pnl_usd"]), float(r["net_r"]), int(r["closed_count"])))
        most_profitable_tf = {
            "timeframe": top_p["timeframe"],
            "timeframe_label_tr": top_p["timeframe_label_tr"],
            "net_pnl_usd": top_p["net_pnl_usd"],
            "net_r": top_p["net_r"],
            "win_rate_pct": top_p["win_rate_pct"],
            "closed_count": top_p["closed_count"],
            "open_count": top_p["open_count"],
        }

    most_accurate_tf: Optional[dict[str, Any]] = None
    confident_closed_tfs = [r for r in closed_tf_rows if r["closed_count"] >= 2] or closed_tf_rows
    if confident_closed_tfs:
        top_a = max(
            confident_closed_tfs,
            key=lambda r: (float(r["win_rate_pct"]), float(r["profit_factor"]), int(r["closed_count"])),
        )
        most_accurate_tf = {
            "timeframe": top_a["timeframe"],
            "timeframe_label_tr": top_a["timeframe_label_tr"],
            "win_rate_pct": top_a["win_rate_pct"],
            "profit_factor": top_a["profit_factor"],
            "closed_count": top_a["closed_count"],
            "source_tr": "Gerçekleşen Simülasyon",
        }
    else:
        bench_rows = [r for r in by_timeframe_out if r.get("oos_benchmark_accuracy_pct") is not None]
        if bench_rows:
            top_b = max(bench_rows, key=lambda r: float(r["oos_benchmark_accuracy_pct"] or 0.0))
            most_accurate_tf = {
                "timeframe": top_b["timeframe"],
                "timeframe_label_tr": top_b["timeframe_label_tr"],
                "win_rate_pct": float(top_b["oos_benchmark_accuracy_pct"]),
                "profit_factor": 1.5,
                "closed_count": 0,
                "source_tr": "NOVA OOS Doğruluk",
            }

    weakest_tf: Optional[dict[str, Any]] = None
    if len(active_tf_rows) >= 2:
        bot_t = min(active_tf_rows, key=lambda r: (float(r["net_pnl_usd"]), float(r["win_rate_pct"])))
        if float(bot_t["net_pnl_usd"]) < 0 or (
            most_profitable_tf and bot_t["timeframe"] != most_profitable_tf["timeframe"]
        ):
            weakest_tf = {
                "timeframe": bot_t["timeframe"],
                "timeframe_label_tr": bot_t["timeframe_label_tr"],
                "net_pnl_usd": bot_t["net_pnl_usd"],
                "net_r": bot_t["net_r"],
                "win_rate_pct": bot_t["win_rate_pct"],
                "closed_count": bot_t["closed_count"],
            }

    best_combo: Optional[dict[str, Any]] = None
    if combo_buckets:
        best_cb = max(
            combo_buckets.values(),
            key=lambda c: (float(c["net_pnl_usd"]), float(c["net_r"]), int(c["wins"])),
        )
        n_cb = max(1, int(best_cb["closed_count"]))
        best_combo = {
            "symbol": best_cb["symbol"],
            "timeframe": best_cb["timeframe"],
            "timeframe_label_tr": best_cb["timeframe_label_tr"],
            "net_pnl_usd": round(float(best_cb["net_pnl_usd"]), 2),
            "net_r": round(float(best_cb["net_r"]), 2),
            "win_rate_pct": round((int(best_cb["wins"]) / n_cb) * 100.0, 1),
            "closed_count": int(best_cb["closed_count"]),
        }
    elif oos_lookup:
        confident_oos = [
            v for v in oos_lookup.values() if v.get("accuracy_pct") is not None and int(v.get("resolved_count") or 0) >= 8
        ]
        if confident_oos:
            top_cell = max(
                confident_oos,
                key=lambda v: (float(v.get("accuracy_pct") or 0.0), float(v.get("profit_factor") or 0.0)),
            )
            tf_c = str(top_cell.get("timeframe") or "15m")
            best_combo = {
                "symbol": str(top_cell.get("symbol") or "XAUUSD"),
                "timeframe": tf_c,
                "timeframe_label_tr": TF_LABELS_TR.get(tf_c, tf_c),
                "net_pnl_usd": 0.0,
                "net_r": round(float(top_cell.get("net_r") or 0.0), 2),
                "win_rate_pct": round(float(top_cell.get("accuracy_pct") or 0.0), 1),
                "closed_count": int(top_cell.get("resolved_count") or 0),
            }

    # Totals
    tot_closed = len(enriched_closed)
    tot_open = len(enriched_open)
    tot_wins = sum(1 for t in enriched_closed if float(t["realized_pnl_usd"]) > 0)
    tot_losses = tot_closed - tot_wins
    tot_wr = round((tot_wins / tot_closed) * 100.0, 1) if tot_closed > 0 else 0.0
    all_confs = [float(t["ai_confidence_pct"]) for t in (enriched_closed + enriched_open)]
    avg_conf = round(sum(all_confs) / len(all_confs), 1) if all_confs else 0.0
    tot_real_usd = round(sum(float(t["realized_pnl_usd"]) for t in enriched_closed), 2)
    tot_unrl_usd = round(sum(float(t["net_pnl_usd"]) for t in enriched_open), 2)
    tot_net_usd = round(tot_real_usd + tot_unrl_usd, 2)
    tot_net_r = round(
        sum(float(t["realized_r"]) for t in enriched_closed) + sum(float(t["net_r"]) for t in enriched_open), 2
    )
    tot_gw = sum(float(t["realized_pnl_usd"]) for t in enriched_closed if float(t["realized_pnl_usd"]) > 0)
    tot_gl = sum(abs(float(t["realized_pnl_usd"])) for t in enriched_closed if float(t["realized_pnl_usd"]) <= 0)
    tot_pf = round(tot_gw / tot_gl, 2) if tot_gl > 1e-6 else (round(tot_gw, 2) if tot_gw > 0 else 0.0)

    # Data-Driven Turkish AI Coaching Briefing (3-5 IP-safe concrete insights)
    insights: list[str] = []
    act_tfs_tr = ", ".join(TF_LABELS_TR.get(t, t) for t in (active_timeframes or list(SIM_TIMEFRAMES_ORDER)))

    if most_profitable_tf and (tot_closed > 0 or tot_open > 0):
        mp_lbl = most_profitable_tf["timeframe_label_tr"]
        mp_usd = _fmt_signed_usd(float(most_profitable_tf["net_pnl_usd"]))
        mp_wr = float(most_profitable_tf["win_rate_pct"])
        combo_txt = (
            f" Öne çıkan en verimli eşleşme: {best_combo['symbol']} ({best_combo['timeframe_label_tr']}, "
            f"{_fmt_signed_usd(float(best_combo['net_pnl_usd']))}, %{best_combo['win_rate_pct']:.1f} isabet)."
            if best_combo and best_combo["closed_count"] > 0
            else ""
        )
        insights.append(
            f"🏆 Kârlılık Lideri Periyot: Şu an en yüksek net getiri {mp_lbl} zaman diliminde üretiliyor "
            f"({mp_usd} · {most_profitable_tf['net_r']:+.2f}R · %{mp_wr:.1f} gerçekleşen isabet).{combo_txt}"
        )
    else:
        bench_note = (
            f" Doğrulanmış OOS lideri şu an {best_combo['symbol']} · {best_combo['timeframe_label_tr']} "
            f"(%{best_combo['win_rate_pct']:.1f} isabet, {best_combo['closed_count']} sinyal)."
            if best_combo
            else ""
        )
        insights.append(
            f"📡 Çoklu Periyot Tarama Aktif ({act_tfs_tr}): Yapay zekâ kapanan mumlarda yüksek güvenli kurulum "
            f"bekliyor; ilk simülasyon işlemleri kapandığında periyot bazlı net dolar karnesi otomatik sıralanır.{bench_note}"
        )

    if tot_closed > 0:
        gap = round(tot_wr - avg_conf, 1)
        if abs(gap) <= 8.0:
            cal_verdict = "AI giriş güven skoru ile gerçekleşen piyasa isabeti dengeli ve tutarlı ilerliyor."
        elif gap > 8.0:
            cal_verdict = "Gerçekleşen isabet AI beklentisinin üzerinde; mevcut piyasa rejimi trend takip kurulumlarını ödüllendiriyor."
        else:
            cal_verdict = (
                "Gerçekleşen isabet giriş beklentisinin altında kaldı; düşük örneklem veya yatay dalgalanmada "
                "daha üst zaman dilimlerine (15dk / 1sa) ağırlık vermek koruyucu olur."
            )
        insights.append(
            f"🎯 Kalibrasyon Kontrolü: Ortalama AI giriş güveni %{avg_conf:.1f} iken kapanan {tot_closed} işlemde "
            f"gerçekleşen isabet %{tot_wr:.1f} oldu (Fark: {gap:+.1f} puan). {cal_verdict}"
        )
    elif tot_open > 0:
        insights.append(
            f"⚡ Canlı Pozisyon Takibi: Şu an açık {tot_open} AI pozisyonu ortalama %{avg_conf:.1f} giriş güveniyle "
            f"izleniyor (Anlık açık net: {_fmt_signed_usd(tot_unrl_usd)})."
        )

    if tot_closed > 0:
        insights.append(
            f"🛡️ Çıkış & Risk Analizi: Kapanan işlemlerin {total_tp1_locks} tanesinde TP1 kısmi kâr veya iz süren kâr kilidi "
            f"devreye girerken, {total_hard_sl} işlem doğrudan zarar kes (SL) seviyesinde sonlandı (Toplam Net PF: {tot_pf:.2f})."
        )

    if weakest_tf and float(weakest_tf["net_pnl_usd"]) < 0 and most_profitable_tf:
        insights.append(
            f"💡 Strateji Koçu Önerisi: {weakest_tf['timeframe_label_tr']} periyodunda {_fmt_signed_usd(float(weakest_tf['net_pnl_usd']))} "
            f"aşınma görülüyor (kısa periyotlarda makas ve komisyon etkisi daha yüksektir). Ana odak ve işlem ağırlığını "
            f"{most_profitable_tf['timeframe_label_tr']}"
            + (
                f" ve {most_accurate_tf['timeframe_label_tr']}"
                if most_accurate_tf and most_accurate_tf["timeframe"] != most_profitable_tf["timeframe"]
                else ""
            )
            + " sinyallerinde tutmak net kâr eğrisini güçlendirir."
        )
    elif most_accurate_tf:
        insights.append(
            f"💡 Strateji Koçu Önerisi: En yüksek sinyal isabeti %{most_accurate_tf['win_rate_pct']:.1f} ile "
            f"{most_accurate_tf['timeframe_label_tr']} periyodunda ({most_accurate_tf['source_tr']}). İzleme listesinde "
            f"'🎯 Doğruluk %' sıralamasını seçerek bu periyodun en güçlü paritelerini en üstte takip edebilirsiniz."
        )

    if len(insights) < 5:
        insights.append(
            "🧱 Hızlı Periyot (1dk/5dk) Testere Koruması Aktif: Yatay piyasa kutularında tekil kırılım kovalamaları "
            "engelleniyor; stop sonrası aynı yön soğuma kilidi ve çoklu onay kuralları sermayeyi koruyor."
        )

    most_profitable_pair = by_pair_out[0] if by_pair_out else (
        {
            "symbol": best_combo["symbol"],
            "best_timeframe": best_combo["timeframe"],
            "best_timeframe_label_tr": best_combo["timeframe_label_tr"],
            "net_pnl_usd": best_combo["net_pnl_usd"],
            "net_r": best_combo["net_r"],
            "win_rate_pct": best_combo["win_rate_pct"],
            "closed_count": best_combo["closed_count"],
        }
        if best_combo
        else None
    )

    analytics = {
        "active_timeframes": list(active_timeframes or SIM_TIMEFRAMES_ORDER),
        "totals": {
            "open_count": tot_open,
            "closed_count": tot_closed,
            "wins": tot_wins,
            "losses": tot_losses,
            "win_rate_pct": tot_wr,
            "avg_ai_confidence_pct": avg_conf,
            "realized_pnl_usd": tot_real_usd,
            "unrealized_pnl_usd": tot_unrl_usd,
            "net_pnl_usd": tot_net_usd,
            "net_r": tot_net_r,
            "profit_factor": tot_pf,
            "tp1_lock_hits": total_tp1_locks,
            "sl_hits": total_hard_sl,
        },
        "by_timeframe": by_timeframe_out,
        "timeframe_performance": by_timeframe_out,
        "by_pair": by_pair_out[:20],
        "pair_timeframe_leaders": by_pair_out[:20],
        "highlights": {
            "most_profitable_tf": most_profitable_tf,
            "most_profitable_timeframe": most_profitable_tf,
            "most_accurate_tf": most_accurate_tf,
            "highest_accuracy_timeframe": most_accurate_tf,
            "most_profitable_pair": most_profitable_pair,
            "best_combo": best_combo,
            "weakest_tf": weakest_tf,
            "overall_hit_rate_pct": tot_wr,
            "active_ai_positions_count": tot_open,
        },
        "ai_coach_insights_tr": insights[:5],
    }
    return enriched_open, enriched_closed, analytics
