"""
Bayesian Rolling Self-Adaptive Specialist Weighting Engine for NOVA (`adaptive_weights.py`).

Combines two strictly causal, version-scoped evidence streams in `qe_nova_signals.db`:
  1. Realized `/test` paper-trade outcomes (`nova_paper_trade_outcomes`, `closed_ts <= ref_ts`, weight `1.5x` per fill)
  2. Resolved OHLCV signal-ledger outcomes (`nova_signal_ledger`, `resolved_ts <= ref_ts`, weight `1.0x`)

Deduplication & Causality Guarantees:
  * Deduplicates on `(symbol, timeframe, signal_bar_ts)` so a signal bar executed in `/test` uses the actual realized
    paper fill rather than double-counting both the bar simulation and the paper fill.
  * Shrinkage prior (`prior_n = 10`, `prior_wr = 58%`, `prior_exp_r = +0.25R`) prevents small-sample overreaction.
  * Strictly ignores any outcome whose completion timestamp (`closed_ts` / `resolved_ts`) exceeds `ref_ts` (`lookahead = 0`).
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

from app.nova import NOVA_ENGINE_VERSION
from app.nova.ledger import _connect_ledger_sync
from app.nova.paper_learning import load_causal_paper_outcomes_sync

PRIOR_TRADES = 10.0
PRIOR_WIN_RATE = 0.58
PRIOR_EXP_R = 0.25
PAPER_OUTCOME_OBS_WEIGHT = 1.50

# V8 trailing OOS circuit-breaker
QUARANTINE_MIN_N = 8  # resolved post-cutoff signals before a starter can be judged
QUARANTINE_PF = 0.85  # trailing OOS profit factor below this demotes a starter to reserve
QUARANTINE_TRAIL = 12  # trailing window for the break-even win-rate test
QUARANTINE_RELEASE_PF = 1.05  # a demoted specialist is released once its trailing window recovers above this
PROMOTE_MIN_PF = 1.05  # a reserve can be promoted only with OOS PF >= this, positive expectancy and >= MIN_N


def _pf(rs: list[float]) -> float:
    gw = sum(r for r in rs if r > 0)
    gl = -sum(r for r in rs if r < 0)
    return gw / gl if gl > 1e-12 else (9.99 if gw > 0 else 0.0)


def compute_oos_quarantine(
    rows: list[tuple[str, str, str, float, int]],
    *,
    cutoff_ts: int,
    ref_ts: Optional[int] = None,
) -> dict[str, dict[str, Any]]:
    """
    Strictly causal trailing-OOS circuit breaker.

    `rows` = (symbol, timeframe, specialist, realized_r, resolved_ts) of resolved signals. Only signals that resolved
    after the calibration cutoff and at or before `ref_ts` count (lookahead = 0). Returns per `"SYMBOL|TF"`:
      {"demote": {SPEC: [[start_ts, end_ts_or_0], ...]}, "promote": {SPEC: [[eligible_from_ts, exp_r], ...]}}
    A starter whose trailing OOS PF (>= QUARANTINE_MIN_N results) drops below QUARANTINE_PF, or whose last
    QUARANTINE_TRAIL results win less often than its break-even rate, is demoted from the resolve time of the result
    that tripped the breaker; it is released when the trailing window recovers. The engine applies each state only to
    bars that close after that timestamp.
    """
    by_key: dict[tuple[str, str, str], list[tuple[int, float]]] = defaultdict(list)
    for sym, tf, sp, r, res_ts in rows:
        if res_ts is None or int(res_ts) < int(cutoff_ts):
            continue
        if ref_ts is not None and int(res_ts) > int(ref_ts):
            continue
        by_key[(str(sym), str(tf), str(sp).upper())].append((int(res_ts), float(r)))
    out: dict[str, dict[str, Any]] = {}
    for (sym, tf, sp), ev in by_key.items():
        ev.sort()
        slot = out.setdefault(f"{sym}|{tf}", {"demote": {}, "promote": {}})
        rs: list[float] = []
        demoted_since = 0
        spans: list[list[int]] = []
        promo: list[list[float]] = []
        for ts, r in ev:
            rs.append(r)
            if len(rs) < QUARANTINE_MIN_N:
                continue
            trail = rs[-QUARANTINE_TRAIL:]
            wins = [x for x in trail if x > 0]
            losses = [-x for x in trail if x < 0]
            avg_w = sum(wins) / len(wins) if wins else 0.0
            avg_l = sum(losses) / len(losses) if losses else 0.0
            be_wr = avg_l / (avg_w + avg_l) if (avg_w + avg_l) > 1e-12 else 0.5
            wr = len(wins) / len(trail)
            bad = _pf(rs) < QUARANTINE_PF or (len(trail) >= QUARANTINE_TRAIL and wr < be_wr)
            if not demoted_since and bad:
                demoted_since = ts
            elif demoted_since and _pf(trail) >= QUARANTINE_RELEASE_PF and not bad:
                spans.append([demoted_since, ts])
                demoted_since = 0
            exp = sum(rs) / len(rs)
            if _pf(rs) >= PROMOTE_MIN_PF and exp > 0 and not demoted_since:
                promo.append([float(ts), round(exp, 4)])
        if demoted_since:
            spans.append([demoted_since, 0])
        if spans:
            slot["demote"][sp] = spans
        if promo:
            slot["promote"][sp] = promo
    return out


def quarantine_role_at(qslot: Optional[dict[str, Any]], spec: str, role: str, bar_close_ts: float, has_demoted: bool) -> str:
    """Effective role of one specialist at a bar that closes at `bar_close_ts` (states only after their timestamp)."""
    if not qslot:
        return role
    sp = str(spec).upper()
    if role == "starter":
        for a, b in qslot.get("demote", {}).get(sp, []):
            if a < bar_close_ts and (b == 0 or bar_close_ts <= b):
                return "reserve"
        return role
    if role == "reserve" and has_demoted:
        best = None
        for ts, exp in qslot.get("promote", {}).get(sp, []):
            if ts < bar_close_ts:
                best = exp
        if best is not None and best > 0:
            return "starter"
    return role


def slot_has_demoted_at(qslot: Optional[dict[str, Any]], bar_close_ts: float) -> bool:
    if not qslot:
        return False
    for spans in qslot.get("demote", {}).values():
        for a, b in spans:
            if a < bar_close_ts and (b == 0 or bar_close_ts <= b):
                return True
    return False


def _clamp_weight(w: float) -> float:
    return round(max(0.65, min(1.35, w)), 3)


def _compute_shrunk_weight(items: list[tuple[float, float, bool]]) -> dict[str, Any]:
    """
    `items`: list of `(realized_r, obs_weight, is_paper_fill)`.
    """
    n = len(items)
    paper_n = sum(1 for _, _, is_p in items if is_p)
    if n == 0:
        return {
            "trades": 0,
            "paper_trades": 0,
            "win_rate_pct": round(PRIOR_WIN_RATE * 100.0, 1),
            "expectancy_r": PRIOR_EXP_R,
            "weight": 1.0,
            "status_tr": "⚖️ Dengeli",
        }
    eff_n = sum(w for _, w, _ in items)
    eff_wins = sum(w for r, w, _ in items if r > 0.0)
    eff_sum_r = sum(r * w for r, w, _ in items)
    raw_wins = sum(1 for r, _, _ in items if r > 0.0)
    raw_sum_r = sum(r for r, _, _ in items)

    post_wr = (eff_wins + PRIOR_TRADES * PRIOR_WIN_RATE) / (eff_n + PRIOR_TRADES)
    post_exp = (eff_sum_r + PRIOR_TRADES * PRIOR_EXP_R) / (eff_n + PRIOR_TRADES)
    raw_w = 1.0 + (post_wr - PRIOR_WIN_RATE) * 0.95 + (post_exp - PRIOR_EXP_R) * 0.30
    w = _clamp_weight(raw_w)

    if eff_n >= 4.0 and w >= 1.10:
        status_tr = "🔥 Formda"
    elif eff_n >= 5.5 and w <= 0.85:
        status_tr = "❄️ Soğuma Koruması"
    else:
        status_tr = "⚖️ Dengeli"

    return {
        "trades": n,
        "paper_trades": paper_n,
        "effective_obs": round(eff_n, 2),
        "win_rate_pct": round(100.0 * raw_wins / n, 1),
        "expectancy_r": round(raw_sum_r / n, 3),
        "posterior_wr_pct": round(post_wr * 100.0, 1),
        "weight": w,
        "status_tr": status_tr,
    }


def compute_adaptive_specialist_weights_sync(
    *,
    db_path: Optional[Path] = None,
    ref_ts: Optional[int] = None,
    window_trades: int = 48,
    max_scan_rows: int = 1600,
    engine_version: str = NOVA_ENGINE_VERSION,
    calibration_cutoff_ts: int = 0,
) -> dict[str, Any]:
    """
    Returns adaptive weight lookup dictionaries keyed by:
      - `by_pair_tf_spec`: `"<SYMBOL>|<TF>|<SPECIALIST>" -> dict`
      - `by_tf_spec`: `"<TF>|<SPECIALIST>" -> dict`
      - `by_spec`: `"<SPECIALIST>" -> dict`
    """
    paper_rows = load_causal_paper_outcomes_sync(
        ref_ts=ref_ts,
        engine_version=engine_version,
        limit=max_scan_rows,
        db_path=db_path,
    )

    conn = _connect_ledger_sync(db_path)
    try:
        ledger_rows = conn.execute(
            """
            SELECT symbol, timeframe, specialist, outcome, realized_r, resolved_ts, bar_ts
            FROM nova_signal_ledger
            WHERE outcome IN ('TP_HIT', 'SL_HIT')
            ORDER BY bar_ts DESC
            LIMIT ?
            """,
            (int(max_scan_rows),),
        ).fetchall()
    except Exception:
        ledger_rows = []
    finally:
        conn.close()

    # Merge chronologically (newest first for rolling window_trades) while deduplicating `(symbol, tf, bar_ts)`
    # in favor of actual `/test` paper fills (`is_paper = True`).
    paper_seen_bars: set[tuple[str, str, int]] = set()
    unified_events: list[tuple[int, str, str, str, float, float, bool]] = []

    for p in paper_rows:
        sym = str(p["symbol"])
        tf = str(p["timeframe"])
        b_ts = int(p["signal_bar_ts"])
        c_ts = int(p["closed_ts"])
        if ref_ts is not None and c_ts > int(ref_ts):
            continue
        paper_seen_bars.add((sym, tf, b_ts))
        val_r = float(p["realized_r"])
        specs = [str(s).strip().upper() for s in (p.get("confirmed_specialists") or []) if str(s).strip()]
        lead_sp = str(p["specialist"]).strip().upper()
        if lead_sp and lead_sp not in specs:
            specs.insert(0, lead_sp)
        for idx_sp, sp_code in enumerate(specs):
            # Lead specialist gets full 1.5x real-fill observation weight; co-voters get 0.9x
            obs_w = PAPER_OUTCOME_OBS_WEIGHT if idx_sp == 0 else 0.90
            unified_events.append((c_ts, sym, tf, sp_code, val_r, obs_w, True))

    ledger_used = 0
    for r in ledger_rows:
        res_ts = r["resolved_ts"]
        bar_ts = int(r["bar_ts"])
        eff_resolved = int(res_ts) if res_ts is not None else bar_ts
        if ref_ts is not None and eff_resolved > int(ref_ts):
            continue
        sym = str(r["symbol"])
        tf = str(r["timeframe"])
        if (sym, tf, bar_ts) in paper_seen_bars:
            continue
        sp = str(r["specialist"]).upper()
        val_r = float(r["realized_r"])
        unified_events.append((eff_resolved, sym, tf, sp, val_r, 1.0, False))
        ledger_used += 1

    unified_events.sort(key=lambda z: -z[0])

    pair_tf_buckets: dict[str, list[tuple[float, float, bool]]] = defaultdict(list)
    tf_buckets: dict[str, list[tuple[float, float, bool]]] = defaultdict(list)
    spec_buckets: dict[str, list[tuple[float, float, bool]]] = defaultdict(list)

    for _cts, sym, tf, sp, val_r, obs_w, is_p in unified_events:
        item = (val_r, obs_w, is_p)
        k_ptf = f"{sym}|{tf}|{sp}"
        if len(pair_tf_buckets[k_ptf]) < window_trades:
            pair_tf_buckets[k_ptf].append(item)

        k_tf = f"{tf}|{sp}"
        if len(tf_buckets[k_tf]) < window_trades:
            tf_buckets[k_tf].append(item)

        if len(spec_buckets[sp]) < window_trades:
            spec_buckets[sp].append(item)

    by_pair_tf_spec = {k: _compute_shrunk_weight(v) for k, v in pair_tf_buckets.items()}
    by_tf_spec = {k: _compute_shrunk_weight(v) for k, v in tf_buckets.items()}
    by_spec = {k: _compute_shrunk_weight(v) for k, v in spec_buckets.items()}

    quarantine: dict[str, Any] = {}
    if calibration_cutoff_ts:
        conn = _connect_ledger_sync(db_path)
        try:
            q_rows = conn.execute(
                """
                SELECT symbol, timeframe, specialist, realized_r, resolved_ts
                FROM nova_signal_ledger
                WHERE outcome IN ('TP_HIT', 'SL_HIT') AND resolved_ts IS NOT NULL AND resolved_ts >= ?
                """,
                (int(calibration_cutoff_ts),),
            ).fetchall()
        except Exception:
            q_rows = []
        finally:
            conn.close()
        quarantine = compute_oos_quarantine(
            [(r["symbol"], r["timeframe"], r["specialist"], float(r["realized_r"]), int(r["resolved_ts"])) for r in q_rows],
            cutoff_ts=int(calibration_cutoff_ts),
            ref_ts=ref_ts,
        )

    return {
        "quarantine": quarantine,
        "window_trades": window_trades,
        "paper_outcomes_sampled": len(paper_rows),
        "ledger_outcomes_sampled": ledger_used,
        "total_resolved_sampled": sum(len(v) for v in spec_buckets.values()),
        "by_pair_tf_spec": by_pair_tf_spec,
        "by_tf_spec": by_tf_spec,
        "by_spec": by_spec,
    }


def resolve_specialist_weight(
    weights_pack: Optional[dict[str, Any]],
    symbol: str,
    timeframe: str,
    family: str,
) -> tuple[float, str]:
    """Blends pair-specific (60%) and timeframe-wide (40%) shrunk Bayesian weights cleanly."""
    if not weights_pack:
        return 1.0, "⚖️ Dengeli"
    fam_u = str(family or "").upper()
    ptf = (weights_pack.get("by_pair_tf_spec") or {}).get(f"{symbol}|{timeframe}|{fam_u}")
    tfw = (weights_pack.get("by_tf_spec") or {}).get(f"{timeframe}|{fam_u}")
    spw = (weights_pack.get("by_spec") or {}).get(fam_u)

    if ptf and ptf["trades"] >= 3 and tfw:
        w = _clamp_weight(0.60 * float(ptf["weight"]) + 0.40 * float(tfw["weight"]))
        st = ptf["status_tr"] if ptf["trades"] >= 5 else tfw["status_tr"]
        return w, st
    if ptf and ptf.get("paper_trades", 0) >= 1 and tfw:
        w = _clamp_weight(0.65 * float(ptf["weight"]) + 0.35 * float(tfw["weight"]))
        return w, str(ptf["status_tr"])
    if tfw and tfw["trades"] >= 3:
        return float(tfw["weight"]), str(tfw["status_tr"])
    if ptf and ptf["trades"] >= 1:
        return float(ptf["weight"]), str(ptf["status_tr"])
    if spw and spw["trades"] >= 3:
        return float(spw["weight"]), str(spw["status_tr"])
    return 1.0, "⚖️ Dengeli"
