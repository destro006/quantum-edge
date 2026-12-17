"""
Bayesian Rolling Self-Adaptive Specialist Weighting Engine for NOVA V2 (`adaptive_weights.py`).

Reads strictly closed (`TP_HIT` / `SL_HIT`) signal outcomes from `qe_nova_signals.db` and computes
shrunk empirical-Bayes multipliers (`0.65x .. 1.35x`) per `(specialist, timeframe)` and `(symbol, timeframe, specialist)`.
  * Shrinkage prior (`prior_n = 10`, `prior_wr = 58%`, `prior_exp_r = +0.25R`) prevents overfitting on small samples.
  * Causal cutoff (`ref_ts`): ignores any trade whose `resolved_ts > ref_ts`, ensuring zero lookahead leak.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

from app.nova.ledger import _connect_ledger_sync

PRIOR_TRADES = 10.0
PRIOR_WIN_RATE = 0.58
PRIOR_EXP_R = 0.25


def _clamp_weight(w: float) -> float:
    return round(max(0.65, min(1.35, w)), 3)


def _compute_shrunk_weight(rs: list[float]) -> dict[str, Any]:
    n = len(rs)
    if n == 0:
        return {
            "trades": 0,
            "win_rate_pct": round(PRIOR_WIN_RATE * 100.0, 1),
            "expectancy_r": PRIOR_EXP_R,
            "weight": 1.0,
            "status_tr": "⚖️ Dengeli",
        }
    wins = sum(1 for r in rs if r > 0.0)
    sum_r = sum(rs)
    post_wr = (wins + PRIOR_TRADES * PRIOR_WIN_RATE) / (n + PRIOR_TRADES)
    post_exp = (sum_r + PRIOR_TRADES * PRIOR_EXP_R) / (n + PRIOR_TRADES)
    raw_w = 1.0 + (post_wr - PRIOR_WIN_RATE) * 0.95 + (post_exp - PRIOR_EXP_R) * 0.30
    w = _clamp_weight(raw_w)

    if n >= 4 and w >= 1.10:
        status_tr = "🔥 Formda"
    elif n >= 6 and w <= 0.85:
        status_tr = "❄️ Soğuma Koruması"
    else:
        status_tr = "⚖️ Dengeli"

    return {
        "trades": n,
        "win_rate_pct": round(100.0 * wins / n, 1),
        "expectancy_r": round(sum_r / n, 3),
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
) -> dict[str, Any]:
    """
    Returns adaptive weight lookup dictionaries keyed by:
      - `by_pair_tf_spec`: `"<SYMBOL>|<TF>|<SPECIALIST>" -> dict`
      - `by_tf_spec`: `"<TF>|<SPECIALIST>" -> dict`
      - `by_spec`: `"<SPECIALIST>" -> dict`
    """
    conn = _connect_ledger_sync(db_path)
    try:
        rows = conn.execute(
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
        rows = []
    finally:
        conn.close()

    pair_tf_buckets: dict[str, list[float]] = defaultdict(list)
    tf_buckets: dict[str, list[float]] = defaultdict(list)
    spec_buckets: dict[str, list[float]] = defaultdict(list)

    for r in rows:
        res_ts = r["resolved_ts"]
        bar_ts = int(r["bar_ts"])
        eff_resolved = int(res_ts) if res_ts is not None else bar_ts
        if ref_ts is not None and eff_resolved > int(ref_ts):
            continue
        sym = str(r["symbol"])
        tf = str(r["timeframe"])
        sp = str(r["specialist"]).upper()
        val_r = float(r["realized_r"])

        k_ptf = f"{sym}|{tf}|{sp}"
        if len(pair_tf_buckets[k_ptf]) < window_trades:
            pair_tf_buckets[k_ptf].append(val_r)

        k_tf = f"{tf}|{sp}"
        if len(tf_buckets[k_tf]) < window_trades:
            tf_buckets[k_tf].append(val_r)

        if len(spec_buckets[sp]) < window_trades:
            spec_buckets[sp].append(val_r)

    by_pair_tf_spec = {k: _compute_shrunk_weight(v) for k, v in pair_tf_buckets.items()}
    by_tf_spec = {k: _compute_shrunk_weight(v) for k, v in tf_buckets.items()}
    by_spec = {k: _compute_shrunk_weight(v) for k, v in spec_buckets.items()}

    return {
        "window_trades": window_trades,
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
    if tfw and tfw["trades"] >= 3:
        return float(tfw["weight"]), str(tfw["status_tr"])
    if ptf and ptf["trades"] >= 1:
        return float(ptf["weight"]), str(ptf["status_tr"])
    if spw and spw["trades"] >= 3:
        return float(spw["weight"]), str(spw["status_tr"])
    return 1.0, "⚖️ Dengeli"
