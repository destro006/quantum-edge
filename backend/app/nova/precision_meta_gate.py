"""
NOVA V10.1 — causal per-cell meta-labeler probability filter (lookahead = 0).

For every candidate signal emitted by the council at closed bar i the gate estimates P(win) from point-in-time setup
features and keeps the signal only when P(win) >= p_min.

Causality contract
  * Features use bars [0, i] only (indicators are causal; the session flag uses bar i's own timestamp).
  * The model that decides candidate j is fitted ONLY on earlier candidates whose trade had fully resolved by the close
    of j's signal bar (`resolved_ts <= bar_close_ts[j]`). Filtered candidates keep their shadow outcome (the simulator
    already resolved them from prices that are in the past by then), so the training set does not depend on the
    gate's own decisions and the gate cannot learn from the future.
  * Until `min_train` resolved candidates exist the gate passes everything (no decision without evidence).
  * `arm_rolling_wr` is the family's smoothed win rate over the same causal training set.

The model is a small L2-regularised logistic regression (IRLS) on standardised features — cheap enough to refit every
few resolved trades inside the series evaluation.
"""

from __future__ import annotations

import bisect
import math
from typing import Any, Optional, Sequence

import numpy as np

FEATURES: tuple[str, ...] = (
    "confluence_count", "arm_rolling_wr", "regime_match", "htf_alignment", "adx", "rvol", "clv",
    "wick_body_ratio", "fee_tp1_ratio", "session_flag",
)
DEFAULT_MIN_TRAIN = 24
DEFAULT_REFIT_EVERY = 4
L2 = 1.0

# which own-timeframe regime suits which sub-engine (self_healing vocabulary)
_REGIME_FIT = {
    "MOMENTUM_IMPULSE": ("TREND",),
    "MICRO_BREAKOUT": ("TREND", "HIGH_VOL"),
    "LIQUIDITY_SWEEP_REVERSAL": ("RANGE_CHOP", "HIGH_VOL"),
    "MEAN_REVERSION_PULLBACK": ("RANGE_CHOP", "TREND"),
}


def _f(v: Any, default: float = 0.0) -> float:
    try:
        out = float(v)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _bar_index(sig: dict[str, Any], idx_of: dict[int, int]) -> Optional[int]:
    i = idx_of.get(int(sig.get("bar_ts") or -1))
    if i is not None:
        return i
    ctx = sig.get("sim_ctx") or {}
    return int(ctx["bar_idx"]) if "bar_idx" in ctx else None


def base_features(sig: dict[str, Any], x: dict[str, np.ndarray], i: int) -> dict[str, float]:
    """Point-in-time features of one candidate (everything except the causal family win rate)."""
    from app.nova.self_healing import classify_regime, sub_engine_for

    o, h, lo, c, v = x["o"], x["h"], x["lo"], x["c"], x["v"]
    rng = max(float(h[i] - lo[i]), 1e-12)
    body = max(abs(float(c[i] - o[i])), 1e-12 * rng)
    wick = rng - abs(float(c[i] - o[i]))
    d = 1 if str(sig.get("direction", "BUY")).upper() == "BUY" else -1
    clv_raw = (float(c[i]) - float(lo[i])) / rng  # 0 = close at low, 1 = close at high
    a = {"c": c, "h": h, "l": lo}
    regime, _phase, _m = classify_regime(a, i + 1)
    eng = sub_engine_for(str(sig.get("specialist") or ""))
    vm = float(np.mean(v[max(0, i - 19) : i + 1])) if i >= 0 else 0.0
    hour = int((int(sig.get("bar_ts") or 0) // 3600) % 24)
    tp1_r = max(_f(sig.get("tp1_r"), 1.0), 1e-6)
    return {
        "confluence_count": float(1 + len(sig.get("confirmed_family_codes") or sig.get("confirmed_specialists") or [])),
        "regime_match": 1.0 if regime in _REGIME_FIT.get(eng, ()) else 0.0,
        "htf_alignment": 1.0 if sig.get("htf_aligned") else 0.0,
        "adx": _f(x["adx"][i], 20.0),
        "rvol": float(v[i]) / vm if vm > 0 else 1.0,
        "clv": clv_raw if d == 1 else 1.0 - clv_raw,  # direction-signed close location
        "wick_body_ratio": min(wick / body, 20.0),
        "fee_tp1_ratio": _f(sig.get("cost_r")) / tp1_r,
        "session_flag": 1.0 if 7 <= hour < 20 else 0.0,  # London / New York hours (UTC)
    }


class LogisticMeta:
    """L2 logistic regression via IRLS on standardised features."""

    def __init__(self, l2: float = L2) -> None:
        self.l2 = float(l2)
        self.mu: Optional[np.ndarray] = None
        self.sd: Optional[np.ndarray] = None
        self.w: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticMeta":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0)
        self.sd[self.sd < 1e-9] = 1.0
        Z = np.hstack([np.ones((len(X), 1)), (X - self.mu) / self.sd])
        w = np.zeros(Z.shape[1])
        p0 = min(max(float(y.mean()), 0.02), 0.98)
        w[0] = math.log(p0 / (1.0 - p0))
        reg = np.full(Z.shape[1], self.l2)
        reg[0] = 1e-6
        for _ in range(25):
            p = 1.0 / (1.0 + np.exp(-np.clip(Z @ w, -30, 30)))
            W = np.maximum(p * (1.0 - p), 1e-6)
            g = Z.T @ (p - y) + reg * w
            H = (Z.T * W) @ Z + np.diag(reg)
            step = np.linalg.solve(H, g)
            w = w - step
            if float(np.max(np.abs(step))) < 1e-7:
                break
        self.w = w
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.w is not None and self.mu is not None and self.sd is not None
        Z = np.hstack([np.ones((len(X), 1)), (np.asarray(X, dtype=float) - self.mu) / self.sd])
        return 1.0 / (1.0 + np.exp(-np.clip(Z @ self.w, -30, 30)))


def _label(sig: dict[str, Any]) -> Optional[int]:
    if sig.get("outcome") not in ("TP_HIT", "SL_HIT"):
        return None
    return 1 if _f(sig.get("realized_r", sig.get("net_r"))) > 0 else 0


def score_candidates(
    signals: Sequence[dict[str, Any]],
    x: dict[str, np.ndarray],
    *,
    tf_sec: int,
    min_train: int = DEFAULT_MIN_TRAIN,
    refit_every: int = DEFAULT_REFIT_EVERY,
) -> list[Optional[float]]:
    """
    Causal P(win) for every candidate (None while fewer than `min_train` resolved candidates are known).
    Candidate j only sees candidates whose `resolved_ts` <= its own bar close.
    """
    t = np.asarray(x["t"]).astype(np.int64)
    idx_of = {int(val): k for k, val in enumerate(t)}
    order = sorted(range(len(signals)), key=lambda k: int(signals[k].get("bar_ts") or 0))
    feats: list[Optional[dict[str, float]]] = [None] * len(signals)
    for k in order:
        i = _bar_index(signals[k], idx_of)
        if i is not None and 0 <= i < len(t):
            feats[k] = base_features(signals[k], x, i)
    # resolved pool ordered by resolution time
    pool = sorted(
        (int(signals[k].get("resolved_ts") or 0), k)
        for k in range(len(signals))
        if feats[k] is not None and _label(signals[k]) is not None and signals[k].get("resolved_ts")
    )
    pool_ts = [p[0] for p in pool]
    out: list[Optional[float]] = [None] * len(signals)
    model: Optional[LogisticMeta] = None
    fitted_on = -1
    for k in order:
        if feats[k] is None:
            continue
        decide_ts = int(signals[k].get("bar_ts") or 0) + int(tf_sec)
        m = bisect.bisect_right(pool_ts, decide_ts)
        if m < min_train:
            continue
        train = [pool[q][1] for q in range(m)]
        fam_now = str(signals[k].get("specialist") or "")
        fam_w = sum(1 for q in train if str(signals[q].get("specialist") or "") == fam_now and _label(signals[q]) == 1)
        fam_n = sum(1 for q in train if str(signals[q].get("specialist") or "") == fam_now)
        if model is None or m - fitted_on >= refit_every:
            X, y = [], []
            fam_hist: dict[str, list[int]] = {}
            for q in train:  # arm_rolling_wr for training rows: smoothed family WR from rows resolved before them
                fq = str(signals[q].get("specialist") or "")
                hist = fam_hist.setdefault(fq, [])
                row = dict(feats[q] or {})
                row["arm_rolling_wr"] = (sum(hist) + 1.0) / (len(hist) + 2.0)
                X.append([row[f] for f in FEATURES])
                y.append(_label(signals[q]))
                hist.append(int(_label(signals[q]) or 0))
            yy = np.asarray(y, dtype=float)
            if 0 < yy.sum() < len(yy):
                model = LogisticMeta().fit(np.asarray(X), yy)
                fitted_on = m
        if model is None:
            continue
        row = dict(feats[k] or {})
        row["arm_rolling_wr"] = (fam_w + 1.0) / (fam_n + 2.0)
        out[k] = round(float(model.predict(np.asarray([[row[f] for f in FEATURES]]))[0]), 4)
    return out


def apply_meta_gate(
    signals: list[dict[str, Any]],
    x: dict[str, np.ndarray],
    *,
    tf_sec: int,
    p_min: float,
    min_train: int = DEFAULT_MIN_TRAIN,
    refit_every: int = DEFAULT_REFIT_EVERY,
    active_from_ts: int = 0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Keeps candidates with causal P(win) >= p_min (or no decision yet). `active_from_ts` (an online promotion's
    activation time) limits filtering to signals at or after it, so history before the promotion is unchanged.
    """
    if not signals or p_min <= 0:
        return signals, {"active": False}
    probs = score_candidates(signals, x, tf_sec=tf_sec, min_train=min_train, refit_every=refit_every)
    kept: list[dict[str, Any]] = []
    dropped = 0
    for s, p in zip(signals, probs):
        if p is not None and p < p_min and int(s.get("bar_ts") or 0) >= int(active_from_ts):
            dropped += 1
            continue
        if p is not None:
            s["meta_p"] = p
        kept.append(s)
    return kept, {"active": True, "p_min": round(float(p_min), 3), "filtered": dropped, "kept": len(kept),
                  "active_from_ts": int(active_from_ts),
                  "decided": sum(1 for p in probs if p is not None)}
