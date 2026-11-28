"""Empirical zero-lookahead probe for the blind backtest + chart signal paths.

Method (future-perturbation invariance): build candles A; build B = A[:T] + a *different* random future.
Any decision/feature at bar t < T that differs between A and B proves information leaked from the future.
"""
from __future__ import annotations

import json
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
from app.backtest.blind_engine import (  # noqa: E402
    BlindBacktestConfig,
    compute_causal_features_matrix,
    run_blind_backtest_pair,
)
from app.market.instruments import get_instrument  # noqa: E402


def make(n, seed, start=2650.0, t0=1_790_000_000, step=900):
    rng = np.random.default_rng(seed)
    px = start
    out = []
    for i in range(n):
        o = px
        drift = 0.0006 * np.sin(i / 37.0)
        c = o * (1 + drift + rng.normal(0, 0.0022))
        h = max(o, c) * (1 + abs(rng.normal(0, 0.0012)))
        lo = min(o, c) * (1 - abs(rng.normal(0, 0.0012)))
        out.append({"time": t0 + i * step, "open": o, "high": h, "low": lo, "close": c, "volume": float(rng.integers(500, 5000))})
        px = c
    return out


report = {}
spec = get_instrument("XAUUSD")
N, T = 1400, 1000
A = make(N, 1)
fut = make(N - T, 99, start=A[T - 1]["close"], t0=A[T - 1]["time"] + 900)
B = A[:T] + fut

for mode in ("STRICT_FROZEN_PRIOR", "EXPANDING_WALK_FORWARD", "RAW_NO_AI_BASELINE"):
    cfg = BlindBacktestConfig(timeframe="15m", ml_blind_mode=mode)
    fa = compute_causal_features_matrix(A, spec, cfg)
    fb = compute_causal_features_matrix(B, spec, cfg)
    leaks = []
    for k, va in fa.items():
        if not isinstance(va, np.ndarray) or va.shape[0] != N:
            continue
        vb = fb[k]
        a, b = va[: T], vb[: T]
        try:
            diff = ~np.isclose(a.astype(float), b.astype(float), equal_nan=True, atol=0, rtol=0)
        except Exception:
            diff = a != b
        if diff.any():
            leaks.append({"key": k, "first_bad_idx": int(np.argmax(diff))})
    ra = run_blind_backtest_pair(A, spec, cfg, blind_start_idx=400)
    rb = run_blind_backtest_pair(B, spec, cfg, blind_start_idx=400)
    ta = [t for t in ra.get("trades", []) if int(t.get("exit_idx", t.get("exit_bar_idx", 10**9))) < T - 1]
    tb = [t for t in rb.get("trades", []) if int(t.get("exit_idx", t.get("exit_bar_idx", 10**9))) < T - 1]
    keyf = lambda t: (t.get("entry_ts") or t.get("entry_time"), t.get("direction"), round(float(t.get("pnl_r", t.get("r_multiple", 0.0))), 6))
    sa = [keyf(t) for t in ta]
    sb = [keyf(t) for t in tb]
    sd_a = {k: v for k, v in ra.get("step_decisions", {}).items() if int(k) < T - 1}
    sd_b = {k: v for k, v in rb.get("step_decisions", {}).items() if int(k) < T - 1}
    report[mode] = {
        "feature_keys_leaking": leaks,
        "trades_before_T_A": len(sa),
        "trades_before_T_equal": sa == sb,
        "trades_total": len(ra.get("trades", [])),
        "step_decisions_before_T_equal": sd_a == sd_b,
        "step_decisions_n": len(sd_a),
        "trade_keys": sorted(ra.get("trades", [{}])[0].keys()) if ra.get("trades") else [],
    }
print(json.dumps(report, indent=1, default=str))
