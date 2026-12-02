"""
Train the shadow meta-label model (a logistic score of "will this NFI candidate make money?") and write it
as plain JSON coefficients for the app: backend/app/quant/meta_shadow_model.json.

Data: Binance spot, 9 crypto pairs, 15m / 30m / 1h, every NFI candidate (guarded ones included) labelled by
app/quant/nfi_candidates.py — the exact code the app uses. Threshold: fit Jan-Sep 2025, pick on Oct-Dec 2025.
The honest out-of-sample check (fit 2025 -> score 2026) is stored in the JSON. The shipped model is then refit
on all resolved candidates; in the app it only records predictions (shadow mode), it never trades.

Usage:  python tools/train_meta_shadow.py [--cache DIR]
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))
sys.path.insert(0, str(REPO / "tools"))

from app.config import settings  # noqa: E402
from app.quant import supertrend_4h as st4h  # noqa: E402
from app.quant.nfi_candidates import FEATURE_NAMES, extract_candidates  # noqa: E402
from app.quant.nfi_freqcore_v12 import compute_nfi_from_candles  # noqa: E402
import strategy_lab as L  # noqa: E402

TF_SEC = {"15m": 900, "30m": 1800, "1h": 3600}
Y2026 = 1767225600
VAL_FROM = 1759276800
OUT = REPO / "backend" / "app" / "quant" / "meta_shadow_model.json"


def dataset(cache: Path) -> list[dict[str, Any]]:
    settings.nfi_retired_tags = ""
    rows: list[dict[str, Any]] = []
    for tf, sec in TF_SEC.items():
        for sym, cost in L.PAIRS:
            bars = L.fetch_binance(sym, tf, cache)
            h1, h4 = L.fetch_binance(sym, "1h", cache), L.fetch_binance(sym, "4h", cache)
            med = float(np.median([b["close"] for b in bars]))
            a = compute_nfi_from_candles(bars, timeframe=tf, roundtrip_cost_px=med * cost, htf_bars={"1h": h1, "4h": h4})
            st = st4h.compute_arrays(h4)["st"]
            closes_at = np.array([b["time"] + st4h.BAR_SEC for b in h4], dtype=np.int64)
            for r in extract_candidates(a, sec, cost, st, closes_at):
                if r["outcome"] != "OPEN":
                    rows.append({**r, "sym": sym, "tf": tf})
    return rows


def portfolio_net(rows: list[dict[str, Any]]) -> tuple[int, float, float]:
    taken, busy = [], {}
    for r in sorted(rows, key=lambda z: z["bar_ts"]):
        key = (r["sym"], r["tf"])
        if r["bar_ts"] <= busy.get(key, -1):
            continue
        taken.append(r)
        busy[key] = r["exit_ts"]
    rr = np.array([x["net_r"] for x in taken]) if taken else np.zeros(0)
    gl = -rr[rr < 0].sum()
    return len(rr), float(rr.sum()), float(rr[rr > 0].sum() / gl) if gl > 0 else 0.0


def main() -> None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(REPO / "tools" / ".bt_cache"))
    args = ap.parse_args()
    rows = dataset(Path(args.cache))
    names = list(FEATURE_NAMES)
    X = lambda rs: np.array([[r["feats"][k] for k in names] for r in rs])  # noqa: E731
    y = lambda rs: np.array([1 if r["net_r"] > 0 else 0 for r in rs])  # noqa: E731

    def fit(rs: list[dict[str, Any]]) -> tuple[StandardScaler, LogisticRegression]:
        sc = StandardScaler().fit(X(rs))
        lr = LogisticRegression(C=0.5, max_iter=3000).fit(sc.transform(X(rs)), y(rs))
        return sc, lr

    y25 = [r for r in rows if r["bar_ts"] < Y2026]
    fit_rows = [r for r in y25 if r["bar_ts"] < VAL_FROM]
    val_rows = [r for r in y25 if r["bar_ts"] >= VAL_FROM]
    sc, lr = fit(fit_rows)
    pv = lr.predict_proba(sc.transform(X(val_rows)))[:, 1]
    thr, best = 0.55, -1e9
    for cand in np.arange(0.45, 0.76, 0.01):
        n, net, _ = portfolio_net([r for r, p in zip(val_rows, pv) if p >= cand])
        if n >= 60 and net > best:
            best, thr = net, round(float(cand), 2)

    sc25, lr25 = fit(y25)
    test = [r for r in rows if r["bar_ts"] >= Y2026]
    pt = lr25.predict_proba(sc25.transform(X(test)))[:, 1]
    oos_n, oos_net, oos_pf = portfolio_net([r for r, p in zip(test, pt) if p >= thr])
    base_n, base_net, base_pf = portfolio_net([r for r in test if not r["mask"] and r["tag"] != "L1"])

    sc_all, lr_all = fit(rows)
    model = {
        "version": "meta-shadow-v1",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "kind": "logistic",
        "features": names,
        "mean": [round(float(v), 8) for v in sc_all.mean_],
        "scale": [round(float(v), 8) for v in sc_all.scale_],
        "coef": [round(float(v), 8) for v in lr_all.coef_[0]],
        "intercept": round(float(lr_all.intercept_[0]), 8),
        "threshold": thr,
        "training": {
            "data": "Binance spot, 9 crypto pairs, 15m/30m/1h, 2025-01-01 .. now, every NFI candidate",
            "rows": len(rows),
            "threshold_picked_on": "fit Jan-Sep 2025, pick on Oct-Dec 2025",
            "oos_2026_model": {"trades": oos_n, "net_r": round(oos_net, 1), "pf": round(oos_pf, 2)},
            "oos_2026_current_guards": {"trades": base_n, "net_r": round(base_net, 1), "pf": round(base_pf, 2)},
        },
    }
    OUT.write_text(json.dumps(model, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in model.items() if k not in ("mean", "scale", "coef", "features")}, indent=1))


if __name__ == "__main__":
    main()
