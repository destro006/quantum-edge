#!/usr/bin/env python3
"""
NOVA brain walk-forward study (`tools/nova_brain_train.py`).

Loads the pattern diary (all families, nothing eliminated) and trains a gradient-boosted "meta" model that
predicts, from the market context at the signal bar, whether a pattern's signal will end in profit after costs.
Strict walk-forward: time is cut into blocks; each block is predicted by a model trained ONLY on signals whose
exit happened before the block started (purged). All reported numbers are on these out-of-sample predictions.

The product view merges simultaneous signals: per symbol/timeframe/bar/direction only the most confident one
counts, so a bar is never counted twice.
Usage: python tools/nova_brain_train.py --diary DIR --out report.json [--blocks 8]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from nova_brain_diary import DV_FEATURES, FAMILIES, FEATURES, OF_FEATURES, SYMS, TFS  # noqa: E402

CAT = [FEATURES.index(k) for k in ("fam", "gate_raw", "tf", "sym")]


def load(diary: Path) -> dict[str, np.ndarray]:
    parts: dict[str, list[np.ndarray]] = {k: [] for k in ("X", "net_r", "tp1", "bar_ts", "exit_ts")}
    for f in sorted(diary.glob("*.npz")):
        d = np.load(f)
        if len(d["net_r"]) == 0:
            continue
        for k in parts:
            parts[k].append(d[k])
    out = {k: np.concatenate(v) for k, v in parts.items()}
    o = np.argsort(out["bar_ts"], kind="stable")
    return {k: v[o] for k, v in out.items()}


def make_model(cat=CAT):
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(
        max_iter=350, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=300, l2_regularization=1.0,
        categorical_features=cat, random_state=7,
    )


def stats(r: np.ndarray, days: float) -> dict[str, float]:
    n = len(r)
    if n == 0:
        return {"n": 0}
    gw, gl = float(r[r > 0].sum()), float(-r[r < 0].sum())
    return {"n": n, "wr": round(100 * float((r > 0).mean()), 1), "exp_r": round(float(r.mean()), 3),
            "net_r": round(float(r.sum()), 1), "pf": round(gw / gl, 2) if gl > 0 else 99.0,
            "per_day": round(n / max(days, 1e-9), 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--diary", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--blocks", type=int, default=8)
    ap.add_argument("--start_frac", type=float, default=0.35)
    ap.add_argument("--groups", default="base", help="comma list of base,of,dv")
    ap.add_argument("--min_ts", type=int, default=0, help="ignore signals before this unix time")
    a = ap.parse_args()
    D = load(Path(a.diary))
    if a.min_ts:
        keep = D["bar_ts"] >= a.min_ts
        D = {k: v[keep] for k, v in D.items()}
    X, r, ts, ex = D["X"], D["net_r"], D["bar_ts"], D["exit_ts"]
    groups = a.groups.split(",")
    cols = list(range(len(FEATURES)))
    if "of" in groups:
        cols += [len(FEATURES) + i for i in range(len(OF_FEATURES))]
    if "dv" in groups:
        cols += [len(FEATURES) + len(OF_FEATURES) + i for i in range(len(DV_FEATURES))]
    cols = [c for c in cols if c < X.shape[1]]
    Xm = X[:, cols]
    y = (r > 0).astype(int)
    t0, t1 = int(ts.min()), int(ts.max())
    start = t0 + int((t1 - t0) * a.start_frac)
    edges = np.linspace(start, t1 + 1, a.blocks + 1).astype(np.int64)
    p = np.full(len(r), np.nan)
    for b in range(a.blocks):
        lo_t, hi_t = edges[b], edges[b + 1]
        tr = ex < lo_t  # purged: outcome known before the block starts
        te = (ts >= lo_t) & (ts < hi_t)
        if tr.sum() < 5000 or te.sum() == 0:
            continue
        m = make_model().fit(Xm[tr], y[tr])
        p[te] = m.predict_proba(Xm[te])[:, 1]
        print(f"block {b}: train={int(tr.sum())} test={int(te.sum())} base_wr={y[te].mean():.3f}", flush=True)
    oos = ~np.isnan(p)
    days = (t1 - start) / 86400.0
    # product view: one signal per symbol/tf/bar/direction, keep the most confident pattern
    key = (X[:, FEATURES.index("sym")].astype(np.int64) * 10 + X[:, FEATURES.index("tf")].astype(np.int64)) * 10**11 \
        + ts * 2 + (X[:, FEATURES.index("dir")] > 0)
    idx = np.flatnonzero(oos)
    order = idx[np.lexsort((-p[idx], key[idx]))]
    _, first = np.unique(key[order], return_index=True)
    best = order[first]
    rep: dict[str, object] = {"groups": groups, "n_features": len(cols), "rows_total": int(len(r)), "rows_oos": int(oos.sum()), "oos_days": round(days, 1),
                              "all_rows_raw": stats(r[oos], days), "merged_raw": stats(r[best], days), "thresholds": {}}
    for th in (0.0, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85):
        sel = best[p[best] >= th]
        row = {"all": stats(r[sel], days)}
        for ti, tf in enumerate(TFS):
            s2 = sel[X[sel, FEATURES.index("tf")] == ti]
            row[tf] = stats(r[s2], days)
        rep["thresholds"][str(th)] = row
    # calibration: predicted vs realised win rate
    cal = []
    for lo_p in np.arange(0.3, 0.95, 0.05):
        s = best[(p[best] >= lo_p) & (p[best] < lo_p + 0.05)]
        if len(s) >= 30:
            cal.append({"p": round(float(lo_p), 2), "n": int(len(s)), "realised_wr": round(100 * float((r[s] > 0).mean()), 1)})
    rep["calibration"] = cal
    # per-family: raw vs brain-approved (>=0.6) — patterns are kept, their weak contexts are filtered
    fam_rep = {}
    for fi, fam in enumerate(FAMILIES):
        s_all = idx[X[idx, 0] == fi]
        s_ok = s_all[p[s_all] >= 0.6]
        if len(s_all) >= 50:
            fam_rep[fam] = {"raw": stats(r[s_all], days), "brain_0.6": stats(r[s_ok], days)}
    rep["families"] = fam_rep
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("rows_oos", "oos_days", "merged_raw")}, indent=0))
    for th, row in rep["thresholds"].items():
        print(th, row["all"])
    print("calibration", cal)


if __name__ == "__main__":
    main()
