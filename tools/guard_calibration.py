"""
Guard calibration: which NFI candidates should the system publish so it gives the MOST signals at the HIGHEST accuracy?

Every NFI candidate (passed or blocked by a guard) on 9 Binance pairs x 15m/30m/1h is labelled with the app's own
exit plan (app/quant/nfi_candidates.py). Candidates are grouped into cells:
    (guards that fired, direction, Supertrend-4h context: with trend / against trend / unknown)
A cell's take/skip decision is chosen on 2025 only (dev), with the rules below, and then checked untouched on
2026 (test) and 2024 (holdout). One position at a time per pair+timeframe, after costs.

  * a blocked cell is UNBLOCKED if on dev: n >= 40, PF >= 1.30, win >= 55 %, and net R > 0 in both halves of 2025
  * a passing cell is DROPPED if on dev: n >= 60 and PF < 0.90 (it loses money even though the guards let it through)

Usage:  python tools/guard_calibration.py [--cache DIR] [--out JSON]
"""

from __future__ import annotations

import argparse
from collections import defaultdict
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
from app.quant.nfi_candidates import extract_candidates  # noqa: E402
from app.quant.nfi_freqcore_v12 import compute_nfi_from_candles  # noqa: E402
import strategy_lab as L  # noqa: E402

TF_SEC = {"15m": 900, "30m": 1800, "1h": 3600}
Y2024, Y2025, Y2026, MID2025 = 1704067200, 1735689600, 1767225600, 1751328000
WARM_2024_MS = 1696118400000  # 2023-10-01: warm-up for EMA200 on 4h before the 2024 holdout


def _rows(cache: Path, start_ms: int, end_ms: int | None, keep_from: int, keep_to: int) -> list[dict[str, Any]]:
    settings.nfi_retired_tags = ""
    out: list[dict[str, Any]] = []
    for tf, sec in TF_SEC.items():
        for sym, cost in L.PAIRS:
            bars = L.fetch_binance(sym, tf, cache, start_ms, end_ms)
            h1 = L.fetch_binance(sym, "1h", cache, start_ms, end_ms)
            h4 = L.fetch_binance(sym, "4h", cache, start_ms, end_ms)
            med = float(np.median([b["close"] for b in bars]))
            a = compute_nfi_from_candles(bars, timeframe=tf, roundtrip_cost_px=med * cost, htf_bars={"1h": h1, "4h": h4})
            st = st4h.compute_arrays(h4)["st"]
            closes_at = np.array([b["time"] + st4h.BAR_SEC for b in h4], dtype=np.int64)
            for r in extract_candidates(a, sec, cost, st, closes_at):
                if r["outcome"] == "OPEN" or not keep_from <= r["bar_ts"] < keep_to or r["tag"] == "L1":
                    continue
                al = r["feats"]["st4h_aligned"]
                out.append({
                    "sym": sym, "tf": tf, "tag": r["tag"], "dir": r["direction"], "bar_ts": r["bar_ts"],
                    "exit_ts": r["exit_ts"], "net_r": r["net_r"], "guards": "+".join(r["guards"]) or "PASS",
                    "ctx": "WITH" if al > 0 else ("AGAINST" if al < 0 else "NA"),
                })
            print(f"  {sym} {tf}: {len(out)} rows so far", file=sys.stderr)
    return out


def cell(r: dict[str, Any]) -> str:
    return f"{r['guards']}|{r['dir']}|{r['ctx']}"


def stats(rs: list[dict[str, Any]]) -> dict[str, Any]:
    if not rs:
        return {"n": 0}
    x = np.array([r["net_r"] for r in rs], dtype=float)
    gl = -x[x < 0].sum()
    return {"n": len(x), "win": round(100 * float((x > 0).mean()), 1), "net_r": round(float(x.sum()), 1),
            "avg_r": round(float(x.mean()), 3), "pf": round(float(x[x > 0].sum() / gl), 2) if gl > 0 else None}


def portfolio(rs: list[dict[str, Any]]) -> dict[str, Any]:
    taken, busy = [], {}
    for r in sorted(rs, key=lambda z: z["bar_ts"]):
        k = (r["sym"], r["tf"])
        if r["bar_ts"] <= busy.get(k, -1):
            continue
        taken.append(r)
        busy[k] = r["exit_ts"]
    return stats(taken)


def calibrate(dev: list[dict[str, Any]]) -> tuple[set[str], set[str], dict[str, Any]]:
    by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in dev:
        by[cell(r)].append(r)
    unblock, drop, table = set(), set(), {}
    for c, rs in sorted(by.items()):
        s = stats(rs)
        h1 = sum(r["net_r"] for r in rs if r["bar_ts"] < MID2025)
        h2 = sum(r["net_r"] for r in rs if r["bar_ts"] >= MID2025)
        s["h1_net"], s["h2_net"] = round(h1, 1), round(h2, 1)
        table[c] = s
        passing = c.startswith("PASS|")
        if not passing and s["n"] >= 40 and (s["pf"] or 0) >= 1.30 and s["win"] >= 55 and h1 > 0 and h2 > 0:
            unblock.add(c)
        if passing and s["n"] >= 60 and s["pf"] is not None and s["pf"] < 0.90:
            drop.add(c)
    return unblock, drop, table


def policy(rs: list[dict[str, Any]], unblock: set[str], drop: set[str]) -> list[dict[str, Any]]:
    return [r for r in rs if (r["guards"] == "PASS" and cell(r) not in drop) or cell(r) in unblock]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(REPO / "tools" / ".bt_cache"))
    ap.add_argument("--out", default=str(REPO / "tools" / "guard_calibration_result.json"))
    args = ap.parse_args()
    cache = Path(args.cache)
    print("2025-2026 ...", file=sys.stderr)
    recent = _rows(cache, L.START_MS, None, Y2025, 1 << 40)
    print("2024 holdout ...", file=sys.stderr)
    hold = _rows(cache, WARM_2024_MS, Y2025 * 1000, Y2024, Y2025)
    dev = [r for r in recent if r["bar_ts"] < Y2026]
    test = [r for r in recent if r["bar_ts"] >= Y2026]
    unblock, drop, table = calibrate(dev)

    def report(rs: list[dict[str, Any]]) -> dict[str, Any]:
        base = [r for r in rs if r["guards"] == "PASS"]
        pol = policy(rs, unblock, drop)
        return {
            "current_guards": portfolio(base),
            "calibrated": portfolio(pol),
            "unblocked_only": stats([r for r in rs if cell(r) in unblock]),
            "dropped_only": stats([r for r in rs if cell(r) in drop]),
            "all_candidates": portfolio(rs),
        }

    res = {
        "rules": {"unblock": sorted(unblock), "drop": sorted(drop)},
        "dev_2025": report(dev), "test_2026": report(test), "holdout_2024": report(hold),
        "per_cell_test_2026": {c: stats([r for r in test if cell(r) == c]) for c in sorted(unblock | drop)},
        "per_cell_holdout_2024": {c: stats([r for r in hold if cell(r) == c]) for c in sorted(unblock | drop)},
        "per_tf_test_2026": {tf: {"current": portfolio([r for r in test if r["tf"] == tf and r["guards"] == "PASS"]),
                                  "calibrated": portfolio([r for r in policy(test, unblock, drop) if r["tf"] == tf])}
                             for tf in TF_SEC},
        "dev_cells": table,
    }
    Path(args.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "dev_cells"}, indent=1))


if __name__ == "__main__":
    main()
