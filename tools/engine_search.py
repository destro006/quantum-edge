"""
Engine search: which signal engines give the most ACCURATE signals that still make money after costs, in
every year?

Search space (backend/app/quant/engine_lab.py, the same code the app runs):
    19 entry families x 7 exit plans x {BUY+SELL, BUY, SELL} x timeframes {15m, 30m, 1h, 2h, 4h, 1d}
Data: Binance spot 2024-01 .. now, 9 crypto pairs (0.10 % round-trip cost) + PAXGUSDT (gold proxy, 0.15 %).

Rule, fixed before the run:
  1. Development (2025 only), 9 crypto pairs together: n >= 60, win >= 60 %, PF >= 1.15, and net R > 0 in
     both halves of 2025.
  2. Gate (2024 and 2026 are not used to rank, only to pass/fail): each year n >= 40, win >= 57 %, PF >= 1.05,
     and at least 6 of the 9 pairs profitable over 2024-2026.
  3. One engine per family: among a family's passing variants, the highest 2025 win rate (ties: 2025 PF).
  4. Gold: an engine is also enabled for XAUUSD only if PAXG has n >= 15 and PF >= 1.10 in 2025 and
     PF >= 1.0 over 2024+2026.
Many variants are tried, so some passes can be luck; live results are tracked in the app for every engine.

Usage:  python tools/engine_search.py [--cache DIR] [--jobs 4]
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from multiprocessing import Pool
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))
sys.path.insert(0, str(REPO / "tools"))

from app.quant import engine_lab as E  # noqa: E402
import strategy_lab as L  # noqa: E402

START_MS = 1696118400000  # 2023-10-01: warm-up before 2024
START_1D_MS = 1672531200000  # 2023-01-01: daily bars need ~210 days of warm-up
Y2024, Y2025, MID2025, Y2026 = 1704067200, 1735689600, 1751328000, 1767225600
PAIRS = list(L.PAIRS) + [("PAXGUSDT", 0.0015)]
TFS = ("15m", "30m", "1h", "2h", "4h", "1d")
SIDES = {"BUY+SELL": (1, -1), "BUY": (1,), "SELL": (-1,)}
PERIODS = ("y2024", "h1_2025", "h2_2025", "y2026")
OUT = REPO / "tools" / "engine_search_result.json"


def _period(t: int) -> str | None:
    if Y2024 <= t < Y2025:
        return "y2024"
    if Y2025 <= t < MID2025:
        return "h1_2025"
    if MID2025 <= t < Y2026:
        return "h2_2025"
    if t >= Y2026:
        return "y2026"
    return None


def _work(job: tuple[str, str, float, str]) -> dict[str, Any]:
    tf, sym, cost, cache = job
    bars = L.fetch_binance(sym, tf, Path(cache), START_1D_MS if tf == "1d" else START_MS)
    x = E.indicators(bars)
    out: dict[str, Any] = {}
    for fam in E.FAMILIES:
        for side, keep in SIDES.items():
            sig, sl_atr = E.family_signal(x, fam, keep)
            if not sig.any():
                continue
            for ex_name, ex in E.EXITS.items():
                acc = {p: [0, 0, 0.0, 0.0] for p in PERIODS}  # n, wins, gross profit, gross loss
                for tr in E.simulate(x, sig, sl_atr, ex, cost, E.MAX_HOLD[tf]):
                    p = _period(tr["t"])
                    if p is None or not tr["resolved"]:
                        continue
                    r = tr["net_r"]
                    a = acc[p]
                    a[0] += 1
                    a[1] += r > 0
                    if r > 0:
                        a[2] += r
                    else:
                        a[3] -= r
                out[f"{tf}|{fam}|{ex_name}|{side}"] = acc
    print(f"  {sym} {tf} done", file=sys.stderr, flush=True)
    return {"sym": sym, "res": out}


def _merge(accs: list[list[float]]) -> dict[str, Any]:
    n = sum(a[0] for a in accs)
    w = sum(a[1] for a in accs)
    gp = sum(a[2] for a in accs)
    gl = sum(a[3] for a in accs)
    return {"n": int(n), "win": round(100.0 * w / n, 1) if n else 0.0, "pf": round(gp / gl, 2) if gl > 0 else (99.0 if gp > 0 else 0.0),
            "net_r": round(gp - gl, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(REPO / "tools" / ".bt_cache"))
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    jobs = [(tf, sym, cost, args.cache) for tf in TFS for sym, cost in PAIRS]
    for tf, sym, _, _ in jobs:  # fetch serially first (network), then compute in parallel
        L.fetch_binance(sym, tf, Path(args.cache), START_1D_MS if tf == "1d" else START_MS)
    with Pool(args.jobs) as pool:
        parts = pool.map(_work, jobs)

    by_key: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(dict)
    for part in parts:
        for key, acc in part["res"].items():
            by_key[key][part["sym"]] = acc

    rows = []
    crypto = [s for s, _ in L.PAIRS]
    for key, per_sym in by_key.items():
        tf, fam, ex, side = key.split("|")
        cr = [per_sym[s] for s in crypto if s in per_sym]
        rec: dict[str, Any] = {"tf": tf, "family": fam, "exit": ex, "side": side}
        rec["dev"] = _merge([a[p] for a in cr for p in ("h1_2025", "h2_2025")])
        rec["h1"] = _merge([a["h1_2025"] for a in cr])
        rec["h2"] = _merge([a["h2_2025"] for a in cr])
        rec["y2024"] = _merge([a["y2024"] for a in cr])
        rec["y2026"] = _merge([a["y2026"] for a in cr])
        rec["pairs_profitable"] = sum(
            1 for s in crypto if s in per_sym and sum(per_sym[s][p][2] - per_sym[s][p][3] for p in PERIODS) > 0
        )
        px = per_sym.get("PAXGUSDT")
        if px:
            rec["gold_dev"] = _merge([px["h1_2025"], px["h2_2025"]])
            rec["gold_other"] = _merge([px["y2024"], px["y2026"]])
        d = rec["dev"]
        rec["stage1"] = d["n"] >= 60 and d["win"] >= 60 and d["pf"] >= 1.15 and rec["h1"]["net_r"] > 0 and rec["h2"]["net_r"] > 0
        rec["stage2"] = rec["stage1"] and rec["pairs_profitable"] >= 6 and all(
            rec[y]["n"] >= 40 and rec[y]["win"] >= 57 and rec[y]["pf"] >= 1.05 for y in ("y2024", "y2026")
        )
        g = rec.get("gold_dev")
        rec["gold_ok"] = bool(g and g["n"] >= 15 and g["pf"] >= 1.10 and rec["gold_other"]["pf"] >= 1.0)
        rows.append(rec)

    passing = [r for r in rows if r["stage2"]]
    chosen: dict[str, dict[str, Any]] = {}
    for r in sorted(passing, key=lambda r: (-r["dev"]["win"], -r["dev"]["pf"])):
        chosen.setdefault(r["family"], r)
    res = {
        "n_variants": len(rows),
        "n_stage1": sum(r["stage1"] for r in rows),
        "n_stage2": len(passing),
        "chosen": sorted(chosen.values(), key=lambda r: -r["dev"]["win"]),
        "stage2_all": sorted(passing, key=lambda r: (-r["dev"]["win"], -r["dev"]["pf"])),
        "stage1_failed_gate": sorted([r for r in rows if r["stage1"] and not r["stage2"]], key=lambda r: -r["dev"]["win"])[:60],
    }
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"{len(rows)} variants · stage1 {res['n_stage1']} · stage2 {res['n_stage2']}")
    for r in res["chosen"]:
        f = lambda s: f"n={s['n']:4d} win={s['win']:5.1f} PF={s['pf']:4.2f} {s['net_r']:+7.1f}R"  # noqa: E731
        print(f"{r['tf']:3s} {r['family']:10s} {r['exit']:8s} {r['side']:8s} | 2025 {f(r['dev'])} | 2024 {f(r['y2024'])} | 2026 {f(r['y2026'])} | pairs {r['pairs_profitable']}/9 gold {r['gold_ok']}")


if __name__ == "__main__":
    main()
