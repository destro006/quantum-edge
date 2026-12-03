"""
Project search: popular open-source signal projects (backend/app/quant/engine_projects.py) with their settings
tuned, plus tuned grids of the six live engines.

Search space: 19 projects x their parameter grid (215 settings) x 7 exit plans x {BUY+SELL, BUY, SELL}
              x timeframes {1h, 2h, 4h, 1d}; Binance spot 2024-01 .. now, 9 crypto pairs + PAXG, after costs.

Rule, fixed before the run (same thresholds as tools/engine_search.py, plus a plateau test for the settings):
  1. Development (2025): n >= 60, win >= 60 %, PF >= 1.15, net R > 0 in both halves of 2025.
  2. Gate (2024 and 2026, pass/fail only): each year n >= 40, win >= 57 %, PF >= 1.05; >= 6 of 9 pairs profitable.
  3. Plateau: at least one neighbouring setting (one parameter moved one step, same timeframe / exit / side)
     also passes 1 and 2. A lone good setting surrounded by failing ones is treated as luck.
  4. One engine per project: the highest 2025 win rate among plateau passes (ties: 2025 PF).
  5. A tuned grid of a live engine replaces it only if, on 2025, the tuned setting beats the live setting on
     BOTH win rate and PF at the same timeframe (decided in tools/build_engine_registry.py).
  6. Gold: as in engine_search.py (PAXG n >= 15 and PF >= 1.10 in 2025, PF >= 1.0 over 2024+2026).

Usage:  python tools/project_search.py [--cache DIR] [--jobs 4]
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import itertools
import json
from multiprocessing import Pool
from pathlib import Path
import sys
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))
sys.path.insert(0, str(REPO / "tools"))

from app.quant import engine_lab as E  # noqa: E402
from app.quant.engine_projects import PROJECTS  # noqa: E402
import engine_search as ES  # noqa: E402
import strategy_lab as L  # noqa: E402

TFS = ("1h", "2h", "4h", "1d")
OUT = REPO / "tools" / "project_search_result.json"


def settings(fam: str) -> list[dict[str, Any]]:
    grid = PROJECTS[fam][2]
    keys = list(grid)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]


def pkey(p: dict[str, Any]) -> str:
    return json.dumps(p, sort_keys=True)


def neighbours(fam: str, p: dict[str, Any]) -> list[str]:
    grid = PROJECTS[fam][2]
    out = []
    for k, vals in grid.items():
        i = vals.index(p[k])
        for j in (i - 1, i + 1):
            if 0 <= j < len(vals):
                out.append(pkey({**p, k: vals[j]}))
    return out


def _work(job: tuple[str, str, float, str]) -> dict[str, Any]:
    tf, sym, cost, cache = job
    bars = L.fetch_binance(sym, tf, Path(cache), ES.START_1D_MS if tf == "1d" else ES.START_MS)
    x = E.indicators(bars)
    out: dict[str, Any] = {}
    for fam in PROJECTS:
        for p in settings(fam):
            for side, keep in ES.SIDES.items():
                sig, sl_atr = E.family_signal(x, fam, keep, p)
                if not sig.any():
                    continue
                for ex_name, ex in E.EXITS.items():
                    acc = {q: [0, 0, 0.0, 0.0] for q in ES.PERIODS}
                    for tr in E.simulate(x, sig, sl_atr, ex, cost, E.MAX_HOLD[tf]):
                        q = ES._period(tr["t"])
                        if q is None or not tr["resolved"]:
                            continue
                        r = tr["net_r"]
                        a = acc[q]
                        a[0] += 1
                        a[1] += r > 0
                        if r > 0:
                            a[2] += r
                        else:
                            a[3] -= r
                    out[f"{tf}|{fam}|{pkey(p)}|{ex_name}|{side}"] = acc
    print(f"  {sym} {tf} done", file=sys.stderr, flush=True)
    return {"sym": sym, "res": out}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(REPO / "tools" / ".bt_cache"))
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--families", default="", help="comma list: search only these projects")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    if args.families:
        keep = set(args.families.split(","))
        for k in [k for k in PROJECTS if k not in keep]:
            PROJECTS.pop(k)
    jobs = [(tf, sym, cost, args.cache) for tf in TFS for sym, cost in ES.PAIRS]
    with Pool(args.jobs) as pool:
        parts = pool.map(_work, jobs)
    by_key: dict[str, dict[str, Any]] = defaultdict(dict)
    for part in parts:
        for key, acc in part["res"].items():
            by_key[key][part["sym"]] = acc

    crypto = [s for s, _ in L.PAIRS]
    rows: dict[str, dict[str, Any]] = {}
    for key, per_sym in by_key.items():
        tf, fam, pk, ex, side = key.split("|")
        cr = [per_sym[s] for s in crypto if s in per_sym]
        rec: dict[str, Any] = {"tf": tf, "family": fam, "params": json.loads(pk), "exit": ex, "side": side}
        rec["dev"] = ES._merge([a[q] for a in cr for q in ("h1_2025", "h2_2025")])
        rec["h1"] = ES._merge([a["h1_2025"] for a in cr])
        rec["h2"] = ES._merge([a["h2_2025"] for a in cr])
        rec["y2024"] = ES._merge([a["y2024"] for a in cr])
        rec["y2026"] = ES._merge([a["y2026"] for a in cr])
        rec["pairs_profitable"] = sum(
            1 for s in crypto if s in per_sym and sum(per_sym[s][q][2] - per_sym[s][q][3] for q in ES.PERIODS) > 0
        )
        px = per_sym.get("PAXGUSDT")
        if px:
            rec["gold_dev"] = ES._merge([px["h1_2025"], px["h2_2025"]])
            rec["gold_other"] = ES._merge([px["y2024"], px["y2026"]])
        d = rec["dev"]
        rec["stage1"] = d["n"] >= 60 and d["win"] >= 60 and d["pf"] >= 1.15 and rec["h1"]["net_r"] > 0 and rec["h2"]["net_r"] > 0
        rec["stage2"] = rec["stage1"] and rec["pairs_profitable"] >= 6 and all(
            rec[y]["n"] >= 40 and rec[y]["win"] >= 57 and rec[y]["pf"] >= 1.05 for y in ("y2024", "y2026")
        )
        g = rec.get("gold_dev")
        rec["gold_ok"] = bool(g and g["n"] >= 15 and g["pf"] >= 1.10 and rec["gold_other"]["pf"] >= 1.0)
        rows[key] = rec

    for key, rec in rows.items():
        if not rec["stage2"]:
            rec["plateau"] = False
            continue
        tf, fam, _, ex, side = key.split("|")
        nb = [rows.get(f"{tf}|{fam}|{n}|{ex}|{side}") for n in neighbours(fam, rec["params"])]
        rec["neighbours_passing"] = sum(1 for r in nb if r and r["stage2"])
        rec["neighbours_total"] = len(nb)
        rec["plateau"] = rec["neighbours_passing"] >= 1

    allr = list(rows.values())
    plateau = [r for r in allr if r["plateau"]]
    chosen: dict[str, dict[str, Any]] = {}
    for r in sorted(plateau, key=lambda r: (-r["dev"]["win"], -r["dev"]["pf"])):
        chosen.setdefault(r["family"], r)
    defaults = []
    for fam, (_, _, _, dflt) in PROJECTS.items():
        same = [r for r in allr if r["family"] == fam and r["params"] == dflt]
        defaults.append({"family": fam, "default": dflt, "stage1": sum(r["stage1"] for r in same), "stage2": sum(r["stage2"] for r in same)})
    res = {
        "n_variants": len(allr),
        "n_stage1": sum(r["stage1"] for r in allr),
        "n_stage2": sum(r["stage2"] for r in allr),
        "n_plateau": len(plateau),
        "chosen": sorted(chosen.values(), key=lambda r: -r["dev"]["win"]),
        "plateau_all": sorted(plateau, key=lambda r: (-r["dev"]["win"], -r["dev"]["pf"]))[:200],
        "stage2_lone": sorted([r for r in allr if r["stage2"] and not r["plateau"]], key=lambda r: -r["dev"]["win"])[:80],
        "published_defaults": defaults,
        "per_family": {
            fam: {"variants": sum(1 for r in allr if r["family"] == fam), "stage1": sum(1 for r in allr if r["family"] == fam and r["stage1"]),
                  "stage2": sum(1 for r in allr if r["family"] == fam and r["stage2"]), "plateau": sum(1 for r in plateau if r["family"] == fam)}
            for fam in PROJECTS
        },
    }
    Path(args.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"{len(allr)} variants · stage1 {res['n_stage1']} · stage2 {res['n_stage2']} · plateau {res['n_plateau']}")
    for fam, v in res["per_family"].items():
        print(f"  {fam:11s} {v}")
    for r in res["chosen"]:
        f = lambda s: f"n={s['n']:4d} win={s['win']:5.1f} PF={s['pf']:4.2f} {s['net_r']:+7.1f}R"  # noqa: E731
        print(f"{r['tf']:3s} {r['family']:11s} {json.dumps(r['params'])} {r['exit']:8s} {r['side']:8s} | 2025 {f(r['dev'])} | 2024 {f(r['y2024'])} | 2026 {f(r['y2026'])} | pairs {r['pairs_profitable']}/9 nb {r['neighbours_passing']}/{r['neighbours_total']} gold {r['gold_ok']}")


if __name__ == "__main__":
    main()
