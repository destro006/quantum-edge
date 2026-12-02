"""
Blend study: turn the registry engines + Supertrend 4h into ONE tradable system.

A real account holds at most one position per pair, so every design below runs as a portfolio: on each of the
9 Binance crypto pairs a new trade is only opened when that pair is flat; the trade then follows the exit plan
of the engine that triggered it. Everything is causal (a signal counts from the close of its bar).

Designs, fixed before the run:
  FIFO                 take the first signal while flat (the "all engines" baseline as a real system)
  NOCONF_W             FIFO, but skip a signal if any engine gave the OPPOSITE side on that pair in the last W h
  VOTE_k_W             enter when the k-th distinct engine agrees on a side within W h (trade of the k-th engine)
  SCORE_t              weighted vote over 48 h: each engine's weight = its 2025 average R (>= 0, mean 1);
                       same side adds, opposite subtracts; enter when the score reaches t
  ELITE                FIFO over the engines whose 2025 PF >= 1.5 only
Weights / ELITE membership use 2025 only.

Rule: choose on 2025 among designs with win >= 68 %, PF >= 1.30 and >= 1 trade a day, the best net R per unit
of max drawdown; then it must pass 2024 and 2026 with win >= 63 %, PF >= 1.15 and >= 1 trade a day. If no
design passes, the blend is not shipped.

Usage:  python tools/blend_study.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Callable

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))
sys.path.insert(0, str(REPO / "tools"))

from app.quant import engine_lab as E  # noqa: E402
from app.quant import signal_engines as se  # noqa: E402
import engine_search as ES  # noqa: E402
import strategy_lab as L  # noqa: E402

CACHE = REPO / "tools" / ".bt_cache"
YEARS = {"2024": (ES.Y2024, ES.Y2025), "2025": (ES.Y2025, ES.Y2026), "2026": (ES.Y2026, 1796169600)}
OUT = REPO / "tools" / "blend_result.json"
ST = {"id": "ST4H", "family": "ST_LIVE", "timeframe": "4h", "exit": "HALF_BE", "side": "BUY+SELL", "params": {"mult": 2.5}}


def all_engines() -> list[dict[str, Any]]:
    se.registry.cache_clear()
    return list(se.engines()) + [ST]


def trades() -> list[dict[str, Any]]:
    out = []
    for sym, cost in L.PAIRS:
        for e in all_engines():
            tf = e["timeframe"]
            bars = L.fetch_binance(sym, tf, CACHE, ES.START_1D_MS if tf == "1d" else ES.START_MS)
            x = E.indicators(bars)
            sig, sl = E.family_signal(x, e["family"], se.SIDES[e["side"]], e.get("params"))
            for t in E.simulate(x, sig, sl, E.EXITS[e["exit"]], cost, E.MAX_HOLD[tf]):
                if t["resolved"]:
                    sec = E.TF_SEC[tf]
                    out.append({"eng": e["id"], "sym": sym, "dir": t["dir"], "known": t["t"] + sec, "done": t["t_exit"] + sec, "net_r": t["net_r"]})
    out.sort(key=lambda z: (z["known"], z["eng"]))
    return out


def portfolio(cands: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One position per pair: take a candidate only when its pair is flat."""
    busy: dict[str, int] = {}
    taken = []
    for c in cands:
        if c["known"] < busy.get(c["sym"], -1):
            continue
        taken.append(c)
        busy[c["sym"]] = c["done"]
    return taken


def recent(tr: list[dict[str, Any]], c: dict[str, Any], w: int) -> list[dict[str, Any]]:
    return [p for p in tr if p["sym"] == c["sym"] and c["known"] - w * 3600 <= p["known"] <= c["known"]]


def design_fns(tr: list[dict[str, Any]], dev_avg: dict[str, float], dev_pf: dict[str, float]) -> dict[str, Callable[[], list[dict[str, Any]]]]:
    by_sym: dict[str, list[dict[str, Any]]] = {}
    for t in tr:
        by_sym.setdefault(t["sym"], []).append(t)
    wraw = {k: max(0.0, v) for k, v in dev_avg.items()}
    mean = float(np.mean([v for v in wraw.values() if v > 0])) or 1.0
    weight = {k: round(v / mean, 4) for k, v in wraw.items()}  # rounded exactly as shipped in the registry

    def window(c: dict[str, Any], w: int) -> list[dict[str, Any]]:
        return [p for p in by_sym[c["sym"]] if c["known"] - w * 3600 <= p["known"] <= c["known"] and p is not c]

    def nconf(w: int) -> Callable[[], list[dict[str, Any]]]:
        return lambda: portfolio([c for c in tr if not any(p["dir"] != c["dir"] for p in window(c, w))])

    def vote(k: int, w: int) -> Callable[[], list[dict[str, Any]]]:
        def run() -> list[dict[str, Any]]:
            out = []
            for c in tr:
                agree = {p["eng"] for p in window(c, w) if p["dir"] == c["dir"] and p["eng"] != c["eng"]}
                if len(agree) + 1 == k:  # c is the k-th distinct engine: the vote completes now
                    out.append(c)
            return portfolio(out)
        return run

    def score(th: float) -> Callable[[], list[dict[str, Any]]]:
        # the app's own function (app/quant/signal_engines.blend_select), one pair at a time
        return lambda: sorted((t for rows in by_sym.values() for t in se.blend_select(rows, weight, 48, th)), key=lambda z: z["known"])

    elite = {k for k, v in dev_pf.items() if v >= 1.5}
    d: dict[str, Callable[[], list[dict[str, Any]]]] = {"FIFO": lambda: portfolio(tr)}
    for w in (24, 48):
        d[f"NOCONF_{w}"] = nconf(w)
    for k in (2, 3):
        for w in (24, 48, 96):
            d[f"VOTE_{k}_{w}"] = vote(k, w)
    for th in (1.5, 2.5, 3.5):
        d[f"SCORE_{th}"] = score(th)
    d["ELITE"] = lambda: portfolio([c for c in tr if c["eng"] in elite])
    return d


def stats(rs: list[dict[str, Any]], days: float) -> dict[str, Any]:
    if not rs:
        return {"n": 0, "per_day": 0.0, "win": 0.0, "pf": 0.0, "net_r": 0.0, "dd": 0.0, "net_per_dd": 0.0}
    rs = sorted(rs, key=lambda z: z["done"])
    r = np.array([z["net_r"] for z in rs])
    eq = np.cumsum(r)
    dd = float(np.max(np.maximum.accumulate(np.r_[0.0, eq])[1:] - eq))
    gl = -r[r < 0].sum()
    return {"n": len(r), "per_day": round(len(r) / days, 2), "win": round(100 * float((r > 0).mean()), 1),
            "pf": round(float(r[r > 0].sum() / gl), 2) if gl > 0 else 99.0, "net_r": round(float(r.sum()), 1),
            "dd": round(dd, 1), "net_per_dd": round(float(r.sum()) / dd, 2) if dd > 0 else 99.0}


def main() -> None:
    tr = trades()
    a, b = YEARS["2025"]
    dev_by: dict[str, list[float]] = {}
    for t in tr:
        if a <= t["known"] < b:
            dev_by.setdefault(t["eng"], []).append(t["net_r"])
    dev_avg = {k: float(np.mean(v)) for k, v in dev_by.items()}
    dev_pf = {k: float(np.sum([x for x in v if x > 0]) / max(1e-9, -np.sum([x for x in v if x < 0]))) for k, v in dev_by.items()}
    wraw = {k: max(0.0, v) for k, v in dev_avg.items()}
    mean = float(np.mean([v for v in wraw.values() if v > 0]))
    res: dict[str, Any] = {"designs": {}, "weights_2025_avg_r": {k: round(v, 3) for k, v in dev_avg.items()},
                           "weights": {k: round(v / mean, 4) for k, v in wraw.items()},
                           "elite": sorted(k for k, v in dev_pf.items() if v >= 1.5)}
    for name, fn in design_fns(tr, dev_avg, dev_pf).items():
        taken = fn()
        row = {y: stats([t for t in taken if lo <= t["known"] < hi], (hi - lo) / 86400) for y, (lo, hi) in YEARS.items()}
        d = row["2025"]
        row["dev_ok"] = d["win"] >= 68 and d["pf"] >= 1.30 and d["per_day"] >= 1.0
        row["gate_ok"] = all(row[y]["win"] >= 63 and row[y]["pf"] >= 1.15 and row[y]["per_day"] >= 1.0 for y in ("2024", "2026"))
        row["engines_used"] = {k: sum(1 for t in taken if t["eng"] == k) for k in sorted({t["eng"] for t in taken})}
        res["designs"][name] = row
        f = lambda s: f"n={s['n']:4d} ({s['per_day']:.1f}/g) %{s['win']:5.1f} PF {s['pf']:.2f} net {s['net_r']:+6.1f}R dd {s['dd']:5.1f}"  # noqa: E731
        print(f"{name:12s} dev_ok={row['dev_ok']!s:5s} gate={row['gate_ok']!s:5s} | 24 {f(row['2024'])} | 25 {f(row['2025'])} | 26 {f(row['2026'])}")
    cands = [(k, v) for k, v in res["designs"].items() if v["dev_ok"]]
    cands.sort(key=lambda kv: -kv[1]["2025"]["net_per_dd"])
    pick = cands[0][0] if cands else None
    res["dev_pick"] = pick
    res["shipped"] = pick if pick and res["designs"][pick]["gate_ok"] else None
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("dev pick:", pick, "| shipped:", res["shipped"])


if __name__ == "__main__":
    main()
