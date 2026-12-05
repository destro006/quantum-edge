"""
Evolution audit: Champion (live HARMAN) vs Challengers on data no research step has seen, plus the statistical
checks the earlier rounds did not run.

Data: Binance spot, 2020-07 .. now. 2021, 2022 and 2023 were NEVER used by any crypto research step (engines,
settings, blend, weights were all chosen on 2025 and gated on 2024/2026), so they are an untouched holdout here.
This script consumes that holdout once. Costs: 0.10 % round trip on the 9 core pairs, 0.15 % on the 41 extra
pool pairs; one position per pair; signals act from the close of their bar.

Champion  : live registry (15 engines + Supertrend, weighted vote, threshold 1.5).
Challengers (same data, costs, risk budget, periods):
  C1_HARMAN14   the previous 14-engine HARMAN (before volatility breakout)
  C2_FIFO       every champion engine, first signal while flat
  C3_ST_ONLY    Supertrend 4h alone
  C4_EQUAL_VOTE the champion's engines with equal weights (are the 2025 weights worth anything?)
  C5_WALKFWD    weights refit each year on the previous year only (anchored-free walk-forward), threshold 1.5

Decisions, fixed before the run (core 9 pairs unless stated):
  D1 Champion robustness: HOLDS if 2021-2023 aggregate PF >= 1.05 and PF >= 1.0 in at least 2 of the 3 years;
     otherwise DEGRADED (recommend suspension / rollback).
  D2 Promotion: a challenger replaces the champion only if on 2021-2023 it has higher PF, higher net R and a max
     drawdown no larger, and on 2024-2026 its PF is not lower by more than 0.05.
  D3 Significance: Deflated Sharpe Ratio of the champion's daily R (2021-2026) >= 0.95 with n_trials = all
     variants tried in the crypto research (engine 2,394 + projects 18,060 + model zoo 2,856 + 13 blend designs).
  D4 Selection overfitting: PBO (CSCV, 16 blocks, daily R 2024-2026) of the blend-design family < 0.5.
  D5 Cost robustness: champion PF >= 1.0 on 2021-2026 at 2x costs.
Writes tools/evolution_audit_result.json (read by the app's AI Strategy Evolution Center).

Usage:  python tools/evolution_audit.py
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from multiprocessing import Pool
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))
sys.path.insert(0, str(REPO / "tools"))

from app.market.instruments import POOL_80_EXCHANGE_ROUTING  # noqa: E402
from app.quant import engine_lab as E  # noqa: E402
from app.quant import signal_engines as se  # noqa: E402
from app.research import validation as V  # noqa: E402
import blend_study as BS  # noqa: E402
import strategy_lab as L  # noqa: E402

CACHE = REPO / "tools" / ".bt_cache"
START_MS = 1593561600000  # 2020-07-01: warm-up before 2021
OUT = REPO / "tools" / "evolution_audit_result.json"
Y = {"2021": 1609459200, "2022": 1640995200, "2023": 1672531200, "2024": 1704067200, "2025": 1735689600, "2026": 1767225600}
END = 1796515200  # 2026-12-05
YEARS = {k: (v, (list(Y.values()) + [END])[i + 1]) for i, (k, v) in enumerate(Y.items())}
HOLDOUT = ("2021", "2022", "2023")
RECENT = ("2024", "2025", "2026")
N_TRIALS = 2394 + 18060 + 2856 + 13
CORE = [s for s, _ in L.PAIRS]


def registries() -> dict[str, dict[str, Any]]:
    champ = json.loads((REPO / "backend" / "app" / "quant" / "signal_engines.json").read_text(encoding="utf-8"))
    prev = json.loads(subprocess.check_output(["git", "-C", str(REPO), "show", "b775933:backend/app/quant/signal_engines.json"]).decode())
    return {"CHAMPION": champ, "C1_HARMAN14": prev}


def _cands(args: tuple[str, float, list[dict[str, Any]], float]) -> list[dict[str, Any]]:
    """Every engine trade on one pair (resolved only), with when it became known and when it ended."""
    b, cost, engines, cost_mult = args
    out = []
    for e in engines:
        tf = e["timeframe"]
        try:
            bars = L.fetch_binance(b, tf, CACHE, START_MS)
        except Exception:
            continue
        if len(bars) < E.WARMUP + 50:
            continue
        x = E.indicators(bars)
        sig, sl = E.family_signal(x, e["family"], se.SIDES[e["side"]], e.get("params"))
        for t in E.simulate(x, sig, sl, E.EXITS[e["exit"]], cost * cost_mult, E.MAX_HOLD[tf]):
            if t["resolved"]:
                sec = E.TF_SEC[tf]
                out.append({"eng": e["id"], "sym": b, "dir": t["dir"], "known": t["t"] + sec, "done": t["t_exit"] + sec, "net_r": t["net_r"]})
    out.sort(key=lambda z: (z["known"], z["eng"]))
    return out


def all_cands(engines: list[dict[str, Any]], pairs: list[tuple[str, float]], cost_mult: float = 1.0) -> dict[str, list[dict[str, Any]]]:
    with Pool(4) as pool:
        res = pool.map(_cands, [(b, c, engines, cost_mult) for b, c in pairs])
    return {b: r for (b, _), r in zip(pairs, res)}


def harman(by_pair: dict[str, list[dict[str, Any]]], weights: dict[str, float], thr: float) -> list[dict[str, Any]]:
    return sorted((t for rows in by_pair.values() for t in se.blend_select(rows, weights, 48, thr)), key=lambda z: z["known"])


def fifo(by_pair: dict[str, list[dict[str, Any]]], keep: Callable[[dict[str, Any]], bool] = lambda t: True) -> list[dict[str, Any]]:
    return sorted((t for rows in by_pair.values() for t in BS.portfolio([r for r in rows if keep(r)])), key=lambda z: z["known"])


def daily(trades: list[dict[str, Any]], lo: int, hi: int) -> np.ndarray:
    """Daily R series (R credited on the exit day; days without exits = 0)."""
    days = np.zeros(max(1, (hi - lo) // 86400))
    for t in trades:
        if lo <= t["known"] < hi:
            i = min(len(days) - 1, max(0, (int(t["done"]) - lo) // 86400))
            days[i] += t["net_r"]
    return days


def metrics(trades: list[dict[str, Any]], lo: int, hi: int) -> dict[str, Any]:
    tr = sorted((t for t in trades if lo <= t["known"] < hi), key=lambda z: z["done"])
    r = np.array([t["net_r"] for t in tr])
    d = daily(trades, lo, hi)
    out = {"n": len(r), "per_day": round(len(r) / ((hi - lo) / 86400), 2)}
    if len(r):
        out.update({"win": round(100 * float((r > 0).mean()), 1), "pf": round(V.profit_factor(r), 3), "net_r": round(float(r.sum()), 1),
                    "exp_r": round(float(r.mean()), 4), "max_dd": round(V.max_drawdown(r), 1), "calmar": round(V.calmar(r), 2),
                    "sharpe": round(V.sharpe(d), 2), "sortino": round(V.sortino(d), 2)})
    return out


def table(trades: list[dict[str, Any]]) -> dict[str, Any]:
    out = {y: metrics(trades, *YEARS[y]) for y in YEARS}
    out["holdout"] = metrics(trades, YEARS["2021"][0], YEARS["2023"][1])
    out["recent"] = metrics(trades, YEARS["2024"][0], END)
    return out


def walk_forward(by_pair: dict[str, list[dict[str, Any]]], ids: set[str]) -> list[dict[str, Any]]:
    """Each year traded with weights fitted on the previous year only."""
    out = []
    ys = list(YEARS)
    for i in range(1, len(ys)):
        lo_p, hi_p = YEARS[ys[i - 1]]
        prev = {}
        for rows in by_pair.values():
            for t in rows:
                if lo_p <= t["known"] < hi_p:
                    prev.setdefault(t["eng"], []).append(t["net_r"])
        avg = {k: max(0.0, float(np.mean(v))) for k, v in prev.items() if k in ids}
        pos = [v for v in avg.values() if v > 0]
        mean = float(np.mean(pos)) if pos else 1.0
        w = {k: v / mean for k, v in avg.items()}
        lo, hi = YEARS[ys[i]]
        out += [t for t in harman(by_pair, w, 1.5) if lo <= t["known"] < hi]
    return out


def verdicts(res: dict[str, Any], champ_dsr: dict[str, float], pbo: dict[str, float], stress2: dict[str, Any]) -> dict[str, Any]:
    ch = res["core"]["CHAMPION"]
    years_ok = sum(1 for y in HOLDOUT if ch[y].get("pf", 0) >= 1.0)
    d1 = "HOLDS" if ch["holdout"].get("pf", 0) >= 1.05 and years_ok >= 2 else "DEGRADED"
    promos = {}
    for name, t in res["core"].items():
        if name == "CHAMPION":
            continue
        h, ch_h = t["holdout"], ch["holdout"]
        promos[name] = bool(h.get("pf", 0) > ch_h.get("pf", 0) and h.get("net_r", 0) > ch_h.get("net_r", 0)
                            and h.get("max_dd", 1e9) <= ch_h.get("max_dd", 0) and t["recent"].get("pf", 0) >= ch["recent"].get("pf", 0) - 0.05)
    return {
        "D1_champion_holdout": d1, "D1_years_pf_ge_1": years_ok,
        "D2_promote": promos,
        "D3_dsr": round(champ_dsr["dsr"], 4), "D3_significant": champ_dsr["dsr"] >= 0.95,
        "D4_pbo": round(pbo.get("pbo", float("nan")), 3), "D4_ok": bool(pbo.get("pbo", 1) < 0.5),
        "D5_pf_2x_cost": stress2.get("pf"), "D5_ok": bool((stress2.get("pf") or 0) >= 1.0),
    }


def main() -> None:
    regs = registries()
    extra = [(str(r["binance_symbol"]), 0.0015) for r in POOL_80_EXCHANGE_ROUTING.values()
             if r.get("pool_group") == "CRYPTO_50" and str(r["binance_symbol"]) not in CORE]
    core = list(L.PAIRS)
    res: dict[str, Any] = {"generated_at": datetime.now(timezone.utc).isoformat(), "n_trials": N_TRIALS, "core": {}, "extra": {}}
    champ = regs["CHAMPION"]
    ch_eng = champ["engines"]
    ids = {e["id"] for e in ch_eng}
    w, thr = champ["blend"]["weights"], float(champ["blend"]["threshold"])

    by_core = all_cands(ch_eng, core)
    prev = regs["C1_HARMAN14"]
    by_core_prev = all_cands(prev["engines"], core)
    champ_core = harman(by_core, w, thr)
    res["core"]["CHAMPION"] = table(champ_core)
    res["core"]["C1_HARMAN14"] = table(harman(by_core_prev, prev["blend"]["weights"], float(prev["blend"]["threshold"])))
    res["core"]["C2_FIFO"] = table(fifo(by_core))
    res["core"]["C3_ST_ONLY"] = table(fifo(by_core, lambda t: t["eng"] == "ST4H"))
    res["core"]["C4_EQUAL_VOTE"] = table(harman(by_core, {k: 1.0 for k in ids}, thr))
    res["core"]["C5_WALKFWD"] = table(walk_forward(by_core, ids))

    by_extra = all_cands(ch_eng, extra)
    res["extra"]["CHAMPION"] = table(harman(by_extra, w, thr))
    res["extra"]["C2_FIFO"] = table(fifo(by_extra))

    # statistics on the champion (core)
    lo, hi = YEARS["2021"][0], END
    d = daily(champ_core, lo, hi)
    dsr = V.deflated_sharpe(d, N_TRIALS)
    r_h = np.array([t["net_r"] for t in champ_core if YEARS["2021"][0] <= t["known"] < YEARS["2023"][1]])
    r_r = np.array([t["net_r"] for t in champ_core if t["known"] >= YEARS["2024"][0]])
    res["stats"] = {
        "dsr": dsr,
        "exp_r_ci_holdout": V.block_bootstrap_ci(r_h) if len(r_h) else None,
        "exp_r_ci_recent": V.block_bootstrap_ci(r_r) if len(r_r) else None,
        "mc_dd_holdout": V.mc_drawdown(r_h, n_sims=2000) if len(r_h) else None,
        "mc_dd_recent": V.mc_drawdown(r_r, n_sims=2000) if len(r_r) else None,
    }
    # PBO of the blend-design family on 2024-2026 (where the design was chosen)
    tr_all = [t for rows in by_core.values() for t in rows]
    a, b = YEARS["2025"]
    dev: dict[str, list[float]] = {}
    for t in tr_all:
        if a <= t["known"] < b:
            dev.setdefault(t["eng"], []).append(t["net_r"])
    dev_avg = {k: float(np.mean(v)) for k, v in dev.items()}
    dev_pf = {k: V.profit_factor(v) for k, v in dev.items()}
    designs = BS.design_fns(sorted(tr_all, key=lambda z: (z["known"], z["eng"])), dev_avg, dev_pf)
    lo2 = YEARS["2024"][0]
    mat = np.column_stack([daily(fn(), lo2, END) for fn in designs.values()])
    res["stats"]["pbo_designs"] = {**V.pbo_cscv(mat, n_splits=16), "designs": list(designs)}
    # cost stress
    stress = {}
    for mult in (1.5, 2.0):
        st = harman(all_cands(ch_eng, core, cost_mult=mult), w, thr)
        stress[str(mult)] = metrics(st, lo, hi)
    res["stats"]["cost_stress"] = stress
    res["decisions"] = verdicts(res, dsr, res["stats"]["pbo_designs"], stress["2.0"])
    OUT.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")

    def line(t: dict[str, Any]) -> str:
        return f"n={t['n']:5d} ({t['per_day']}/g) %{t.get('win')} PF {t.get('pf')} net {t.get('net_r')}R dd {t.get('max_dd')} sh {t.get('sharpe')}"

    for grp in ("core", "extra"):
        print(f"== {grp}")
        for name, t in res[grp].items():
            print(f"  {name:14s} HOLDOUT {line(t['holdout'])} | RECENT {line(t['recent'])}")
            print("      " + " ".join(f"{y}:PF{t[y].get('pf')}" for y in YEARS))
    print("stats:", json.dumps({k: v for k, v in res["stats"].items() if k != "pbo_designs"}, default=float)[:900])
    print("pbo:", res["stats"]["pbo_designs"]["pbo"])
    print("decisions:", json.dumps(res["decisions"]))


if __name__ == "__main__":
    main()
