"""
More signals study (owner's request, 2026-12-09: "Sinyallerin çoğalması için harmanın içine bu motorları veya ajanları
entegre et ... daha çok doğru sinyal lazım").

Ways to get more HARMAN signals, fixed BEFORE the run (no tuning, one run):
  T125      vote threshold 1.25 instead of 1.5
  T100      vote threshold 1.0
  STACK2    a second position on a pair is allowed while one is open, only in the same direction (max 2)
  DESK      the agent desk (technical + regime + engine council, app/ai/agent_desk.py, replayed causally) votes in
            the blend as one more engine "DESK"; its weight = its 2025 average R / the mean of the positive 2025
            average R of all engines (same recipe as every engine weight)
  DESK_T125 DESK with threshold 1.25
  UNION     coordinated: HARMAN first; when a pair is flat, the desk's own signal is taken too
Crypto: the 9 research pairs, 2024-2026, 0.1 % cost (as tools/blend_study.py), baseline = shipped SCORE_1.5.
Gold: PAXGUSDT 2021-2026, 0.05 % cost, baseline = shipped gold HARMAN with its Asian-session filter; every gold
variant keeps that filter.

Rule (fixed now), per market, against its baseline:
  ships if trades per day >= 1.15 x baseline, total net R >= baseline net R, and in each of 2024, 2025, 2026:
  PF >= max(1.15, baseline PF - 0.05) and win >= baseline win - 3 points.
If several pass, the one with the most net R ships. Writes tools/more_signals_result.json.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from typing import Any, Optional

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))
sys.path.insert(0, str(REPO / "tools"))

import blend_study as BS  # noqa: E402
import engine_search as ES  # noqa: E402
import gold_search as G  # noqa: E402  (also widens ES.START_MS to 2020-07 for gold; crypto restored below)
import strategy_lab as L  # noqa: E402
from app.ai import agent_desk as ad  # noqa: E402
from app.quant import engine_lab as E  # noqa: E402
from app.quant import signal_engines as se  # noqa: E402

OUT = REPO / "tools" / "more_signals_result.json"
CRYPTO_START_MS, CRYPTO_START_1D_MS = 1696118400000, 1672531200000  # as tools/engine_search.py: warm-up before 2024
RECENT = ("2024", "2025", "2026")


def x_of(sym: str, tf: str, start_ms: int) -> dict[str, np.ndarray]:
    return E.indicators(L.fetch_binance(sym, tf, BS.CACHE, start_ms))


def engine_trades(sym: str, cost: float, engines: list[dict[str, Any]], start: int, start_1d: int) -> list[dict[str, Any]]:
    out = []
    for e in engines:
        tf = e["timeframe"]
        x = x_of(sym, tf, start_1d if tf == "1d" else start)
        sig, sl = E.family_signal(x, e["family"], se.SIDES[e["side"]], e.get("params"))
        for t in E.simulate(x, sig, sl, E.EXITS[e["exit"]], cost, E.MAX_HOLD[tf]):
            if t["resolved"]:
                sec = E.TF_SEC[tf]
                out.append({"eng": e["id"], "sym": sym, "dir": t["dir"], "known": t["t"] + sec, "done": t["t_exit"] + sec, "net_r": t["net_r"]})
    return out


def desk_trades(sym: str, cost: float, tr: list[dict[str, Any]], weights: dict[str, float], start: int, start_1d: int,
                btc4: Optional[dict[str, np.ndarray]], is_btc: bool) -> list[dict[str, Any]]:
    packs: dict[str, list[dict[str, Any]]] = {}
    for t in tr:
        packs.setdefault(t["eng"], []).append({"direction": "BUY" if t["dir"] == 1 else "SELL", "entry_ts": t["known"]})
    pk = [{"engine": k, "supported": True, "signals": v} for k, v in packs.items()]
    x4, x1d = x_of(sym, "4h", start), x_of(sym, "1d", start_1d)
    rows = ad.replay_desk_signals(x4, x1d, btc4, pk, weights, is_btc, cost)
    return [{"eng": "DESK", "sym": sym, "dir": 1 if r["direction"] == "BUY" else -1, "known": int(r["known"]),
             "done": int(r["exit_ts"]), "net_r": float(r["net_r"])} for r in rows if r.get("outcome") in ("WIN", "LOSS")]


def stack2(rows: list[dict[str, Any]], weights: dict[str, float], th: float, accept=None) -> list[dict[str, Any]]:
    """blend_select scoring, but a second same-direction position may open while one is open (max 2)."""
    rows = sorted(rows, key=lambda z: (z["known"], z["eng"]))
    w = 48 * 3600
    taken: list[dict[str, Any]] = []
    for i, c in enumerate(rows):
        score, seen = float(weights.get(c["eng"], 0.0)), {c["eng"]}
        for p in sorted((r for j, r in enumerate(rows) if j != i and c["known"] - w <= r["known"] <= c["known"]), key=lambda z: -z["known"]):
            if p["eng"] in seen:
                continue
            seen.add(p["eng"])
            score += float(weights.get(p["eng"], 0.0)) * (1 if p["dir"] == c["dir"] else -1)
        if score < th or (accept is not None and not accept(c)):
            continue
        open_ = [t for t in taken if t["done"] > c["known"]]
        if len(open_) >= 2 or any(t["dir"] != c["dir"] for t in open_):
            continue
        taken.append(c)
    return taken


def union(harman: list[dict[str, Any]], desk: list[dict[str, Any]]) -> list[dict[str, Any]]:
    taken = list(harman)
    for d in sorted(desk, key=lambda z: z["known"]):
        if not any(t["known"] <= d["known"] < t["done"] for t in taken):
            taken.append(d)
    return sorted(taken, key=lambda z: z["known"])


def desk_weight(tr: list[dict[str, Any]], desk: list[dict[str, Any]], dev: tuple[int, int]) -> float:
    a, b = dev
    by: dict[str, list[float]] = {}
    for t in tr + desk:
        if a <= t["known"] < b:
            by.setdefault(t["eng"], []).append(t["net_r"])
    avg = {k: float(np.mean(v)) for k, v in by.items()}
    pos = [v for v in avg.values() if v > 0]
    return round(max(0.0, avg.get("DESK", 0.0)) / (float(np.mean(pos)) if pos else 1.0), 4)


def per_pair(variant: str, rows: list[dict[str, Any]], desk: list[dict[str, Any]], w: dict[str, float], th: float,
             accept) -> list[dict[str, Any]]:
    if variant == "BASE":
        return se.blend_select(rows, w, 48, th, accept=accept)
    if variant == "T125":
        return se.blend_select(rows, w, 48, 1.25, accept=accept)
    if variant == "T100":
        return se.blend_select(rows, w, 48, 1.0, accept=accept)
    if variant == "STACK2":
        return stack2(rows, w, th, accept)
    if variant == "DESK":
        return se.blend_select(rows + desk, w, 48, th, accept=accept)
    if variant == "DESK_T125":
        return se.blend_select(rows + desk, w, 48, 1.25, accept=accept)
    if variant == "UNION":
        return union(se.blend_select(rows, w, 48, th, accept=accept), [d for d in desk if accept is None or accept(d)])
    raise ValueError(variant)


VARIANTS = ("BASE", "T125", "T100", "STACK2", "DESK", "DESK_T125", "UNION")


def yearly(taken: list[dict[str, Any]], years: dict[str, tuple[int, int]]) -> dict[str, Any]:
    row = {y: BS.stats([t for t in taken if lo <= t["known"] < hi], (hi - lo) / 86400) for y, (lo, hi) in years.items()}
    lo, hi = min(v[0] for v in years.values()), max(v[1] for v in years.values())
    row["total"] = BS.stats([t for t in taken if lo <= t["known"] < hi], (hi - lo) / 86400)
    return row


def judge(row: dict[str, Any], base: dict[str, Any]) -> dict[str, Any]:
    ok_years = [y for y in RECENT if row[y]["pf"] >= max(1.15, base[y]["pf"] - 0.05) and row[y]["win"] >= base[y]["win"] - 3]
    more = row["total"]["per_day"] >= 1.15 * base["total"]["per_day"]
    net = row["total"]["net_r"] >= base["total"]["net_r"]
    return {"years_ok": ok_years, "more_signals": more, "net_ok": net, "passes": bool(len(ok_years) == 3 and more and net)}


def run_market(name: str, pairs: list[tuple[str, float]], engines: list[dict[str, Any]], cfg: dict[str, Any],
               years: dict[str, tuple[int, int]], start: int, start_1d: int, accept) -> dict[str, Any]:
    w0, th = dict(cfg["weights"]), float(cfg["threshold"])
    btc4 = x_of("BTCUSDT", "4h", start) if name == "crypto" else None
    per: dict[str, tuple[list, list]] = {}

    def job(pc: tuple[str, float]) -> tuple[str, list, list]:
        sym, cost = pc
        tr = engine_trades(sym, cost, engines, start, start_1d)
        desk = desk_trades(sym, cost, tr, w0, start, start_1d, btc4, name != "crypto" or sym == "BTCUSDT")
        return sym, tr, desk

    with ThreadPoolExecutor(max_workers=4) as ex:
        for sym, tr, desk in ex.map(job, pairs):
            per[sym] = (tr, desk)
            print(f"  {name} {sym}: {len(tr)} engine trades, {len(desk)} desk signals", flush=True)
    all_tr = [t for tr, _ in per.values() for t in tr]
    all_desk = [d for _, desk in per.values() for d in desk]
    w = {**w0, "DESK": desk_weight(all_tr, all_desk, years["2025"])}
    res: dict[str, Any] = {"desk_weight": w["DESK"], "desk_alone": yearly(all_desk, years)}
    for v in VARIANTS:
        taken = [t for sym, (tr, desk) in per.items() for t in per_pair(v, tr, desk, w, th, accept)]
        res[v] = yearly(taken, years)
    for v in VARIANTS[1:]:
        res[v]["verdict"] = judge(res[v], res["BASE"])
    passing = [v for v in VARIANTS[1:] if res[v]["verdict"]["passes"]]
    res["passing"] = passing
    res["ship"] = max(passing, key=lambda v: res[v]["total"]["net_r"]) if passing else None
    return res


def show(name: str, res: dict[str, Any], years: dict[str, tuple[int, int]]) -> None:
    print(f"== {name}  (desk weight {res['desk_weight']})")
    for v in ("desk_alone",) + VARIANTS:
        r = res[v]
        t = r["total"]
        print(f"  {v:10s} n={t['n']:5d} /gün {t['per_day']:5.2f} isabet %{t['win']:5.1f} PF {t['pf']:5.2f} net {t['net_r']:+8.1f}R dd {t['dd']:6.1f}"
              f" | " + " ".join(f"{y[2:]}:{r[y]['pf']:.2f}" for y in years) + (f" | {r['verdict']}" if "verdict" in r else ""))
    print(f"  passing: {res['passing']}  ship: {res['ship']}")


def main() -> None:
    se.registry.cache_clear()
    out: dict[str, Any] = {"rules_tr": __doc__.strip().splitlines()[0]}
    # gold first (gold_search widened ES.START_MS to 2020-07)
    gcfg = se.blend_config("GOLD")
    out["gold"] = run_market("gold", [(G.SYM, G.COST)], list(se.engines(include_blend_only=True, market="GOLD")), gcfg, G.YEARS, ES.START_MS,
                             ES.START_1D_MS, lambda c: se.session_ok(gcfg, c["known"]))
    show("gold", out["gold"], G.YEARS)
    ccfg = se.blend_config("CRYPTO")
    out["crypto"] = run_market("crypto", list(L.PAIRS), list(se.engines(include_blend_only=True)), ccfg, BS.YEARS, CRYPTO_START_MS, CRYPTO_START_1D_MS, None)
    show("crypto", out["crypto"], BS.YEARS)
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
