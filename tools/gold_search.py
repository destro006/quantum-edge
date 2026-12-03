"""
Gold: which engines give accurate XAUUSD signals, and a gold-only HARMAN built from them.

Data: Binance PAXGUSDT (gold-backed token, the proxy used throughout the research) 2024-01 .. now, timeframes
{15m, 30m, 1h, 2h, 4h, 1d} (15m / 30m added in the second run, for more gold signals); round-trip cost 0.05 % (XAUUSD spread + slippage). Same code as the app (engine_lab /
engine_projects); every classic family and every project setting is tried (tools/engine_search.py and
tools/project_search.py search spaces).

Third run (owner: "the best gold signal software"): the 2026 gold decline showed engines chosen in 2024-26 lean on
the uptrend, so the history now starts in 2020 and 2021, 2022 (a falling year) and 2023 join the gate:
  2b. Older-regime gate: each of 2021, 2022, 2023 with n >= 10 trades must have PF >= 1.0 and win >= 55 %.
      The gold HARMAN must also have PF >= 1.0 in each of 2021, 2022 and 2023.

Rule, fixed before the run (one instrument has fewer trades, so the counts are lower than for 9 crypto pairs):
  1. Development (2025): n >= 25, win >= 60 %, PF >= 1.15, net R > 0 in both halves of 2025.
  2. Gate (2024 and 2026, pass/fail only): each year n >= 15, win >= 57 %, PF >= 1.05.
  3. Stability: a classic family needs >= 2 passing variants; a project setting needs a passing neighbour setting.
  4. One engine per family: highest 2025 win rate (ties: 2025 PF).
  5. Gold HARMAN: weights = each engine's 2025 average R (>= 0, mean 1), 48 h window, one position at a time.
     Thresholds {1.0, 1.5, 2.0, 2.5}; choose on 2025 the best net R per unit of drawdown among those with
     win >= 65 %, PF >= 1.30 and >= 0.2 trades a day, then it must pass 2024 and 2026 with win >= 60 %,
     PF >= 1.15 and >= 0.15 trades a day; otherwise the next 2025 design that passes everything; else none.
Writes tools/gold_result.json and backend/app/quant/signal_engines_gold.json.

Usage:  python tools/gold_search.py
"""

from __future__ import annotations

from datetime import datetime, timezone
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
from app.quant import signal_engines as se  # noqa: E402
import build_engine_registry as BR  # noqa: E402
import engine_search as ES  # noqa: E402
import project_search as PS  # noqa: E402
import strategy_lab as L  # noqa: E402

SYM, COST = "PAXGUSDT", 0.0005
TFS = ("15m", "30m", "1h", "2h", "4h", "1d")
CACHE = REPO / "tools" / ".bt_cache"
OUT = REPO / "tools" / "gold_result.json"
DST = REPO / "backend" / "app" / "quant" / "signal_engines_gold.json"
Y2021, Y2022, Y2023 = 1609459200, 1640995200, 1672531200
YEARS = {"2021": (Y2021, Y2022), "2022": (Y2022, Y2023), "2023": (Y2023, ES.Y2024),
         "2024": (ES.Y2024, ES.Y2025), "2025": (ES.Y2025, ES.Y2026), "2026": (ES.Y2026, 1796169600)}
OLD_YEARS = ("2021", "2022", "2023")


def _period_long(t: int) -> str | None:
    if Y2021 <= t < Y2022:
        return "y2021"
    if Y2022 <= t < Y2023:
        return "y2022"
    if Y2023 <= t < ES.Y2024:
        return "y2023"
    return _period_short(t)


_period_short = ES._period
# the workers (forked) read these module globals: longer history and the extra periods
ES.START_MS = 1593561600000  # 2020-07-01 (PAXG on Binance; warm-up before 2021)
ES.START_1D_MS = 1593561600000
ES.PERIODS = ("y2021", "y2022", "y2023") + tuple(ES.PERIODS)
ES._period = _period_long


def _job(a: tuple[str, str]) -> dict[str, Any]:
    kind, tf = a
    fn = ES._work if kind == "classic" else PS._work
    return {"kind": kind, "res": fn((tf, SYM, COST, str(CACHE)))["res"]}


def _row(key: str, acc: dict[str, list[float]], kind: str) -> dict[str, Any]:
    parts = key.split("|")
    if kind == "classic":
        tf, fam, ex, side = parts
        params: dict[str, Any] = {}
    else:
        tf, fam, pk, ex, side = parts
        params = json.loads(pk)
    r = {"tf": tf, "family": fam, "params": params, "exit": ex, "side": side, "kind": kind, "pairs_profitable": 1,
         "dev": ES._merge([acc["h1_2025"], acc["h2_2025"]]), "h1": ES._merge([acc["h1_2025"]]), "h2": ES._merge([acc["h2_2025"]]),
         "y2024": ES._merge([acc["y2024"]]), "y2026": ES._merge([acc["y2026"]])}
    d = r["dev"]
    r["stage1"] = d["n"] >= 25 and d["win"] >= 60 and d["pf"] >= 1.15 and r["h1"]["net_r"] > 0 and r["h2"]["net_r"] > 0
    for y in ("y2021", "y2022", "y2023"):
        r[y] = ES._merge([acc[y]])
    old_ok = all(r[y]["n"] < 10 or (r[y]["pf"] >= 1.0 and r[y]["win"] >= 55) for y in ("y2021", "y2022", "y2023"))
    r["stage2"] = r["stage1"] and old_ok and all(r[y]["n"] >= 15 and r[y]["win"] >= 57 and r[y]["pf"] >= 1.05 for y in ("y2024", "y2026"))
    return r


def select_engines() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    jobs = [(k, tf) for tf in TFS for k in ("classic", "project")]
    with Pool(4) as pool:
        parts = pool.map(_job, jobs)
    rows: dict[str, dict[str, Any]] = {}
    for p in parts:
        for key, acc in p["res"].items():
            rows[f"{p['kind']}|{key}"] = _row(key, acc, p["kind"])
    passing_cls: dict[str, int] = {}
    for r in rows.values():
        if r["kind"] == "classic" and r["stage2"]:
            passing_cls[r["family"]] = passing_cls.get(r["family"], 0) + 1
    for key, r in rows.items():
        if not r["stage2"]:
            r["stable"] = False
        elif r["kind"] == "classic":
            r["stable"] = passing_cls.get(r["family"], 0) >= 2
        else:
            nb = [rows.get(f"project|{r['tf']}|{r['family']}|{n}|{r['exit']}|{r['side']}") for n in PS.neighbours(r["family"], r["params"])]
            r["neighbours_passing"] = sum(1 for x in nb if x and x["stage2"])
            r["neighbours_total"] = len(nb)
            r["stable"] = r["neighbours_passing"] >= 1
    chosen: dict[str, dict[str, Any]] = {}
    for r in sorted((r for r in rows.values() if r["stable"]), key=lambda r: (-r["dev"]["win"], -r["dev"]["pf"])):
        chosen.setdefault(r["family"], r)
    summary = {"variants": len(rows), "stage1": sum(r["stage1"] for r in rows.values()), "stage2": sum(r["stage2"] for r in rows.values()),
               "stable": sum(r["stable"] for r in rows.values()),
               "stage2_unstable": sorted([r for r in rows.values() if r["stage2"] and not r["stable"]], key=lambda r: -r["dev"]["win"])[:40]}
    return sorted(chosen.values(), key=lambda r: -r["dev"]["win"]), summary


def engine_entry(r: dict[str, Any], i: int) -> dict[str, Any]:
    fam = r["family"]
    return {
        "id": f"G_{fam}_{r['tf']}".upper(), "family": fam, "name_tr": E.family_name(fam), "label": BR.LABELS.get(fam, fam[:4]),
        "color": BR.COLORS[i % len(BR.COLORS)], "timeframe": r["tf"], "exit": r["exit"], "side": r["side"], "params": r["params"],
        "source": "gold-" + r["kind"], "gold_ok": True,
        "evidence": {"y2021": r["y2021"], "y2022": r["y2022"], "y2023": r["y2023"],
                     "y2024": r["y2024"], "y2025": r["dev"], "y2026": r["y2026"], "pairs_profitable": 1,
                     **({"neighbours_passing": r["neighbours_passing"], "neighbours_total": r["neighbours_total"]} if "neighbours_passing" in r else {})},
    }


def trades(engines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for e in engines:
        tf = e["timeframe"]
        x = E.indicators(L.fetch_binance(SYM, tf, CACHE, ES.START_1D_MS if tf == "1d" else ES.START_MS))
        sig, sl = E.family_signal(x, e["family"], se.SIDES[e["side"]], e.get("params"))
        for t in E.simulate(x, sig, sl, E.EXITS[e["exit"]], COST, E.MAX_HOLD[tf]):
            if t["resolved"]:
                sec = E.TF_SEC[tf]
                out.append({"eng": e["id"], "sym": SYM, "dir": t["dir"], "known": t["t"] + sec, "done": t["t_exit"] + sec, "net_r": t["net_r"]})
    return sorted(out, key=lambda z: (z["known"], z["eng"]))


def blend(engines: list[dict[str, Any]]) -> dict[str, Any]:
    import blend_study as BS

    tr = trades(engines)
    a, b = YEARS["2025"]
    dev: dict[str, list[float]] = {}
    for t in tr:
        if a <= t["known"] < b:
            dev.setdefault(t["eng"], []).append(t["net_r"])
    avg = {k: max(0.0, float(np.mean(v))) for k, v in dev.items()}
    pos = [v for v in avg.values() if v > 0]
    mean = float(np.mean(pos)) if pos else 1.0
    weights = {k: round(v / mean, 4) for k, v in avg.items()}
    designs: dict[str, Any] = {}
    for name, taken in [("FIFO", BS.portfolio(tr))] + [(f"SCORE_{th}", se.blend_select(tr, weights, 48, th)) for th in (1.0, 1.5, 2.0, 2.5)]:
        row = {y: BS.stats([t for t in taken if lo <= t["known"] < hi], (hi - lo) / 86400) for y, (lo, hi) in YEARS.items()}
        d = row["2025"]
        row["dev_ok"] = d["win"] >= 65 and d["pf"] >= 1.30 and d["per_day"] >= 0.2
        row["gate_ok"] = all(row[y]["win"] >= 60 and row[y]["pf"] >= 1.15 and row[y]["per_day"] >= 0.15 for y in ("2024", "2026")) and all(
            row[y]["n"] == 0 or row[y]["pf"] >= 1.0 for y in OLD_YEARS)
        designs[name] = row
    ranked = sorted((k for k, v in designs.items() if v["dev_ok"] and k != "FIFO"), key=lambda k: -designs[k]["2025"]["net_per_dd"])
    pick = ranked[0] if ranked else None
    shipped = next((k for k in ranked if designs[k]["gate_ok"]), None)
    return {"weights": weights, "designs": designs, "dev_pick": pick, "shipped": shipped}


def main() -> None:
    chosen, summary = select_engines()
    engines = [engine_entry(r, i) for i, r in enumerate(chosen)]
    bl = blend(engines) if engines else {"weights": {}, "designs": {}, "dev_pick": None, "shipped": None}
    res = {"summary": summary, "chosen": chosen, "blend": bl}
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    sh = bl["shipped"]
    note = "kuralın seçimi" if sh and sh == bl["dev_pick"] else (f"kuralın 2025 seçimi {bl['dev_pick']} kapıyı geçemedi; sıradaki ve tüm kapıları geçen {sh}" if sh else None)
    reg = {
        "generated_at": datetime.now(timezone.utc).isoformat(), "source": "tools/gold_search.py", "market": "GOLD",
        "rule_tr": ("Altın (PAXG vekili, %0,05 maliyet): 2025'te seçim (en az 25 işlem, isabet ≥ %60, PF ≥ 1,15, iki yarıyılda "
                    "kâr); 2024 ve 2026 kapısı (en az 15 işlem, isabet ≥ %57, PF ≥ 1,05); komşu ayar / ikinci varyant da geçmeli."),
        "consensus_window_h": None,
        "blend": ({"design": sh, "threshold": float(sh.split("_")[1]), "window_h": 48, "weights": bl["weights"], "selection_tr": note,
                   "evidence": {y: bl["designs"][sh][y] for y in YEARS}, "baseline_fifo": {y: bl["designs"]["FIFO"][y] for y in YEARS}}
                  if sh else None),
        "engines": engines,
    }
    DST.write_text(json.dumps(reg, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "stage2_unstable"}))
    for e in engines:
        ev = e["evidence"]
        print(f"  {e['id']:20s} {e['exit']:8s} {e['side']:8s} {json.dumps(e['params'])} 24 {ev['y2024']['n']}/{ev['y2024']['win']}/{ev['y2024']['pf']} "
              f"25 {ev['y2025']['n']}/{ev['y2025']['win']}/{ev['y2025']['pf']} 26 {ev['y2026']['n']}/{ev['y2026']['win']}/{ev['y2026']['pf']}")
    for k, v in bl["designs"].items():
        print(f"  {k:10s} dev={v['dev_ok']!s:5s} gate={v['gate_ok']!s:5s} " + " | ".join(
            f"{y} n={v[y]['n']} ({v[y]['per_day']}/g) %{v[y]['win']} PF {v[y]['pf']} {v[y]['net_r']:+}R dd {v[y]['dd']}" for y in YEARS))
    print("blend dev pick:", bl["dev_pick"], "shipped:", sh)


if __name__ == "__main__":
    main()
