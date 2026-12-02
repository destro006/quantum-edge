"""
Confluence study: is a signal more accurate when another engine already pointed the same way on the same pair?

For every finished trade of every registry engine (plus Supertrend 4h) on 9 Binance crypto pairs, count the
OTHER engines whose signal in the same direction on the same pair was given within the previous W hours
(signals before this one only: causal). Compare hit rate / PF of confirmed vs unconfirmed trades per year.
Rule, fixed before the run: a "confirmed" mark is shipped only if, for some W, confirmed trades beat the rest on
both hit rate and PF in each of 2024, 2025 and 2026, with at least 40 confirmed trades a year.

Usage:  python tools/confluence_study.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))
sys.path.insert(0, str(REPO / "tools"))

from app.quant import engine_lab as E  # noqa: E402
from app.quant import signal_engines as se  # noqa: E402
from app.quant import supertrend_4h as st4h  # noqa: E402
import engine_search as ES  # noqa: E402
import strategy_lab as L  # noqa: E402

CACHE = REPO / "tools" / ".bt_cache"
WINDOWS_H = (12, 24, 48, 96)
YEARS = {"2024": (ES.Y2024, ES.Y2025), "2025": (ES.Y2025, ES.Y2026), "2026": (ES.Y2026, 1 << 40)}
OUT = REPO / "tools" / "confluence_result.json"


def trades() -> list[dict[str, Any]]:
    se.registry.cache_clear()
    out: list[dict[str, Any]] = []
    for sym, cost in L.PAIRS:
        for e in se.engines():
            tf = e["timeframe"]
            bars = L.fetch_binance(sym, tf, CACHE, ES.START_1D_MS if tf == "1d" else ES.START_MS)
            x = E.indicators(bars)
            sig, sl = E.family_signal(x, e["family"], se.SIDES[e["side"]], e.get("params"))
            for t in E.simulate(x, sig, sl, E.EXITS[e["exit"]], cost, E.MAX_HOLD[tf]):
                if t["resolved"]:
                    # the signal is known when its bar closes
                    out.append({"eng": e["id"], "sym": sym, "dir": t["dir"], "known": t["t"] + E.TF_SEC[tf], "net_r": t["net_r"]})
        bars = L.fetch_binance(sym, "4h", CACHE, ES.START_MS)
        for s in st4h.historical_signals(bars, 2e9):
            if s["outcome"] != "OPEN":
                out.append({"eng": "ST4H", "sym": sym, "dir": 1 if s["direction"] == "BUY" else -1,
                            "known": s["entry_ts"], "net_r": float(s["net_r"])})
    return out


def stat(rs: list[float]) -> dict[str, Any]:
    if not rs:
        return {"n": 0}
    r = np.array(rs)
    gl = -r[r < 0].sum()
    return {"n": len(r), "win": round(100 * float((r > 0).mean()), 1), "pf": round(float(r[r > 0].sum() / gl), 2) if gl > 0 else 99.0,
            "net_r": round(float(r.sum()), 1)}


def main() -> None:
    tr = trades()
    by = {}
    for t in tr:
        by.setdefault((t["sym"], t["dir"]), []).append(t)
    res: dict[str, Any] = {"windows": {}}
    ship = None
    for w in WINDOWS_H:
        for t in tr:
            peers = by[(t["sym"], t["dir"])]
            t[f"c{w}"] = len({p["eng"] for p in peers if p["eng"] != t["eng"] and t["known"] - w * 3600 <= p["known"] <= t["known"]})
        row = {}
        ok = True
        for y, (a, b) in YEARS.items():
            yr = [t for t in tr if a <= t["known"] < b]
            conf = stat([t["net_r"] for t in yr if t[f"c{w}"] >= 1])
            rest = stat([t["net_r"] for t in yr if t[f"c{w}"] == 0])
            two = stat([t["net_r"] for t in yr if t[f"c{w}"] >= 2])
            row[y] = {"confirmed": conf, "unconfirmed": rest, "confirmed_2plus": two, "all": stat([t["net_r"] for t in yr])}
            ok = ok and conf["n"] >= 40 and rest["n"] > 0 and conf["win"] > rest["win"] and conf["pf"] > rest["pf"]
        row["passes"] = ok
        res["windows"][str(w)] = row
        if ok and ship is None:
            ship = w
        print(f"W={w:3d}h passes={ok}")
        for y in YEARS:
            c, u, t2 = row[y]["confirmed"], row[y]["unconfirmed"], row[y]["confirmed_2plus"]
            print(f"   {y}: teyitli n={c['n']:4d} %{c.get('win', 0):5.1f} PF {c.get('pf', 0):5.2f} | teyitsiz n={u['n']:4d} %{u.get('win', 0):5.1f} PF {u.get('pf', 0):5.2f} | 2+ teyit n={t2['n']:4d} %{t2.get('win', 0):5.1f} PF {t2.get('pf', 0):5.2f}")
    res["ship_window_h"] = ship
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("ship window:", ship)


if __name__ == "__main__":
    main()
