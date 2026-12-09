"""
XAUUSD accuracy study (owner's request, 2026-12-09: "XAUUSD için isabetli sinyal nasıl artar onu araştır").

Ideas from research, turned into rules fixed BEFORE the run (no tuning, one run):
  * W_MARKET   - real gold is closed Fri 21:00 UTC - Sun 22:00 UTC, PAXG is not: a signal known then cannot be
                 taken on XAUUSD at that price. Skip it (realism).
  * S_LDN_NY   - London + New York hours only: known hour in [07, 20) UTC on weekdays (most consistent results
                 in the London-NY overlap, worst in Asia; MQL5 XAUUSD session statistics, TU Research survey).
  * S_NO_ASIA  - skip only the Asian session: known hour in [22, 24) or [00, 06) UTC.
  * M_TSMOM6   - time-series momentum (Moskowitz-Ooi-Pedersen; gold timing studies): trade only in the direction
                 of gold's 126-day return known at the signal.
  * M_TSMOM12  - the same with the 252-day return.
  * V_CALM     - skip when the 4h ATR / price is above 85 % of its last 500 bars (stops are hit by noise).
  * T_125      - more signals: vote threshold 1.25 instead of 1.5 (no filter).
  * W_MARKET+T_125, S_NO_ASIA+T_125 - the realism / session filter with the lower threshold.
  * LDN_BRK      - a new standalone engine (London breakout of the Asian range, the most common XAUUSD bot idea in
                 open-source / MQL5 projects): Asian range = 1h bars 00:00-07:00 UTC; first 1h close above the high
                 (below the low) between 07:00 and 12:00 UTC opens long (short); stop at the other side of the range,
                 target 1.5x the risk, exit at 20:00 UTC otherwise; skip ranges wider than 1.5x the 1d ATR; weekdays.
                 Ships as an extra signal source if PF >= 1.2 in each of 2024, 2025, 2026, total PF >= 1.2, >= 60
                 trades a year.

Data: PAXGUSDT (the proxy every gold engine was researched on) 2020-07 .. now through the app's read-only relay
(QE_KLINES_URL), 0.05 % cost, the live gold engines, weights and 48 h window, one position at a time; a filtered
signal leaves gold flat (other engines' votes are unchanged).

Pass rules (fixed now), against LIVE, years 2021-2026:
  filters:  PF >= LIVE PF in >= 5 of 6 years, total net R >= 0.9 x LIVE, trades >= 60 % of LIVE, 2026 PF >= 1.15
  T_125 and combos (more signals): total net R > LIVE, trades > LIVE, PF >= LIVE PF - 0.05 in >= 5 of 6 years,
           2026 PF >= 1.15
Writes tools/gold_accuracy_result.json.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Callable, Optional

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))
sys.path.insert(0, str(REPO / "tools"))

import gold_search as G  # noqa: E402  (long-history settings: data from 2020-07)
import blend_study as BS  # noqa: E402
import engine_search as ES  # noqa: E402
import strategy_lab as L  # noqa: E402
from app.quant import engine_lab as E  # noqa: E402
from app.quant import signal_engines as se  # noqa: E402

OUT = REPO / "tools" / "gold_accuracy_result.json"
H4 = 4 * 3600


def gold_closed(ts: int) -> bool:
    d = datetime.fromtimestamp(int(ts), tz=timezone.utc)
    wd, h = d.weekday(), d.hour  # Mon=0 .. Sun=6
    return (wd == 4 and h >= 21) or wd == 5 or (wd == 6 and h < 22)


def hour(ts: int) -> int:
    return datetime.fromtimestamp(int(ts), tz=timezone.utc).hour


def momentum(days: int) -> Callable[[int], int]:
    bars = L.fetch_binance(G.SYM, "1d", G.CACHE, ES.START_1D_MS)
    t = np.array([b["time"] + 86400 for b in bars], dtype=np.int64)  # known at the daily close
    c = np.array([b["close"] for b in bars], dtype=float)

    def sign_at(ts: int) -> int:
        j = int(np.searchsorted(t, ts, side="right")) - 1
        if j < days:
            return 0
        return int(np.sign(c[j] - c[j - days]))

    return sign_at


def calm() -> Callable[[int], bool]:
    x = E.indicators(L.fetch_binance(G.SYM, "4h", G.CACHE, ES.START_MS))
    a = x["atr"] / np.maximum(x["c"], 1e-12)
    pct = np.full(len(a), 0.5)
    for i in range(len(a)):
        past = a[max(0, i - 500):i]
        past = past[np.isfinite(past)]
        if len(past) >= 50 and np.isfinite(a[i]):
            pct[i] = float(np.mean(past < a[i]))
    close_t = x["t"] + H4

    def ok(ts: int) -> bool:
        j = int(np.searchsorted(close_t, ts, side="right")) - 1
        return j < 0 or pct[j] <= 0.85

    return ok


def london_breakout() -> list[dict[str, Any]]:
    h = L.fetch_binance(G.SYM, "1h", G.CACHE, ES.START_MS)
    d = E.indicators(L.fetch_binance(G.SYM, "1d", G.CACHE, ES.START_1D_MS))
    d_close = d["t"] + 86400
    days: dict[int, list[dict[str, Any]]] = {}
    for b in h:
        days.setdefault(int(b["time"]) // 86400, []).append(b)
    out = []
    for day, bars in sorted(days.items()):
        if datetime.fromtimestamp(day * 86400, tz=timezone.utc).weekday() >= 5:
            continue
        asia = [b for b in bars if hour(b["time"]) < 7]
        if len(asia) < 7:
            continue
        hi, lo = max(b["high"] for b in asia), min(b["low"] for b in asia)
        j = int(np.searchsorted(d_close, day * 86400, side="right")) - 1
        if j < 14 or not np.isfinite(d["atr"][j]) or hi - lo > 1.5 * d["atr"][j] or hi <= lo:
            continue
        entry = None
        for b in bars:
            hr = hour(b["time"])
            if entry is None:
                if 7 <= hr < 12 and (b["close"] > hi or b["close"] < lo):
                    side = 1 if b["close"] > hi else -1
                    px = b["close"]
                    stop = lo if side == 1 else hi
                    risk = abs(px - stop)
                    if risk <= 0:
                        break
                    entry = {"dir": side, "px": px, "stop": stop, "tgt": px + side * 1.5 * risk, "risk": risk,
                             "known": int(b["time"]) + 3600}
                continue
            if b["time"] + 3600 <= entry["known"]:
                continue
            side, px, risk = entry["dir"], entry["px"], entry["risk"]
            hit_stop = b["low"] <= entry["stop"] if side == 1 else b["high"] >= entry["stop"]
            hit_tgt = b["high"] >= entry["tgt"] if side == 1 else b["low"] <= entry["tgt"]
            ex = entry["stop"] if hit_stop else entry["tgt"] if hit_tgt else (b["close"] if hr >= 19 else None)
            if ex is not None:
                cost_r = 2 * G.COST * px / risk
                out.append({"eng": "LDN_BRK", "dir": side, "known": entry["known"], "done": int(b["time"]) + 3600,
                            "net_r": side * (ex - px) / risk - cost_r})
                break
    return out


def yearly(taken: list[dict[str, Any]]) -> dict[str, Any]:
    row = {y: BS.stats([t for t in taken if lo <= t["known"] < hi], (hi - lo) / 86400) for y, (lo, hi) in G.YEARS.items()}
    allr = [t for t in taken if G.YEARS["2021"][0] <= t["known"] < G.YEARS["2026"][1]]
    row["total"] = BS.stats(allr, (G.YEARS["2026"][1] - G.YEARS["2021"][0]) / 86400)
    return row


def judge(name: str, row: dict[str, Any], live: dict[str, Any], more: bool) -> dict[str, Any]:
    ys = list(G.YEARS)
    if more:
        better = sum(row[y]["pf"] >= live[y]["pf"] - 0.05 for y in ys)
        ok = (row["total"]["net_r"] > live["total"]["net_r"] and row["total"]["n"] > live["total"]["n"]
              and better >= 5 and row["2026"]["pf"] >= 1.15)
    else:
        better = sum(row[y]["pf"] >= live[y]["pf"] for y in ys)
        ok = (better >= 5 and row["total"]["net_r"] >= 0.9 * live["total"]["net_r"]
              and row["total"]["n"] >= 0.6 * live["total"]["n"] and row["2026"]["pf"] >= 1.15)
    return {"years_ok": int(better), "passes": bool(ok)}


def main() -> None:
    se.registry.cache_clear()
    eng = se.engines(market="GOLD")
    cfg = se.blend_config("GOLD")
    w, th = cfg["weights"], float(cfg["threshold"])
    tr = G.trades(eng)
    mom6, mom12, calm_ok = momentum(126), momentum(252), calm()

    filters: dict[str, Optional[Callable[[dict[str, Any]], bool]]] = {
        "LIVE": None,
        "W_MARKET": lambda c: not gold_closed(c["known"]),
        "S_LDN_NY": lambda c: not gold_closed(c["known"]) and 7 <= hour(c["known"]) < 20,
        "S_NO_ASIA": lambda c: not (hour(c["known"]) >= 22 or hour(c["known"]) < 6),
        "M_TSMOM6": lambda c: mom6(c["known"]) == c["dir"],
        "M_TSMOM12": lambda c: mom12(c["known"]) == c["dir"],
        "V_CALM": lambda c: calm_ok(c["known"]),
    }
    res: dict[str, Any] = {"rules_tr": __doc__.strip().splitlines()[0]}
    rows: dict[str, Any] = {}
    for name, acc in filters.items():
        rows[name] = yearly(se.blend_select(tr, w, 48, th, accept=acc))
    for name, acc in (("T_125", None), ("W_MARKET+T_125", filters["W_MARKET"]), ("S_NO_ASIA+T_125", filters["S_NO_ASIA"])):
        rows[name] = yearly(se.blend_select(tr, w, 48, 1.25, accept=acc))
    rows["LDN_BRK"] = yearly(london_breakout())
    live = rows["LIVE"]
    for name, row in rows.items():
        if name == "LDN_BRK":
            ok = all(row[y]["pf"] >= 1.2 for y in ("2024", "2025", "2026")) and row["total"]["pf"] >= 1.2 and                 all(row[y]["n"] >= 60 for y in ("2024", "2025"))
            row["verdict"] = {"years_ok": sum(row[y]["pf"] >= 1.2 for y in G.YEARS), "passes": bool(ok)}
        elif name != "LIVE":
            row["verdict"] = judge(name, row, live, more="T_125" in name)
    res["results"] = rows
    res["passing"] = [k for k, v in rows.items() if k != "LIVE" and v["verdict"]["passes"]]
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    for name, row in rows.items():
        t = row["total"]
        v = row.get("verdict", {})
        print(f"{name:16s} n={t['n']:4d} isabet %{t['win']:5.1f} PF {t['pf']:5.2f} net {t['net_r']:+7.1f}R dd {t['dd']:5.1f} "
              f"| yıllar " + " ".join(f"{y[2:]}:{row[y]['pf']:.2f}" for y in G.YEARS) + (f" | {v}" if v else ""))
    print("passing:", res["passing"])


if __name__ == "__main__":
    main()
