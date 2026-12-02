"""
Supertrend engine calibration: which variant gives the MOST signals while staying accurate after costs?

Grid (all with the live exit family: part at +TP1 R, stop to entry, 3 ATR trail, 8R cap, 30-bar time stop,
stop = 2 ATR, stop-first, gap fills at the open, 0.10 % round-trip cost; PAXG 0.15 %):
    timeframe {1h, 2h, 4h} x Supertrend multiplier {2.0, 2.5, 3.0, 3.5} x filter {EMA200, EMA200+ADX>20, none}
    x first take-profit {0.5R, 0.7R, 1.0R}
Data: Binance spot, 9 crypto pairs + PAXGUSDT (gold proxy), 2024-01 .. now.
Selection uses 2025 only: a variant qualifies if PF >= 1.25 and win >= 55 % on 2025 and is profitable in both
halves of 2025; the qualifier with the most trades per day wins. 2024 (holdout) and 2026 (test) are then read.

Usage:  python tools/supertrend_calibration.py [--cache DIR]
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))
sys.path.insert(0, str(REPO / "tools"))

from app.quant.nfi_freqcore_v12 import _atr_adx_di, _ema  # noqa: E402
from app.quant.supertrend_4h import supertrend_direction  # noqa: E402
import strategy_lab as L  # noqa: E402

START_MS = 1696118400000  # 2023-10-01 (EMA200 warm-up before 2024)
Y2024, Y2025, MID2025, Y2026 = 1704067200, 1735689600, 1751328000, 1767225600
PAIRS = list(L.PAIRS) + [("PAXGUSDT", 0.0015)]
TFS = {"1h": 3600, "2h": 7200, "4h": 14400}
MULTS = (2.0, 2.5, 3.0, 3.5)
FILTERS = ("EMA200", "EMA200+ADX20", "NONE")
TP1S = (0.5, 0.7, 1.0)
SL_ATR, TRAIL_ATR, TP2_R, PART, MAX_HOLD = 2.0, 3.0, 8.0, 0.5, 30


def simulate(o, h, lo, c, atr, t, d, tp1_r, cost):  # noqa: ANN001
    n = len(o)
    if t + 1 >= n:
        return None
    risk = SL_ATR * float(atr[t])
    if not risk > 0:
        return None
    entry = float(o[t + 1])
    sl = entry - d * risk
    banked, rem, half, best, mfe = 0.0, 1.0, False, entry, 0.0
    k_end = t + 1 + MAX_HOLD
    if k_end >= n:
        return None
    exit_r = None
    for k in range(t + 1, k_end + 1):
        hk, lk, ok = float(h[k]), float(lo[k]), float(o[k])
        if (d == 1 and lk <= sl) or (d == -1 and hk >= sl):
            fill = (min(ok, sl) if d == 1 else max(ok, sl)) if k > t + 1 else sl
            exit_r = (fill - entry) * d / risk
            break
        fav = hk if d == 1 else lk
        mfe = max(mfe, (fav - entry) * d / risk)
        if not half and mfe >= tp1_r:
            half, banked, rem = True, PART * tp1_r, 1.0 - PART
            sl = max(sl, entry) if d == 1 else min(sl, entry)
        if half and mfe >= TP2_R:
            exit_r = TP2_R
            break
        if half:
            best = max(best, fav) if d == 1 else min(best, fav)
            tr = best - d * TRAIL_ATR * float(atr[k])
            sl = max(sl, tr) if d == 1 else min(sl, tr)
    if exit_r is None:
        exit_r = (float(c[k_end]) - entry) * d / risk
    return banked + rem * exit_r - cost * entry / risk, k


def stats(rs: list[tuple[int, float]], days: float) -> dict[str, Any]:
    if not rs:
        return {"n": 0, "per_day": 0.0}
    x = np.array([r for _, r in rs])
    gl = -x[x < 0].sum()
    return {"n": len(x), "per_day": round(len(x) / days, 2), "win": round(100 * float((x > 0).mean()), 1),
            "net_r": round(float(x.sum()), 1), "avg_r": round(float(x.mean()), 3),
            "pf": round(float(x[x > 0].sum() / gl), 2) if gl > 0 else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(REPO / "tools" / ".bt_cache"))
    ap.add_argument("--out", default=str(REPO / "tools" / "supertrend_calibration_result.json"))
    args = ap.parse_args()
    cache = Path(args.cache)
    trades: dict[tuple, list[tuple[int, float, str]]] = {}
    last_ts = 0
    for tf, sec in TFS.items():
        for sym, cost in PAIRS:
            bars = L.fetch_binance(sym, tf, cache, START_MS)
            t_arr = np.array([b["time"] for b in bars], dtype=np.int64)
            o, h, lo, c = (np.array([b[k] for b in bars], dtype=float) for k in ("open", "high", "low", "close"))
            last_ts = max(last_ts, int(t_arr[-1]))
            atr14, adx = _atr_adx_di(h, lo, c, 14)[:2]
            atr10 = _atr_adx_di(h, lo, c, 10)[0]
            ema200 = _ema(c, 200)
            for m in MULTS:
                st = supertrend_direction(h, lo, c, atr10, m)
                up = np.zeros(len(c), bool)
                dn = np.zeros(len(c), bool)
                up[1:] = (st[1:] > 0) & (st[:-1] <= 0)
                dn[1:] = (st[1:] < 0) & (st[:-1] >= 0)
                for flt, tp1 in itertools.product(FILTERS, TP1S):
                    key = (tf, m, flt, tp1)
                    busy = -1
                    for t in np.nonzero(up | dn)[0]:
                        t = int(t)
                        if t < 210 or t <= busy:
                            continue
                        d = 1 if up[t] else -1
                        if flt != "NONE" and not ((d == 1 and c[t] > ema200[t]) or (d == -1 and c[t] < ema200[t])):
                            continue
                        if flt == "EMA200+ADX20" and not adx[t] > 20:
                            continue
                        res = simulate(o, h, lo, c, atr14, t, d, tp1, cost)
                        if res is None:
                            continue
                        busy = res[1]
                        trades.setdefault(key, []).append((int(t_arr[t]), float(res[0]), sym))
            print(f"  {sym} {tf} done", file=sys.stderr)

    periods = {"holdout_2024": (Y2024, Y2025), "dev_2025": (Y2025, Y2026), "test_2026": (Y2026, last_ts + 1)}
    days = {k: (b - a) / 86400 for k, (a, b) in periods.items()}
    rows = []
    for key, tr in trades.items():
        rec: dict[str, Any] = {"tf": key[0], "mult": key[1], "filter": key[2], "tp1": key[3]}
        for p, (a, b) in periods.items():
            rec[p] = stats([(t, r) for t, r, _ in tr if a <= t < b], days[p])
        rec["dev_h1"] = round(sum(r for t, r, _ in tr if Y2025 <= t < MID2025), 1)
        rec["dev_h2"] = round(sum(r for t, r, _ in tr if MID2025 <= t < Y2026), 1)
        rec["paxg_test"] = stats([(t, r) for t, r, s in tr if s == "PAXGUSDT" and t >= Y2026], days["test_2026"])
        d = rec["dev_2025"]
        rec["qualifies"] = bool(d["n"] >= 60 and (d["pf"] or 0) >= 1.25 and d["win"] >= 55 and rec["dev_h1"] > 0 and rec["dev_h2"] > 0)
        rows.append(rec)
    live = next(r for r in rows if (r["tf"], r["mult"], r["filter"], r["tp1"]) == ("4h", 3.0, "EMA200", 0.7))
    quals = sorted([r for r in rows if r["qualifies"]], key=lambda r: -r["dev_2025"]["per_day"])
    res = {"live_engine": live, "champion": quals[0] if quals else None, "qualifiers": quals[:15],
           "n_variants": len(rows), "n_qualifiers": len(quals)}
    Path(args.out).write_text(json.dumps({**res, "all": rows}, indent=1), encoding="utf-8")

    def line(r: dict[str, Any]) -> str:
        f = lambda s: f"n={s['n']:4d} ({s['per_day']:.2f}/g) win={s.get('win', 0):5.1f} PF={s.get('pf')} net={s.get('net_r', 0):+6.1f}R"  # noqa: E731
        return f"{r['tf']:3s} x{r['mult']} {r['filter']:13s} tp1={r['tp1']} | 2025 {f(r['dev_2025'])} | 2026 {f(r['test_2026'])} | 2024 {f(r['holdout_2024'])}"

    print("LIVE      ", line(live))
    for r in quals[:15]:
        print("QUALIFIES ", line(r))
    print(f"{len(quals)}/{len(rows)} variants qualify on 2025")


if __name__ == "__main__":
    main()
