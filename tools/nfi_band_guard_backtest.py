"""
Fee-aware multi-month backtest of the v12 NFI signal core: spec band guard vs ATR-scaled band guard.

Data comes from the live app's `/api/market/history` (real, non-synthetic candles only):
  * 3 months of 1h and 30m entry candles (the app caps a 90-day 15m request at 30m),
  * the last 30 days of native 15m candles,
  * 3 months of 1h / 4h informative candles for the HTF guards.

Exit model = NFI v12 geometry: entry at next bar open; SL = NFI structural stop; +1.0R banks 40% and
locks SL at entry + 0.20R; the 60% runner trails 2.2 x ATR and targets +2.4R; time stop after a
fixed number of bars. Intrabar ambiguity is resolved SL-first (conservative). Round-trip costs are
charged once per trade in R. One open position per pair at a time.

Usage:  backend/.venv/Scripts/python.exe tools/nfi_band_guard_backtest.py [--cache DIR]
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

import httpx
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))

from app.quant.nfi_freqcore_v12 import compute_nfi_from_candles  # noqa: E402

APP = "https://quantum-edge-terminal-production.up.railway.app"
PAIRS: list[tuple[str, float]] = [  # (symbol, round-trip cost as fraction of price: taker fees + spread/slippage)
    ("BTC/USDT", 0.0010),
    ("ETH/USDT", 0.0010),
    ("SOL/USDT", 0.0010),
    ("XRP/USDT", 0.0010),
    ("BNB/USDT", 0.0010),
    ("DOGE/USDT", 0.0010),
    ("ADA/USDT", 0.0010),
    ("AVAX/USDT", 0.0010),
    ("LINK/USDT", 0.0010),
    ("XAUUSD", 0.0002),
]
DATASETS: list[tuple[str, str, int]] = [("1h", "3A", 48), ("30m", "3A", 64), ("15m", "1A", 96)]  # tf, range, max hold bars
VARIANTS: list[tuple[str, float | None]] = [("SPEC_0.4%", None), ("ATR_0.15", 0.15)]


def fetch(symbol: str, tf: str, rng: str, cache: Path) -> list[dict[str, Any]]:
    key = cache / f"{symbol.replace('/', '')}_{tf}_{rng}.json"
    if key.exists():
        return json.loads(key.read_text(encoding="utf-8"))
    r = httpx.get(f"{APP}/api/market/history", params={"symbol": symbol, "timeframe": tf, "range": rng}, timeout=120)
    r.raise_for_status()
    body = r.json()
    if body.get("effective_timeframe") != tf:
        raise RuntimeError(f"{symbol} {tf} {rng}: app returned {body.get('effective_timeframe')}")
    rows = [c for c in body.get("candles", []) if not c.get("synthetic")][:-1]  # drop forming bar
    key.write_text(json.dumps(rows), encoding="utf-8")
    return rows


def simulate(a: dict[str, np.ndarray], cost_frac: float, max_hold: int) -> list[dict[str, Any]]:
    o, h, lo, c, atr, t_arr = a["opens"], a["highs"], a["lows"], a["closes"], a["nfi_atr14"], a["times"]
    sig = a["nfi_signal_dir"]
    n = len(c)
    trades: list[dict[str, Any]] = []
    busy_until = -1
    for t in np.nonzero(sig)[0]:
        t = int(t)
        if t <= busy_until or t + 1 >= n:
            continue
        d = int(sig[t])
        risk = float(a["nfi_sl_dist"][t])
        if risk <= 0:
            continue
        entry = float(o[t + 1])
        sl = entry - d * risk
        tp1, tp2 = entry + d * 1.0 * risk, entry + d * 2.4 * risk
        tp1_hit = False
        banked = 0.0
        best = entry
        exit_r = None
        k_end = min(n - 1, t + 1 + max_hold)
        for k in range(t + 1, k_end + 1):
            hk, lk, ok = float(h[k]), float(lo[k]), float(o[k])
            # 1. stop first (gap-through fills at the open)
            if (d == 1 and lk <= sl) or (d == -1 and hk >= sl):
                fill = (min(ok, sl) if d == 1 else max(ok, sl)) if k > t + 1 else sl
                exit_r = (fill - entry) * d / risk
                break
            fav = hk if d == 1 else lk
            # 2. TP1: bank 40% at +1R and lock the stop at +0.2R
            if not tp1_hit and ((d == 1 and hk >= tp1) or (d == -1 and lk <= tp1)):
                tp1_hit = True
                banked = 0.40 * 1.0
                sl = (max(sl, entry + 0.20 * risk) if d == 1 else min(sl, entry - 0.20 * risk))
            # 3. TP2 for the runner
            if tp1_hit and ((d == 1 and hk >= tp2) or (d == -1 and lk <= tp2)):
                exit_r = 2.4
                break
            # 4. runner trail (2.2 ATR from best price), applied for the next bar
            if tp1_hit:
                best = max(best, fav) if d == 1 else min(best, fav)
                trail = best - d * 2.2 * float(atr[k])
                sl = max(sl, trail) if d == 1 else min(sl, trail)
            if k == k_end:
                exit_r = (float(c[k]) - entry) * d / risk
        if exit_r is None:
            exit_r = (float(c[k_end]) - entry) * d / risk
        gross = banked + (0.60 if tp1_hit else 1.0) * exit_r
        cost_r = cost_frac * entry / risk
        net = gross - cost_r
        trades.append(
            {"t": int(t_arr[t]), "dir": d, "gross_r": gross, "cost_r": cost_r, "net_r": net, "tp1": tp1_hit, "exit_bar": k}
        )
        busy_until = k
    return trades


def stats(trades: list[dict[str, Any]], days: float) -> dict[str, Any]:
    if not trades:
        return {"n": 0, "per_day": 0.0, "win": 0.0, "pf": 0.0, "net": 0.0, "avg": 0.0, "dd": 0.0, "cost": 0.0}
    r = np.array([x["net_r"] for x in trades])
    gp, gl = float(r[r > 0].sum()), float(-r[r < 0].sum())
    eq = np.cumsum(r)
    dd = float(np.max(np.maximum.accumulate(np.r_[0.0, eq])[1:] - eq)) if len(eq) else 0.0
    return {
        "n": len(r),
        "per_day": len(r) / max(days, 1e-9),
        "win": 100.0 * float(np.mean(r > 0)),
        "pf": gp / gl if gl > 1e-9 else float("inf"),
        "net": float(r.sum()),
        "avg": float(r.mean()),
        "dd": dd,
        "cost": float(np.mean([x["cost_r"] for x in trades])),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(REPO / "tools" / ".bt_cache"))
    args = ap.parse_args()
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)

    results: dict[tuple[str, str], list[dict[str, Any]]] = {}
    days_by_tf: dict[str, float] = {}
    pair_rows: list[str] = []
    for sym, cost in PAIRS:
        try:
            htf = {"1h": fetch(sym, "1h", "3A", cache), "4h": fetch(sym, "4h", "3A", cache)}
        except Exception as exc:  # noqa: BLE001
            print(f"skip {sym}: {exc}")
            continue
        for tf, rng, hold in DATASETS:
            try:
                bars = fetch(sym, tf, rng, cache)
            except Exception as exc:  # noqa: BLE001
                print(f"skip {sym} {tf}: {exc}")
                continue
            if len(bars) < 300:
                print(f"skip {sym} {tf}: only {len(bars)} bars")
                continue
            days = (bars[-1]["time"] - bars[0]["time"]) / 86400.0
            days_by_tf[tf] = max(days_by_tf.get(tf, 0.0), days)
            med = float(np.median([b["close"] for b in bars[-200:]]))
            for vname, k in VARIANTS:
                a = compute_nfi_from_candles(bars, timeframe=tf, roundtrip_cost_px=med * cost, htf_bars=htf, band_buffer_atr=k)
                tr = simulate(a, cost, hold)
                for x in tr:
                    x["sym"] = sym
                results.setdefault((tf, vname), []).extend(tr)
                st = stats(tr, days)
                pair_rows.append(
                    f"{sym:10s} {tf:>4s} {vname:9s} n={st['n']:3d} ({st['per_day']:.2f}/g) win%={st['win']:5.1f} "
                    f"PF={st['pf']:5.2f} net={st['net']:+7.2f}R"
                )

    print("\n=== Per pair ===")
    print("\n".join(pair_rows))
    print("\n=== Portfolio (all pairs, after costs) ===")
    for tf, _, _ in DATASETS:
        for vname, _ in VARIANTS:
            tr = results.get((tf, vname), [])
            n_pairs = len({x["sym"] for x in tr}) or 1
            st = stats(sorted(tr, key=lambda x: x["t"]), days_by_tf.get(tf, 1.0))
            print(
                f"{tf:>4s} {vname:9s} trades={st['n']:4d} ({st['per_day'] / n_pairs:.2f}/pair/day) "
                f"win%={st['win']:5.1f} PF={st['pf']:5.2f} net={st['net']:+8.2f}R avg={st['avg']:+.3f}R "
                f"maxDD={st['dd']:6.2f}R avgCost={st['cost']:.3f}R"
            )
            months: dict[str, float] = {}
            for x in tr:
                mk = datetime.fromtimestamp(x["t"], tz=timezone.utc).strftime("%Y-%m")
                months[mk] = months.get(mk, 0.0) + x["net_r"]
            if months:
                print("      by month: " + " · ".join(f"{m} {v:+.1f}R" for m, v in sorted(months.items())))


if __name__ == "__main__":
    main()
