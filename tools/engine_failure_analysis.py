"""
Engine failure analysis: WHY each HARMAN engine loses, which of its losing trades share a market condition, and
whether removing those conditions makes the engine and the blend better on data that did not choose the fix.

Data: Binance spot 2020-07 .. 2026-12-05 (9 core pairs, 0.10 % round trip), engines from the live registry
(backend/app/quant/signal_engines.json, Supertrend 4h included), the same simulation the research used
(app/quant/engine_lab.simulate). Every feature is causal: known at the close of the signal bar.

Features of each trade (at the signal bar):
  trend    dir x sign(close - EMA200) on the pair's last closed 4h bar     (+1 with the trend, -1 against)
  st4h     dir x Supertrend(10, 3) direction on the pair's last closed 4h bar
  btc      dir x sign(close - EMA200) on BTC's last closed 4h bar           (market regime)
  adx      ADX(14) of the engine's timeframe
  volp     ATR/close percentile over the previous 500 bars of the engine's timeframe (0..1)
  stretch  dir x (close - EMA20) / ATR                                        (how far the move already ran)
  rsi_ext  dir x (RSI14 - 50)                                                 (overbought for a BUY, oversold for a SELL)

Periods: HOLDOUT 2021-2023 (never used to build the engines), DEV 2024-2025, RECENT 2026.

Candidate fixes, fixed BEFORE any result (each drops the engine's trades that match):
  F_TREND    against the 4h EMA200 trend        F_ST      against Supertrend 4h
  F_BTC      against BTC's 4h trend             F_ADX18   ADX < 18 (no trend)
  F_VOL80    volatility percentile >= 0.80      F_STRETCH stretch > 2.5 ATR (late entry)
  F_RSI25    rsi_ext > 25 (chasing an extreme)

Acceptance rule per engine and fix (fixed before the run):
  on DEV and on HOLDOUT separately: the dropped trades have a NEGATIVE average R, the kept trades have a higher
  average R than all trades, and the fix keeps >= 60 % of the trades; then on RECENT the kept trades' average R
  is not lower than all trades' by more than 0.02 R. At most one fix per engine: the accepted one with the largest
  DEV gain in total R.
Blend: HARMAN (champion weights, 48 h window) with the accepted fixes; thresholds 1.5 / 1.25 / 1.0 are compared.
A fixed blend replaces the champion only if, on HOLDOUT and on RECENT separately, its PF is >= the champion's and
its net R is >= the champion's (the threshold choice is made on DEV: highest net R per max drawdown).

Writes tools/engine_failure_result.json.
Usage:  QE_KLINES_URL=<app>/api/evolution/klines python tools/engine_failure_analysis.py
"""

from __future__ import annotations

import json
from multiprocessing import Pool
from pathlib import Path
import sys
from typing import Any, Callable

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))
sys.path.insert(0, str(REPO / "tools"))

from app.quant import engine_lab as E  # noqa: E402
from app.quant import signal_engines as se  # noqa: E402
import strategy_lab as L  # noqa: E402

CACHE = REPO / "tools" / ".bt_cache"
OUT = REPO / "tools" / "engine_failure_result.json"
START_MS = 1593561600000  # 2020-07-01
Y = {"2021": 1609459200, "2022": 1640995200, "2023": 1672531200, "2024": 1704067200, "2025": 1735689600, "2026": 1767225600}
END = 1796515200  # 2026-12-05
PERIODS = {"HOLDOUT": (Y["2021"], Y["2024"]), "DEV": (Y["2024"], Y["2026"]), "RECENT": (Y["2026"], END)}
H4 = 14400

FIXES: dict[str, Callable[[dict[str, Any]], bool]] = {  # True = drop the trade
    "F_TREND": lambda f: f["trend"] < 0,
    "F_ST": lambda f: f["st4h"] < 0,
    "F_BTC": lambda f: f["btc"] < 0,
    "F_ADX18": lambda f: f["adx"] < 18.0,
    "F_VOL80": lambda f: f["volp"] >= 0.80,
    "F_STRETCH": lambda f: f["stretch"] > 2.5,
    "F_RSI25": lambda f: f["rsi_ext"] > 25.0,
}
FIX_TR = {
    "F_TREND": "4s EMA200 trendine ters", "F_ST": "Supertrend 4s yönüne ters", "F_BTC": "BTC 4s trendine ters",
    "F_ADX18": "trend yok (ADX < 18)", "F_VOL80": "aşırı oynaklık (en üst %20)", "F_STRETCH": "geç giriş (EMA20'den > 2,5 ATR uzak)",
    "F_RSI25": "aşırı uç RSI'ı kovalama",
}


def bars(sym: str, tf: str) -> list[dict[str, Any]]:
    """Newest cached download of the series (the cache key carries the download day), else fetch it."""
    hits = sorted(CACHE.glob(f"lab_{sym}_{tf}_{START_MS}_*.json"), key=lambda q: q.stat().st_mtime)
    if hits:
        return json.loads(hits[-1].read_text(encoding="utf-8"))
    return L.fetch_binance(sym, tf, CACHE, START_MS)


def registry() -> dict[str, Any]:
    return json.loads((REPO / "backend" / "app" / "quant" / "signal_engines.json").read_text(encoding="utf-8"))


def _ctx_4h(bars4: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    x = E.indicators(bars4)
    return {"close_ts": x["t"] + H4, "trend": np.sign(x["c"] - x["ema200"]), "st": x["st"]}


def _at(ctx: dict[str, np.ndarray], key: str, ts: int) -> float:
    j = int(np.searchsorted(ctx["close_ts"], ts, side="right")) - 1
    return float(ctx[key][j]) if j >= 210 else 0.0


def _vol_pct(x: dict[str, np.ndarray], i: int, look: int = 500) -> float:
    a = x["atr"] / np.maximum(x["c"], 1e-12)
    lo = max(0, i - look)
    past = a[lo:i]
    past = past[np.isfinite(past)]
    return float(np.mean(past < a[i])) if len(past) >= 50 and np.isfinite(a[i]) else 0.5


def _trades_for_pair(args: tuple[str, float, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    sym, cost, engines = args
    ctx = _ctx_4h(bars(sym, "4h"))
    btc = _ctx_4h(bars("BTCUSDT", "4h"))
    xs: dict[str, dict[str, np.ndarray]] = {}
    out: list[dict[str, Any]] = []
    for e in engines:
        tf = e["timeframe"]
        if tf not in xs:
            xs[tf] = E.indicators(bars(sym, tf))
        x = xs[tf]
        sig, sl = E.family_signal(x, e["family"], se.SIDES[e["side"]], e.get("params"))
        sec = E.TF_SEC[tf]
        for t in E.simulate(x, sig, sl, E.EXITS[e["exit"]], cost, E.MAX_HOLD[tf]):
            if not t["resolved"]:
                continue
            i, d = int(t["i"]), int(t["dir"])
            known = int(t["t"]) + sec
            atr = float(x["atr"][i]) or 1e-12
            out.append({
                "eng": e["id"], "sym": sym, "dir": d, "known": known, "done": int(t["t_exit"]) + sec, "net_r": float(t["net_r"]),
                "f": {
                    "trend": d * _at(ctx, "trend", known), "st4h": d * _at(ctx, "st", known), "btc": d * _at(btc, "trend", known),
                    "adx": float(x["adx"][i]), "volp": _vol_pct(x, i),
                    "stretch": d * (float(x["c"][i]) - float(x["ema20"][i])) / atr, "rsi_ext": d * (float(x["rsi14"][i]) - 50.0),
                },
            })
    out.sort(key=lambda z: (z["known"], z["eng"]))
    return out


def stats(rs: list[float]) -> dict[str, Any]:
    if not rs:
        return {"n": 0, "avg": 0.0, "net": 0.0, "win": 0.0, "pf": None}
    a = np.array(rs)
    gl = -a[a < 0].sum()
    return {"n": len(rs), "avg": round(float(a.mean()), 4), "net": round(float(a.sum()), 2), "win": round(100.0 * float(np.mean(a > 0)), 1),
            "pf": round(float(a[a > 0].sum() / gl), 3) if gl > 0 else None}


def in_period(t: dict[str, Any], p: str) -> bool:
    lo, hi = PERIODS[p]
    return lo <= t["known"] < hi


def bucket_table(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Average R per condition bucket, per period: where an engine loses."""
    specs = {
        "trend": [("ters", lambda v: v < 0), ("uyumlu", lambda v: v > 0)],
        "st4h": [("ters", lambda v: v < 0), ("uyumlu", lambda v: v > 0)],
        "btc": [("ters", lambda v: v < 0), ("uyumlu", lambda v: v > 0)],
        "adx": [("<18", lambda v: v < 18), ("18-25", lambda v: 18 <= v < 25), (">=25", lambda v: v >= 25)],
        "volp": [("düşük", lambda v: v < 0.33), ("orta", lambda v: 0.33 <= v < 0.8), ("aşırı", lambda v: v >= 0.8)],
        "stretch": [("<=1", lambda v: v <= 1.0), ("1-2.5", lambda v: 1.0 < v <= 2.5), (">2.5", lambda v: v > 2.5)],
        "rsi_ext": [("<=10", lambda v: v <= 10), ("10-25", lambda v: 10 < v <= 25), (">25", lambda v: v > 25)],
    }
    out: dict[str, Any] = {}
    for feat, buckets in specs.items():
        out[feat] = {}
        for name, fn in buckets:
            out[feat][name] = {p: stats([r["net_r"] for r in rows if in_period(r, p) and fn(r["f"][feat])]) for p in PERIODS}
    return out


def evaluate_fix(rows: list[dict[str, Any]], drop: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
    res: dict[str, Any] = {}
    for p in PERIODS:
        allr = [r["net_r"] for r in rows if in_period(r, p)]
        dropped = [r["net_r"] for r in rows if in_period(r, p) and drop(r["f"])]
        kept = [r["net_r"] for r in rows if in_period(r, p) and not drop(r["f"])]
        res[p] = {"all": stats(allr), "dropped": stats(dropped), "kept": stats(kept),
                  "keep_share": round(len(kept) / len(allr), 3) if allr else None}
    ok = True
    for p in ("DEV", "HOLDOUT"):
        r = res[p]
        if r["all"]["n"] < 10 or r["dropped"]["n"] < 3:
            ok = False
            continue
        ok &= r["dropped"]["avg"] < 0 and r["kept"]["avg"] > r["all"]["avg"] and (r["keep_share"] or 0) >= 0.60
    rc = res["RECENT"]
    if rc["all"]["n"] >= 5:
        ok &= rc["kept"]["avg"] >= rc["all"]["avg"] - 0.02
    res["accepted"] = bool(ok)
    res["dev_gain_r"] = round(res["DEV"]["kept"]["net"] - res["DEV"]["all"]["net"], 2)
    return res


def max_dd(rows: list[dict[str, Any]]) -> float:
    if not rows:
        return 0.0
    eq = np.cumsum([r["net_r"] for r in sorted(rows, key=lambda z: z["done"])])
    return float(np.max(np.maximum.accumulate(np.r_[0.0, eq])[1:] - eq))


def blend(by_pair: dict[str, list[dict[str, Any]]], weights: dict[str, float], thr: float,
          drop: dict[str, Callable[[dict[str, Any]], bool]]) -> list[dict[str, Any]]:
    out = []
    for rows in by_pair.values():
        keep = [r for r in rows if not (r["eng"] in drop and drop[r["eng"]](r["f"]))]
        out.extend(se.blend_select(keep, weights, 48, thr))
    return sorted(out, key=lambda z: z["known"])


def blend_table(trades: list[dict[str, Any]]) -> dict[str, Any]:
    out = {}
    for p, (lo, hi) in PERIODS.items():
        rows = [t for t in trades if lo <= t["known"] < hi]
        s = stats([t["net_r"] for t in rows])
        s["per_day"] = round(len(rows) / ((hi - lo) / 86400), 2)
        s["max_dd"] = round(max_dd(rows), 1)
        out[p] = s
    return out


def main() -> None:
    reg = registry()
    engines = reg["engines"]
    weights, thr0 = reg["blend"]["weights"], float(reg["blend"]["threshold"])
    with Pool(4) as pool:
        res = pool.map(_trades_for_pair, [(s, c, engines) for s, c in L.PAIRS])
    by_pair = {s: r for (s, _), r in zip(L.PAIRS, res)}
    allrows = [r for rows in by_pair.values() for r in rows]
    for r in allrows:  # blend_select expects these names
        r["dir"] = int(r["dir"])

    per_engine: dict[str, Any] = {}
    accepted: dict[str, str] = {}
    for e in engines:
        rows = [r for r in allrows if r["eng"] == e["id"]]
        fixes = {k: evaluate_fix(rows, fn) for k, fn in FIXES.items()}
        ok = {k: v for k, v in fixes.items() if v["accepted"]}
        pick = max(ok, key=lambda k: ok[k]["dev_gain_r"]) if ok else None
        if pick:
            accepted[e["id"]] = pick
        per_engine[e["id"]] = {
            "family": e["family"], "timeframe": e["timeframe"], "side": e["side"],
            "periods": {p: stats([r["net_r"] for r in rows if in_period(r, p)]) for p in PERIODS},
            "by_direction": {("BUY" if d == 1 else "SELL"): {p: stats([r["net_r"] for r in rows if r["dir"] == d and in_period(r, p)]) for p in PERIODS} for d in (1, -1)},
            "buckets": bucket_table(rows), "fixes": fixes, "accepted_fix": pick,
        }

    drop = {eid: FIXES[k] for eid, k in accepted.items()}
    champion = blend(by_pair, weights, thr0, {})
    designs = {"CHAMPION": blend_table(champion)}
    for th in (1.5, 1.25, 1.0):
        designs[f"FIXED_{th}"] = blend_table(blend(by_pair, weights, th, drop))
    cands = {k: v for k, v in designs.items() if k.startswith("FIXED_")}
    dev_pick = max(cands, key=lambda k: (cands[k]["DEV"]["net"] / max(cands[k]["DEV"]["max_dd"], 1e-9)))
    ch, pk = designs["CHAMPION"], designs[dev_pick]
    ships = all((pk[p]["pf"] or 0) >= (ch[p]["pf"] or 0) and pk[p]["net"] >= ch[p]["net"] for p in ("HOLDOUT", "RECENT"))

    result = {
        "periods": {k: list(v) for k, v in PERIODS.items()}, "fix_labels_tr": FIX_TR,
        "engines": per_engine, "accepted_fixes": accepted, "blend": designs, "dev_pick": dev_pick, "ship": ships,
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print("accepted fixes:", accepted)
    for k, v in designs.items():
        print(k, {p: {m: v[p][m] for m in ("n", "per_day", "win", "pf", "net", "max_dd")} for p in PERIODS})
    print("dev pick:", dev_pick, "ship:", ships)


if __name__ == "__main__":
    main()
