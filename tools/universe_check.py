"""
Universe check: does HARMAN (unchanged: same engines, weights and threshold) hold on the app's other crypto pairs?

The 9 research pairs chose everything. The other pairs of the app's 50-pair crypto pool were never used for any
choice, so they are a genuine out-of-sample test. Binance spot, 2024-01 .. now, 0.15 % round-trip cost (smaller
coins have wider spreads), one position per pair.

Rule, fixed before the run: the extra pairs join the autonomous trader only if, all extra pairs together, every
year of 2024, 2025 and 2026 with at least 100 HARMAN trades has win >= 63 % and PF >= 1.15, and at least 60 % of
the pairs with >= 20 trades are profitable over the whole period. No pair-by-pair picking (that would fit to the
test). Writes tools/universe_result.json.

Usage:  python tools/universe_check.py
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))
sys.path.insert(0, str(REPO / "tools"))

from app.market.instruments import POOL_80_EXCHANGE_ROUTING  # noqa: E402
from app.quant import engine_lab as E  # noqa: E402
from app.quant import signal_engines as se  # noqa: E402
import blend_study as BS  # noqa: E402
import engine_search as ES  # noqa: E402
import strategy_lab as L  # noqa: E402

CACHE = REPO / "tools" / ".bt_cache"
COST = 0.0015
OUT = REPO / "tools" / "universe_result.json"
YEARS = {"2024": (ES.Y2024, ES.Y2025), "2025": (ES.Y2025, ES.Y2026), "2026": (ES.Y2026, 1796169600)}


def extra_pairs() -> list[tuple[str, str]]:
    research = {s for s, _ in L.PAIRS}
    out = []
    for sym, r in POOL_80_EXCHANGE_ROUTING.items():
        b = r.get("binance_symbol")
        if b and r.get("pool_group") == "CRYPTO_50" and b not in research:
            out.append((sym, str(b)))
    return out


def _fetch(b: str, tf: str) -> list[dict[str, Any]]:
    try:
        return L.fetch_binance(b, tf, CACHE, ES.START_1D_MS if tf == "1d" else ES.START_MS)
    except Exception as exc:  # delisted / not on spot
        print(f"  {b} {tf}: {exc}", file=sys.stderr)
        return []


def pair_trades(b: str) -> list[dict[str, Any]]:
    se.registry.cache_clear()
    engines = se.engines(include_blend_only=True)
    out = []
    for e in engines:
        tf = e["timeframe"]
        bars = _fetch(b, tf)
        if len(bars) < E.WARMUP + 50:
            continue
        x = E.indicators(bars)
        sig, sl = E.family_signal(x, e["family"], se.SIDES[e["side"]], e.get("params"))
        for t in E.simulate(x, sig, sl, E.EXITS[e["exit"]], COST, E.MAX_HOLD[tf]):
            if t["resolved"]:
                sec = E.TF_SEC[tf]
                out.append({"eng": e["id"], "sym": b, "dir": t["dir"], "known": t["t"] + sec, "done": t["t_exit"] + sec, "net_r": t["net_r"]})
    out.sort(key=lambda z: (z["known"], z["eng"]))
    cfg = se.blend_config()
    return se.blend_select(out, cfg["weights"], int(cfg["window_h"]), float(cfg["threshold"]))


def main() -> None:
    pairs = extra_pairs()
    print(f"{len(pairs)} extra pairs", file=sys.stderr)
    jobs = [(b, tf) for _, b in pairs for tf in ("2h", "4h", "1d")]
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda j: _fetch(*j), jobs))
    from multiprocessing import Pool

    with Pool(4) as pool:
        per = pool.map(pair_trades, [b for _, b in pairs])
    allt = [t for p in per for t in p]
    years = {}
    for y, (lo, hi) in YEARS.items():
        years[y] = BS.stats([t for t in allt if lo <= t["known"] < hi], (hi - lo) / 86400)
    per_pair = {}
    for (sym, b), tr in zip(pairs, per):
        r = [t["net_r"] for t in tr]
        per_pair[sym] = {"n": len(r), "net_r": round(float(np.sum(r)), 1) if r else 0.0,
                         "win": round(100 * float(np.mean(np.array(r) > 0)), 1) if r else None}
    eligible = [v for v in per_pair.values() if v["n"] >= 20]
    prof = sum(1 for v in eligible if v["net_r"] > 0)
    year_ok = all(v["win"] >= 63 and v["pf"] >= 1.15 for v in years.values() if v["n"] >= 100)
    share = prof / len(eligible) if eligible else 0.0
    res = {"pairs": len(pairs), "years": years, "per_pair": per_pair, "eligible_pairs": len(eligible), "profitable_pairs": prof,
           "profitable_share": round(share, 3), "passes": bool(year_ok and share >= 0.6 and any(v["n"] >= 100 for v in years.values())),
           "cost": COST}
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    for y, v in years.items():
        print(f"{y}: n={v['n']} ({v['per_day']}/g) win={v['win']} PF={v['pf']} net={v['net_r']:+}R dd={v['dd']}")
    print(f"profitable pairs {prof}/{len(eligible)} ({share:.0%}) -> passes={res['passes']}")


if __name__ == "__main__":
    main()
