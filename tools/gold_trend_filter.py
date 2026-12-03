"""
Gold HARMAN with a trend filter: trade only while gold's last closed daily bar is above its 200-day EMA.

Why: the live gold HARMAN (tools/gold_search.py, chosen on 2024-26) lost money in 2021 (PF 0.78) and 2022
(PF 0.83), years when gold went sideways / down. The owner asked to test one filter for that.

Test, fixed before the run (one filter, no tuning): PAXGUSDT (gold proxy) 2021-2026, 0.05 % cost, same engines,
weights and threshold as the live gold HARMAN, one position at a time; a filtered-out signal leaves gold flat
(other engines' votes are unchanged). It ships if:
  * 2021, 2022, 2023: PF >= 1.0 in each year with at least 10 trades;
  * 2024 and 2026: PF >= 1.15 and win >= 60 %;
  * 2025: PF >= 1.30;
  * at least 0.1 trades a day over 2021-2026.
Writes tools/gold_trend_filter_result.json.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))
sys.path.insert(0, str(REPO / "tools"))

import gold_search as G  # noqa: E402  (long-history settings: data from 2020)
import blend_study as BS  # noqa: E402
import strategy_lab as L  # noqa: E402
from app.quant.nfi_freqcore_v12 import _ema  # noqa: E402
from app.quant import signal_engines as se  # noqa: E402

OUT = REPO / "tools" / "gold_trend_filter_result.json"


def daily_trend() -> tuple[np.ndarray, np.ndarray]:
    bars = L.fetch_binance(G.SYM, "1d", G.CACHE, 1593561600000)
    t = np.array([b["time"] + 86400 for b in bars], dtype=np.int64)  # known at the daily close
    c = np.array([b["close"] for b in bars], dtype=float)
    up = c > _ema(c, 200)
    up[:200] = False
    return t, up


def main() -> None:
    se.registry.cache_clear()
    eng = se.engines(market="GOLD")
    cfg = se.blend_config("GOLD")
    tr = G.trades(eng)
    t_close, up = daily_trend()

    def accept(c: dict) -> bool:
        j = int(np.searchsorted(t_close, int(c["known"]), side="right")) - 1
        return j >= 0 and bool(up[j])

    res = {}
    for name, taken in (("live", se.blend_select(tr, cfg["weights"], 48, cfg["threshold"])),
                        ("trend_filter", se.blend_select(tr, cfg["weights"], 48, cfg["threshold"], accept=accept))):
        res[name] = {y: BS.stats([t for t in taken if lo <= t["known"] < hi], (hi - lo) / 86400) for y, (lo, hi) in G.YEARS.items()}
        total_days = (G.YEARS["2026"][1] - G.YEARS["2021"][0]) / 86400
        res[name]["per_day_all"] = round(sum(res[name][y]["n"] for y in G.YEARS) / total_days, 3)
    f = res["trend_filter"]
    ok = (all(f[y]["n"] < 10 or f[y]["pf"] >= 1.0 for y in ("2021", "2022", "2023"))
          and all(f[y]["pf"] >= 1.15 and f[y]["win"] >= 60 for y in ("2024", "2026"))
          and f["2025"]["pf"] >= 1.30 and f["per_day_all"] >= 0.1)
    res["passes"] = bool(ok)
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    for name in ("live", "trend_filter"):
        print(name, "per_day_all", res[name]["per_day_all"])
        for y in G.YEARS:
            s = res[name][y]
            print(f"  {y}: n={s['n']} isabet %{s['win']} PF {s['pf']} net {s['net_r']:+}R dd {s['dd']}")
    print("passes:", ok)


if __name__ == "__main__":
    main()
