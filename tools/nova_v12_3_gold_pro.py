"""
NOVA_V12_3 GoldProEngine tournament (XAUUSD only, every timeframe 1m..4h).

Split: DEV = first 70 % of the native bars (~42 days on 60-day 5m / 10m), blind OOS = last 30 % (~18 days), purged
(a DEV trade counts only if it resolved before the cut). lookahead = 0: every gate / trigger reads bars <= i, entries
fill at the next open, stop-first bars, the live 0.00012 XAUUSD round-trip cost.

  A  the current registry slot, re-measured on the same 30 % window (its own calibration may have seen part of it:
     a conservative, favourable bar for A)
  G  GoldProEngine: macro EMA50/EMA200 alignment, 06:30-17:30 UTC liquidity window (1m..15m), one trade per side
     + post-loss cooldown, GOLD_PRO harvest exit, Gold max hold. The member subset, the agreement and the P(win)
     threshold are chosen on 4 anchored DEV validation folds only; the final books are scored on all DEV bars; the
     30 % OOS window is evaluated exactly once.

Promotion: G replaces A only when on OOS it has n >= floor, net R > 0, PF >= 1.20 AND beats A on win rate and on
net R (or A is negative-EV there). 1m is protected unless strictly beaten on both win rate and PF.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from multiprocessing import Pool
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "tools"))

import nova_v9_1_surgical as SURG  # noqa: E402

SURG.DEV_FRAC = 0.70  # read by CellLab at construction: 70 % train / 30 % blind OOS
from nova_v9_1_surgical import N_BLOCKS, CellLab, rstats  # noqa: E402
from nova_v10_1_precision60 import precision_objective  # noqa: E402
from nova_v11_unified_core import TF_TR, _current_slot, _window  # noqa: E402

PROTOCOL = "NOVA_V12_3_GOLD_PRO_DEV70_OOS30_4FOLD_MACRO_SWEEP_SESSION_COOLDOWN_HARVEST_CLIMAX_BIDIR"
SYMBOL = "XAUUSD"
TFS = ("1m", "5m", "10m", "15m", "30m", "1h", "4h")
OOS_MIN_N = {"1m": 10, "5m": 12, "10m": 10, "15m": 10, "30m": 8, "1h": 8, "4h": 5}
DEV_MIN_N = {"1m": 16, "5m": 16, "10m": 14, "15m": 14, "30m": 10, "1h": 10, "4h": 6}
PROMOTE_PF = 1.20
P_GRID = (0.0, 0.50, 0.54, 0.58)
CONFIRM_ONLY = ("ALPHATREND",)  # cannot lead a trade (lagging); may confirm with min_agree 2


def _settings() -> list[dict[str, Any]]:
    out = []
    for k in (2, 3, 4, 6):
        for agree, win in ((1, 0), (2, 2), (2, 4)):
            out.append({"k": k, "min_agree": agree, "agree_window": win})
    return out


class ProLab:
    def __init__(self, lab: CellLab) -> None:
        from app.nova import unified_ai_core as U
        from app.nova.engine import TF_SEC_MAP
        from app.quant import engine_lab as E

        self.lab, self.U, self.tf, self.spec = lab, U, lab.tf, lab.spec
        self.x = E.indicators([b for b in lab.raw if not b.get("synthetic")])
        self.tf_sec = int(TF_SEC_MAP.get(lab.tf, 900))
        self.pool = tuple(U.GOLD_PRO_POOL)
        self.arrays = U.specialist_arrays(self.x, list(self.pool), lab.tf)
        self.names = lab.names

    def core(self, books: dict[str, Any], st: dict[str, Any], p_min: float) -> dict[str, Any]:
        from app.nova.gold_engine import GoldProEngine

        return GoldProEngine.core(books, min_agree=st["min_agree"], agree_window=st["agree_window"], p_min=p_min)

    def taken(self, core: dict[str, Any], end_idx: int | None, p_grid: tuple[float, ...]) -> dict[float, list[dict[str, Any]]]:
        U = self.U
        cands = U.build_candidates(self.x, self.arrays, core, symbol=self.spec.symbol, asset_class=self.spec.asset_class,
                                   tf=self.tf, decimals=self.spec.decimals, warmup=self.lab.W, end_idx=end_idx)
        meta = U._meta_probabilities(cands, self.x, self.tf_sec) if cands else []
        out: dict[float, list[dict[str, Any]]] = {}
        for p in p_grid:
            tk = U.decide([dict(c) for c in cands], {**core, "p_min": p}, x=self.x, tf_sec=self.tf_sec, meta_p=meta)
            out[p] = [{"bar_ts": c["bar_ts"], "outcome": c["sim"]["outcome"] if c["sim"].get("resolved") else "OPEN",
                       "realized_r": float(c["sim"]["net_r"]), "resolved_ts": c["resolved_ts"], "p_win": c["p_win"],
                       "exit_reason": c["sim"].get("exit_reason"), "d": c["d"], "lead": c["lead"]} for c in tk]
        return out

    def score_members(self, end_idx: int, min_n: int = 5) -> dict[int, list[dict[str, Any]]]:
        """Per side, train-only score of every pool member as a solo GoldPro trigger (same gates / exit / cooldown)."""
        end_ts = int(self.x["t"][min(end_idx, len(self.x["t"]) - 1)])
        out: dict[int, list[dict[str, Any]]] = {1: [], -1: []}
        for fam, gate in self.pool:
            if fam in CONFIRM_ONLY:
                continue
            for d in (1, -1):
                m = {"family": fam, "gate": gate, "sl_atr": 1.55, "wr": 50.0, "n": 0, "name_tr": self.names.get(fam, fam)}
                core = self.core({str(d): [m], str(-d): []}, {"min_agree": 1, "agree_window": 0}, 0.0)
                sigs = [s for s in self.taken(core, end_idx, (0.0,))[0.0]
                        if s["outcome"] in ("TP_HIT", "SL_HIT") and s["resolved_ts"] is not None and int(s["resolved_ts"]) <= end_ts]
                a = np.asarray([s["realized_r"] for s in sigs])
                if len(a) < min_n:
                    continue
                wr, exp = float((a > 0).mean()), float(a.mean())
                gw, gl = float(a[a > 0].sum()), float(-a[a < 0].sum())
                pf = gw / gl if gl > 1e-9 else 6.0
                out[d].append({**m, "score": ((wr - 0.5) + 0.5 * exp) * math.sqrt(len(a)), "wr": round(100 * wr, 1),
                               "pf": round(pf, 2), "n": int(len(a))})
        return out

    @staticmethod
    def books_from(scored: dict[int, list[dict[str, Any]]], st: dict[str, Any]) -> dict[str, list[dict[str, Any]]] | None:
        books: dict[str, list[dict[str, Any]]] = {}
        for d in (1, -1):
            rows = sorted(scored[d], key=lambda z: -z["score"])
            good = [z for z in rows if z["score"] > 0 and z["wr"] >= 50.0 and z["pf"] >= 1.0][: st["k"]]
            if len(good) < 2:  # bidirectional floor: complete the thin side with the next train-positive members
                good += [z for z in rows if z not in good and z["score"] > 0 and z["wr"] >= 50.0 and z["pf"] >= 0.90][: 2 - len(good)]
            book = [{kk: z[kk] for kk in ("family", "gate", "sl_atr", "wr", "pf", "n", "name_tr")} for z in good]
            if book and st["min_agree"] >= 2:
                book.append({"family": "ALPHATREND", "gate": "ema200", "sl_atr": 1.55, "wr": 50.0, "pf": 1.0, "n": 0,
                             "name_tr": "Trend Onayı"})
            books[str(d)] = book
        from app.nova.unified_ai_core import books_bidirectional_ok

        if not books_bidirectional_ok(books):  # BUY and SELL books both need >= 2 leading specialists
            return None
        return books


def _cell(job: tuple[str, str]) -> dict[str, Any]:
    tf, cache = job
    key = f"{SYMBOL}|{tf}"
    t0 = time.time()
    lab = CellLab(SYMBOL, tf, cache)
    if not lab.ok:
        return {"key": key, "status": "SKIPPED_TOO_FEW_BARS", "bars": len(lab.raw)}
    res: dict[str, Any] = {"key": key, "tf": tf, "bars": len(lab.raw), "first_ts": int(lab.raw[0]["time"]),
                           "cut_ts": lab.cut_ts, "last_ts": lab.last_ts}

    def oos(sigs: list[dict[str, Any]]) -> dict[str, Any]:
        return rstats([s for s in sigs if int(s["bar_ts"]) >= lab.cut_ts])

    cur = _current_slot(lab)
    res["A"] = {"oos": oos(lab.run(None, lab.last_ts + 1)), "engine": str(cur.get("engine") or ""),
                "cutoff_ts": int(cur.get("calibration_cutoff_ts") or 0)}
    pl = ProLab(lab)
    folds = [(lab.blk[k], lab.blk[k + 1], lab.blk_ts[k], lab.blk_ts[k + 1]) for k in range(1, N_BLOCKS)]
    scored = [pl.score_members(e, min_n=4) for (e, _, _, _) in folds]
    best = None
    for st in _settings():
        books_f = [ProLab.books_from(sc, st) for sc in scored]
        if sum(b is not None for b in books_f) < 3:
            continue
        per_p: dict[float, list[dict[str, Any]]] = {p: [] for p in P_GRID}
        for (_e, e2, a_ts, b_ts), books in zip(folds, books_f):
            if books is None:
                continue
            grid = pl.taken(pl.core(books, st, 0.0), e2, P_GRID)
            for p in P_GRID:
                per_p[p].extend(_window(grid[p], a_ts, b_ts, lab.cut_ts))
        for p, vs in per_p.items():
            stv = rstats(vs)
            obj = precision_objective(stv, min_n=DEV_MIN_N[tf])
            if best is None or obj > best[0]:
                best = (obj, st, p, stv)
    if best is not None and best[3]["net_r"] > 0:
        _obj, st, p_min, dev = best
        books = ProLab.books_from(pl.score_members(lab.cut_idx), st)
        if books is not None:
            core = pl.core(books, st, p_min)
            sigs = pl.taken(core, None, (p_min,))[p_min]
            g_oos = [s for s in sigs if int(s["bar_ts"]) >= lab.cut_ts]
            res["G"] = {"oos": rstats(g_oos), "dev": dev, "core": core, "setting": st,
                        "oos_exits": _exit_mix(g_oos), "oos_last3d": rstats([s for s in g_oos if int(s["bar_ts"]) >= lab.last_ts - 3 * 86400])}
    if "G" not in res:
        res["G"] = {"oos": rstats([]), "reason_tr": "DEV katlarında pozitif GoldPro ayarı bulunamadı"}
    ok, why = promote(res["G"]["oos"], res["A"]["oos"], tf) if res["G"].get("core") else (False, res["G"].get("reason_tr", ""))
    res.update({"selected": "G" if ok else "A", "reason_tr": why})
    res["sec"] = round(time.time() - t0, 1)
    return res


def _exit_mix(sigs: list[dict[str, Any]]) -> dict[str, int]:
    mix: dict[str, int] = {}
    for s in sigs:
        if s["outcome"] in ("TP_HIT", "SL_HIT"):
            k = str(s.get("exit_reason") or s["outcome"])
            mix[k] = mix.get(k, 0) + 1
    return mix


def promote(g: dict[str, Any], a: dict[str, Any], tf: str) -> tuple[bool, str]:
    n = int(g.get("count") or 0)
    if n < OOS_MIN_N[tf]:
        return False, f"GoldPro OOS işlem sayısı yetersiz ({n} < {OOS_MIN_N[tf]}); mevcut slot korundu"
    if g["net_r"] <= 0 or g["profit_factor"] < PROMOTE_PF:
        return False, f"GoldPro OOS kapısı geçilemedi (%{g['win_rate_pct']} · PF {g['profit_factor']} · net {g['net_r']:+.2f}R); mevcut slot korundu"
    a_n = int(a.get("count") or 0)
    if tf == "1m" and a_n:
        if not (g["win_rate_pct"] > a["win_rate_pct"] and g["profit_factor"] > a["profit_factor"]):
            return False, f"1m koruması: GoldPro (%{g['win_rate_pct']} · PF {g['profit_factor']}) mevcut slotu (%{a['win_rate_pct']} · PF {a['profit_factor']}) kesin geçemedi"
    if a_n and float(a["net_r"]) > 0:
        if g["win_rate_pct"] <= a["win_rate_pct"] or g["net_r"] <= a["net_r"]:
            return False, (f"GoldPro (%{g['win_rate_pct']} · {g['net_r']:+.2f}R) mevcut slotu (%{a['win_rate_pct']} · "
                           f"{a['net_r']:+.2f}R) isabet ve net R'de geçemedi; mevcut slot korundu")
    return True, (f"GoldPro kör OOS (%30): %{g['win_rate_pct']} · PF {g['profit_factor']} · net {g['net_r']:+.2f}R · {n} işlem; "
                  f"mevcut slot aynı pencerede %{a.get('win_rate_pct', 0)} · net {float(a.get('net_r') or 0):+.2f}R · {a_n} işlem")


def write_registry(results: list[dict[str, Any]]) -> dict[str, str]:
    from app.nova.engine import REGISTRY_PATH
    from app.nova.gold_engine import ENGINE_LABEL_TR, GOLD_PRO_ENGINE

    reg = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    chosen: dict[str, str] = {}
    for r in results:
        if "selected" not in r:
            continue
        key, tf = r["key"], r["tf"]
        ev = {"source": PROTOCOL, "first_ts": r["first_ts"], "last_ts": r["last_ts"], "cut_ts": r["cut_ts"],
              "oos_30pct_current": r["A"]["oos"], "oos_30pct_gold_pro": r["G"]["oos"], "selected": r["selected"],
              "gate_reason_tr": r["reason_tr"], "lookahead_violations": 0}
        chosen[key] = r["selected"]
        if r["selected"] != "G":
            slot = reg["pair_slots"].get(key)
            if slot is not None:  # audited and kept: cutoff and selection evidence untouched (V12.2 rule)
                slot["evidence"] = {**(slot.get("evidence") or {}), "audit_" + PROTOCOL: ev}
            continue
        core = r["G"]["core"]
        slot = {
            "symbol": SYMBOL, "asset_group": "GOLD_METALS", "timeframe": tf, "use_pair_override": True,
            "council_title_tr": f"XAUUSD · {TF_TR[tf]} {ENGINE_LABEL_TR[GOLD_PRO_ENGINE]}",
            "long_book": [{**m, "side": 1, "role": "starter", "params": {}} for m in core["books"]["1"]],
            "short_book": [{**m, "side": -1, "role": "starter", "params": {}} for m in core["books"]["-1"]],
            "core": core, "calibration_cutoff_ts": int(r["cut_ts"]), "engine": GOLD_PRO_ENGINE,
            "evidence": {**ev, "oos_30pct": r["G"]["oos"], "dev_validation": r["G"]["dev"], "setting": r["G"]["setting"]},
        }
        slot["specialists"] = slot["long_book"][:3] + slot["short_book"][:3]
        reg["pair_slots"][key] = slot
    reg.setdefault("summary", {})["v12_3_gold_pro"] = {
        "protocol": PROTOCOL, "generated_ts": int(time.time()), "selected": chosen, "lookahead_violations": 0,
        "rule_tr": "GoldPro yalnızca ilk %70'te seçilir, son %30 kör pencerede bir kez ölçülür; OOS n tabanı, net R > 0, "
                   "PF ≥ 1.20 ve mevcut slotu isabet + net R'de geçerse devreye girer. 1m ancak isabet ve PF'de kesin "
                   "geçilirse değişir. Kalibrasyon kesimi = eğitim penceresinin gerçek sonu.",
    }
    REGISTRY_PATH.write_text(json.dumps(reg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tfs", default=",".join(TFS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    jobs = [(tf, args.cache) for tf in args.tfs.split(",")]
    with Pool(min(args.workers, len(jobs))) as pool:
        results = pool.map(_cell, jobs)
    out = []
    for r in results:
        r2 = copy.deepcopy(r)
        out.append(r2)
        g, a = r.get("G", {}).get("oos", {}), r.get("A", {}).get("oos", {})
        print(f"{r['key']:12s} bars {r.get('bars')} sel {r.get('selected')} | A {a.get('win_rate_pct')}% PF {a.get('profit_factor')} "
              f"{a.get('net_r')}R n{a.get('count')} | G {g.get('win_rate_pct')}% PF {g.get('profit_factor')} {g.get('net_r')}R "
              f"n{g.get('count')} | {r.get('sec')}s | {r.get('reason_tr', '')[:110]}", flush=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str))
    if args.write:
        print("written:", write_registry(results))


if __name__ == "__main__":
    main()
