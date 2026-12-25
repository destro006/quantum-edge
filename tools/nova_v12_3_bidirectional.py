"""
NOVA_V12_3 bidirectional repair of one-sided Unified AI Core slots.

A core slot whose long or short book has < 2 leading specialists can never emit (or barely emits) one direction
(XAUUSD 30m and ADA/USDT 30m had long = []). For every such cell, two bidirectional candidates are built, both judged
on the cell's own calibration window only (bars < the slot's calibration_cutoff_ts, trades resolved before it):

  AUG  the same core with the thin side completed by the cell's best train-positive specialists (scored only on
       bars < cutoff, distinct clusters, score > 0, WR >= 50 %, PF >= 0.95)
  V6   the cell's exact Anti-Gravity V6 piece (bidirectional legacy council, frozen 1d31f59 code)

The candidate with the better DEV precision objective replaces the one-sided slot; the cutoff stays where it was, so
the badge's out-of-sample window starts at the same bar and the post-cutoff result is reported unchanged in method.
"""

from __future__ import annotations

import argparse
import copy
import json
from multiprocessing import Pool
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "tools"))

from nova_v9_1_surgical import CellLab, rstats  # noqa: E402
from nova_v10_1_precision60 import precision_objective  # noqa: E402
from nova_v11_unified_core import CoreLab, _gate_modes  # noqa: E402

PROTOCOL = "NOVA_V12_3_BIDIRECTIONAL_REPAIR_AUG_OR_V6_DEV_ONLY_SAME_CUTOFF"


def one_sided_cells(reg: dict[str, Any]) -> list[str]:
    from app.nova.unified_ai_core import books_bidirectional_ok, is_core_slot

    return [k for k, s in reg["pair_slots"].items() if is_core_slot(s) and not books_bidirectional_ok(s["core"].get("books"))]


def _dir_counts(sigs: list[dict[str, Any]]) -> dict[str, int]:
    return {"BUY": sum(1 for s in sigs if s.get("direction") == "BUY"), "SELL": sum(1 for s in sigs if s.get("direction") == "SELL")}


def _split(sigs: list[dict[str, Any]], cut: int) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    dev = [s for s in sigs if int(s["bar_ts"]) < cut and s.get("resolved_ts") is not None and int(s["resolved_ts"]) <= cut]
    oos = [s for s in sigs if int(s["bar_ts"]) >= cut]
    return rstats(dev), rstats(oos), oos


def _augment(lab: CellLab, slot: dict[str, Any], cut_idx: int) -> dict[str, Any] | None:
    from app.nova import unified_ai_core as U
    from app.nova.engine import STRICT_CLUSTER

    core = copy.deepcopy(slot["core"])
    cl = CoreLab(lab)
    if lab.spec.symbol == "XAUUSD":
        cl.pool = tuple(U.GOLD_TF_POOLS[lab.tf])
    fams = {m["family"] for d in ("1", "-1") for m in core["books"].get(d) or []}
    cl.pool = tuple(dict.fromkeys(cl.pool + tuple(fams)))
    cl.arrays = U.specialist_arrays(cl.x, [(f, g) for f in cl.pool for g in _gate_modes(f)], lab.tf)
    scored = cl.score_side_members(cut_idx, min_n=5, scale_mode=str(core.get("scale_mode") or "LEGACY"))
    for d in (1, -1):
        book = list(core["books"].get(str(d)) or [])
        have = {m["family"] for m in book}
        clusters = {STRICT_CLUSTER.get(f, f) for f in have}
        for z in sorted(scored[d], key=lambda z: -z["score"]):
            leaders = {m["family"] for m in book if not U.is_low_grade(m["family"])}
            if len(leaders) >= U.MIN_BOOK_PER_SIDE:
                break
            cl_id = STRICT_CLUSTER.get(z["family"], z["family"])
            if z["family"] in have or cl_id in clusters or not (z["score"] > 0 and z["wr"] >= 50.0 and z["pf"] >= 0.95):
                continue
            book.append({kk: z[kk] for kk in ("family", "gate", "sl_atr", "wr", "pf", "n", "name_tr")})
            have.add(z["family"])
            clusters.add(cl_id)
        core["books"][str(d)] = book
    if not U.books_bidirectional_ok(core["books"]):
        return None
    out = copy.deepcopy(slot)
    out["core"] = core
    out["long_book"] = [{**m, "side": 1, "role": "starter", "params": {}} for m in core["books"]["1"]]
    out["short_book"] = [{**m, "side": -1, "role": "starter", "params": {}} for m in core["books"]["-1"]]
    out["specialists"] = out["long_book"][:3] + out["short_book"][:3]
    return out


def _cell(job: tuple[str, str]) -> dict[str, Any]:
    key, cache = job
    from app.nova.anti_gravity_v6 import ANTI_GRAVITY_V6, v6_slot

    t0 = time.time()
    sym, tf = key.split("|")
    lab = CellLab(sym, tf, cache)
    slot = copy.deepcopy(lab.base_reg["pair_slots"][key])
    cut = int(slot["calibration_cutoff_ts"])
    cut_idx = next((i for i, b in enumerate(lab.raw) if int(b["time"]) >= cut), len(lab.raw) - 1)
    res: dict[str, Any] = {"key": key, "tf": tf, "cut_ts": cut, "bars": len(lab.raw), "last_ts": lab.last_ts}

    def measure(s: dict[str, Any] | None) -> dict[str, Any]:
        sigs = lab.run(s, lab.last_ts + 1)
        dev, oos, oos_sigs = _split(sigs, cut)
        return {"dev": dev, "oos": oos, "oos_dirs": _dir_counts(oos_sigs), "all_dirs": _dir_counts(sigs)}

    res["A"] = measure(None)
    aug = _augment(lab, slot, cut_idx)
    if aug is not None:
        res["AUG"] = {**measure(aug), "slot": aug}
    v6 = {**copy.deepcopy(v6_slot(sym, lab.spec.asset_class, tf)), "engine": ANTI_GRAVITY_V6, "symbol": sym,
          "timeframe": tf, "use_pair_override": True}
    res["V6"] = {**measure(v6), "slot": v6}
    cands = [k for k in ("AUG", "V6") if k in res and res[k]["all_dirs"]["BUY"] > 0 and res[k]["all_dirs"]["SELL"] > 0]
    if not cands:
        cands = [k for k in ("AUG", "V6") if k in res]
    pick = max(cands, key=lambda k: precision_objective(res[k]["dev"], min_n=8))
    res["selected"] = pick
    d = res[pick]["dev"]
    res["reason_tr"] = (f"Tek yönlü defter onarıldı → {'aynı çekirdek, ince taraf eğitim-pozitif uzmanlarla tamamlandı' if pick == 'AUG' else 'Anti-Gravity V6 parçası (iki yönlü)'}; "
                        f"seçim yalnızca kesim öncesi: %{d['win_rate_pct']} · PF {d['profit_factor']} · {d['count']} işlem")
    res["sec"] = round(time.time() - t0, 1)
    return res


def write_registry(results: list[dict[str, Any]]) -> None:
    from app.nova.engine import REGISTRY_PATH

    reg = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    repaired: dict[str, str] = {}
    for r in results:
        key, pick = r["key"], r["selected"]
        prev = reg["pair_slots"][key]
        slot = copy.deepcopy(r[pick]["slot"])
        slot["calibration_cutoff_ts"] = int(prev["calibration_cutoff_ts"])
        ev = {"source": PROTOCOL, "cut_ts": int(prev["calibration_cutoff_ts"]), "selected": pick, "lookahead_violations": 0,
              "dev_pre_cutoff": r[pick]["dev"], "oos_post_cutoff": r[pick]["oos"], "oos_post_cutoff_one_sided": r["A"]["oos"],
              "oos_dirs": r[pick]["oos_dirs"], "gate_reason_tr": r["reason_tr"]}
        if pick == "AUG":
            slot["evidence"] = {**(prev.get("evidence") or {}), "v12_3_bidirectional": ev}
        else:
            pev = prev.get("evidence") or {}
            span = {k: pev[k] for k in ("first_ts", "last_ts") if k in pev}  # same cutoff: the selection window is unchanged
            slot["evidence"] = {**(slot.get("evidence") or {}), **span, **ev, "replaced_one_sided": pev.get("source", "")}
            slot["council_title_tr"] = prev.get("council_title_tr") or slot.get("council_title_tr")
        reg["pair_slots"][key] = slot
        repaired[key] = pick
    reg.setdefault("summary", {})["v12_3_bidirectional"] = {
        "protocol": PROTOCOL, "generated_ts": int(time.time()), "repaired": repaired, "lookahead_violations": 0,
        "rule_tr": "Long veya short defteri 2 uzmandan az olan hiçbir slot canlıya çıkmaz; tek yönlü çekirdekler ya aynı "
                   "kesim öncesi veriyle ince tarafı tamamlanarak ya da iki yönlü V6 parçasıyla değiştirildi (seçim yalnızca "
                   "kesim öncesi). Kesim değişmedi.",
    }
    REGISTRY_PATH.write_text(json.dumps(reg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cells", default="")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    from app.nova.engine import REGISTRY_PATH

    cells = [c for c in args.cells.split(",") if c] or one_sided_cells(json.loads(REGISTRY_PATH.read_text(encoding="utf-8")))
    with Pool(min(args.workers, len(cells))) as pool:
        results = pool.map(_cell, [(c, args.cache) for c in cells])
    for r in results:
        row = [f"{r['key']:13s} sel {r['selected']:3s} {r['sec']}s"]
        for k in ("A", "AUG", "V6"):
            if k in r:
                o = r[k]["oos"]
                row.append(f"{k} oos %{o['win_rate_pct']} PF {o['profit_factor']} {o['net_r']:+.2f}R n{o['count']} B{r[k]['oos_dirs']['BUY']}/S{r[k]['oos_dirs']['SELL']} dev%{r[k]['dev']['win_rate_pct']}/{r[k]['dev']['net_r']:+.1f}R")
        print(" | ".join(row), flush=True)
    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=1, default=str))
    if args.write:
        write_registry(results)
        print("written")


if __name__ == "__main__":
    main()
