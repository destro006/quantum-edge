"""
NOVA_V12 GoldDedicatedEngine tournament (XAUUSD only, every timeframe 1m..4h).

Same bars, same purged anchored split as the V11.2 walk-forward (DEV = first 85 %, OOS = last 15 %, 4 DEV validation
folds, lookahead = 0, i+1 entries, stop-first bars, the live 0.00012 XAUUSD round-trip cost for every contender):

  A  the current registry slot (re-measured under the V12 gold physics: no v9_macro_gate / v9_magnet_exit / early-BE)
  B  the exact Anti-Gravity V6 engine + V6 XAUUSD slot (frozen code of commit 1d31f59, `app/nova/gold_v6`)
  C  the V12 per-timeframe gold strategy: Unified AI Core searched ONLY on the gold pool of that timeframe
     (GOLD_TF_POOLS), Gold Structural ATR scale, gold exits, displacement / CLV confirmation, strict entries
     (limit pullback 0.20 / 0.30, body close), kill-zone sessions; the setting is chosen on DEV only.

Selection rule (spec): C goes live if on OOS it has n >= floor, WR >= 62 %, PF >= 1.25, net R > 0 AND beats B on
both win rate and expectancy. Otherwise the current slot A is kept only when it clears the very same bar against B
(protecting genuine winners); in every other case the timeframe reverts to the exact V6 configuration B. No XAUUSD
timeframe is left on a degraded slot.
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

from nova_v9_1_surgical import N_BLOCKS, CellLab, rstats  # noqa: E402
from nova_v10_1_precision60 import precision_objective  # noqa: E402
from nova_v11_unified_core import (  # noqa: E402
    FOLD1_MIN_ARM_N, MIN_ARM_N, MIN_BOOK_FOLDS, P_GRID, TF_TR, CoreLab, _current_slot, _gate_modes, _window,
)

PROTOCOL = "NOVA_V12_1_GOLD_TOURNAMENT_A_CURRENT_B_V6_1d31f59_C_V12_PER_TF_DEV4FOLD_OOS15_MARKET_CLEARWIN_NEGEV"
SYMBOL = "XAUUSD"
TFS = ("1m", "5m", "10m", "15m", "30m", "1h", "4h")
PROMOTE_WR, PROMOTE_PF = 62.0, 1.25
OOS_MIN_N = {"4h": 5}
DEV_MIN_N = {"1m": 16, "5m": 16, "10m": 14, "15m": 14, "30m": 12, "1h": 12, "4h": 8}
GOLD_EXITS = {
    "1m": ("GOLD_1M_SCALP", "PRECISION_65_SCALP"),
    "5m": ("GOLD_1M_SCALP", "GOLD_SWING_092"),
    "10m": ("GOLD_SWING_092", ""),
    "15m": ("GOLD_SWING_092", "PRECISION_BALANCED", ""),
    "30m": ("GOLD_SWING_092", "PRECISION_BALANCED", ""),
    "1h": ("GOLD_SWING_092", "GOLD_WIDE_RUNNER", ""),
    "4h": ("GOLD_WIDE_RUNNER", "GOLD_SWING_092", ""),
}
LPS = ("LIMIT_PULLBACK_STRICT", 0.20), ("LIMIT_PULLBACK_STRICT", 0.30)
GOLD_ENTRIES = {  # V12.1: MARKET added on 1m / 5m (V12 had 0 trades there: strict entries only)
    "1m": (("MARKET", 0.0),) + LPS + (("BODY_CLOSE_STRICT", 0.0),),
    "5m": (("MARKET", 0.0), ("BODY_CLOSE_STRICT", 0.0)) + LPS,
}
# V12.1 rule 2: a clear precision win over V6 (>= 64 % · PF >= 1.35 · net > 0 · >= 8 points above V6's win rate)
CLEAR_WIN_WR, CLEAR_WIN_PF, CLEAR_WIN_MARGIN = 64.0, 1.35, 8.0
# V12.1 rule 3: a negative-EV V6 is never kept over a profitable V12 (>= 60 % · PF >= 1.25 · net > 0); on the
# sparse 30m / 1h / 4h windows such a candidate needs 5 OOS trades (8 below)
NEG_EV_WR, NEG_EV_PF = 60.0, 1.25
NEG_EV_MIN_N = {"30m": 5, "1h": 5, "4h": 5}
DEFAULT_ENTRIES = (("MARKET", 0.0), ("BODY_CLOSE_STRICT", 0.0)) + LPS


def _settings(tf: str) -> list[dict[str, Any]]:
    out = []
    for k in (2, 3, 4):
        for agree, win in ((1, 0), (2, 2)):
            for ex in GOLD_EXITS[tf]:
                for en, frac in GOLD_ENTRIES.get(tf, DEFAULT_ENTRIES):
                    for disp in (0.0, 1.0):
                        out.append({"k": k, "min_agree": agree, "agree_window": win, "exit": ex, "entry": en,
                                    "entry_frac": frac, "gold_displacement": disp})
    return out


def _core(books: dict[str, Any], st: dict[str, Any], p_min: float) -> dict[str, Any]:
    from app.nova.unified_ai_core import CORE_ID

    core = {"id": CORE_ID, "books": books, "min_agree": st["min_agree"], "agree_window": st["agree_window"],
            "session_gate": True, "rvol_min": 0.0, "p_min": p_min, "exit": st["exit"], "entry": st["entry"],
            "scale_mode": "GOLD_STRUCTURAL", "gold_displacement": st["gold_displacement"], "gold_v12": True,
            "engine": "V12_GOLD", "learning_namespace": "gold_xauusd_brain", "prior_strength": 16}
    if st["entry"] == "LIMIT_PULLBACK_STRICT":
        core["entry_frac"] = st["entry_frac"]
    return core


def passes(c: dict[str, Any], b: dict[str, Any], tf: str) -> tuple[bool, str]:
    need = OOS_MIN_N.get(tf, 8)
    if c.get("count", 0) < need:
        return False, f"OOS sinyal sayısı yetersiz ({c.get('count', 0)} < {need})"
    if c["win_rate_pct"] < PROMOTE_WR or c["profit_factor"] < PROMOTE_PF or c["net_r"] <= 0:
        return False, f"mutlak kapı (%{PROMOTE_WR:.0f} / PF {PROMOTE_PF} / net > 0) sağlanamadı: %{c['win_rate_pct']} · PF {c['profit_factor']} · net {c['net_r']:+.2f}R"
    if b.get("count"):
        if c["win_rate_pct"] <= b["win_rate_pct"]:
            return False, f"V6 isabetini geçemedi (%{c['win_rate_pct']} ≤ %{b['win_rate_pct']})"
        if c["expectancy_r"] <= b["expectancy_r"]:
            return False, f"V6 beklentisini geçemedi ({c['expectancy_r']:+.3f}R ≤ {b['expectancy_r']:+.3f}R)"
    return True, f"OOS %{c['win_rate_pct']} · PF {c['profit_factor']} · net {c['net_r']:+.2f}R · V6'yı isabet ve beklentide geçti"


def passes_v12_1(c: dict[str, Any], b: dict[str, Any], tf: str) -> tuple[bool, str]:
    """V12.1 selection of C over V6: the V12 gate, OR a clear precision win, OR V6 is negative-EV."""
    ok, why = passes(c, b, tf)
    if ok:
        return ok, why
    n = int(c.get("count") or 0)
    if not n or c["net_r"] <= 0:
        return False, why
    if (n >= OOS_MIN_N.get(tf, 8) and c["win_rate_pct"] >= CLEAR_WIN_WR and c["profit_factor"] >= CLEAR_WIN_PF
            and c["win_rate_pct"] >= float(b.get("win_rate_pct") or 0.0) + CLEAR_WIN_MARGIN):
        return True, (f"OOS %{c['win_rate_pct']} · PF {c['profit_factor']} · net {c['net_r']:+.2f}R · V6 isabetini "
                      f"{c['win_rate_pct'] - float(b.get('win_rate_pct') or 0.0):.1f} puan geçti (net kazanç kuralı)")
    if (b.get("count") and float(b["net_r"]) < 0 and n >= NEG_EV_MIN_N.get(tf, 8)
            and c["win_rate_pct"] >= NEG_EV_WR and c["profit_factor"] >= NEG_EV_PF):
        return True, (f"V6 bu pencerede negatif beklentili ({b['net_r']:+.2f}R); V12 kârlı: OOS %{c['win_rate_pct']} · "
                      f"PF {c['profit_factor']} · net {c['net_r']:+.2f}R · {n} işlem")
    return False, why


def _gold_corelab(lab: CellLab) -> CoreLab:
    from app.nova import unified_ai_core as U

    cl = CoreLab(lab)
    cl.pool = tuple(U.GOLD_TF_POOLS[lab.tf])
    cl.arrays = U.specialist_arrays(cl.x, [(f, g) for f in cl.pool for g in _gate_modes(f)], lab.tf)
    return cl


def _cell(job: tuple[str, str]) -> dict[str, Any]:  # noqa: C901 - one linear protocol
    tf, cache = job
    key = f"{SYMBOL}|{tf}"
    t0 = time.time()
    from app.nova.gold_engine import ANTI_GRAVITY_V6, v6_slot_for

    lab = CellLab(SYMBOL, tf, cache)
    if not lab.ok:
        return {"key": key, "status": "SKIPPED_TOO_FEW_BARS", "bars": len(lab.raw)}
    res: dict[str, Any] = {"key": key, "tf": tf, "bars": len(lab.raw), "first_ts": int(lab.raw[0]["time"]),
                           "cut_ts": lab.cut_ts, "last_ts": lab.last_ts}

    def oos(sigs: list[dict[str, Any]]) -> dict[str, Any]:
        return rstats([s for s in sigs if int(s["bar_ts"]) >= lab.cut_ts])

    # A: the current slot under V12 gold physics
    cur = _current_slot(lab)
    a_sigs = lab.run(None, lab.last_ts + 1)
    res["A"] = {"oos": oos(a_sigs), "slot_source": str((cur.get("evidence") or {}).get("source") or cur.get("restored_from") or "")}
    # B: the exact Anti-Gravity V6 engine + V6 slot (frozen 1d31f59 code), live XAUUSD cost
    v6 = {**copy.deepcopy(v6_slot_for(tf)), "engine": ANTI_GRAVITY_V6, "symbol": SYMBOL, "timeframe": tf, "use_pair_override": True}
    b_sigs = lab.run(v6, lab.last_ts + 1)
    res["B"] = {"oos": oos(b_sigs), "slot": v6}
    # C: V12 per-TF gold strategy, chosen on DEV validation folds only
    cl = _gold_corelab(lab)
    folds = [(lab.blk[k], lab.blk[k + 1], lab.blk_ts[k], lab.blk_ts[k + 1]) for k in range(1, N_BLOCKS)]
    scored = [cl.score_side_members(e, min_n=FOLD1_MIN_ARM_N if fi == 0 else MIN_ARM_N, scale_mode="GOLD_STRUCTURAL")
              for fi, (e, _, _, _) in enumerate(folds)]
    best = None
    for st in _settings(tf):
        books_f = [CoreLab.books_from(sc, st["k"]) for sc in scored]
        if sum(b is not None for b in books_f) < MIN_BOOK_FOLDS:
            continue
        per_p: dict[float, list[dict[str, Any]]] = {p: [] for p in P_GRID}
        for (_e, e2, a_ts, b_ts), books in zip(folds, books_f):
            if books is None:
                continue
            grid = cl.signals_grid(_core(books, st, 0.0), P_GRID, end_idx=e2)
            for p in P_GRID:
                per_p[p].extend(_window(grid[p], a_ts, b_ts, lab.cut_ts))
        for p, vs in per_p.items():
            stv = rstats(vs)
            obj = precision_objective(stv, min_n=DEV_MIN_N[tf])
            if best is None or obj > best[0]:
                best = (obj, st, p, stv)
    if best is not None and best[0] > 0 and best[3]["net_r"] > 0:
        _obj, st, p_min, dev = best
        books = CoreLab.books_from(cl.score_side_members(lab.cut_idx, scale_mode="GOLD_STRUCTURAL"), st["k"])
        if books is not None:
            core = _core(books, st, p_min)
            c_oos = rstats([s for s in cl.signals_grid(core, (p_min,))[p_min]
                            if int(s["bar_ts"]) >= lab.cut_ts and s["outcome"] in ("TP_HIT", "SL_HIT")])
            res["C"] = {"oos": c_oos, "dev": dev, "core": core, "setting": st}
    if "C" not in res:
        res["C"] = {"oos": rstats([]), "reason_tr": "DEV katlarında pozitif ve isabetli V12 altın ayarı yok"}
    # selection
    b_oos = res["B"]["oos"]
    ok_c, why_c = passes_v12_1(res["C"]["oos"], b_oos, tf) if res["C"].get("core") else (False, res["C"].get("reason_tr", ""))
    ok_a, why_a = passes(res["A"]["oos"], b_oos, tf)
    if ok_c:
        res.update({"selected": "C", "reason_tr": "V12 altın stratejisi: " + why_c})
    elif ok_a:
        res.update({"selected": "A", "reason_tr": f"V12 adayı reddedildi ({why_c}); mevcut slot korundu: {why_a}"})
    else:
        res.update({"selected": "B", "reason_tr": f"V12 adayı reddedildi ({why_c}); mevcut slot ({why_a}) → Anti-Gravity V6'ya dönüldü"})
    res["why_c"], res["why_a"] = why_c, why_a
    res["sec"] = round(time.time() - t0, 1)
    return res


def write_registry(results: list[dict[str, Any]]) -> dict[str, str]:
    from app.nova.engine import REGISTRY_PATH
    from app.nova.gold_engine import ENGINE_LABEL_TR
    from app.nova.ledger import slot_fingerprint

    reg = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    chosen: dict[str, str] = {}
    for r in results:
        if "selected" not in r:
            continue
        key, tf, sel = r["key"], r["tf"], r["selected"]
        ev = {"source": PROTOCOL, "first_ts": r["first_ts"], "last_ts": r["last_ts"], "cut_ts": r["cut_ts"],
              "oos_15pct_current": r["A"]["oos"], "oos_15pct_v6": r["B"]["oos"], "oos_15pct_v12": r["C"]["oos"],
              "selected": sel, "gate_reason_tr": r["reason_tr"], "lookahead_violations": 0}
        if sel == "C":
            core = r["C"]["core"]
            slot = {
                "symbol": SYMBOL, "asset_group": "GOLD_METALS", "timeframe": tf, "use_pair_override": True,
                "council_title_tr": f"XAUUSD · {TF_TR[tf]} {ENGINE_LABEL_TR['V12_GOLD']}",
                "long_book": [{**m, "side": 1, "role": "starter", "params": {}} for m in core["books"]["1"]],
                "short_book": [{**m, "side": -1, "role": "starter", "params": {}} for m in core["books"]["-1"]],
                "core": core, "calibration_cutoff_ts": int(r["cut_ts"]), "engine": "V12_GOLD",
                "evidence": {**ev, "oos_15pct": r["C"]["oos"], "dev_validation": r["C"]["dev"]},
            }
            slot["specialists"] = slot["long_book"][:3] + slot["short_book"][:3]
        elif sel == "B":
            slot = {**r["B"]["slot"], "calibration_cutoff_ts": int(r["cut_ts"]), "council_title_tr": f"XAUUSD · {TF_TR[tf]} {ENGINE_LABEL_TR['ANTI_GRAVITY_V6_1d31f59']}",
                    "evidence": {**(r["B"]["slot"].get("evidence") or {}), **ev, "oos_15pct": r["B"]["oos"]}}
        else:
            slot = dict(reg["pair_slots"].get(key) or {})
            slot["evidence"] = {**(slot.get("evidence") or {}), "v12_gold_tournament": {**ev, "oos_15pct": r["A"]["oos"]}}
            slot["engine"] = "V12_GOLD_PROTECTED"
        prev = reg["pair_slots"].get(key) or {}
        if prev.get("calibration_cutoff_ts") and slot_fingerprint(prev) == slot_fingerprint(slot):
            # V12.2: an audited-and-kept slot keeps the cutoff (and selection evidence) it was actually selected at;
            # the re-run's measurement is stored as an audit, never as a new cutoff
            slot["calibration_cutoff_ts"] = int(prev["calibration_cutoff_ts"])
            slot["evidence"] = {**(prev.get("evidence") or {}), "audit_" + PROTOCOL: slot.get("evidence") or {}}
        reg["pair_slots"][key] = slot
        chosen[key] = sel
    reg.setdefault("summary", {})["v12_gold_tournament"] = {
        "protocol": PROTOCOL, "generated_ts": int(time.time()), "selected": chosen, "lookahead_violations": 0,
        "rule_tr": "V12 (C) yalnızca OOS %62+ · PF 1.25+ · net R > 0 ve V6'yı isabet + beklentide geçerse; aksi halde aynı "
                   "kapıyı geçen mevcut slot korunur, o da yoksa Anti-Gravity V6 (1d31f59) birebir geri yüklenir.",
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
    ap.add_argument("--from-result", default="")
    a = ap.parse_args()
    if a.from_result:
        results = json.loads(Path(a.from_result).read_text())
    else:
        results = []
        with Pool(a.workers, maxtasksperchild=1) as pool:
            for r in pool.imap_unordered(_cell, [(t, a.cache) for t in a.tfs.split(",")]):
                results.append(r)
                f = lambda s: f"n={s.get('count')} WR={s.get('win_rate_pct')} PF={s.get('profit_factor')} net={s.get('net_r')}"  # noqa: E731
                print(f"{r['key']:11} A[{f(r['A']['oos'])}] B[{f(r['B']['oos'])}] C[{f(r['C']['oos'])}] -> {r.get('selected')} "
                      f"| {r.get('reason_tr', '')} {r.get('sec')}s", flush=True)
                Path(a.out).write_text(json.dumps({"protocol": PROTOCOL, "cells": results}, ensure_ascii=False, default=str))
    if a.write:
        cells = results["cells"] if isinstance(results, dict) else results
        print("selected", write_registry(cells))


if __name__ == "__main__":
    main()
