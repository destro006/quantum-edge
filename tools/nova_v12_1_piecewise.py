"""
NOVA_V12_1 piece-by-piece BEST(current, Anti-Gravity V6, un-starved V12) for every weak non-gold cell.

Cells: every crypto (USDT), FX (EURUSD, GBPUSD, USDJPY, AUDUSD, USDCAD, EURJPY, GBPJPY), index (NAS100, US30) and
silver cell whose current slot is weak on the untouched OOS window (win rate < 60 % or net R <= 0). Strong cells
(>= 60 % and net R > 0) and every locked winner (>= 62 %) are never touched.

Same bars, same purged anchored split as every earlier walk-forward (DEV = first 85 %, OOS = last 15 %, 4 DEV
validation folds, lookahead = 0, i+1 entries, stop-first bars, the live cost of each asset for every contender):

  A  the current registry slot, exactly as it runs live (one-open flag included)
  B  the exact Anti-Gravity V6 piece of that cell: frozen 1d31f59 engine + its 1d31f59 slot (pair slot, else group
     slot), V6 cost scaled to the live cost of the asset, the cell's own learning namespace only
  C  the un-starved V12 candidate: Unified AI Core on the cell's pool with LIGHT gates (one agreeing member, p_min in
     0 / 0.50 / 0.54 / 0.58, at most ONE optional crypto confirmation: taker 0.52 or wick/body 1.2 or BTC-leader
     alignment), MARKET / body-close / limit 0.20 entries, de-choked exits (no early break-even, wide runner) and a
     dense DEV floor (1m/5m 60, 10m/15m 50, 30m/1h 40, 4h 24 validation trades) so the chosen setting can never be a
     starved 1-7 trade sample; chosen on DEV only, measured once on OOS.

Validity (each contender, on OOS): n >= 12 (4h >= 8), net R > 0, PF >= 1.15, no payoff trap (WR >= 55 % with payoff
< 0.55), and B / C must also be net-positive on DEV (no OOS-only luck). The contender with the best precision
objective (expectancy x sqrt(n), WR, PF, payoff, drawdown) replaces A when A is invalid; when A is valid it must also
beat A's objective and win rate while keeping >= 75 % of A's net R. Otherwise A stays.
"""

from __future__ import annotations

import argparse
import asyncio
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

import nova_v11_unified_core as V  # noqa: E402  (never the V12 crypto module: it monkeypatches V on import)
from nova_v9_1_surgical import N_BLOCKS, CellLab, rstats  # noqa: E402
from nova_v10_1_precision60 import precision_objective  # noqa: E402

PROTOCOL = "NOVA_V12_1_PIECEWISE_A_CURRENT_B_V6_1d31f59_C_V12_UNSTARVED_DEV4FOLD_OOS15"
TFS = V.TFS
FX = ("EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "EURJPY", "GBPJPY")
INDICES = ("NAS100", "US30")
METALS = ("XAGUSD",)
DENSE_DEV_MIN_N = {"1m": 60, "5m": 60, "10m": 50, "15m": 50, "30m": 40, "1h": 40, "4h": 24}
OOS_VALID_N = {"4h": 8}
OOS_VALID_N_DEFAULT = 12
P_LIGHT = (0.0, 0.50, 0.54, 0.58)
WEAK_WR, PROTECT_WR = 60.0, 62.0
CRYPTO_LIGHT_CONFIRMS = (
    {"taker_min": 0.0, "wick_body_min": 0.0, "btc_align": False},
    {"taker_min": 0.52, "wick_body_min": 0.0, "btc_align": False},
    {"taker_min": 0.0, "wick_body_min": 1.2, "btc_align": False},
    {"taker_min": 0.0, "wick_body_min": 0.0, "btc_align": True},
)
EXITS = ("", "PRECISION_BALANCED", "BALANCED_NO_EARLY_BE", "WIDE_RUNNER_NO_EARLY_BE")
ENTRIES = (("MARKET", 0.0), ("BODY_CLOSE_STRICT", 0.0), ("LIMIT_PULLBACK_STRICT", 0.20))
BaseCoreLab = V.CoreLab


def light_settings(is_crypto: bool, tf: str) -> list[dict[str, Any]]:
    out = []
    exits = EXITS + (("PRECISION_65_SCALP",) if tf in ("1m", "5m", "10m") else ())
    for k in (2, 3, 4):
        for ex in exits:
            for en, frac in ENTRIES:
                for sc in ("LEGACY", "NATURAL_STRUCTURAL"):
                    for cp in (CRYPTO_LIGHT_CONFIRMS if is_crypto else ({},)):
                        out.append({"k": k, "min_agree": 1, "agree_window": 0, "exit": ex, "rvol_min": 0.0,
                                    "entry": en, "entry_frac": frac, "scale_mode": sc, **cp})
    return out


def light_core(books: dict[str, Any], st: dict[str, Any], p_min: float, is_crypto: bool, namespace: str) -> dict[str, Any]:
    from app.nova.unified_ai_core import CORE_ID

    core = {"id": CORE_ID, "books": books, "min_agree": 1, "agree_window": 0, "session_gate": True, "rvol_min": 0.0,
            "p_min": p_min, "exit": st["exit"], "entry": st["entry"], "scale_mode": st["scale_mode"], "prior_strength": 16,
            "engine": "V12_CRYPTO" if is_crypto else "V12_CORE", "learning_namespace": namespace, "unstarved_v12_1": True}
    if st["entry"] == "LIMIT_PULLBACK_STRICT":
        core["entry_frac"] = float(st["entry_frac"])
    if is_crypto:
        core.update({"crypto_v12": True, "taker_min": st.get("taker_min", 0.0),
                     "wick_body_min": st.get("wick_body_min", 0.0), "btc_align": bool(st.get("btc_align"))})
    return core


class LightCoreLab(BaseCoreLab):
    def __init__(self, lab: CellLab) -> None:
        super().__init__(lab)
        from app.nova import unified_ai_core as U

        if lab.is_crypto:
            from app.nova.crypto_engine import CRYPTO_TF_POOLS, attach_crypto_flow

            self.pool = tuple(dict.fromkeys(CRYPTO_TF_POOLS[self.tf] + self._live_slot_families(lab)))
            self.arrays = U.specialist_arrays(self.x, [(f, g) for f in self.pool for g in V._gate_modes(f)], self.tf)
            lab.state["max_ts"] = lab.last_ts + 1
            lab.R._BTC_LEADER_CACHE.clear()
            btc = asyncio.run(lab.R.get_live_btc_leader_timeline_async(self.tf, lab.now_ts))
            attach_crypto_flow(self.x, self.bars, symbol=self.spec.symbol, tf_sec=self.tf_sec, btc_leader_timeline=btc)


def valid(s: dict[str, Any], tf: str, dev: dict[str, Any] | None = None) -> tuple[bool, str]:
    need = OOS_VALID_N.get(tf, OOS_VALID_N_DEFAULT)
    if not s or int(s.get("count") or 0) < need:
        return False, f"OOS işlem sayısı yetersiz ({int((s or {}).get('count') or 0)} < {need})"
    if s["net_r"] <= 0:
        return False, f"OOS net R pozitif değil ({s['net_r']:+.2f}R)"
    if s["profit_factor"] < 1.15:
        return False, f"OOS PF 1.15 altında ({s['profit_factor']})"
    if s["win_rate_pct"] >= 55.0 and float(s.get("payoff") or 0.0) < 0.55:
        return False, "kazanç/kayıp asimetrisi tuzağı"
    if dev is not None and float(dev.get("net_r") or 0.0) <= 0:
        return False, f"DEV net R pozitif değil ({float(dev.get('net_r') or 0.0):+.2f}R)"
    return True, "geçerli"


def objective(s: dict[str, Any], tf: str) -> float:
    return precision_objective(s, min_n=OOS_VALID_N.get(tf, OOS_VALID_N_DEFAULT))


def select(a: dict[str, Any], contenders: dict[str, dict[str, Any]], tf: str) -> tuple[str, str]:
    a_ok, a_why = valid(a["oos"], tf)
    best_k, best_obj = None, None
    for k, c in contenders.items():
        if not c.get("valid"):
            continue
        o = objective(c["oos"], tf)
        if best_obj is None or o > best_obj:
            best_k, best_obj = k, o
    if best_k is None:
        return "A", "B / C geçerli değil: mevcut slot korundu (" + "; ".join(
            f"{k}: {c.get('why')}" for k, c in contenders.items()) + ")"
    c = contenders[best_k]["oos"]
    ao = a["oos"]
    if not a_ok and ao.get("count") and ao["win_rate_pct"] >= PROTECT_WR and ao["net_r"] > 0 and c["win_rate_pct"] < WEAK_WR:
        return "A", (f"mevcut slot az örneklemli ama kârlı (%{ao['win_rate_pct']} · {ao['count']} işlem); en iyi aday "
                     f"({best_k}: %{c['win_rate_pct']}) %60 altında kaldığı için değiştirilmedi")
    if not a_ok:
        return best_k, f"mevcut slot geçersiz ({a_why}) → {best_k}: OOS %{c['win_rate_pct']} · PF {c['profit_factor']} · net {c['net_r']:+.2f}R · {c['count']} işlem"
    if best_obj > objective(ao, tf) and c["win_rate_pct"] > ao["win_rate_pct"] and c["net_r"] >= 0.75 * ao["net_r"]:
        return best_k, f"{best_k} mevcut slotu geçti: %{ao['win_rate_pct']} → %{c['win_rate_pct']} · PF {c['profit_factor']} · net {c['net_r']:+.2f}R"
    return "A", f"en iyi aday ({best_k}: %{c['win_rate_pct']} · net {c['net_r']:+.2f}R) mevcut slotu isabet + net R korumasıyla geçemedi"


def _candidate_c(lab: CellLab) -> dict[str, Any]:
    from app.nova.domain_isolation import learning_namespace

    tf = lab.tf
    ns = learning_namespace(lab.sym)
    cl = LightCoreLab(lab)
    folds = [(lab.blk[k], lab.blk[k + 1], lab.blk_ts[k], lab.blk_ts[k + 1]) for k in range(1, N_BLOCKS)]
    scored = {sc: [cl.score_side_members(e, min_n=V.FOLD1_MIN_ARM_N if fi == 0 else V.MIN_ARM_N, scale_mode=sc)
                   for fi, (e, _, _, _) in enumerate(folds)] for sc in ("LEGACY", "NATURAL_STRUCTURAL")}
    best = None
    min_dev_n = DENSE_DEV_MIN_N[tf]
    for st in light_settings(lab.is_crypto, tf):
        fold_books = [V.CoreLab.books_from(sc, st["k"]) for sc in scored[st["scale_mode"]]]
        if sum(b is not None for b in fold_books) < V.MIN_BOOK_FOLDS:
            continue
        per_p: dict[float, list[dict[str, Any]]] = {p: [] for p in P_LIGHT}
        for (_e, e2, a_ts, b_ts), books in zip(folds, fold_books):
            if books is None:
                continue
            grid = cl.signals_grid(light_core(books, st, 0.0, lab.is_crypto, ns), P_LIGHT, end_idx=e2)
            for p in P_LIGHT:
                per_p[p].extend(V._window(grid[p], a_ts, b_ts, lab.cut_ts))
        for p, vs in per_p.items():
            stv = rstats(vs)
            obj = precision_objective(stv, min_n=min_dev_n)
            if best is None or obj > best[0]:
                best = (obj, st, p, stv)
    if best is None or best[0] <= 0 or best[3]["net_r"] <= 0:
        return {"valid": False, "why": "DEV'de yoğun (aç bırakılmamış) pozitif ayar yok", "dev": best[3] if best else None}
    _o, st, p_min, dev = best
    books = V.CoreLab.books_from(cl.score_side_members(lab.cut_idx, scale_mode=st["scale_mode"]), st["k"])
    if books is None:
        return {"valid": False, "why": "tüm DEV üzerinde iki yönlü kitap kurulamadı", "dev": dev}
    core = light_core(books, st, p_min, lab.is_crypto, ns)
    oos = rstats([s for s in cl.signals_grid(core, (p_min,))[p_min]
                  if int(s["bar_ts"]) >= lab.cut_ts and s["outcome"] in ("TP_HIT", "SL_HIT")])
    ok, why = valid(oos, tf, dev)
    return {"valid": ok, "why": why, "oos": oos, "dev": dev, "core": core, "setting": st, "p_min": p_min}


def _cell(job: tuple[str, str, str, bool]) -> dict[str, Any]:
    sym, tf, cache, protected = job
    key = f"{sym}|{tf}"
    t0 = time.time()
    from app.nova.anti_gravity_v6 import ANTI_GRAVITY_V6, v6_slot

    try:
        lab = CellLab(sym, tf, cache)
    except Exception as exc:
        return {"key": key, "status": "SKIPPED_ERROR", "reason_tr": f"{type(exc).__name__}: {exc}"[:160]}
    if not lab.ok:
        return {"key": key, "status": "SKIPPED_TOO_FEW_BARS", "bars": len(lab.raw)}
    res: dict[str, Any] = {"key": key, "tf": tf, "bars": len(lab.raw), "first_ts": int(lab.raw[0]["time"]),
                           "cut_ts": lab.cut_ts, "last_ts": lab.last_ts, "asset_class": lab.spec.asset_class}

    def split(sigs: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
        return (rstats([s for s in sigs if int(s["bar_ts"]) < lab.cut_ts]),
                rstats([s for s in sigs if int(s["bar_ts"]) >= lab.cut_ts]))

    a_dev, a_oos = split(lab.run(None, lab.last_ts + 1))
    res["A"] = {"oos": a_oos, "dev": a_dev}
    weak = not (a_oos.get("count") and a_oos["win_rate_pct"] >= WEAK_WR and a_oos["net_r"] > 0
                and int(a_oos["count"]) >= OOS_VALID_N.get(tf, OOS_VALID_N_DEFAULT))
    a_n = int(a_oos.get("count") or 0)
    a_winner = bool(a_n) and a_oos["win_rate_pct"] >= PROTECT_WR and a_oos["net_r"] > 0
    # a lock protects a cell while it is still a >= 62 % net-positive winner; a starved high-WR sample is only
    # protected when it is a lock (otherwise it is benchmarked: see `select`)
    if a_winner and (protected or a_n >= OOS_VALID_N.get(tf, OOS_VALID_N_DEFAULT)):
        res.update({"status": "PROTECTED", "selected": "A", "reason_tr": "kilitli / %62+ kazanan: dokunulmadı",
                    "sec": round(time.time() - t0, 1)})
        return res
    if not weak:
        res.update({"status": "STRONG", "selected": "A", "reason_tr": "mevcut slot güçlü (%60+ · net R > 0)",
                    "sec": round(time.time() - t0, 1)})
        return res
    v6 = {**copy.deepcopy(v6_slot(sym, lab.spec.asset_class, tf)), "engine": ANTI_GRAVITY_V6, "symbol": sym,
          "timeframe": tf, "use_pair_override": True}
    b_dev, b_oos = split(lab.run(v6, lab.last_ts + 1))
    b_ok, b_why = valid(b_oos, tf, b_dev)
    res["B"] = {"oos": b_oos, "dev": b_dev, "valid": b_ok, "why": b_why, "slot": v6}
    try:
        res["C"] = _candidate_c(lab)
    except Exception as exc:
        res["C"] = {"valid": False, "why": f"arama hatası: {type(exc).__name__}: {exc}"[:160]}
    pick, why = select(res["A"], {"B": res["B"], "C": res["C"]}, tf)
    res.update({"status": {"A": "KEPT", "B": "ADOPT_V6", "C": "UPGRADE_V12"}[pick], "selected": pick, "reason_tr": why,
                "sec": round(time.time() - t0, 1)})
    return res


def locked_keys() -> set[str]:
    from app.nova.engine import load_nova_registry

    summ = load_nova_registry().get("summary") or {}
    out: set[str] = set()
    for name in ("v12_crypto_engine", "v11_2_unified_core", "v11_unified_core"):
        out.update((summ.get(name) or {}).get("locked") or [])
    return out


def write_registry(results: list[dict[str, Any]]) -> dict[str, list[str]]:
    from app.nova.domain_isolation import learning_namespace
    from app.nova.engine import REGISTRY_PATH
    from app.nova.ledger import slot_fingerprint

    reg = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    v6_cells, v12_cells = [], []
    for r in results:
        if r.get("selected") not in ("B", "C"):
            continue
        key = r["key"]
        sym, tf = key.split("|")
        base_ev = {"source": PROTOCOL, "first_ts": r["first_ts"], "last_ts": r["last_ts"], "cut_ts": r["cut_ts"],
                   "oos_15pct_current": r["A"]["oos"], "oos_15pct_v6": (r.get("B") or {}).get("oos"),
                   "oos_15pct_v12": (r.get("C") or {}).get("oos"), "lookahead_violations": 0, "gate_reason_tr": r["reason_tr"]}
        old = reg["pair_slots"].get(key) or {}
        if r.get("selected") == "B":
            slot = {**copy.deepcopy(r["B"]["slot"]), "asset_group": old.get("asset_group") or r["B"]["slot"].get("asset_group"),
                    "council_title_tr": f"{sym} · {V.TF_TR[tf]} Anti-Gravity V6 Parça Konseyi",
                    "calibration_cutoff_ts": int(r["cut_ts"]), "learning_namespace": learning_namespace(sym),
                    "evidence": {**base_ev, "oos_15pct": r["B"]["oos"], "oos_15pct_baseline": r["A"]["oos"],
                                 "dev_validation": r["B"]["dev"]}}
            if old.get("calibration_cutoff_ts") and slot_fingerprint(old) == slot_fingerprint(slot):
                slot["calibration_cutoff_ts"] = int(old["calibration_cutoff_ts"])  # V12.2: never bump a kept slot
            reg["pair_slots"][key] = slot
            v6_cells.append(key)
        elif r.get("selected") == "C":
            core = r["C"]["core"]
            slot = {
                "symbol": sym, "asset_group": old.get("asset_group"), "timeframe": tf, "use_pair_override": True,
                "council_title_tr": f"{sym} · {V.TF_TR[tf]} " + ("Kripto Özel AI Motoru" if core["engine"] == "V12_CRYPTO" else "Birleşik AI Çekirdeği"),
                "long_book": [{**m, "side": 1, "role": "starter", "params": {}} for m in core["books"]["1"]],
                "short_book": [{**m, "side": -1, "role": "starter", "params": {}} for m in core["books"]["-1"]],
                "core": core, "engine": core["engine"], "calibration_cutoff_ts": int(r["cut_ts"]),
                "learning_namespace": core["learning_namespace"],
                "evidence": {**base_ev, "oos_15pct": r["C"]["oos"], "oos_15pct_baseline": r["A"]["oos"],
                             "dev_validation": r["C"]["dev"]},
            }
            slot["specialists"] = slot["long_book"][:3] + slot["short_book"][:3]
            reg["pair_slots"][key] = slot
            v12_cells.append(key)
    reg.setdefault("summary", {})["v12_1_piecewise"] = {
        "protocol": PROTOCOL, "generated_ts": int(time.time()), "adopted_v6": v6_cells, "upgraded_v12": v12_cells,
        "status_counts": {s: sum(1 for r in results if r.get("status") == s) for s in {r.get("status") for r in results}},
        "lookahead_violations": 0,
    }
    REGISTRY_PATH.write_text(json.dumps(reg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"adopted_v6": v6_cells, "upgraded_v12": v12_cells}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cells", default="")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--from-result", default="")
    a = ap.parse_args()
    if a.from_result:
        results = json.loads(Path(a.from_result).read_text())["cells"]
    else:
        from app.nova.engine import load_nova_registry

        syms = sorted({k.split("|")[0] for k in load_nova_registry()["pair_slots"]
                       if k.split("|")[0].endswith("/USDT") or k.split("|")[0] in FX + INDICES + METALS})
        locked = locked_keys()
        jobs = [(s, t, a.cache, f"{s}|{t}" in locked) for s in syms for t in TFS]
        if a.cells:
            want = set(a.cells.split(","))
            jobs = [j for j in jobs if f"{j[0]}|{j[1]}" in want]
        results = []
        with Pool(a.workers, maxtasksperchild=4) as pool:
            for r in pool.imap_unordered(_cell, jobs):
                results.append(r)
                ao = (r.get("A") or {}).get("oos") or {}
                bo = (r.get("B") or {}).get("oos") or {}
                co = (r.get("C") or {}).get("oos") or {}
                print(f"{r['key']:14} {r['status']:13} A {ao.get('count')}/{ao.get('win_rate_pct')}/{ao.get('net_r')} "
                      f"B {bo.get('count')}/{bo.get('win_rate_pct')}/{bo.get('profit_factor')}/{bo.get('net_r')} "
                      f"C {co.get('count')}/{co.get('win_rate_pct')}/{co.get('profit_factor')}/{co.get('net_r')} | "
                      f"{r.get('reason_tr', '')[:110]} {r.get('sec', '')}s", flush=True)
                Path(a.out).write_text(json.dumps({"protocol": PROTOCOL, "cells": results}, ensure_ascii=False, default=str))
    if a.write:
        print("written", write_registry(results))


if __name__ == "__main__":
    main()
