#!/usr/bin/env python3
"""
NOVA_V10_1 — Precision-60 walk-forward for every weak cell (OOS WR < 60 %, PF < 1.25 or payoff trap).

Same bars, split and simulator as V9 / V9.1 / V10 (lookahead = 0, costs inside the barrier, stop-first bars, i+1
fills): DEV = first 85 % of usable bars in 5 blocks -> 4 anchored folds (Tier-2 books are re-built on the bars before
each fold; only trades that open AND close inside a fold are scored). OOS = last 15 %, used ONCE per cell as the
pass/fail gate for the single candidate chosen on DEV.

Candidates
  Tier 1 on the live slot: strict body-close confirmation / strict limit pullback (0.15 and 0.30 R, cancel or expire,
         never a late market chase), PRECISION_BALANCED / PRECISION_65_SCALP exits, their combinations, and
         min_confluence = 2 on 1m-15m.
  Tier 2 compact asymmetric precision books: long (+1) and short (-1) families scored independently on the causal
         DEV bars; 2-4 specialists per side (distinct clusters), optionally min_confluence = 2 on 1m-15m.
  Every candidate x causal meta-labeler threshold p_min in META_GRID (precision_meta_gate, fitted only on trades
         resolved before each decision; DEV calibration is a post-filter of the same causal probabilities).

DEV selection: precision-first Pareto objective (Expectancy_R * sqrt(n) with heavy penalties for WR < 60 %,
PF < 1.20 and payoff < 0.75, and a reward for WR lift toward 70 %+ on positive-EV candidates).

OOS gate (V10.1): net R > 0, PF >= 1.20, no payoff trap, n >= max(8, 40 % of baseline n), and either
  (a) OOS WR >= 60 % (a positive baseline may not lose more than 25 % of its net R), or
  (b) WR +4 pts or more AND net R AND PF above a weak / negative baseline.
Locked winners (WR >= 63 % and PF >= 1.50 on OOS) are audited only.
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

from nova_v9_1_surgical import N_BLOCKS, CellLab, _baseline_slot, rstats  # noqa: E402
from nova_v10_evolution import MANDATES, SMC_POOL, _clean, _with  # noqa: E402
from recalibrate_rolling_walkforward import CRYPTO_POOL, GOLD_POOL, SYMBOLS, TF_TR, TFS, dna_mode_tr  # noqa: E402

PROTOCOL = "NOVA_V10_1_PRECISION60_DEV4FOLD_SELECT_OOS15_GATE_V3"
LOCKED = frozenset({
    "BTC/USDT|1h", "BTC/USDT|30m", "XRP/USDT|1h", "XRP/USDT|30m", "SOL/USDT|1h", "DOGE/USDT|30m",
    "ETH/USDT|1h", "ETH/USDT|10m", "ETH/USDT|30m", "DOGE/USDT|4h",
})
FAST_TFS = ("1m", "5m", "10m", "15m")
META_GRID = (0.0, 0.50, 0.54, 0.58, 0.62)
STRICT_CONFIRM = {"mode": "BODY_CLOSE_STRICT", "wait": 3}
STRICT_LIMIT_15 = {"mode": "LIMIT_PULLBACK_STRICT", "frac": 0.15, "wait": 4}
STRICT_LIMIT_30 = {"mode": "LIMIT_PULLBACK_STRICT", "frac": 0.30, "wait": 3}
BAL = {"exit_override": "PRECISION_BALANCED"}
SCALP = {"exit_override": "PRECISION_65_SCALP"}


def weak(st: dict[str, Any]) -> bool:
    if not st or not st.get("count"):
        return True
    trap = st["win_rate_pct"] >= 55.0 and st["net_r"] <= 0
    return st["win_rate_pct"] < 60.0 or st["profit_factor"] < 1.25 or trap or st.get("payoff", 1.0) < 0.55


def precision_objective(st: dict[str, Any], min_n: int = 8) -> float:
    n = int(st.get("count") or 0)
    if n < min_n:
        return -1e6 + n
    exp = float(st["net_r"]) / n
    wr = float(st["win_rate_pct"])
    pf = float(st["profit_factor"])
    payoff = float(st.get("payoff") or 0.0)
    score = exp * math.sqrt(n)
    if exp > 0:
        score += 0.05 * max(0.0, min(wr, 78.0) - 55.0)  # WR lift toward 70 %+ on positive EV only
    score -= 0.10 * max(0.0, 60.0 - wr)
    score -= 3.0 * max(0.0, 1.20 - pf)
    score -= 4.0 * max(0.0, 0.75 - payoff)
    score -= 0.25 * max(0.0, float(st.get("max_dd_r") or 0.0) - 12.0)
    return score


def gate_v3(c: dict[str, Any], b: dict[str, Any]) -> tuple[bool, str]:
    need = max(8, int(0.40 * b["count"]))
    if c["count"] < need:
        return False, f"sinyal sayısı yetersiz ({c['count']} < {need})"
    if c["net_r"] <= 0:
        return False, f"net R pozitif değil ({c['net_r']})"
    if c["profit_factor"] < 1.20:
        return False, f"PF 1.20 altında ({c['profit_factor']})"
    if (c["win_rate_pct"] >= 55.0 and c["payoff"] < 0.55) or (c["payoff"] < 0.55 and c["win_rate_pct"] < c["break_even_wr_pct"] + 5):
        return False, "kazanç/kayıp asimetrisi tuzağı"
    if c["win_rate_pct"] >= 60.0:
        if b["net_r"] > 0 and c["net_r"] < 0.75 * b["net_r"]:
            return False, f"%60+ isabet ama pozitif temel slotun net R'sini fazla düşürüyor ({c['net_r']} < 0.75 × {b['net_r']})"
        return True, f"OOS isabet %{c['win_rate_pct']} ≥ %60, net R {c['net_r']} > 0, PF {c['profit_factor']}"
    if c["win_rate_pct"] >= b["win_rate_pct"] + 4.0 and c["net_r"] > b["net_r"] and c["profit_factor"] > b["profit_factor"]:
        return True, f"isabet +{round(c['win_rate_pct'] - b['win_rate_pct'], 1)} puan, net R ve PF zayıf temel slotu geçti"
    return False, f"%60 tabanına ulaşamadı (%{c['win_rate_pct']}) ve +4 puan + net R + PF iyileşmesi yok"


def _meta_filter(lab: CellLab, sigs: list[dict[str, Any]], p_min: float, max_ts: int) -> list[dict[str, Any]]:
    """Offline DEV calibration: the same causal probabilities the engine computes, as a post-filter."""
    if p_min <= 0 or not sigs:
        return sigs
    from app.nova.precision_meta_gate import score_candidates
    from app.quant import engine_lab as E

    bars = [b for b in lab.raw if int(b["time"]) < max_ts]
    x = E.indicators(bars)
    probs = score_candidates(sigs, x, tf_sec=lab.EN.TF_SEC_MAP.get(lab.tf, 900))
    return [s for s, p in zip(sigs, probs) if p is None or p >= p_min]


def _all_signals(lab: CellLab, slot: dict[str, Any], max_ts: int) -> list[dict[str, Any]]:
    """Every resolved signal of a slot WITHOUT its meta gate (the gate is applied as a post-filter)."""
    s = copy.deepcopy(slot)
    s.pop("meta_gate", None)
    return lab.run(s, max_ts)


def score_sided(lab: CellLab, end_idx: int, pool: tuple[str, ...]) -> dict[int, list[tuple[float, str, str, float, float, float, int]]]:
    """Long and short arms scored independently on bars [0, end_idx) (trades must close before end_idx)."""
    from app.nova.crypto_microstructure import crypto_base_sl_scale
    from app.nova.simulator import MEAN_REV_FAMILIES, cost_rate_for_asset, select_nova_exit_plan, simulate_nova_candidate_at
    from app.nova.smc_formations import SMC_FORMATIONS
    from app.quant import engine_lab as E

    EN, tf, W, spec = lab.EN, lab.tf, lab.W, lab.spec
    train = lab.raw[:end_idx]
    end_ts = int(lab.raw[end_idx]["time"])
    x = E.indicators(train)
    atr_s = np.maximum(np.nan_to_num(x["atr"], nan=1e-6), 1e-9)
    st_dir, e20 = EN.compute_timeframe_wave_state(x["h"], x["lo"], x["c"], atr_s, tf)
    ext50 = (x["c"] - x["ema50"]) / atr_s
    rsi_s = np.nan_to_num(x["rsi14"], nan=50.0)
    clv = (x["c"] - x["lo"]) / np.maximum(x["h"] - x["lo"], 1e-9)
    cost = cost_rate_for_asset(spec.symbol, spec.asset_class)
    prof = EN.resolve_microstructure_profile(spec.symbol, spec.asset_class)
    sl_mult = crypto_base_sl_scale(spec.symbol, tf) if lab.is_crypto else (1.13 if tf in ("1m", "5m", "10m", "15m", "30m") else 1.04)
    gap = 10 if tf == "1m" else (3 if tf in ("5m", "10m") else 2)
    n_tr = len(train)
    out: dict[int, list[tuple[float, str, str, float, float, float, int]]] = {1: [], -1: []}
    for fid in pool:
        is_mr = fid in MEAN_REV_FAMILIES
        modes = ("raw",) if fid.startswith("HZ") else (("raw", "st_wave") if (is_mr or fid in SMC_FORMATIONS) else ("st_wave",))
        for gmode in modes:
            try:
                s_arr, sl_raw = EN.evaluate_wave_specialist(x, st_dir, e20, ext50, rsi_s, clv, fid, None, gmode, nova_tf=tf)
            except Exception:
                continue
            plan = select_nova_exit_plan(fid, quality_grade="A", dynamic_enabled=True, timeframe=tf, micro_profile=prof)
            rs: dict[int, list[float]] = {1: [], -1: []}
            last_j = {1: -999, -1: -999}
            for j_np in np.flatnonzero(s_arr[W : n_tr - 1] != 0) + W:
                j = int(j_np)
                d = int(s_arr[j])
                if j - last_j[d] < gap:
                    continue
                sim = simulate_nova_candidate_at(j, d, float(sl_raw) * sl_mult, x, timeframe=tf, cost_rate=cost,
                                                 decimals=spec.decimals, exit_plan=plan, warmup_bars=W)
                if sim is None or not sim["resolved"] or int(sim["exit_ts"] or end_ts) >= end_ts:
                    continue
                last_j[d] = j
                rs[d].append(float(sim["net_r"]))
            for d in (1, -1):
                a = np.asarray(rs[d])
                if len(a) < 5:
                    continue
                wr = float((a > 0).mean())
                exp = float(a.mean())
                gw, gl = float(a[a > 0].sum()), float(-a[a < 0].sum())
                pf = gw / gl if gl > 1e-9 else 6.0
                # precision score: hit-rate edge over a coin flip and expectancy, both scaled by sqrt(n)
                score = ((wr - 0.5) + 0.5 * exp) * math.sqrt(len(a))
                out[d].append((score, fid, gmode, float(sl_raw), round(100 * wr, 1), round(pf, 2), int(len(a))))
    return out


def build_compact(lab: CellLab, pool: tuple[str, ...], end_idx: int, feats: dict[str, bool], min_conf: int) -> dict[str, Any] | None:
    from app.nova.engine import STRICT_CLUSTER

    sided = score_sided(lab, end_idx, pool)
    books: dict[int, list[dict[str, Any]]] = {}
    for d in (1, -1):
        rows = sorted(sided[d], key=lambda z: -z[0])
        good = [z for z in rows if z[0] > 0 and z[4] >= 52.0 and z[5] >= 1.0]
        pick_from = good if len(good) >= 2 else rows
        used: set[str] = set()
        book: list[dict[str, Any]] = []
        for score, fid, gmode, sl_raw, wr, pf, n_d in pick_from:
            cl = STRICT_CLUSTER.get(fid, fid)
            if cl in used:
                continue
            used.add(cl)
            book.append({"family": fid, "name_tr": lab.names.get(fid, fid), "params": {}, "gate": gmode, "sl_atr": round(sl_raw, 3),
                         "role": "starter", "wr": wr, "pf": pf, "disc": {"n": n_d, "wr": wr, "pf": pf}, "side": d})
            if len(book) >= 4:
                break
        if len(book) < 2:
            return None
        books[d] = book
    slot = {"symbol": lab.spec.symbol, "asset_group": lab.group, "timeframe": lab.tf, "use_pair_override": True,
            "long_book": books[1], "short_book": books[-1], "specialists": books[1][:3] + books[-1][:3], "dna_features": feats}
    if min_conf > 1 and lab.tf in FAST_TFS:
        slot["min_confluence"] = int(min_conf)
    return slot


def _pool(lab: CellLab, base: dict[str, Any], key: str) -> tuple[str, ...]:
    base_fams = tuple(str(b.get("family")) for b in (base.get("long_book") or []) + (base.get("short_book") or []) if b.get("family"))
    fams = MANDATES.get(key, ((), "", {}, {}))[0]
    asset_pool = (CRYPTO_POOL if lab.is_crypto else GOLD_POOL)[:14]
    return _clean(lab, tuple(dict.fromkeys(base_fams + tuple(fams) + SMC_POOL + asset_pool)))


def _cell(job: tuple[str, str, str]) -> dict[str, Any]:  # noqa: C901 - one linear protocol
    sym, tf, cache = job
    t0 = time.time()
    key = f"{sym}|{tf}"
    lab = CellLab(sym, tf, cache)
    if not lab.ok:
        return {"key": key, "status": "SKIPPED_TOO_FEW_BARS"}
    base = _baseline_slot(lab)
    base_oos = rstats(lab.window(lab.run(base, lab.last_ts + 1), lab.cut_ts, lab.last_ts + 1))
    out: dict[str, Any] = {"key": key, "cut_ts": lab.cut_ts, "last_ts": lab.last_ts, "first_ts": int(lab.raw[0]["time"]),
                           "bars": len(lab.raw), "oos_baseline": base_oos, "weak": weak(base_oos)}
    if key in LOCKED:
        out.update({"status": "LOCKED", "secs": round(time.time() - t0, 1)})
        return out
    if not out["weak"]:
        out.update({"status": "HEALTHY_AUDIT", "secs": round(time.time() - t0, 1)})
        return out

    fixed: dict[str, dict[str, Any]] = {
        "BASELINE": base,
        "T1_STRICT_CONFIRM": _with(base, STRICT_CONFIRM),
        "T1_STRICT_LIMIT_15": _with(base, STRICT_LIMIT_15),
        "T1_STRICT_LIMIT_30": _with(base, STRICT_LIMIT_30),
        "T1_PREC_BAL": _with(base, BAL),
        "T1_PREC_SCALP": _with(base, SCALP),
        "T1_STRICT_CONFIRM_BAL": _with(base, {**STRICT_CONFIRM, **BAL}),
        "T1_STRICT_CONFIRM_SCALP": _with(base, {**STRICT_CONFIRM, **SCALP}),
    }
    if tf in FAST_TFS:
        fixed["T1_CONFLUENCE2"] = {**copy.deepcopy(base), "min_confluence": 2}
    feats = dict(base.get("dna_features") or {})
    pool = _pool(lab, base, key)
    built = {"T2_COMPACT": 1}
    if tf in FAST_TFS:
        built["T2_COMPACT_CONF2"] = 2

    dev_sigs: dict[str, list[dict[str, Any]]] = {}
    for name, slot in fixed.items():
        sigs = _all_signals(lab, slot, lab.cut_ts)
        dev_sigs[name] = sigs
    fold_sigs: dict[str, list[dict[str, Any]]] = {}
    for name, sigs in dev_sigs.items():
        fold_sigs[name] = sigs
    for name, conf in built.items():
        acc: list[dict[str, Any]] = []
        for k in range(1, N_BLOCKS):
            slot = build_compact(lab, pool, lab.blk[k], dict(feats), conf)
            if slot is None:
                continue
            sig_k = _all_signals(lab, slot, lab.blk_ts[k + 1])
            acc += [s for s in sig_k if lab.blk_ts[k] <= int(s["bar_ts"]) < lab.blk_ts[k + 1]]
        fold_sigs[name] = acc

    dev: dict[str, dict[str, Any]] = {}
    for name, sigs in fold_sigs.items():
        for p in META_GRID:
            if name.startswith("T2"):
                # Tier-2 signals come from per-fold books; the meta gate is applied per fold on the whole fold run
                filt = sigs if p <= 0 else _meta_filter(lab, sigs, p, lab.cut_ts)
            else:
                filt = _meta_filter(lab, sigs, p, lab.cut_ts)
            folds = [s for k in range(1, N_BLOCKS) for s in lab.window(filt, lab.blk_ts[k], lab.blk_ts[k + 1])]
            dev[f"{name}@{p:.2f}"] = rstats(folds)
    obj = {k: precision_objective(v) for k, v in dev.items()}
    b_dev = dev["BASELINE@0.00"]
    chall = [k for k in obj if k != "BASELINE@0.00" and dev[k]["net_r"] > 0 and dev[k]["profit_factor"] >= 1.05
             and obj[k] > obj["BASELINE@0.00"] and dev[k]["count"] >= max(8, int(0.4 * b_dev["count"]))]
    chosen = max(chall, key=lambda k: obj[k]) if chall else ""
    out.update({"dev": dev, "dev_obj": {k: round(v, 3) for k, v in obj.items()}, "chosen": chosen, "pool": list(pool)})
    if not chosen:
        out.update({"promote": False, "gate_reason_tr": "DEV katlarında hassas hedefte temel slotu geçen pozitif aday yok",
                    "status": "NO_CANDIDATE", "secs": round(time.time() - t0, 1)})
        return out
    name, p_s = chosen.split("@")
    p_min = float(p_s)
    if name in fixed:
        fslot = copy.deepcopy(fixed[name])
    else:
        fslot = build_compact(lab, pool, lab.cut_idx, dict(feats), built[name])
    if fslot is None:
        out.update({"promote": False, "gate_reason_tr": "aday kurulamadı", "status": "BUILD_FAILED", "secs": round(time.time() - t0, 1)})
        return out
    if p_min > 0:
        fslot["meta_gate"] = {"p_min": p_min, "min_train": 24, "refit_every": 4}
    else:
        fslot.pop("meta_gate", None)
    c = rstats(lab.window(lab.run(fslot, lab.last_ts + 1), lab.cut_ts, lab.last_ts + 1))  # the real engine, meta gate inside
    ok, why = gate_v3(c, base_oos)
    out.update({"oos_candidate": c, "promote": ok, "gate_reason_tr": why, "slot": fslot, "status": "PROMOTED" if ok else "REJECTED",
                "tier": "TIER2_COMPACT_BOOK" if name.startswith("T2") else "TIER1_RULE", "secs": round(time.time() - t0, 1)})
    return out


TIER_TR = {"TIER1_RULE": "Hassas Kural", "TIER2_COMPACT_BOOK": "Kompakt Asimetrik Kitap"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cells", nargs="*", default=[])
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--from-result", default="")
    a = ap.parse_args()
    cells = a.cells or [f"{s}|{t}" for s in SYMBOLS for t in TFS]
    results: list[dict[str, Any]] = json.loads(Path(a.from_result).read_text()) if a.from_result else []
    if not a.from_result:
        jobs = [(*c.split("|"), a.cache) for c in cells]
        with Pool(a.workers, maxtasksperchild=1) as pool:
            for r in pool.imap_unordered(_cell, jobs):
                results.append(r)
                b, c = r.get("oos_baseline") or {}, r.get("oos_candidate") or {}
                print(f"{r['key']:14} {r.get('status')!s:13} {r.get('chosen')!s:28} base n={b.get('count')} WR={b.get('win_rate_pct')} "
                      f"PF={b.get('profit_factor')} net={b.get('net_r')} W/L={b.get('avg_win_r')}/{b.get('avg_loss_r')} | cand n={c.get('count')} "
                      f"WR={c.get('win_rate_pct')} PF={c.get('profit_factor')} net={c.get('net_r')} W/L={c.get('avg_win_r')}/{c.get('avg_loss_r')} | "
                      f"{r.get('gate_reason_tr', '')} {r.get('secs')}s", flush=True)
                Path(a.out).write_text(json.dumps(results, ensure_ascii=False, indent=1, default=str))
    if a.write:
        from app.nova.engine import REGISTRY_PATH

        reg = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        promoted = []
        for r in results:
            if not r.get("promote") or r["key"] in LOCKED:
                continue
            slot = copy.deepcopy(r["slot"])
            sym, tf = r["key"].split("|")
            slot["use_pair_override"] = True
            extra = []
            plan = slot.get("entry_policy") or {}
            if plan.get("mode") == "BODY_CLOSE_STRICT":
                extra.append("kesin kapanış onayı")
            elif plan.get("mode") == "LIMIT_PULLBACK_STRICT":
                extra.append("kesin limit giriş")
            if plan.get("exit_override") in ("PRECISION_BALANCED", "PRECISION_65_SCALP"):
                extra.append("hassas çıkış")
            if slot.get("meta_gate"):
                extra.append(f"meta filtre p≥{slot['meta_gate']['p_min']:.2f}")
            if slot.get("min_confluence"):
                extra.append(f"en az {slot['min_confluence']} teyit")
            tag = (" · " + " · ".join(extra)) if extra else ""
            slot["council_title_tr"] = f"{sym} · {TF_TR.get(tf, tf)} V10.1 Hassas Konsey ({TIER_TR[r['tier']]}{tag}) ({dna_mode_tr(slot)})"
            slot["calibration_cutoff_ts"] = int(r["cut_ts"])
            slot["evidence"] = {"source": PROTOCOL, "recipe": r["chosen"], "tier": r["tier"], "oos_15pct": r["oos_candidate"],
                                "oos_15pct_baseline": r["oos_baseline"], "dev": r["dev"].get(r["chosen"]), "cut_ts": r["cut_ts"],
                                "last_ts": r["last_ts"], "first_ts": r["first_ts"]}
            reg["pair_slots"][r["key"]] = slot
            promoted.append(r["key"])
        reg.setdefault("summary", {})["v10_1_precision60"] = {
            "protocol": PROTOCOL,
            "promoted": sorted(promoted),
            "locked_winners": sorted(LOCKED),
            "cells": {r["key"]: {k: r.get(k) for k in ("status", "chosen", "tier", "promote", "gate_reason_tr", "oos_baseline", "oos_candidate")}
                      for r in results},
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        REGISTRY_PATH.write_text(json.dumps(reg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("promoted", len(promoted), sorted(promoted))


if __name__ == "__main__":
    main()
