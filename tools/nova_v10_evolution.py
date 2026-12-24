#!/usr/bin/env python3
"""
NOVA_V10 — per-pair x per-timeframe evolution walk-forward (Tier 1 rule mutation + Tier 2 formation swap).

Same bars, split and simulator as V9 / V9.1 (lookahead = 0, costs inside the barrier, stop-first bars, i+1 fills):
DEV = first 85 % of usable bars in 5 blocks -> 4 anchored purged folds (fit on bars before the fold, score only
trades that open AND close inside the fold); OOS = last 15 %, used once per cell as a pass/fail gate for the single
candidate chosen on DEV.

Candidates per cell
  Tier 1 (on the live slot): entry BODY_CLOSE_CONFIRM / LIMIT_PULLBACK 0.30 / stop buffer +0.25 ATR, exit WIDE_RUNNER,
         dna_early_be toggled, v9_magnet_exit / v9_macro_gate removed when present.
  Tier 2 (new council): the cell's mandated formations + the V10 SMC/session pool (+ a forced horizon engine where the
         mandate names one), with MARKET and with the mandate's entry plan.
Locked winners are audited only.

Gate v2 (OOS): net R above baseline, PF above baseline OR (PF >= 1.35 with a higher WR), net R > 0, n >= max(10, 60 %
of baseline n), and the payoff trap blocker (avg win R / avg loss R / break-even WR reported; a configuration whose WR
is above 55 % with net R <= 0 is rejected by construction).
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

from nova_v9_1_surgical import N_BLOCKS, CellLab, _baseline_slot, rstats  # noqa: E402
from recalibrate_rolling_walkforward import CRYPTO_LAGGY, GOLD_NOISY, SYMBOLS, TF_TR, TFS, dna_mode_tr, objective  # noqa: E402

PROTOCOL = "NOVA_V10_EVOLUTION_DEV4FOLD_SELECT_OOS15_GATE_V2"
SMC_POOL = (
    "LIQUIDITY_SWEEP_RECLAIM", "BOS_RETEST", "CHOCH_FVG_MITIGATION", "OB_MITIGATION", "NY_13UTC_ORB_BREAKOUT",
    "LONDON_07UTC_ORB_BREAKOUT", "SR_SWING_BOUNCE", "SQUEEZE_RVOL_IMPULSE", "VWAP_BAND_REVERSION",
)
LOCKED = frozenset({
    "XAUUSD|30m", "BTC/USDT|1m", "BTC/USDT|1h", "ETH/USDT|1h", "SOL/USDT|1h",
    "XRP/USDT|15m", "XRP/USDT|30m", "XRP/USDT|1h", "DOGE/USDT|15m", "DOGE/USDT|30m", "DOGE/USDT|4h",
})
CONFIRM = {"mode": "BODY_CLOSE_CONFIRM", "wait": 3}
LIMIT = {"mode": "LIMIT_PULLBACK", "frac": 0.30, "wait": 3}
# cell -> (mandated families, forced horizon engine or "", entry plan for the mandate, dna flags for the mandate)
MANDATES: dict[str, tuple[tuple[str, ...], str, dict[str, Any], dict[str, bool]]] = {
    "XAUUSD|1m": (("LIQUIDITY_SWEEP_RECLAIM", "VWAP_BAND_REVERSION"), "", LIMIT, {}),
    "XAUUSD|5m": (("GOLD_STOP_HUNT_WICK", "LIQUIDITY_SWEEP_RECLAIM", "OB_MITIGATION"), "", CONFIRM, {}),
    "XAUUSD|10m": (("SR_SWING_BOUNCE", "BOS_RETEST", "NY_13UTC_ORB_BREAKOUT"), "", {"sl_buffer_atr": 0.25}, {}),
    "XAUUSD|15m": (("NY_13UTC_ORB_BREAKOUT", "LONDON_07UTC_ORB_BREAKOUT", "MICRO_VWAP_PULLBACK", "GOLD_STOP_HUNT_WICK"), "", {}, {}),
    "XAUUSD|1h": (("NY_13UTC_ORB_BREAKOUT", "SR_SWING_BOUNCE", "CHANDELIER", "ICHIMOKU_P"), "", {}, {}),
    "XAUUSD|4h": (("BOS_RETEST", "SMC_LIQ_SWEEP", "CHANDELIER"), "", {}, {}),
    "BTC/USDT|5m": (("LIQUIDITY_SWEEP_RECLAIM", "SFP_LIQUIDITY_RAID", "SQUEEZE_RVOL_IMPULSE", "MICRO_VWAP_PULLBACK"), "", CONFIRM, {}),
    "BTC/USDT|10m": (("BOS_RETEST", "SQUEEZE_RVOL_IMPULSE"), "HZ2_SESSION_DISPLACEMENT_COIL", {}, {}),
    "BTC/USDT|15m": (("OB_MITIGATION", "LIQUIDITY_SWEEP_RECLAIM"), "", LIMIT, {}),
    "BTC/USDT|30m": (("BOS_RETEST", "LIQUIDITY_SWEEP_RECLAIM", "NADARAYA_ENV"), "", {}, {}),
    "BTC/USDT|4h": (("BOS_RETEST",), "HZ4_MACRO_REGIME_POSITION", {"exit_override": "WIDE_RUNNER"}, {}),
    "ETH/USDT|1m": ((), "", CONFIRM, {}),
    "ETH/USDT|5m": (("LIQUIDITY_SWEEP_RECLAIM", "SQUEEZE_RVOL_IMPULSE"), "", {}, {}),
    "ETH/USDT|10m": (("OB_MITIGATION",), "", LIMIT, {}),
    "ETH/USDT|15m": (("BOS_RETEST", "WAVE_PULLBACK"), "", {}, {"v8_regime_priority": True}),
    "ETH/USDT|30m": ((), "", {}, {}),
    "ETH/USDT|4h": (("BOS_RETEST",), "HZ4_MACRO_REGIME_POSITION", {"exit_override": "WIDE_RUNNER"}, {}),
    "SOL/USDT|1m": ((), "", {}, {}),
    "SOL/USDT|5m": ((), "", {"exit_override": "WIDE_RUNNER"}, {}),
    "SOL/USDT|10m": (("BOS_RETEST", "SQUEEZE_RVOL_IMPULSE", "SMT_RS_MOMENTUM"), "", {}, {}),
    "SOL/USDT|15m": (("BOS_RETEST", "SQUEEZE_RVOL_IMPULSE", "WAVE_PULLBACK", "SMT_RS_MOMENTUM", "ICHIMOKU"), "", CONFIRM, {}),
    "SOL/USDT|30m": (("BOS_RETEST", "LIQUIDITY_SWEEP_RECLAIM", "WAVE_PULLBACK"), "", {}, {}),
    "SOL/USDT|4h": ((), "", {"exit_override": "WIDE_RUNNER"}, {}),
    "BNB/USDT|1m": (("LIQUIDITY_SWEEP_RECLAIM", "MICRO_VWAP_PULLBACK"), "", LIMIT, {}),
    "BNB/USDT|5m": ((), "", {"exit_override": "WIDE_RUNNER"}, {}),
    "BNB/USDT|10m": (("BOS_RETEST", "OB_MITIGATION", "RANGEF"), "", {}, {"v8_regime_priority": True}),
    "BNB/USDT|15m": ((), "", {}, {}),
    "BNB/USDT|30m": ((), "", {}, {}),
    "BNB/USDT|1h": (("BOS_RETEST", "TSMOM", "MACRO_RSI_PULLBACK"), "", {}, {}),
    "BNB/USDT|4h": ((), "", {"exit_override": "WIDE_RUNNER"}, {}),
    "XRP/USDT|1m": (("LIQUIDITY_SWEEP_RECLAIM", "SQUEEZE_RVOL_IMPULSE"), "", {"sl_buffer_atr": 0.25}, {}),
    "XRP/USDT|5m": (("LIQUIDITY_SWEEP_RECLAIM", "SQUEEZE_RVOL_IMPULSE"), "", {"sl_buffer_atr": 0.25}, {}),
    "XRP/USDT|10m": ((), "", {}, {}),
    "XRP/USDT|4h": (("BOS_RETEST", "SQUEEZE_RVOL_IMPULSE", "TSMOM"), "", {}, {}),
    "DOGE/USDT|1m": (("LIQUIDITY_SWEEP_RECLAIM", "SQUEEZE_RVOL_IMPULSE"), "", CONFIRM, {}),
    "DOGE/USDT|5m": (("LIQUIDITY_SWEEP_RECLAIM", "NFI_DIP_ABSORPTION"), "", {}, {}),
    "DOGE/USDT|10m": ((), "", {"exit_override": "WIDE_RUNNER"}, {}),
    "DOGE/USDT|1h": (("SQUEEZE_RVOL_IMPULSE", "LIQUIDITY_SWEEP_RECLAIM", "BOS_RETEST"), "", {}, {}),
}


def gate_v2(c: dict[str, Any], b: dict[str, Any]) -> tuple[bool, str]:
    need_n = max(10, int(0.6 * b["count"]))
    if c["count"] < need_n:
        return False, f"sinyal sayısı yetersiz ({c['count']} < {need_n})"
    if c["net_r"] <= 0:
        trap = " (yüksek isabet / negatif R tuzağı)" if c["win_rate_pct"] >= 55 else ""
        return False, f"net R pozitif değil ({c['net_r']}){trap}"
    if not c["net_r"] > b["net_r"]:
        return False, f"net R temel slotu geçemedi ({c['net_r']} ≤ {b['net_r']})"
    if not (c["profit_factor"] > b["profit_factor"] or (c["profit_factor"] >= 1.35 and c["win_rate_pct"] > b["win_rate_pct"])):
        return False, f"PF iyileşmedi ({c['profit_factor']} ≤ {b['profit_factor']})"
    return True, "kapı geçildi"


def _clean(lab: CellLab, pool: tuple[str, ...]) -> tuple[str, ...]:
    tf = lab.tf
    return tuple(dict.fromkeys(
        f for f in pool
        if not (lab.is_crypto and tf != "4h" and f in CRYPTO_LAGGY)
        and not ((not lab.is_crypto) and tf in ("1m", "10m", "15m") and f in GOLD_NOISY)
        and not (lab.is_crypto and f == "GOLD_STOP_HUNT_WICK")
    ))


def _with(slot: dict[str, Any], entry: dict[str, Any] | None = None, flags: dict[str, bool] | None = None) -> dict[str, Any]:
    s = copy.deepcopy(slot)
    if entry is not None:
        s["entry_policy"] = {**(s.get("entry_policy") or {}), **entry}
    if flags is not None:
        s["dna_features"] = {**(s.get("dna_features") or {}), **flags}
    return s


def _cell(job: tuple[str, str, str, str]) -> dict[str, Any]:  # noqa: C901
    sym, tf, cache, mode = job
    t0 = time.time()
    key = f"{sym}|{tf}"
    lab = CellLab(sym, tf, cache)
    if not lab.ok:
        return {"key": key, "status": "SKIPPED_TOO_FEW_BARS"}
    base = _baseline_slot(lab)
    base_sigs = lab.run(base, lab.last_ts + 1)
    out: dict[str, Any] = {"key": key, "cut_ts": lab.cut_ts, "last_ts": lab.last_ts, "first_ts": int(lab.raw[0]["time"]),
                           "bars": len(lab.raw), "oos_baseline": rstats(lab.window(base_sigs, lab.cut_ts, lab.last_ts + 1))}
    if key in LOCKED or mode == "audit":
        out.update({"status": "LOCKED" if key in LOCKED else "AUDIT", "secs": round(time.time() - t0, 1)})
        return out
    bf = dict(base.get("dna_features") or {})
    fixed: dict[str, dict[str, Any]] = {
        "BASELINE": base,
        "T1_CONFIRM": _with(base, CONFIRM),
        "T1_LIMIT": _with(base, LIMIT),
        "T1_SL_BUFFER": _with(base, {"sl_buffer_atr": 0.25}),
        "T1_WIDE_RUNNER": _with(base, {"exit_override": "WIDE_RUNNER"}),
        f"T1_EARLY_BE={int(not bf.get('dna_early_be'))}": _with(base, None, {"dna_early_be": not bf.get("dna_early_be")}),
    }
    if bf.get("v9_magnet_exit"):
        fixed["T1_NO_MAGNET"] = _with(base, None, {"v9_magnet_exit": False})
    if bf.get("v9_macro_gate"):
        fixed["T1_NO_MACRO_GATE"] = _with(base, None, {"v9_macro_gate": False})
    fams, force, m_entry, m_flags = MANDATES.get(key, ((), "", {}, {}))
    if m_entry and not fams and not force:
        fixed["T1_MANDATE"] = _with(base, m_entry, m_flags or None)
    built: dict[str, tuple[tuple[str, ...], dict[str, bool], str, dict[str, Any]]] = {}
    if fams or force:
        pool = _clean(lab, tuple(fams) + SMC_POOL)
        built["T2_MANDATE"] = (pool, m_flags, force, {})
        if m_entry:
            built["T2_MANDATE_PLAN"] = (pool, m_flags, force, m_entry)
        built["T2_SMC_ONLY"] = (_clean(lab, SMC_POOL), m_flags, "", {})

    folds: dict[str, list[dict[str, Any]]] = {}
    for name, slot in fixed.items():
        sigs = lab.run(slot, lab.cut_ts)
        folds[name] = [s for k in range(1, N_BLOCKS) for s in lab.window(sigs, lab.blk_ts[k], lab.blk_ts[k + 1])]
    for name, (pool, feats, force_f, entry) in built.items():
        acc: list[dict[str, Any]] = []
        for k in range(1, N_BLOCKS):
            slot = lab.build(pool, lab.blk[k], dict(feats), force_f)
            if slot is None:
                continue
            if entry:
                slot["entry_policy"] = dict(entry)
            acc += lab.window(lab.run(slot, lab.blk_ts[k + 1]), lab.blk_ts[k], lab.blk_ts[k + 1])
        folds[name] = acc
    dev = {k: rstats(v) for k, v in folds.items()}
    obj = {k: objective({"count": v["count"], "net_r": v["net_r"], "max_dd_r": v["max_dd_r"]}, 10) for k, v in dev.items()}
    chall = [k for k in obj if k != "BASELINE" and dev[k]["net_r"] > 0 and dev[k]["profit_factor"] >= 1.05 and obj[k] > obj["BASELINE"]
             and dev[k]["count"] >= max(8, int(0.5 * dev["BASELINE"]["count"]))]
    chosen = max(chall, key=lambda k: obj[k]) if chall else ""
    out.update({"dev": dev, "dev_obj": {k: round(v, 3) for k, v in obj.items()}, "chosen": chosen})
    if not chosen:
        out.update({"promote": False, "gate_reason_tr": "DEV katlarında temel slotu geçen pozitif aday yok", "status": "NO_CANDIDATE"})
    else:
        if chosen in fixed:
            fslot = fixed[chosen]
        else:
            pool, feats, force_f, entry = built[chosen]
            fslot = lab.build(pool, lab.cut_idx, dict(feats), force_f)
            if fslot is not None and entry:
                fslot["entry_policy"] = dict(entry)
        if fslot is None:
            out.update({"promote": False, "gate_reason_tr": "aday kurulamadı", "status": "BUILD_FAILED"})
        else:
            c = rstats(lab.window(lab.run(fslot, lab.last_ts + 1), lab.cut_ts, lab.last_ts + 1))
            ok, why = gate_v2(c, out["oos_baseline"])
            out.update({"oos_candidate": c, "promote": ok, "gate_reason_tr": why, "slot": fslot,
                        "status": "PROMOTED" if ok else "REJECTED", "tier": "TIER2_FORMATION" if chosen.startswith("T2") else "TIER1_RULE"})
    out["secs"] = round(time.time() - t0, 1)
    return out


TIER_TR = {"TIER1_RULE": "Kural Mutasyonu", "TIER2_FORMATION": "Formasyon Değişimi"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cells", nargs="*", default=[])
    ap.add_argument("--mode", choices=("evolve", "audit"), default="evolve")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--from-result", default="")
    a = ap.parse_args()
    cells = a.cells or [f"{s}|{t}" for s in SYMBOLS for t in TFS]
    results: list[dict[str, Any]] = json.loads(Path(a.from_result).read_text()) if a.from_result else []
    if not a.from_result:
        jobs = [(*c.split("|"), a.cache, a.mode) for c in cells]
        with Pool(a.workers, maxtasksperchild=1) as pool:
            for r in pool.imap_unordered(_cell, jobs):
                results.append(r)
                b, c = r.get("oos_baseline") or {}, r.get("oos_candidate") or {}
                print(f"{r['key']:14} {r.get('status')!s:12} {r.get('chosen')!s:22} base n={b.get('count')} WR={b.get('win_rate_pct')} "
                      f"PF={b.get('profit_factor')} net={b.get('net_r')} avgW={b.get('avg_win_r')} avgL={b.get('avg_loss_r')} | cand n={c.get('count')} "
                      f"WR={c.get('win_rate_pct')} PF={c.get('profit_factor')} net={c.get('net_r')} | {r.get('gate_reason_tr', '')} {r.get('secs')}s", flush=True)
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
            plan = slot.get("entry_policy") or {}
            plan_tr = {"BODY_CLOSE_CONFIRM": " · kapanış onaylı giriş", "LIMIT_PULLBACK": " · limit geri çekilme girişi"}.get(str(plan.get("mode")), "")
            slot["council_title_tr"] = f"{sym} · {TF_TR.get(tf, tf)} V10 Evrim Konseyi ({TIER_TR[r['tier']]}{plan_tr}) ({dna_mode_tr(slot)})"
            slot["calibration_cutoff_ts"] = int(r["cut_ts"])
            slot["evidence"] = {"source": PROTOCOL, "recipe": r["chosen"], "tier": r["tier"], "oos_15pct": r["oos_candidate"],
                                "oos_15pct_baseline": r["oos_baseline"], "dev": r["dev"].get(r["chosen"]), "cut_ts": r["cut_ts"],
                                "last_ts": r["last_ts"], "first_ts": r["first_ts"]}
            if "long_book" in slot:
                slot["specialists"] = (slot.get("long_book") or [])[:3] + (slot.get("short_book") or [])[:3]
            reg["pair_slots"][r["key"]] = slot
            promoted.append(r["key"])
        reg.setdefault("summary", {})["v10_evolution"] = {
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
