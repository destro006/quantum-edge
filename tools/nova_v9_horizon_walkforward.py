#!/usr/bin/env python3
"""
NOVA_UNIFIED_HORIZON_BRAIN_V9 walk-forward (`tools/nova_v9_horizon_walkforward.py`).

Per (symbol, timeframe) on the native closed-bar series the live engine evaluates:

  usable = bars after the 210-bar warmup
  DEV    = first 85 % of usable bars        (all selection happens here)
  OOS    = last 15 %                        (read ONCE, after the choice is frozen; never used to select)

  DEV is cut into 5 equal blocks B0..B4 -> 4 anchored, expanding, purged folds:
      fold k (k = 1..4): train = B0..B(k-1),  test = Bk
  A recipe that has to be fitted (specialist scoring + council construction) is re-fitted on each fold's train span;
  only trades that EXIT before the fold boundary are used for fitting (purge), and test trades are the engine's
  resolved signals whose entry bar is inside Bk (the engine is causal: bar i only sees bars 0..i).

Recipes:
  INCUMBENT          the registry slot as it is (its calibration overlaps DEV: biased in its favour)
  INCUMBENT_MACRO    the same + V9 macro-impulse anti-countertrend gate
  PAIR_V8            V8 pair council from the pair's own scored pool (+ v8_regime_priority)
  HORIZON            timeframe-horizon engine (HZ1..HZ4) forced into both books + the best scored horizon-pool
                     specialists, V9 macro gate + V9 structural-magnet exit (TP1 0.80R x 67 %, cost-locked stop,
                     2.6R runner, early structural invalidation)
  HORIZON_STD_EXIT   the same council with the profile exits (macro gate only)

Choice: the recipe with the best aggregate 4-fold OOS objective (Expectancy_R * sqrt(N), density floor 10, drawdown
penalty). Ties go to a pair-dedicated recipe. The chosen recipe is re-fitted on all of DEV (frozen at the 85 % cut),
then the untouched OOS 15 % is evaluated once for it and for the incumbent. Every cell is written as a pair slot:
no cell falls back to a shared sector / asset-group council. `calibration_cutoff_ts` = the 85 % cut.

Usage: python tools/nova_v9_horizon_walkforward.py --cache DIR --out result.json [--write] [--workers 4]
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

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "tools"))

from recalibrate_rolling_walkforward import (  # noqa: E402
    CRYPTO_LAGGY,
    GOLD_NOISY,
    SYMBOLS,
    TF_TR,
    TFS,
    _name_map,
    _NoPool,
    dna_mode_tr,
    objective,
    pool_for,
)

PROTOCOL = "NOVA_UNIFIED_HORIZON_BRAIN_V9_WF_4FOLD_ANCHORED_PURGED_DEV85_OOS15_ONCE"
ENGINE_VERSION = "NOVA_UNIFIED_HORIZON_BRAIN_V9"
DEV_FRAC = 0.85
N_BLOCKS = 5
FOLD_MIN_N = 10
EVICT_SWING = frozenset({"ST_WAVE_FLIP", "QQE", "RANGEF"})

HORIZON_POOL = {
    "HZ1": ("SFP_LIQUIDITY_RAID", "COMPRESSION_RVOL_IMPULSE", "MICRO_VWAP_PULLBACK", "SMC_LIQ_SWEEP",
            "NFI_DIP_ABSORPTION", "WAVE_PULLBACK", "GOLD_STOP_HUNT_WICK", "SESSION_ORB_VWAP_IMPULSE"),
    "HZ2": ("WAVE_PULLBACK", "MICRO_VWAP_PULLBACK", "SFP_LIQUIDITY_RAID", "COMPRESSION_RVOL_IMPULSE", "SQUEEZE",
            "SMC_LIQ_SWEEP", "MACRO_RSI_PULLBACK", "SESSION_ORB_VWAP_IMPULSE"),
    "HZ3": ("WAVE_PULLBACK", "SMC_LIQ_SWEEP", "SFP_LIQUIDITY_RAID", "MACRO_RSI_PULLBACK", "ICHIMOKU", "MEGALODON",
            "NADARAYA_ENV", "ALPHATREND"),
    "HZ4": ("DONCHIAN_N", "KELTNER", "TSMOM", "MACRO_RSI_PULLBACK", "NADARAYA_ENV", "WAVE_PULLBACK", "SQUEEZE",
            "ALPHATREND"),
}


def _sector_like(slot: dict[str, Any]) -> bool:
    return not bool(slot.get("use_pair_override"))


def _cell(job: tuple[str, str, str]) -> dict[str, Any]:  # noqa: C901 - one linear protocol
    sym, tf, cache_dir = job
    t0 = time.time()
    from app.market.instruments import get_instrument
    from app.nova import engine as EN
    from app.nova import router as R
    from app.nova.crypto_microstructure import crypto_base_sl_scale
    from app.nova.horizon_engines import HORIZON_FAMILIES, HORIZON_OF_TF
    from app.nova.premier_engines import PREMIER_PROJECTS
    from app.nova.simulator import MEAN_REV_FAMILIES, cost_rate_for_asset, select_nova_exit_plan, simulate_nova_candidate_at, summarize_nova_signals
    from app.quant import engine_lab as E
    from nova_oos_baseline import fetch_bars
    from nova_research import _select_6_symmetric_books

    cache = Path(cache_dir)
    spec = get_instrument(sym)
    is_crypto = spec.asset_class == "CRYPTO"
    base_reg = EN.load_nova_registry()
    names = _name_map(base_reg)
    now_ts = time.time()
    raw = EN.filter_strictly_closed_bars(fetch_bars(sym, tf, cache), tf, now_ts=now_ts)
    W = EN.NOVA_WARMUP_BARS
    usable = len(raw) - W
    if usable < 400:
        return {"key": f"{sym}|{tf}", "status": "SKIPPED_TOO_FEW_BARS", "bars": len(raw)}
    cut_idx = W + int(DEV_FRAC * usable)
    blk = [W + int(DEV_FRAC * usable * b / N_BLOCKS) for b in range(N_BLOCKS + 1)]
    blk_ts = [int(raw[min(i, len(raw) - 1)]["time"]) for i in blk]
    cut_ts = int(raw[cut_idx]["time"])
    last_ts = int(raw[-1]["time"])
    hz = HORIZON_OF_TF.get(tf, "HZ2")
    hz_family = HORIZON_FAMILIES[hz]
    group = EN.resolve_asset_group(spec.symbol, spec.asset_class)

    state: dict[str, Any] = {"max_ts": cut_ts, "reg": base_reg}

    async def _loader(symbol: str, nova_tf: str, now: float, **_kw: Any) -> list[dict[str, Any]]:
        bars = EN.filter_strictly_closed_bars(fetch_bars(symbol, nova_tf, cache), nova_tf, now_ts=now)
        sec = EN.TF_SEC_MAP.get(nova_tf, 900)
        return [b for b in bars if int(b["time"]) + sec <= state["max_ts"]]

    R.load_native_closed_bars_for_nova = _loader  # type: ignore[assignment]
    EN.load_nova_registry = lambda: state["reg"]  # type: ignore[assignment]

    async def _ctx() -> tuple[Any, Any, Any, Any]:
        R._CRYPTO_SECTOR_CACHE.clear()
        R._BTC_LEADER_CACHE.clear()
        bars, htf = await R._load_bars_and_parent_htf(spec.symbol, tf, now_ts)
        sector = btc = None
        if is_crypto:
            sector = await R.get_live_crypto_sector_timeline_async(tf, now_ts)
            btc = await R.get_live_btc_leader_timeline_async(tf, now_ts)
        return bars, htf, sector, btc

    def run_engine(slot: dict[str, Any] | None, max_ts: int) -> list[dict[str, Any]]:
        state["max_ts"] = max_ts
        reg = copy.deepcopy(base_reg)
        if slot is not None:
            reg["pair_slots"][f"{sym}|{tf}"] = slot
        state["reg"] = reg
        bars, htf, sector, btc = asyncio.run(_ctx())
        bars = [b for b in bars if int(b["time"]) < max_ts]
        res = EN.evaluate_nova_series_sync(
            bars, symbol=spec.symbol, asset_class=spec.asset_class, nova_tf=tf, decimals=spec.decimals,
            htf_closed_bars=htf, crypto_sector_timeline=sector, btc_leader_timeline=btc,
            adaptive_weights_pack=None, paper_outcomes=None, use_stored_derivatives=False, live_news_check=False,
            now_ts=now_ts,
        )
        return [s for s in res.get("signals") or [] if s.get("outcome") in ("TP_HIT", "SL_HIT")]

    cost = cost_rate_for_asset(spec.symbol, spec.asset_class)
    prof = EN.resolve_microstructure_profile(spec.symbol, spec.asset_class)
    sl_mult = crypto_base_sl_scale(spec.symbol, tf) if is_crypto else (1.13 if tf in ("1m", "5m", "10m", "15m", "30m") else 1.04)
    gap = 10 if tf == "1m" else (3 if tf in ("5m", "10m") else 2)

    def score_pool(end_idx: int, pool: tuple[str, ...]) -> list[tuple[Any, ...]]:
        """Stand-alone specialist scoring on bars [0, end_idx): only trades exiting before bar end_idx count."""
        train = raw[:end_idx]
        end_ts = int(raw[end_idx]["time"])
        x = E.indicators(train)
        atr_s = np.maximum(np.nan_to_num(x["atr"], nan=1e-6), 1e-9)
        st_dir, e20 = EN.compute_timeframe_wave_state(x["h"], x["lo"], x["c"], atr_s, tf)
        ext50 = (x["c"] - x["ema50"]) / atr_s
        rsi_s = np.nan_to_num(x["rsi14"], nan=50.0)
        clv = (x["c"] - x["lo"]) / np.maximum(x["h"] - x["lo"], 1e-9)
        n_tr = len(train)
        out: list[tuple[Any, ...]] = []
        for fid in pool:
            if fid not in PREMIER_PROJECTS and fid.startswith("HZ"):
                continue
            is_mr = fid in MEAN_REV_FAMILIES
            modes = ("raw",) if fid.startswith("HZ") else (("raw", "st_wave") if is_mr else ("st_wave",))
            for gmode in modes:
                try:
                    s_arr, sl_raw = EN.evaluate_wave_specialist(x, st_dir, e20, ext50, rsi_s, clv, fid, None, gmode, nova_tf=tf)
                except Exception:
                    continue
                plan = select_nova_exit_plan(fid, quality_grade="A", dynamic_enabled=True, timeframe=tf, micro_profile=prof)
                rs: list[float] = []
                last_j = -999
                for j_np in np.flatnonzero(s_arr[W : n_tr - 1] != 0) + W:
                    j = int(j_np)
                    if j - last_j < gap:
                        continue
                    sim = simulate_nova_candidate_at(j, int(s_arr[j]), float(sl_raw) * sl_mult, x, timeframe=tf, cost_rate=cost,
                                                     decimals=spec.decimals, exit_plan=plan, warmup_bars=W)
                    if sim is None or not sim["resolved"] or int(sim["exit_ts"] or end_ts) >= end_ts:
                        continue
                    last_j = j
                    rs.append(float(sim["net_r"]))
                if len(rs) < 6:
                    continue
                a = np.asarray(rs)
                eq = np.cumsum(a)
                dd = float(np.max(np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:] - eq))
                score = float(a.sum()) / (len(a) + 8.0) * np.sqrt(len(a)) - 0.02 * dd
                gw, gl = float(a[a > 0].sum()), float(-a[a < 0].sum())
                pf = round(gw / gl, 2) if gl > 1e-9 else 6.0
                wr = round(100.0 * float((a > 0).mean()), 1)
                out.append((score, fid, names.get(fid, fid), {}, gmode, float(sl_raw), wr, pf, len(a)))
        return out

    v8_pool = pool_for(is_crypto, tf)
    hz_pool = tuple(
        f for f in (hz_family,) + HORIZON_POOL[hz]
        if f not in EVICT_SWING
        and not (is_crypto and tf != "4h" and f in CRYPTO_LAGGY)
        and not ((not is_crypto) and tf in ("1m", "10m", "15m") and f in GOLD_NOISY)
        and not (is_crypto and f == "GOLD_STOP_HUNT_WICK")
    )

    def build_slot(recipe: str, end_idx: int) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        if recipe == "PAIR_V8":
            scored = score_pool(end_idx, v8_pool)
            feats = {"v8_regime_priority": True}
        else:
            scored = score_pool(end_idx, hz_pool)
            feats = {"v9_macro_gate": True, "v9_magnet_exit": recipe == "HORIZON", "dna_early_be": recipe != "HORIZON"}
        pos = [z for z in scored if z[0] > 0]
        rank = pos if len(pos) >= 3 else sorted(scored, key=lambda z: -z[0])[:6]
        info = {"scored": [(round(z[0], 3), z[1], z[4], z[8], z[7]) for z in sorted(scored, key=lambda z: -z[0])[:8]]}
        if recipe == "PAIR_V8" and len(rank) < 4:
            return None, info
        if recipe != "PAIR_V8":
            hz_row = next((z for z in scored if z[1] == hz_family), None)
            rank = [z for z in rank if z[1] != hz_family]
            if len(rank) < 2:
                rank = sorted([z for z in scored if z[1] != hz_family], key=lambda z: -z[0])[:4]
            if len(rank) < 2:
                lb, sb = [], []
            else:
                lb, sb = _select_6_symmetric_books(rank, [], starter_slots=3, max_specs=5)
            sl_hz = float(PREMIER_PROJECTS[hz_family][3].get("sl", 1.5))
            wr, pf, n_d = (hz_row[6], hz_row[7], hz_row[8]) if hz_row else (0.0, 0.0, 0)
            for book, side in ((lb, 1), (sb, -1)):
                book.insert(0, {
                    "family": hz_family, "name_tr": PREMIER_PROJECTS[hz_family][0], "params": {}, "gate": "raw",
                    "sl_atr": sl_hz, "role": "starter", "wr": wr, "pf": pf, "disc": {"n": n_d, "wr": wr, "pf": pf},
                    "side": side,
                })
        else:
            lb, sb = _select_6_symmetric_books(rank, [], starter_slots=4, max_specs=6)
        slot = {
            "symbol": spec.symbol, "asset_group": group, "timeframe": tf, "use_pair_override": True,
            "long_book": lb, "short_book": sb, "specialists": lb[:3] + sb[:3], "dna_features": feats,
        }
        return slot, info

    inc_slot = copy.deepcopy(EN.get_slot_config(spec.symbol, group, tf))
    inc_is_sector = _sector_like(inc_slot)
    inc_pair = {**copy.deepcopy(inc_slot), "use_pair_override": True, "symbol": spec.symbol, "timeframe": tf}
    inc_macro = copy.deepcopy(inc_pair)
    inc_macro["dna_features"] = {**(inc_macro.get("dna_features") or {}), "v9_macro_gate": True}

    def window(sigs: list[dict[str, Any]], a_ts: int, b_ts: int) -> list[dict[str, Any]]:
        return [s for s in sigs if a_ts <= int(s["bar_ts"]) < b_ts]

    fold_sigs: dict[str, list[dict[str, Any]]] = {}
    per_fold: dict[str, list[dict[str, Any]]] = {}
    infos: dict[str, Any] = {}
    # fixed (not refitted) recipes: one causal run over DEV, split into the 4 fold test blocks
    for name, slot in (("INCUMBENT", None), ("INCUMBENT_MACRO", inc_macro)):
        sigs = run_engine(slot, cut_ts)
        fold_sigs[name] = []
        per_fold[name] = []
        for k in range(1, N_BLOCKS):
            w = window(sigs, blk_ts[k], blk_ts[k + 1])
            fold_sigs[name] += w
            per_fold[name].append(summarize_nova_signals(w))
    for name in ("PAIR_V8", "HORIZON", "HORIZON_STD_EXIT"):
        fold_sigs[name] = []
        per_fold[name] = []
        infos[name] = []
        for k in range(1, N_BLOCKS):
            slot, info = build_slot(name, blk[k])
            infos[name].append(info)
            if slot is None:
                per_fold[name].append(summarize_nova_signals([]))
                continue
            w = window(run_engine(slot, blk_ts[k + 1]), blk_ts[k], blk_ts[k + 1])
            fold_sigs[name] += w
            per_fold[name].append(summarize_nova_signals(w))
    agg = {k: summarize_nova_signals(v) for k, v in fold_sigs.items()}
    obj = {k: objective(v, FOLD_MIN_N) for k, v in agg.items()}
    pair_pref = {"HORIZON": 3, "HORIZON_STD_EXIT": 2, "PAIR_V8": 1, "INCUMBENT_MACRO": 0, "INCUMBENT": -1}
    chosen = max(obj, key=lambda k: (round(obj[k], 3), pair_pref[k]))

    # ---- freeze at the 85 % cut, then read the untouched OOS 15 % once --------------------------------------------
    if chosen in ("PAIR_V8", "HORIZON", "HORIZON_STD_EXIT"):
        final_slot, final_info = build_slot(chosen, cut_idx)
        if final_slot is None:
            chosen, final_slot, final_info = "INCUMBENT_MACRO", inc_macro, {}
    elif chosen == "INCUMBENT_MACRO":
        final_slot, final_info = inc_macro, {}
    else:
        final_slot, final_info = inc_pair, {}
    inc_full = run_engine(None, last_ts + 1)
    ch_full = run_engine(final_slot, last_ts + 1)
    oos_inc = summarize_nova_signals(window(inc_full, cut_ts, last_ts + 1))
    oos_ch = summarize_nova_signals(window(ch_full, cut_ts, last_ts + 1))
    return {
        "key": f"{sym}|{tf}", "bars": len(raw), "horizon": hz, "cut_ts": cut_ts, "last_ts": last_ts, "block_ts": blk_ts,
        "first_ts": int(raw[0]["time"]), "incumbent_was_sector": inc_is_sector,
        "folds": {k: {"agg": agg[k], "obj": round(obj[k], 3), "per_fold": per_fold[k]} for k in agg},
        "chosen": chosen, "slot": final_slot, "final_info": final_info,
        "oos_incumbent": oos_inc, "oos_chosen": oos_ch,
        "dev_incumbent": summarize_nova_signals(window(inc_full, blk_ts[1], cut_ts)),
        "secs": round(time.time() - t0, 1),
    }


def council_title(sym: str, tf: str, r: dict[str, Any]) -> str:
    from app.nova.horizon_engines import HORIZON_TITLES_TR

    hz = r.get("horizon", "HZ2")
    ch = r["chosen"]
    if ch.startswith("HORIZON"):
        base = HORIZON_TITLES_TR.get(hz, "Ufuk Motoru")
    elif ch == "PAIR_V8":
        base = "Parite Yapısal Konseyi"
    elif r.get("incumbent_was_sector"):
        base = "Parite Konseyi (eski ortak kadrodan dondurulmuş parite kopyası)"
    else:
        base = "Parite Konseyi (V8 parite kadrosu)"
    return f"{sym} · {TF_TR.get(tf, tf)} {base} ({dna_mode_tr(r['slot'])})"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--symbols", nargs="*", default=list(SYMBOLS))
    ap.add_argument("--tfs", nargs="*", default=list(TFS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--from-result", default="")
    a = ap.parse_args()
    jobs = [(s, t, a.cache) for s in a.symbols for t in a.tfs]
    results: list[dict[str, Any]] = json.loads(Path(a.from_result).read_text()) if a.from_result else []
    with (_NoPool() if a.from_result else Pool(a.workers, maxtasksperchild=4)) as pool:
        for r in pool.imap_unordered(_cell, jobs):
            results.append(r)
            if r.get("status"):
                print(f"{r['key']:14} {r['status']}", flush=True)
                continue
            fo = " ".join(f"{k[:9]}={v['obj']:+.2f}/{v['agg']['count']}" for k, v in r["folds"].items())
            oi, oc = r["oos_incumbent"], r["oos_chosen"]
            print(
                f"{r['key']:14} {fo} -> {r['chosen']:16} | OOS inc n={oi['count']} WR={oi['win_rate_pct']} PF={oi['profit_factor']} "
                f"net={oi['net_r']:+.1f} | chosen n={oc['count']} WR={oc['win_rate_pct']} PF={oc['profit_factor']} net={oc['net_r']:+.1f} ({r['secs']}s)",
                flush=True,
            )
            Path(a.out).write_text(json.dumps(results, ensure_ascii=False, indent=1, default=str))
    if not a.from_result:
        Path(a.out).write_text(json.dumps(results, ensure_ascii=False, indent=1, default=str))

    if a.write:
        from app.nova.engine import REGISTRY_PATH

        reg = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        written, cuts = [], []
        for r in results:
            if r.get("status"):
                continue
            sym, tf = r["key"].split("|")
            slot = copy.deepcopy(r["slot"])
            slot["use_pair_override"] = True
            slot["council_title_tr"] = council_title(sym, tf, r)
            slot["calibration_cutoff_ts"] = int(r["cut_ts"])
            slot["evidence"] = {
                "source": PROTOCOL, "recipe": r["chosen"], "horizon": r.get("horizon"),
                "dev_folds": {k: {"obj": v["obj"], **{m: v["agg"][m] for m in ("count", "win_rate_pct", "profit_factor", "net_r")}}
                              for k, v in r["folds"].items()},
                "oos_15pct": r["oos_chosen"], "oos_15pct_incumbent": r["oos_incumbent"],
                "cut_ts": r["cut_ts"], "last_ts": r["last_ts"], "first_ts": r.get("first_ts"),
            }
            slot["specialists"] = (slot.get("long_book") or [])[:3] + (slot.get("short_book") or [])[:3]
            reg["pair_slots"][r["key"]] = slot
            written.append(r["key"])
            cuts.append(int(r["cut_ts"]))
        reg["engine_version"] = ENGINE_VERSION
        if cuts:
            reg["calibration_cutoff_ts"] = int(min(cuts))
        reg.setdefault("summary", {})["unified_horizon_v9"] = {
            "protocol": PROTOCOL, "cells": len(written), "pair_slots_written": sorted(written),
            "recipes": {r["key"]: r.get("chosen", r.get("status", "")) for r in results},
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        REGISTRY_PATH.write_text(json.dumps(reg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {len(written)} V9 pair slots -> {REGISTRY_PATH}")


if __name__ == "__main__":
    main()
