#!/usr/bin/env python3
"""
NOVA_STRUCTURAL_ALPHA_V8 rolling walk-forward recalibration (`tools/recalibrate_rolling_walkforward.py`).

Repeatable maintenance CLI: re-run it on fresh bars to refresh the registry councils as regimes change. Same strict
protocol as the V7 tournament (Train 45 % -> Validation 25 % -> untouched Holdout 30 %, holdout read once), with the
V8 pools and switches:
  * crypto 1m..1h: lagging continuous oscillators (TSMOM, QQE, DONCHIAN_N, SESSION_MACRO_BREAKOUT, VORTEX, HULL,
    ROUTER) are not offered as council members; structural V8 specialists are (SFP_LIQUIDITY_RAID,
    COMPRESSION_RVOL_IMPULSE, sweeps, exhaustion inflections, BTC-relative strength);
  * gold 1m/10m/15m: VORTEX, HULL, PSAR not offered; gold 1m/10m also try `pullback_reset: False`;
  * switches tried greedily on Train+Validation: v8_regime_priority, dna_early_be, dna_stale_derisk;
  * XAUUSD 1h is kept as is.
Deploy tiers (holdout, once):
  VALIDATED - beat the incumbent on Validation, holdout expectancy > 0, PF >= 1.05, holdout net R >= incumbent;
  COVERAGE  - crypto cells still on the shared sector book: a pair council is installed only if its holdout net R is
              >= the incumbent's and it keeps >= 60 % of the incumbent's holdout signal count (no degradation, no
              starvation). Cells failing both keep the incumbent; the report lists them.

Original V7 notes:

Per (symbol, timeframe) on the native series the live engine evaluates (bars cached from the production
read-only history endpoint by `tools/nova_oos_baseline.py`):

  usable = bars after the warmup;  Train = first 45 %,  Validation = next 25 %,  Holdout = last 30 %.

  1. Specialists are scored on Train only (stand-alone simulation, real costs, i+1 open entry, stop-loss first),
     ranked by a Pareto objective  Expectancy_R * sqrt(N)  with a density floor and a drawdown penalty.
  2. A symmetric pair council is built from the Train ranking (`_select_6_symmetric_books`).
  3. Variants are compared on Train + Validation only (series truncated at the holdout start, so no holdout bar
     can be read): the incumbent council, the pair council, and greedy additions of the V7 switches
     (`dna_regime_router`; crypto only: `dna_early_be`, `dna_stale_derisk`; pair council: book clean-up off).
     A variant must keep a positive Train expectancy and beat the incumbent's Validation objective.
  4. The holdout is evaluated once, for the chosen variant and the incumbent. The variant is deployed
     (`use_pair_override: true`) only if its holdout expectancy is > 0, its PF >= 1.05 and its holdout net R is at
     least the incumbent's. The incumbent's holdout overlaps its own calibration window, so this comparison is
     biased in the incumbent's favour (conservative for the challenger).

Usage: python tools/nova_dna_v7_tournament.py --cache DIR --out result.json [--write]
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

PROTOCOL = "NOVA_STRUCTURAL_ALPHA_V8_WF_45_25_30_TRAIN_VAL_SELECT_HOLDOUT_ONCE"
SYMBOLS = ("BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT", "DOGE/USDT", "XAUUSD")
TFS = ("1m", "5m", "10m", "15m", "30m", "1h", "4h")
# Crypto specialists that lost on BOTH the calibration-era replay and post-cutoff bars of the Phase 2A audit are
# not offered to crypto councils: ST_WAVE_FLIP, HEIKIN, CHANDELIER, GOLD_STOP_HUNT_WICK.
CRYPTO_POOL = (
    "WAVE_PULLBACK", "MICRO_VWAP_PULLBACK", "CCI", "RANGEF", "ROUTER", "PSAR", "ICHIMOKU", "SMC_LIQ_SWEEP",
    "SESSION_MACRO_BREAKOUT", "NADARAYA_ENV", "TSMOM", "MFI_PIVOT_REV", "QQE", "SQUEEZE", "HULL",
    "CRYPTO_SQUEEZE_EXPANSION", "DONCHIAN_N", "RSI2_PB", "VUMANCHU_CIPHER", "MACRO_RSI_PULLBACK", "MEGALODON",
    "STOCHRSI", "CONNORS", "ZSCORE", "NFI_DIP_ABSORPTION", "MACD_BB_INFLECTION", "SMT_RS_MOMENTUM",
)
GOLD_POOL = (
    "WAVE_PULLBACK", "MICRO_VWAP_PULLBACK", "SMC_LIQ_SWEEP", "GOLD_STOP_HUNT_WICK", "MEGALODON", "ALPHATREND",
    "ST_WAVE_FLIP", "SESSION_MACRO_BREAKOUT", "SESSION_ORB_VWAP_IMPULSE", "MACRO_RSI_PULLBACK",
    "ORDERFLOW_DIVERGENCE_REV", "ZSCORE", "SQUEEZE", "KELTNER", "HULL", "NADARAYA_ENV", "DONCHIAN_N", "CCI",
    "ICHIMOKU", "NFI_DIP_ABSORPTION", "MACD_BB_INFLECTION", "SMT_RS_MOMENTUM",
)
V8_STRUCTURAL = ("SFP_LIQUIDITY_RAID", "COMPRESSION_RVOL_IMPULSE")
CRYPTO_LAGGY = frozenset({"TSMOM", "QQE", "DONCHIAN_N", "SESSION_MACRO_BREAKOUT", "VORTEX", "HULL", "ROUTER"})
GOLD_NOISY = frozenset({"VORTEX", "HULL", "PSAR"})
KEEP_AS_IS = frozenset({"XAUUSD|1h"})


def pool_for(is_crypto: bool, tf: str) -> tuple[str, ...]:
    if is_crypto:
        base = CRYPTO_POOL + V8_STRUCTURAL
        return tuple(f for f in base if not (tf != "4h" and f in CRYPTO_LAGGY))
    base = GOLD_POOL + V8_STRUCTURAL
    return tuple(f for f in base if not (tf in ("1m", "10m", "15m") and f in GOLD_NOISY))


TF_TR = {"1m": "1dk", "5m": "5dk", "10m": "10dk", "15m": "15dk", "30m": "30dk", "1h": "1sa", "4h": "4sa"}
VAL_MIN_N = 10
DD_CAP_R = 12.0


def objective(st: dict[str, Any], min_n: int = VAL_MIN_N) -> float:
    """Pareto objective: Expectancy_R * sqrt(N), with a density floor and a drawdown cap."""
    n = int(st.get("count") or 0)
    if n < min_n:
        return -1e6 + n
    exp = float(st["net_r"]) / n
    pen = max(0.0, float(st.get("max_dd_r") or 0.0) - DD_CAP_R) * 0.25
    return exp * np.sqrt(n) - pen


def _name_map(reg: dict[str, Any]) -> dict[str, str]:
    from app.nova.premier_engines import PREMIER_PROJECTS

    out = {k: v[0] for k, v in PREMIER_PROJECTS.items()}
    for sec in ("slots", "pair_slots"):
        for sl in reg.get(sec, {}).values():
            for b in (sl.get("long_book") or []) + (sl.get("short_book") or []) + (sl.get("specialists") or []):
                if b.get("family") and b.get("name_tr"):
                    out.setdefault(b["family"], b["name_tr"])
    return out


def _cell(job: tuple[str, str, str]) -> dict[str, Any]:  # noqa: C901 - one linear protocol
    sym, tf, cache_dir = job
    t0 = time.time()
    from app.market.instruments import get_instrument
    from app.nova import engine as EN
    from app.nova import router as R
    from app.nova.ai_postmortem import family_archetype
    from app.nova.crypto_microstructure import crypto_base_sl_scale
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
    if usable < 300:
        return {"key": f"{sym}|{tf}", "status": "SKIPPED_TOO_FEW_BARS", "bars": len(raw)}
    val_idx = W + int(0.45 * usable)
    hold_idx = W + int(0.70 * usable)
    val_ts, hold_ts = int(raw[val_idx]["time"]), int(raw[hold_idx]["time"])
    last_ts = int(raw[-1]["time"])

    state: dict[str, Any] = {"max_ts": hold_ts, "reg": base_reg}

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
        bars = [b for b in bars if int(b["time"]) < max_ts] if max_ts < last_ts + 1 else bars
        res = EN.evaluate_nova_series_sync(
            bars, symbol=spec.symbol, asset_class=spec.asset_class, nova_tf=tf, decimals=spec.decimals,
            htf_closed_bars=htf, crypto_sector_timeline=sector, btc_leader_timeline=btc,
            adaptive_weights_pack=None, paper_outcomes=None, use_stored_derivatives=False, live_news_check=False,
            now_ts=now_ts,
        )
        return [s for s in res.get("signals") or [] if s.get("outcome") in ("TP_HIT", "SL_HIT")]

    def split(sigs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        tr = [s for s in sigs if int(s["bar_ts"]) < val_ts]
        va = [s for s in sigs if val_ts <= int(s["bar_ts"]) < hold_ts]
        ho = [s for s in sigs if int(s["bar_ts"]) >= hold_ts]
        return {"train": summarize_nova_signals(tr), "val": summarize_nova_signals(va), "hold": summarize_nova_signals(ho)}

    # ---- 1. Train-only specialist scoring -------------------------------------------------------------------
    train = raw[:val_idx]
    x = E.indicators(train)
    atr_s = np.maximum(np.nan_to_num(x["atr"], nan=1e-6), 1e-9)
    st_dir, e20 = EN.compute_timeframe_wave_state(x["h"], x["lo"], x["c"], atr_s, tf)
    ext50 = (x["c"] - x["ema50"]) / atr_s
    rsi_s = np.nan_to_num(x["rsi14"], nan=50.0)
    clv = (x["c"] - x["lo"]) / np.maximum(x["h"] - x["lo"], 1e-9)
    cost = cost_rate_for_asset(spec.symbol, spec.asset_class)
    prof = EN.resolve_microstructure_profile(spec.symbol, spec.asset_class)
    sl_mult = crypto_base_sl_scale(spec.symbol, tf) if is_crypto else (1.13 if tf in ("1m", "5m", "10m", "15m", "30m") else 1.04)
    gap = 10 if tf == "1m" else (3 if tf in ("5m", "10m") else 2)
    n_tr = len(train)
    scored: list[tuple[Any, ...]] = []
    for fid in pool_for(is_crypto, tf):
        is_mr = fid in MEAN_REV_FAMILIES
        for gmode in (("raw", "st_wave") if is_mr else ("st_wave",)):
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
                if sim is None or not sim["resolved"] or int(sim["exit_ts"] or val_ts) >= val_ts:
                    continue
                last_j = j
                rs.append(float(sim["net_r"]))
            if len(rs) < 8:
                continue
            a = np.asarray(rs)
            eq = np.cumsum(a)
            dd = float(np.max(np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:] - eq))
            exp_shrunk = float(a.sum()) / (len(a) + 8.0)
            score = exp_shrunk * np.sqrt(len(a)) - 0.02 * dd
            gw, gl = float(a[a > 0].sum()), float(-a[a < 0].sum())
            pf = round(gw / gl, 2) if gl > 1e-9 else 6.0
            wr = round(100.0 * float((a > 0).mean()), 1)
            scored.append((score, fid, names.get(fid, fid), {}, gmode, float(sl_raw), wr, pf, len(a)))
    scored_pos = [z for z in scored if z[0] > 0]

    # ---- 2./3. Train + Validation comparison (holdout bars are cut off) -------------------------------------
    inc_slot = copy.deepcopy(EN.get_slot_config(spec.symbol, EN.resolve_asset_group(spec.symbol, spec.asset_class), tf))
    variants: dict[str, dict[str, Any]] = {}

    def tv_eval(name: str, slot: dict[str, Any] | None) -> dict[str, Any]:
        st = split(run_engine(slot, hold_ts))
        variants[name] = {"train": st["train"], "val": st["val"], "slot": slot}
        return variants[name]

    tv_eval("INCUMBENT", None)
    bases = ["INCUMBENT"]
    pool_rank = scored_pos if len(scored_pos) >= 4 else sorted(scored, key=lambda z: -z[0])[:6]
    if len(pool_rank) >= 4:
        lb, sb = _select_6_symmetric_books(pool_rank, [], starter_slots=4, max_specs=6)
        pair = {
            "symbol": spec.symbol, "asset_group": EN.resolve_asset_group(spec.symbol, spec.asset_class), "timeframe": tf,
            "use_pair_override": True, "long_book": lb, "short_book": sb, "specialists": lb[:3] + sb[:3],
        }
        tv_eval("PAIR", {**pair, "dna_features": {}})
        bases.append("PAIR")
        if is_crypto:
            tv_eval("PAIR_NOCLEAN", {**pair, "dna_features": {"crypto_book_cleanup": False}})
            bases.append("PAIR_NOCLEAN")

    def ok_train(v: dict[str, Any]) -> bool:
        return v["train"]["count"] >= 8 and v["train"]["net_r"] > 0

    best = max(bases, key=lambda b: (objective(variants[b]["val"]) if (b == "INCUMBENT" or ok_train(variants[b])) else -1e9))
    feats_try: list[tuple[str, bool]] = [("v8_regime_priority", True), ("dna_early_be", True)]
    if is_crypto:
        feats_try.append(("dna_stale_derisk", True))
    elif tf in ("1m", "10m"):
        feats_try.append(("pullback_reset", False))
    cur_name = best
    cur_slot = variants[best]["slot"]
    improved = True
    while improved and feats_try:
        improved = False
        base_slot = copy.deepcopy(cur_slot if cur_slot is not None else {**inc_slot, "use_pair_override": True})
        trials = []
        for f, val in feats_try:
            sl = copy.deepcopy(base_slot)
            sl["dna_features"] = {**(sl.get("dna_features") or {}), f: val}
            nm = f"{cur_name}+{f}={int(val)}"
            trials.append(((f, val), nm, tv_eval(nm, sl)))
        cur_obj = objective(variants[cur_name]["val"])
        good = [(objective(v["val"]), fv, nm) for fv, nm, v in trials if ok_train(v) and objective(v["val"]) > cur_obj + 0.05]
        if good:
            _, fv, nm = max(good)
            cur_name, cur_slot = nm, variants[nm]["slot"]
            feats_try.remove(fv)
            improved = True

    inc_val = objective(variants["INCUMBENT"]["val"])
    chosen_val = objective(variants[cur_name]["val"])
    challenger = cur_name != "INCUMBENT" and ok_train(variants[cur_name]) and chosen_val > inc_val + 0.25

    # ---- 4. Holdout, once ----------------------------------------------------------------------------------
    inc_full = split(run_engine(None, last_ts + 1))
    out: dict[str, Any] = {
        "key": f"{sym}|{tf}", "bars": len(raw), "val_ts": val_ts, "hold_ts": hold_ts, "last_ts": last_ts,
        "scored": [(round(z[0], 3), z[1], z[4], z[8], z[7]) for z in sorted(scored, key=lambda z: -z[0])[:10]],
        "variants": {k: {"train": v["train"], "val": v["val"], "obj_val": round(objective(v["val"]), 3)} for k, v in variants.items()},
        "incumbent": inc_full, "chosen": cur_name, "challenger_on_val": challenger, "deploy": False,
    }
    # best non-incumbent council (for the coverage tier when Validation did not pick a challenger)
    non_inc = [k for k in variants if k != "INCUMBENT" and ok_train(variants[k])]
    cand_name = cur_name if challenger else (max(non_inc, key=lambda k: objective(variants[k]["val"])) if non_inc else "")
    on_sector_book = bool(is_crypto and not inc_slot.get("use_pair_override"))
    if f"{sym}|{tf}" in KEEP_AS_IS:
        cand_name = ""
    if cand_name and (challenger or on_sector_book):
        cand_slot = variants[cand_name]["slot"]
        ch_full = split(run_engine(cand_slot, last_ts + 1))
        h, hi = ch_full["hold"], inc_full["hold"]
        exp_h = h["net_r"] / h["count"] if h["count"] else 0.0
        validated = bool(challenger and h["count"] >= 8 and exp_h > 0 and h["profit_factor"] >= 1.05 and h["net_r"] >= hi["net_r"])
        coverage = bool(
            not validated and on_sector_book and h["count"] >= max(5, int(0.6 * hi["count"])) and h["net_r"] >= hi["net_r"]
        )
        out.update({"challenger": ch_full, "chosen": cand_name, "deploy": validated or coverage,
                    "tier": "VALIDATED" if validated else ("COVERAGE" if coverage else "KEPT_INCUMBENT"), "slot": cand_slot})
    else:
        out["tier"] = "KEPT_INCUMBENT"
    out["secs"] = round(time.time() - t0, 1)
    return out


class _NoPool:
    def __enter__(self) -> "_NoPool":
        return self

    def __exit__(self, *_a: Any) -> None:
        return None

    def imap_unordered(self, _fn: Any, _jobs: Any) -> list[Any]:
        return []


def dna_mode_tr(slot: dict[str, Any]) -> str:
    from app.nova.ai_postmortem import family_archetype

    arch = {family_archetype(b["family"]) for b in (slot.get("long_book") or []) + (slot.get("short_book") or [])}
    base = "Çift Rejim" if ("MEAN_REV_SWEEP" in arch and len(arch) > 1) else ("Ortalamaya Dönüş" if arch == {"MEAN_REV_SWEEP"} else "Trend Dalga")
    f = slot.get("dna_features") or {}
    tags = [t for k, t in (("v8_regime_priority", "Rejim Öncelik Yönlendirici"), ("dna_regime_router", "Rejim Yönlendirici"),
                           ("dna_early_be", "Erken Başabaş"), ("dna_stale_derisk", "Bayat İşlem Çıkışı"),
                           ("v9_macro_gate", "Makro İtki Kapısı"), ("v9_magnet_exit", "Yapısal Mıknatıs Çıkışı")) if f.get(k)]
    if f.get("pullback_reset") is False:
        tags.append("Yapısal Yeniden Giriş")
    return " + ".join([base] + tags)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--symbols", nargs="*", default=list(SYMBOLS))
    ap.add_argument("--tfs", nargs="*", default=list(TFS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--write", action="store_true", help="write deployed DNA cells into nova_registry.json")
    ap.add_argument("--from-result", default="", help="write the registry from an earlier --out file (no re-run)")
    a = ap.parse_args()
    jobs = [(s, t, a.cache) for s in a.symbols for t in a.tfs]
    results: list[dict[str, Any]] = json.loads(Path(a.from_result).read_text()) if a.from_result else []
    with (_NoPool() if a.from_result else Pool(a.workers)) as pool:
        for r in pool.imap_unordered(_cell, jobs):
            results.append(r)
            if r.get("status"):
                print(f"{r['key']:14} {r['status']}", flush=True)
                continue
            ih = r["incumbent"]["hold"]
            msg = f"{r['key']:14} chosen={r['chosen']:40} val-challenger={r['challenger_on_val']!s:5}"
            msg += f" | incumbent hold n={ih['count']:3} PF={ih['profit_factor']:5} net={ih['net_r']:+7.2f}"
            if "challenger" in r:
                ch = r["challenger"]["hold"]
                msg += f" | challenger hold n={ch['count']:3} PF={ch['profit_factor']:5} net={ch['net_r']:+7.2f} tier={r.get('tier')}"
            print(msg + f" ({r['secs']}s)", flush=True)
    if not a.from_result:
        Path(a.out).write_text(json.dumps(results, ensure_ascii=False, indent=1, default=str))

    if a.write:
        from app.nova.engine import REGISTRY_PATH

        reg = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        deployed = []
        for r in results:
            if not r.get("deploy"):
                continue
            sym, tf = r["key"].split("|")
            slot = copy.deepcopy(r["slot"])
            slot["use_pair_override"] = True
            slot["council_title_tr"] = f"{sym} · {TF_TR.get(tf, tf)} V8 Yapısal Konsey ({dna_mode_tr(slot)})"
            slot["calibration_cutoff_ts"] = int(r["last_ts"])  # the holdout gated the deploy: no bar up to here is OOS
            slot["evidence"] = {
                "source": PROTOCOL, "variant": r["chosen"], "tier": r.get("tier"),
                "train": r["challenger"]["train"], "val": r["challenger"]["val"], "holdout": r["challenger"]["hold"],
                "incumbent_holdout": r["incumbent"]["hold"], "val_ts": r["val_ts"], "hold_ts": r["hold_ts"],
            }
            slot.pop("specialists", None)
            slot["specialists"] = (slot.get("long_book") or [])[:3] + (slot.get("short_book") or [])[:3]
            reg["pair_slots"][r["key"]] = slot
            deployed.append(r["key"])
        reg["engine_version"] = "NOVA_STRUCTURAL_ALPHA_V8"
        reg.setdefault("summary", {})["structural_v8"] = {
            "protocol": PROTOCOL, "cells_evaluated": len(results), "deployed": sorted(deployed),
            "tiers": {r["key"]: r.get("tier", r.get("status", "")) for r in results},
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        REGISTRY_PATH.write_text(json.dumps(reg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"deployed {len(deployed)} V8 cells -> {REGISTRY_PATH}: {sorted(deployed)}")


if __name__ == "__main__":
    main()
