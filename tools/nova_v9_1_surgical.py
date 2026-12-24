#!/usr/bin/env python3
"""
NOVA_V9_1_SURGICAL_PATCH — honest per-cell optimization with a hard non-regression gate.

Same bars and the same split as the V9 walk-forward (tools/nova_v9_horizon_walkforward.py): DEV = first 85 % of the
usable bars, OOS = last 15 %. Lookahead = 0 (the engine is causal; fold fits only use trades that EXIT before the fold
boundary), real costs, i+1 open entry, stop-loss-first bars.

  --audit      every cell's CURRENT registry slot on the OOS window: n, WR, PF, net R, average win R, average loss R,
               payoff. Flags: NEEDS_OPTIMIZATION (WR < 70 % or PF < 1.30), EXPECTANCY_TRAP (WR >= 55 % with net R <= 0
               or PF < 1.0: small wins, full losses).
  --optimize   targeted cells only. Candidates (baseline flag variants, gold-native / trend-momentum / V8 councils,
               horizon engine councils) are compared on the 4 anchored purged DEV folds; ONE candidate per cell (the
               best DEV objective) is then evaluated once on OOS. Promotion only if, on OOS, it beats the baseline on
               net R AND profit factor, has PF >= 1.25, net R > 0 and keeps >= max(10, 60 % of the baseline's n)
               signals. Protected (winning) cells are never touched.
  --write      apply promotions + write the audit flags to registry summary `v9_1_surgical`.

The OOS window was already read once by V9 (for its own choices); here it is used only as a pass/fail gate for one
pre-selected candidate per cell, never to tune.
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

from recalibrate_rolling_walkforward import CRYPTO_LAGGY, GOLD_NOISY, SYMBOLS, TF_TR, TFS, _name_map, dna_mode_tr, objective, pool_for  # noqa: E402

PROTOCOL = "NOVA_V9_1_SURGICAL_DEV4FOLD_SELECT_OOS15_GATE"
DEV_FRAC = 0.85
N_BLOCKS = 5
WR_TARGET = 70.0
PF_TARGET = 1.30
PROMOTE_MIN_PF = 1.25
TARGETS = (
    "XAUUSD|5m", "XAUUSD|10m", "XAUUSD|15m", "XAUUSD|30m", "XAUUSD|4h",
    "BTC/USDT|5m", "BTC/USDT|4h", "ETH/USDT|1h", "SOL/USDT|15m",
)
PROTECTED = frozenset({
    "XAUUSD|1h", "XAUUSD|1m", "BTC/USDT|1m", "BTC/USDT|15m", "BTC/USDT|30m", "BTC/USDT|1h",
    "XRP/USDT|15m", "XRP/USDT|30m", "XRP/USDT|1h", "DOGE/USDT|15m", "DOGE/USDT|30m", "DOGE/USDT|4h", "SOL/USDT|1h",
})
GOLD_NATIVE = (
    "GOLD_STOP_HUNT_WICK", "SMC_LIQ_SWEEP", "SFP_LIQUIDITY_RAID", "SESSION_ORB_VWAP_IMPULSE", "SESSION_MACRO_BREAKOUT",
    "MICRO_VWAP_PULLBACK", "WAVE_PULLBACK", "MEGALODON", "ALPHATREND", "KELTNER", "DONCHIAN_N", "MACRO_RSI_PULLBACK",
    "COMPRESSION_RVOL_IMPULSE", "NADARAYA_ENV",
)
TREND_MOMENTUM = (
    "WAVE_PULLBACK", "MICRO_VWAP_PULLBACK", "COMPRESSION_RVOL_IMPULSE", "SQUEEZE", "CRYPTO_SQUEEZE_EXPANSION",
    "SMC_LIQ_SWEEP", "SFP_LIQUIDITY_RAID", "MACRO_RSI_PULLBACK", "ICHIMOKU", "MEGALODON", "ALPHATREND",
    "SESSION_MACRO_BREAKOUT", "DONCHIAN_N",
)


def rstats(sigs: list[dict[str, Any]]) -> dict[str, Any]:
    """Honest expectancy audit of resolved signals (net of costs)."""
    rs = [float(s.get("realized_r", s.get("net_r", 0.0)) or 0.0) for s in sigs if s.get("outcome") in ("TP_HIT", "SL_HIT")]
    n = len(rs)
    wins = [r for r in rs if r > 0]
    losses = [-r for r in rs if r <= 0]
    gw, gl = float(sum(wins)), float(sum(losses))
    a = np.asarray(rs) if rs else np.zeros(0)
    eq = np.cumsum(a) if n else np.zeros(1)
    dd = float(np.max(np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:] - eq)) if n else 0.0
    out = {
        "count": n,
        "win_rate_pct": round(100.0 * len(wins) / n, 1) if n else 0.0,
        "profit_factor": round(gw / gl, 2) if gl > 1e-9 else (99.0 if gw > 0 else 0.0),
        "net_r": round(float(sum(rs)), 2),
        "expectancy_r": round(float(sum(rs)) / n, 3) if n else 0.0,
        "avg_win_r": round(gw / len(wins), 3) if wins else 0.0,
        "avg_loss_r": round(gl / len(losses), 3) if losses else 0.0,
        "max_dd_r": round(dd, 2),
    }
    out["payoff"] = round(out["avg_win_r"] / out["avg_loss_r"], 2) if out["avg_loss_r"] > 0 else 0.0
    out["break_even_wr_pct"] = (
        round(100.0 * out["avg_loss_r"] / (out["avg_win_r"] + out["avg_loss_r"]), 1) if (out["avg_win_r"] + out["avg_loss_r"]) > 0 else 0.0
    )
    flags = []
    if n and (out["win_rate_pct"] < WR_TARGET or out["profit_factor"] < PF_TARGET):
        flags.append("NEEDS_OPTIMIZATION")
    if n and ((out["win_rate_pct"] >= 55.0 and out["net_r"] <= 0) or out["profit_factor"] < 1.0):
        flags.append("EXPECTANCY_TRAP" if out["win_rate_pct"] >= 55.0 else "NEGATIVE_EDGE")
    if n < 10:
        flags.append("LOW_SAMPLE")
    out["flags"] = flags
    return out


def passes_gate(cand: dict[str, Any], base: dict[str, Any]) -> tuple[bool, str]:
    if cand["count"] < max(10, int(0.6 * base["count"])):
        return False, f"sinyal sayısı yetersiz ({cand['count']} < {max(10, int(0.6 * base['count']))})"
    if cand["net_r"] <= 0 or cand["profit_factor"] < PROMOTE_MIN_PF:
        return False, f"mutlak kapı: PF {cand['profit_factor']} < {PROMOTE_MIN_PF} veya net R {cand['net_r']} <= 0"
    if not (cand["net_r"] > base["net_r"] and cand["profit_factor"] > base["profit_factor"]):
        return False, "temel slotu net R VE PF'de birlikte geçemedi"
    return True, "kapı geçildi"


class CellLab:
    def __init__(self, sym: str, tf: str, cache_dir: str) -> None:
        from app.market.instruments import get_instrument
        from app.nova import engine as EN
        from app.nova import router as R
        from nova_oos_baseline import fetch_bars

        self.EN, self.R, self.fetch = EN, R, fetch_bars
        self.sym, self.tf, self.cache = sym, tf, Path(cache_dir)
        self.spec = get_instrument(sym)
        self.is_crypto = self.spec.asset_class == "CRYPTO"
        self.base_reg = EN.load_nova_registry()
        self.names = _name_map(self.base_reg)
        self.now_ts = time.time()
        self.raw = EN.filter_strictly_closed_bars(fetch_bars(sym, tf, self.cache), tf, now_ts=self.now_ts)
        W = EN.NOVA_WARMUP_BARS
        self.W = W
        usable = len(self.raw) - W
        self.ok = usable >= 400
        if not self.ok:
            return
        self.cut_idx = W + int(DEV_FRAC * usable)
        self.blk = [W + int(DEV_FRAC * usable * b / N_BLOCKS) for b in range(N_BLOCKS + 1)]
        self.blk_ts = [int(self.raw[min(i, len(self.raw) - 1)]["time"]) for i in self.blk]
        self.cut_ts = int(self.raw[self.cut_idx]["time"])
        self.last_ts = int(self.raw[-1]["time"])
        self.group = EN.resolve_asset_group(self.spec.symbol, self.spec.asset_class)
        self.state: dict[str, Any] = {"max_ts": self.cut_ts, "reg": self.base_reg}
        st = self.state
        cache = self.cache

        async def _loader(symbol: str, nova_tf: str, now: float, **_kw: Any) -> list[dict[str, Any]]:
            bars = EN.filter_strictly_closed_bars(fetch_bars(symbol, nova_tf, cache), nova_tf, now_ts=now)
            sec = EN.TF_SEC_MAP.get(nova_tf, 900)
            return [b for b in bars if int(b["time"]) + sec <= st["max_ts"]]

        R.load_native_closed_bars_for_nova = _loader  # type: ignore[assignment]
        EN.load_nova_registry = lambda: st["reg"]  # type: ignore[assignment]

    def run(self, slot: dict[str, Any] | None, max_ts: int) -> list[dict[str, Any]]:
        EN, R, spec = self.EN, self.R, self.spec
        self.state["max_ts"] = max_ts
        reg = copy.deepcopy(self.base_reg)
        if slot is not None:
            reg["pair_slots"][f"{self.sym}|{self.tf}"] = slot
        self.state["reg"] = reg

        async def _ctx() -> tuple[Any, Any, Any, Any]:
            R._CRYPTO_SECTOR_CACHE.clear()
            R._BTC_LEADER_CACHE.clear()
            bars, htf = await R._load_bars_and_parent_htf(spec.symbol, self.tf, self.now_ts)
            sector = btc = None
            if self.is_crypto:
                sector = await R.get_live_crypto_sector_timeline_async(self.tf, self.now_ts)
                btc = await R.get_live_btc_leader_timeline_async(self.tf, self.now_ts)
            return bars, htf, sector, btc

        bars, htf, sector, btc = asyncio.run(_ctx())
        bars = [b for b in bars if int(b["time"]) < max_ts]
        res = EN.evaluate_nova_series_sync(
            bars, symbol=spec.symbol, asset_class=spec.asset_class, nova_tf=self.tf, decimals=spec.decimals,
            htf_closed_bars=htf, crypto_sector_timeline=sector, btc_leader_timeline=btc,
            adaptive_weights_pack=None, paper_outcomes=None, use_stored_derivatives=False, live_news_check=False,
            now_ts=self.now_ts,
        )
        return [s for s in res.get("signals") or [] if s.get("outcome") in ("TP_HIT", "SL_HIT")]

    def window(self, sigs: list[dict[str, Any]], a: int, b: int) -> list[dict[str, Any]]:
        return [s for s in sigs if a <= int(s["bar_ts"]) < b]

    def score_pool(self, end_idx: int, pool: tuple[str, ...]) -> list[tuple[Any, ...]]:
        from app.nova.crypto_microstructure import crypto_base_sl_scale
        from app.nova.simulator import MEAN_REV_FAMILIES, cost_rate_for_asset, select_nova_exit_plan, simulate_nova_candidate_at
        from app.quant import engine_lab as E

        EN, tf, W, spec = self.EN, self.tf, self.W, self.spec
        train = self.raw[:end_idx]
        end_ts = int(self.raw[end_idx]["time"])
        x = E.indicators(train)
        atr_s = np.maximum(np.nan_to_num(x["atr"], nan=1e-6), 1e-9)
        st_dir, e20 = EN.compute_timeframe_wave_state(x["h"], x["lo"], x["c"], atr_s, tf)
        ext50 = (x["c"] - x["ema50"]) / atr_s
        rsi_s = np.nan_to_num(x["rsi14"], nan=50.0)
        clv = (x["c"] - x["lo"]) / np.maximum(x["h"] - x["lo"], 1e-9)
        cost = cost_rate_for_asset(spec.symbol, spec.asset_class)
        prof = EN.resolve_microstructure_profile(spec.symbol, spec.asset_class)
        sl_mult = crypto_base_sl_scale(spec.symbol, tf) if self.is_crypto else (1.13 if tf in ("1m", "5m", "10m", "15m", "30m") else 1.04)
        gap = 10 if tf == "1m" else (3 if tf in ("5m", "10m") else 2)
        n_tr = len(train)
        out: list[tuple[Any, ...]] = []
        for fid in pool:
            is_mr = fid in MEAN_REV_FAMILIES
            from app.nova.smc_formations import SMC_FORMATIONS as _SMC

            modes = ("raw",) if fid.startswith("HZ") else (("raw", "st_wave") if (is_mr or fid in _SMC) else ("st_wave",))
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
                out.append((score, fid, self.names.get(fid, fid), {}, gmode, float(sl_raw), wr, pf, len(a)))
        return out

    def build(self, pool: tuple[str, ...], end_idx: int, feats: dict[str, bool], force_first: str = "") -> dict[str, Any] | None:
        from app.nova.premier_engines import PREMIER_PROJECTS
        from nova_research import _select_6_symmetric_books

        scored = self.score_pool(end_idx, pool)
        pos = [z for z in scored if z[0] > 0]
        rank = pos if len(pos) >= 3 else sorted(scored, key=lambda z: -z[0])[:6]
        if force_first:
            rank = [z for z in rank if z[1] != force_first]
        if len(rank) < (2 if force_first else 4):
            return None
        lb, sb = _select_6_symmetric_books(rank, [], starter_slots=3 if force_first else 4, max_specs=5 if force_first else 6)
        if force_first:
            row = next((z for z in scored if z[1] == force_first), None)
            wr, pf, n_d = (row[6], row[7], row[8]) if row else (0.0, 0.0, 0)
            sl = float(PREMIER_PROJECTS[force_first][3].get("sl", 1.5))
            for book, side in ((lb, 1), (sb, -1)):
                book.insert(0, {"family": force_first, "name_tr": PREMIER_PROJECTS[force_first][0], "params": {}, "gate": "raw",
                                "sl_atr": sl, "role": "starter", "wr": wr, "pf": pf, "disc": {"n": n_d, "wr": wr, "pf": pf}, "side": side})
        return {"symbol": self.spec.symbol, "asset_group": self.group, "timeframe": self.tf, "use_pair_override": True,
                "long_book": lb, "short_book": sb, "specialists": lb[:3] + sb[:3], "dna_features": feats}


def _baseline_slot(lab: CellLab) -> dict[str, Any]:
    EN = lab.EN
    s = copy.deepcopy(EN.get_slot_config(lab.spec.symbol, lab.group, lab.tf))
    return {**s, "use_pair_override": True, "symbol": lab.spec.symbol, "timeframe": lab.tf}


def _audit(job: tuple[str, str, str]) -> dict[str, Any]:
    sym, tf, cache = job
    lab = CellLab(sym, tf, cache)
    if not lab.ok:
        return {"key": f"{sym}|{tf}", "status": "SKIPPED_TOO_FEW_BARS"}
    sigs = lab.run(None, lab.last_ts + 1)
    return {"key": f"{sym}|{tf}", "cut_ts": lab.cut_ts, "last_ts": lab.last_ts,
            "oos": rstats(lab.window(sigs, lab.cut_ts, lab.last_ts + 1)),
            "dev": rstats(lab.window(sigs, lab.blk_ts[1], lab.cut_ts))}


def _optimize(job: tuple[str, str, str]) -> dict[str, Any]:  # noqa: C901
    sym, tf, cache = job
    t0 = time.time()
    from app.nova.horizon_engines import HORIZON_FAMILIES, HORIZON_OF_TF

    key = f"{sym}|{tf}"
    lab = CellLab(sym, tf, cache)
    if not lab.ok or key in PROTECTED:
        return {"key": key, "status": "SKIPPED"}
    is_gold = not lab.is_crypto
    base = _baseline_slot(lab)
    bf = dict(base.get("dna_features") or {})
    hz_family = HORIZON_FAMILIES[HORIZON_OF_TF.get(tf, "HZ2")]

    def clean(pool: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(
            f for f in pool
            if not (lab.is_crypto and tf != "4h" and f in CRYPTO_LAGGY)
            and not (is_gold and tf in ("1m", "10m", "15m") and f in GOLD_NOISY)
            and not (lab.is_crypto and f == "GOLD_STOP_HUNT_WICK")
        )

    fixed: dict[str, dict[str, Any]] = {"BASELINE": base}
    for flag, val in (("dna_early_be", not bf.get("dna_early_be")), ("v9_macro_gate", False), ("v9_wide_runner", True),
                      ("v8_regime_priority", not bf.get("v8_regime_priority"))):
        if bool(bf.get(flag, False)) == val:
            continue
        v = copy.deepcopy(base)
        v["dna_features"] = {**bf, flag: val}
        fixed[f"BASELINE[{flag}={int(val)}]"] = v
    built: dict[str, tuple[tuple[str, ...], dict[str, bool], str]] = {}
    if is_gold:
        built["GOLD_NATIVE"] = (clean(GOLD_NATIVE), {}, "")
        built["GOLD_NATIVE_EARLY_BE"] = (clean(GOLD_NATIVE), {"dna_early_be": True}, "")
    else:
        built["TREND_MOMENTUM"] = (clean(TREND_MOMENTUM), {"v8_regime_priority": True}, "")
        built["TREND_MOMENTUM_RAW"] = (clean(TREND_MOMENTUM), {}, "")
        built["PAIR_V8"] = (pool_for(True, tf), {"v8_regime_priority": True}, "")
        built["HORIZON_PLAIN"] = (clean(TREND_MOMENTUM), {}, hz_family)

    folds: dict[str, list[dict[str, Any]]] = {}
    for name, slot in fixed.items():
        sigs = lab.run(slot, lab.cut_ts)
        folds[name] = [s for k in range(1, N_BLOCKS) for s in lab.window(sigs, lab.blk_ts[k], lab.blk_ts[k + 1])]
    for name, (pool, feats, force) in built.items():
        acc: list[dict[str, Any]] = []
        for k in range(1, N_BLOCKS):
            slot = lab.build(pool, lab.blk[k], feats, force)
            if slot is None:
                continue
            acc += lab.window(lab.run(slot, lab.blk_ts[k + 1]), lab.blk_ts[k], lab.blk_ts[k + 1])
        folds[name] = acc
    dev = {k: rstats(v) for k, v in folds.items()}
    obj = {k: objective({"count": v["count"], "net_r": v["net_r"], "max_dd_r": v["max_dd_r"]}, 10) for k, v in dev.items()}
    # DEV choice among challengers; a challenger must itself be positive on DEV (no promotion of a known loser)
    challengers = [
        k for k in obj
        if k != "BASELINE" and dev[k]["net_r"] > 0 and dev[k]["profit_factor"] >= 1.05 and obj[k] > obj["BASELINE"]
    ]
    chosen = max(challengers, key=lambda k: obj[k]) if challengers else ""
    out: dict[str, Any] = {"key": key, "cut_ts": lab.cut_ts, "last_ts": lab.last_ts, "first_ts": int(lab.raw[0]["time"]),
                           "dev": dev, "dev_obj": {k: round(v, 3) for k, v in obj.items()}, "chosen": chosen}
    base_sigs = lab.run(base, lab.last_ts + 1)
    out["oos_baseline"] = rstats(lab.window(base_sigs, lab.cut_ts, lab.last_ts + 1))
    if chosen:
        if chosen in fixed:
            final_slot = fixed[chosen]
        else:
            pool, feats, force = built[chosen]
            final_slot = lab.build(pool, lab.cut_idx, feats, force)
        if final_slot is not None:
            ch_sigs = lab.run(final_slot, lab.last_ts + 1)
            out["oos_candidate"] = rstats(lab.window(ch_sigs, lab.cut_ts, lab.last_ts + 1))
            ok, why = passes_gate(out["oos_candidate"], out["oos_baseline"])
            out.update({"promote": ok, "gate_reason_tr": why, "slot": final_slot})
        else:
            out.update({"promote": False, "gate_reason_tr": "aday kurulamadı"})
    else:
        out.update({"promote": False, "gate_reason_tr": "DEV katlarında pozitif aday yok"})
    out["secs"] = round(time.time() - t0, 1)
    return out


def _title(key: str, recipe: str, slot: dict[str, Any]) -> str:
    sym, tf = key.split("|")
    base = {
        "GOLD_NATIVE": "Altın Yerel Likidite & Seans Konseyi",
        "GOLD_NATIVE_EARLY_BE": "Altın Yerel Likidite & Seans Konseyi",
        "TREND_MOMENTUM": "Trend & Momentum Geri Çekilme/Kırılım Konseyi",
        "TREND_MOMENTUM_RAW": "Trend & Momentum Geri Çekilme/Kırılım Konseyi",
        "PAIR_V8": "Parite Yapısal Konseyi",
        "HORIZON_PLAIN": "Ufuk Motoru Konseyi",
    }.get(recipe, "Parite Konseyi (bayrak ayarı)")
    return f"{sym} · {TF_TR.get(tf, tf)} {base} ({dna_mode_tr(slot)})"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=("audit", "optimize"), required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--cells", nargs="*", default=[])
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--from-result", default="", help="write from an earlier --out file (no re-run)")
    ap.add_argument("--audit-file", default="", help="audit result to store as NEEDS_OPTIMIZATION flags")
    a = ap.parse_args()
    if a.mode == "audit":
        cells = a.cells or [f"{s}|{t}" for s in SYMBOLS for t in TFS]
        fn = _audit
    else:
        cells = a.cells or list(TARGETS)
        fn = _optimize
    jobs = [(*c.split("|"), a.cache) for c in cells]
    results = json.loads(Path(a.from_result).read_text()) if a.from_result else []
    with Pool(a.workers, maxtasksperchild=2) as pool:
        for r in ([] if a.from_result else pool.imap_unordered(fn, jobs)):
            results.append(r)
            if a.mode == "audit":
                o = r.get("oos") or {}
                print(f"{r['key']:14} n={o.get('count')} WR={o.get('win_rate_pct')} PF={o.get('profit_factor')} net={o.get('net_r')} "
                      f"avgW={o.get('avg_win_r')} avgL={o.get('avg_loss_r')} {o.get('flags')}", flush=True)
            else:
                b, c = r.get("oos_baseline") or {}, r.get("oos_candidate") or {}
                print(f"{r['key']:14} chosen={r.get('chosen')!s:32} base n={b.get('count')} WR={b.get('win_rate_pct')} PF={b.get('profit_factor')} "
                      f"net={b.get('net_r')} | cand n={c.get('count')} WR={c.get('win_rate_pct')} PF={c.get('profit_factor')} net={c.get('net_r')} "
                      f"-> {r.get('promote')} ({r.get('gate_reason_tr')}) {r.get('secs')}s", flush=True)
            Path(a.out).write_text(json.dumps(results, ensure_ascii=False, indent=1, default=str))

    if a.write and a.mode == "optimize":
        from app.nova.engine import REGISTRY_PATH

        reg = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        promoted = []
        for r in results:
            if not r.get("promote") or r["key"] in PROTECTED:
                continue
            slot = copy.deepcopy(r["slot"])
            slot["use_pair_override"] = True
            slot["council_title_tr"] = _title(r["key"], r["chosen"], slot)
            slot["calibration_cutoff_ts"] = int(r["cut_ts"])
            slot["evidence"] = {"source": PROTOCOL, "recipe": r["chosen"], "oos_15pct": r["oos_candidate"],
                                "oos_15pct_baseline": r["oos_baseline"], "dev": r["dev"].get(r["chosen"]),
                                "cut_ts": r["cut_ts"], "last_ts": r["last_ts"], "first_ts": r["first_ts"]}
            slot["specialists"] = (slot.get("long_book") or [])[:3] + (slot.get("short_book") or [])[:3]
            reg["pair_slots"][r["key"]] = slot
            promoted.append(r["key"])
        summ = reg.setdefault("summary", {}).setdefault("v9_1_surgical", {})
        summ.update({"protocol": PROTOCOL, "promoted": sorted(promoted),
                     "gate": {r["key"]: {"chosen": r.get("chosen"), "promote": bool(r.get("promote")),
                                         "reason_tr": r.get("gate_reason_tr"), "oos_baseline": r.get("oos_baseline"),
                                         "oos_candidate": r.get("oos_candidate")} for r in results if not r.get("status")},
                     "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        if a.audit_file:
            aud = json.loads(Path(a.audit_file).read_text())
            summ["oos_audit"] = {r["key"]: r["oos"] for r in aud if r.get("oos")}
            summ["needs_optimization"] = sorted(r["key"] for r in aud if "NEEDS_OPTIMIZATION" in (r.get("oos") or {}).get("flags", []))
            summ["expectancy_traps"] = sorted(r["key"] for r in aud if "EXPECTANCY_TRAP" in (r.get("oos") or {}).get("flags", []))
            summ["targets"] = {"win_rate_pct": WR_TARGET, "profit_factor": PF_TARGET, "promote_min_pf": PROMOTE_MIN_PF}
        REGISTRY_PATH.write_text(json.dumps(reg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"promoted {len(promoted)} cells: {sorted(promoted)}")


if __name__ == "__main__":
    main()
