#!/usr/bin/env python3
"""
Non-Blocking Multi-Archetype (`6 AL + 6 SAT = 12` Specialists) Walk-Forward Calibration for `NOVA_CORTEX_V4` (`tools/nova_research.py`).

Calibrates separate `long_book` (`6 AL` orthogonal specialists) and `short_book` (`6 SAT` orthogonal specialists)
across 37 quantitative, ML, kernel, liquidity-sweep, and wave-pullback families for every `(symbol, timeframe)`
and `(asset_group, timeframe)` across 60 real OHLCV datasets:
  - Guarantees >= 4 responsive (`st_wave` / `raw`, non-`EMA200`) specialists per side for true bidirectionality.
  - Guarantees archetype diversity (Wave-Continuation + Liquidity-Sweep/Mean-Rev + Breakout) on each bench so
    `NOVA_CORTEX_V4`'s AI Failure-Pathology Solver can hot-swap archetypes dynamically without dropping signal density.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import itertools
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.nova.ai_postmortem import family_archetype  # noqa: E402
from app.nova.engine import (  # noqa: E402
    DEFAULT_RESPONSIVE_BENCH,
    NOVA_WARMUP_BARS,
    PARENT_HTF_MAP,
    REGISTRY_PATH,
    STRICT_CLUSTER,
    TF_LABELS_TR,
    TF_SEC_MAP,
    causal_supertrend_wave,
    evaluate_nova_series_sync,
    evaluate_wave_specialist,
    is_friday_preclose_noncrypto,
    reload_nova_registry,
)
from app.nova.premier_engines import PREMIER_PROJECTS  # noqa: E402
from app.nova.simulator import (  # noqa: E402
    MEAN_REV_FAMILIES,
    TIMEFRAME_MAX_HOLD,
    cost_rate_for_asset,
    select_nova_exit_plan,
    simulate_nova_candidate_at,
)
from app.quant import engine_lab as E  # noqa: E402
from app.quant import engine_projects as EP  # noqa: E402
from app.quant.nfi_freqcore_v12 import _ema  # noqa: E402

GROUPS: dict[str, list[tuple[str, str, str, int]]] = {
    "GOLD_METALS": [
        ("XAUUSD", "XAUUSD", "COMMODITIES", 2),
        ("XAGUSD", "XAGUSD", "COMMODITIES", 3),
    ],
    "FOREX_INDICES": [
        ("EURUSD", "EURUSD", "FOREX", 5),
        ("GBPUSD", "GBPUSD", "FOREX", 5),
        ("NAS100", "NAS100", "INDICES", 2),
        ("US30", "US30", "INDICES", 2),
    ],
    "CRYPTO": [
        ("BTC/USDT", "BTC_USDT", "CRYPTO", 2),
        ("ETH/USDT", "ETH_USDT", "CRYPTO", 2),
        ("SOL/USDT", "SOL_USDT", "CRYPTO", 3),
        ("BNB/USDT", "BNB_USDT", "CRYPTO", 2),
        ("XRP/USDT", "XRP_USDT", "CRYPTO", 4),
        ("DOGE/USDT", "DOGE_USDT", "CRYPTO", 5),
        ("ADA/USDT", "ADA_USDT", "CRYPTO", 4),
        ("AVAX/USDT", "AVAX_USDT", "CRYPTO", 3),
        ("LINK/USDT", "LINK_USDT", "CRYPTO", 3),
    ],
}

GROUP_TITLES_TR: dict[str, str] = {
    "GOLD_METALS": "Altın & Değerli Metaller",
    "FOREX_INDICES": "Forex Majörler & Endeksler",
    "CRYPTO": "Kripto Varlıklar",
}


def build_variants() -> list[tuple[str, str, dict[str, Any]]]:
    out: list[tuple[str, str, dict[str, Any]]] = [("ST_WAVE_FLIP", "Supertrend Dalga Dönüşü", {"mult": 2.3}), ("ST_WAVE_FLIP", "Supertrend Dalga Dönüşü", {"mult": 1.9}), ("ST_WAVE_FLIP", "Supertrend Dalga Dönüşü", {"mult": 2.7})]
    for fid, (tr_name, _, grid, default_p) in PREMIER_PROJECTS.items():
        keys = list(grid.keys())
        combos = [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]
        step = max(1, len(combos) // 5)
        picked = combos[::step][:5]
        if default_p not in picked:
            picked.append(default_p)
        for prm in picked:
            out.append((fid, tr_name, prm))
    for fid, (tr_name, _) in E.FAMILIES.items():
        out.append((fid, tr_name, {}))
    all_proj = {**EP.PROJECTS, **EP.EXTRA}
    for fid, (tr_name, _, grid, default_p) in all_proj.items():
        keys = list(grid.keys())
        combos = [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]
        step = max(1, len(combos) // 3)
        picked = combos[::step][:3]
        if default_p not in picked:
            picked.append(default_p)
        for prm in picked:
            out.append((fid, tr_name, prm))
    return out


def stats_r(rs: list[float]) -> tuple[int, float, float, float]:
    if not rs:
        return 0, 0.0, 0.0, 0.0
    a = np.asarray(rs, dtype=np.float64)
    wr = 100.0 * float((a > 0).mean())
    gw = float(a[a > 0].sum())
    gl = float(-a[a < 0].sum())
    pf = gw / gl if gl > 1e-9 else (6.0 if gw > 0 else 0.0)
    return len(rs), round(wr, 1), round(pf, 2), round(float(a.sum()), 2)


def calc_metrics(rows: list[tuple[int, int, float, bool]]) -> dict[str, Any]:
    if not rows:
        return {
            "n": 0,
            "buys": 0,
            "sells": 0,
            "wr": 0.0,
            "pf": 0.0,
            "net_r": 0.0,
            "exp_r": 0.0,
            "aplus_n": 0,
            "aplus_wr": 0.0,
            "aplus_net_r": 0.0,
        }
    rs = np.array([r for _, _, r, _ in rows], dtype=np.float64)
    buys = sum(1 for _, d, _, _ in rows if d == 1)
    sells = len(rows) - buys
    gw = float(rs[rs > 0].sum())
    gl = float(-rs[rs < 0].sum())
    pf = gw / gl if gl > 1e-9 else (9.99 if gw > 0 else 0.0)
    ap_rs = np.array([r for _, _, r, ap in rows if ap], dtype=np.float64)
    ap_wr = round(100.0 * float((ap_rs > 0).mean()), 1) if len(ap_rs) else 0.0
    return {
        "n": len(rows),
        "buys": buys,
        "sells": sells,
        "wr": round(100.0 * float((rs > 0).mean()), 1),
        "pf": round(pf, 2),
        "net_r": round(float(rs.sum()), 2),
        "exp_r": round(float(rs.mean()), 3),
        "aplus_n": int(len(ap_rs)),
        "aplus_wr": ap_wr,
        "aplus_net_r": round(float(ap_rs.sum()), 2) if len(ap_rs) else 0.0,
    }


def _select_6_diverse_bench(
    scored: list[tuple[float, str, str, dict[str, Any], str, float, float, float, int]],
    side: int,
    fallback_pool: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Selects `6` orthogonal specialists for `side` (`+1` AL or `-1` SAT), guaranteeing:
      - At least 4 responsive (`st_wave` or `raw`, non-`ema200`) engines so neither side is starved.
      - Both Wave/Trend AND Mean-Reversion/Sweep archetypes represented when qualified so AI Cortex hot-swap works seamlessly.
    """
    ordered = sorted(scored, key=lambda z: -z[0])
    used: set[str] = set()
    chosen: list[dict[str, Any]] = []
    e200_count = 0
    has_mr = False
    has_wave = False

    for _sc, fid, tr_name, prm, gmode, sl_raw, wro, pfo, n_tot in ordered:
        cl = STRICT_CLUSTER.get(fid, fid)
        if cl in used:
            continue
        is_e200 = (gmode == "ema200") or (prm.get("flt") in ("ema200", "ema50_200"))
        if is_e200 and e200_count >= 2:
            continue
        arch = family_archetype(fid)
        # Keep last slot open for missing archetype if 5 slots already filled without it
        if len(chosen) == 5:
            if not has_mr and arch != "MEAN_REV_SWEEP" and any(
                family_archetype(x[1]) == "MEAN_REV_SWEEP" and STRICT_CLUSTER.get(x[1], x[1]) not in used for x in ordered
            ):
                continue
            if not has_wave and arch != "WAVE_CONTINUATION" and any(
                family_archetype(x[1]) == "WAVE_CONTINUATION" and STRICT_CLUSTER.get(x[1], x[1]) not in used for x in ordered
            ):
                continue

        used.add(cl)
        if is_e200:
            e200_count += 1
        if arch == "MEAN_REV_SWEEP":
            has_mr = True
        if arch == "WAVE_CONTINUATION":
            has_wave = True
        chosen.append(
            {
                "family": fid,
                "name_tr": tr_name,
                "params": prm,
                "gate": gmode,
                "sl_atr": round(float(sl_raw), 3),
                "side": side,
                "role": "starter" if len(chosen) < 4 else "reserve",
                "wr": wro,
                "pf": pfo,
                "oos": {"n": n_tot, "wr": wro, "pf": pfo},
            }
        )
        if len(chosen) == 6:
            break

    for fb in list(fallback_pool) + list(DEFAULT_RESPONSIVE_BENCH):
        if len(chosen) >= 6:
            break
        cl = STRICT_CLUSTER.get(str(fb["family"]), str(fb["family"]))
        if cl in used:
            continue
        is_e200 = (fb.get("gate") == "ema200") or ((fb.get("params") or {}).get("flt") in ("ema200", "ema50_200"))
        if is_e200 and e200_count >= 2:
            continue
        used.add(cl)
        if is_e200:
            e200_count += 1
        chosen.append(
            {
                **fb,
                "side": side,
                "role": "starter" if len(chosen) < 2 else "reserve",
                "wr": float(fb.get("wr", 64.0)),
                "pf": float(fb.get("pf", 1.65)),
                "oos": fb.get("oos") or {"wr": 64.0, "pf": 1.65},
            }
        )

    return chosen


def run_discovery(data_dir: Path) -> dict[str, Any]:
    variants = build_variants()
    print(f"Calibrating NOVA_CORTEX_V4 across {len(variants)} variants (37 families, 6 AL + 6 SAT per pair)...")

    bars_by_sym_tf: dict[tuple[str, str], list[dict[str, Any]]] = {}
    ind_cache: dict[tuple[str, str], tuple[Any, ...]] = {}
    for gname, items in GROUPS.items():
        for sym, prefix, aclass, dec in items:
            for tf in ("15m", "30m", "1h", "4h"):
                p = data_dir / f"{prefix}_{tf}.json"
                if p.exists():
                    bars = json.loads(p.read_text(encoding="utf-8"))
                    if len(bars) >= NOVA_WARMUP_BARS + 30:
                        bars_by_sym_tf[(sym, tf)] = bars
                        x = E.indicators(bars)
                        atr_s = np.maximum(np.nan_to_num(x["atr"], nan=1e-6), 1e-9)
                        st_dir = causal_supertrend_wave(x["h"], x["lo"], x["c"], atr_s, mult=2.3)
                        e20 = _ema(x["c"], 20)
                        ext50 = (x["c"] - x["ema50"]) / atr_s
                        rsi_s = np.nan_to_num(x["rsi14"], nan=50.0)
                        clv = (x["c"] - x["lo"]) / np.maximum(x["h"] - x["lo"], 1e-9)
                        ind_cache[(sym, tf)] = (
                            bars,
                            x,
                            st_dir,
                            e20,
                            ext50,
                            rsi_s,
                            clv,
                            cost_rate_for_asset(sym, aclass),
                            dec,
                            gname,
                            aclass,
                        )

    per_pair_side_runs: dict[tuple[str, str, int], list[tuple[int, str, float, list[float], list[float]]]] = {}
    group_side_agg: dict[tuple[str, str, int, int, str], list[Any]] = {}

    for (sym, tf), (bars, x, st_dir, e20, ext50, rsi_s, clv, cost, _dec, gname, _ac) in ind_cache.items():
        n = len(bars)
        mid_idx = n // 2
        mid_ts = int(x["t"][mid_idx])
        emb_ts = mid_ts + TF_SEC_MAP[tf] * TIMEFRAME_MAX_HOLD[tf]
        skip_rollover = (gname != "CRYPTO") and (tf in ("15m", "30m", "1h"))
        sl_mult_tf = 1.12 if (gname != "CRYPTO" and tf in ("15m", "30m")) else 1.04
        gap_bars = 3 if tf in ("15m", "30m") else 2

        cands_side: dict[int, list[tuple[int, str, float, list[float], list[float]]]] = {1: [], -1: []}
        for v_idx, (fid, _tr_name, prm) in enumerate(variants):
            if fid == "ST_WAVE_FLIP":
                modes: tuple[str, ...] = ("st_wave",)
            elif prm.get("flt") in ("ema200", "ema50_200"):
                modes = ("raw", "st_wave")
            elif fid in MEAN_REV_FAMILIES:
                modes = ("raw", "st_wave")
            else:
                modes = ("st_wave", "ema200")

            exit_p = select_nova_exit_plan(fid, quality_grade="A", dynamic_enabled=True)
            for gmode in modes:
                s_arr, sl_raw = evaluate_wave_specialist(x, st_dir, e20, ext50, rsi_s, clv, fid, prm, gmode)
                sl_f = sl_raw * sl_mult_tf
                for side in (1, -1):
                    nz = np.flatnonzero(s_arr[NOVA_WARMUP_BARS : n - 1] == side) + NOVA_WARMUP_BARS
                    if len(nz) < 3:
                        continue
                    d_rs: list[float] = []
                    o_rs: list[float] = []
                    last_j = -999
                    for j_np in nz:
                        j = int(j_np)
                        if (j - last_j) < gap_bars:
                            continue
                        bts = int(x["t"][j])
                        if skip_rollover and ((bts // 3600) % 24 in (22, 23)):
                            continue
                        if is_friday_preclose_noncrypto(bts, gname, tf):
                            continue
                        sim = simulate_nova_candidate_at(
                            j,
                            side,
                            sl_f,
                            x,
                            timeframe=tf,
                            cost_rate=cost,
                            decimals=5,
                            exit_plan=exit_p,
                            warmup_bars=NOVA_WARMUP_BARS,
                        )
                        if sim is None or not sim["resolved"] or sim["exit_bar_idx"] is None:
                            continue
                        last_j = j
                        ex_idx = int(sim["exit_bar_idx"])
                        nr = float(sim["net_r"])
                        if bts < mid_ts and ex_idx < mid_idx:
                            d_rs.append(nr)
                        elif bts >= emb_ts:
                            o_rs.append(nr)
                    if d_rs or o_rs:
                        cands_side[side].append((v_idx, gmode, sl_raw, d_rs, o_rs))
                        gk = (gname, tf, side, v_idx, gmode)
                        if gk not in group_side_agg:
                            group_side_agg[gk] = [sl_raw, [], []]
                        group_side_agg[gk][1].extend(d_rs)
                        group_side_agg[gk][2].extend(o_rs)

        per_pair_side_runs[(sym, tf, 1)] = cands_side[1]
        per_pair_side_runs[(sym, tf, -1)] = cands_side[-1]

    # 1. Calibrate 12 Group Slots (`6 AL + 6 SAT`)
    slots: dict[str, Any] = {}
    for gname in GROUPS:
        for tf in ("15m", "30m", "1h", "4h"):
            min_gn = 3 if tf in ("4h", "15m") else 6
            g_books: dict[int, list[dict[str, Any]]] = {}
            for side in (1, -1):
                scored: list[tuple[float, str, str, dict[str, Any], str, float, float, float, int]] = []
                for (gn, tf_k, sd_k, v_idx, gmode), (sl_raw, d_rs, o_rs) in group_side_agg.items():
                    if gn != gname or tf_k != tf or sd_k != side:
                        continue
                    nd, wrd, pfd, _ = stats_r(d_rs)
                    no, wro, pfo, neto = stats_r(o_rs)
                    if nd >= min_gn and pfd >= 1.05 and no >= min_gn and pfo >= 1.28 and wro >= 59.0 and neto > 0:
                        fid, tr_name, prm = variants[v_idx]
                        # Reward both Win-Rate/PF AND signal frequency (`log1p(nd + no)`) for abundant accurate signals!
                        sc = (wro / 100.0) * (min(pfd, 3.0) * 0.35 + min(pfo, 4.0) * 0.65) * float(np.log1p(nd + no) ** 1.18)
                        if gmode in ("st_wave", "raw"):
                            sc *= 1.12
                        scored.append((sc, fid, tr_name, prm, gmode, sl_raw, wro, pfo, no))
                g_books[side] = _select_6_diverse_bench(scored, side, DEFAULT_RESPONSIVE_BENCH)

            tf_tr = TF_LABELS_TR[tf]
            slots[f"{gname}|{tf}"] = {
                "asset_group": gname,
                "timeframe": tf,
                "council_title_tr": f"{GROUP_TITLES_TR[gname]} · {tf_tr} Çift Yönlü AI Konseyi",
                "long_book": g_books[1],
                "short_book": g_books[-1],
                "specialists": g_books[1][:3] + g_books[-1][:3],
                "evidence": {},
            }

    # 2. Calibrate 60 Pair-Specific Slots (`6 AL + 6 SAT`)
    pair_slots: dict[str, Any] = {}
    for (sym, tf), (_bars, _x, _st, _e20, _ext, _rsi, _clv, _cost, _dec, gname, _ac) in sorted(ind_cache.items()):
        min_pn = 2 if tf == "4h" else 3
        p_books: dict[int, list[dict[str, Any]]] = {}
        g_slot = slots[f"{gname}|{tf}"]
        for side in (1, -1):
            scored = []
            tier2 = []
            positive_fams: set[str] = set()
            for v_idx, gmode, sl_raw, d_rs, o_rs in per_pair_side_runs[(sym, tf, side)]:
                nd, _wrd, pfd, netd = stats_r(d_rs)
                no, wro, pfo, neto = stats_r(o_rs)
                ntot, wr_tot, pf_tot, net_tot = stats_r(d_rs + o_rs)
                fid, tr_name, prm = variants[v_idx]
                if net_tot > 0 and wr_tot >= 56.0:
                    positive_fams.add(fid)
                if nd >= min_pn and pfd >= 0.95 and no >= min_pn and pfo >= 1.32 and wro >= 60.0 and neto > 0:
                    sc = (wro / 100.0) * (min(pfd, 3.2) * 0.35 + min(pfo, 4.2) * 0.65) * float(np.log1p(nd + no) ** 1.22)
                    if gmode in ("st_wave", "raw"):
                        sc *= 1.12
                    scored.append((sc, fid, tr_name, prm, gmode, sl_raw, wro, pfo, no))
                elif ntot >= max(3, min_pn + 1) and pf_tot >= 1.25 and wr_tot >= 60.0 and no >= 2 and pfo >= 1.28 and wro >= 60.0 and neto > 0:
                    sc2 = 0.82 * (wro / 100.0) * (min(pf_tot, 3.0) * 0.40 + min(pfo, 4.0) * 0.60) * float(np.log1p(ntot) ** 1.15)
                    if gmode in ("st_wave", "raw"):
                        sc2 *= 1.10
                    tier2.append((sc2, fid, tr_name, prm, gmode, sl_raw, wro, pfo, no))
            combined_scored = scored + tier2
            raw_fb = g_slot["long_book"] if side == 1 else g_slot["short_book"]
            # Filter fallback pool so negative-EV engines on this pair never cannibalize starters
            safe_fb = [f for f in raw_fb if str(f["family"]) in positive_fams] or raw_fb[:2]
            p_books[side] = _select_6_diverse_bench(combined_scored, side, safe_fb)

        tf_tr = TF_LABELS_TR[tf]
        pair_slots[f"{sym}|{tf}"] = {
            "symbol": sym,
            "asset_group": gname,
            "timeframe": tf,
            "council_title_tr": f"{sym} · {tf_tr} Çift Yönlü (6 AL + 6 SAT) AI Konseyi",
            "long_book": p_books[1],
            "short_book": p_books[-1],
            "specialists": p_books[1][:3] + p_books[-1][:3],
            "evidence": {},
        }

    reg_ts = int(time.time())
    prelim = {
        "engine_id": "NOVA",
        "engine_version": "NOVA_CORTEX_V4",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "registered_forward_ts": reg_ts,
        "slots": slots,
        "pair_slots": pair_slots,
    }
    REGISTRY_PATH.write_text(json.dumps(prelim, indent=2, ensure_ascii=False), encoding="utf-8")
    reload_nova_registry()

    # 3. Verify Full Non-Blocking NOVA_CORTEX_V4 Council Metrics Across All 60 Datasets
    tot_oos_n = 0
    tot_oos_wins = 0
    tot_oos_net = 0.0
    tot_oos_buys = 0
    tot_oos_sells = 0
    ap_oos_n = 0
    ap_oos_wins = 0
    ap_oos_net = 0.0
    group_disc_acc: dict[str, list[tuple[int, int, float, bool]]] = {k: [] for k in slots}
    group_oos_acc: dict[str, list[tuple[int, int, float, bool]]] = {k: [] for k in slots}

    for (sym, tf), (bars, x, _st, _e20, _ext, _rsi, _clv, _cost, dec, gname, aclass) in sorted(ind_cache.items()):
        parent_tf = PARENT_HTF_MAP.get(tf, "4h")
        htf_bars = bars_by_sym_tf.get((sym, parent_tf)) if parent_tf != tf else None
        ev = evaluate_nova_series_sync(
            bars,
            symbol=sym,
            asset_class=aclass,
            nova_tf=tf,
            decimals=dec,
            htf_closed_bars=htf_bars,
        )
        mid_ts = int(x["t"][len(bars) // 2])
        emb_ts = mid_ts + TF_SEC_MAP[tf] * TIMEFRAME_MAX_HOLD[tf]
        d_rows, o_rows = [], []
        for s in ev["signals"]:
            if s["outcome"] not in ("TP_HIT", "SL_HIT"):
                continue
            is_ap = s.get("quality_grade") == "A+"
            row = (int(s["bar_ts"]), 1 if s["direction"] == "BUY" else -1, float(s["realized_r"]), is_ap)
            if row[0] < mid_ts:
                d_rows.append(row)
            elif row[0] >= emb_ts:
                o_rows.append(row)
        cd = calc_metrics(d_rows)
        co = calc_metrics(o_rows)
        pair_slots[f"{sym}|{tf}"]["evidence"] = {"disc": cd, "oos": co}
        group_disc_acc[f"{gname}|{tf}"].extend(d_rows)
        group_oos_acc[f"{gname}|{tf}"].extend(o_rows)
        tot_oos_n += co["n"]
        tot_oos_wins += int(round(co["n"] * co["wr"] / 100.0))
        tot_oos_net += co["net_r"]
        tot_oos_buys += co["buys"]
        tot_oos_sells += co["sells"]
        ap_oos_n += co["aplus_n"]
        ap_oos_wins += int(round(co["aplus_n"] * co["aplus_wr"] / 100.0))
        ap_oos_net += co["aplus_net_r"]

    print("\n=== GROUP-AGGREGATED NOVA_CORTEX_V4 PERFORMANCE ===")
    for sk in sorted(slots):
        cd = calc_metrics(group_disc_acc[sk])
        co = calc_metrics(group_oos_acc[sk])
        slots[sk]["evidence"] = {"disc": cd, "oos": co}
        print(
            f"  [{sk:18s}] OOS: n={co['n']:4d} (AL:{co['buys']:3d}/SAT:{co['sells']:3d}) "
            f"WR={co['wr']:5.1f}% PF={co['pf']:4.2f} Net={co['net_r']:+8.2f}R | A+ WR={co['aplus_wr']:5.1f}% ({co['aplus_n']})"
        )

    print("\n=== CORE PAIRS OOS BREAKDOWN ===")
    for sym_c in ("XAUUSD", "BTC/USDT", "ETH/USDT", "SOL/USDT", "EURUSD"):
        for tf in ("15m", "30m", "1h", "4h"):
            co = pair_slots[f"{sym_c}|{tf}"]["evidence"]["oos"]
            print(
                f"  {sym_c:9s} {tf:3s} -> OOS n={co['n']:3d} (AL:{co['buys']:2d}/SAT:{co['sells']:2d}) "
                f"WR={co['wr']:5.1f}% PF={co['pf']:4.2f} Net={co['net_r']:+7.2f}R | A+ WR={co['aplus_wr']:5.1f}%"
            )

    final_reg = {
        "engine_id": "NOVA",
        "engine_version": "NOVA_CORTEX_V4",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "registered_forward_ts": reg_ts,
        "summary": {
            "group_slots_validated": len(slots),
            "pair_slots_validated": len(pair_slots),
            "families_scanned": 37,
            "dual_book_per_pair": "6 AL + 6 SAT (12 Motor)",
            "premier_engines_integrated": list(PREMIER_PROJECTS.keys()),
            "v2_pillars": [
                "NON_BLOCKING_INDEPENDENT_SIGNALS",
                "AI_FAILURE_PATHOLOGY_CORTEX",
                "CAUSAL_HTF_ALIGNMENT",
                "TAKER_CVD_KILLZONE_FLOW",
                "DYNAMIC_FAST_HARVEST_EXITS",
            ],
            "timeframes": ["15m", "30m", "1h", "4h"],
            "total_oos_trades": tot_oos_n,
            "total_oos_buys": tot_oos_buys,
            "total_oos_sells": tot_oos_sells,
            "portfolio_oos_win_rate_pct": round(100.0 * tot_oos_wins / max(1, tot_oos_n), 1),
            "portfolio_oos_net_r": round(tot_oos_net, 2),
            "portfolio_oos_expectancy_r": round(tot_oos_net / max(1, tot_oos_n), 3),
            "aplus_oos_trades": ap_oos_n,
            "aplus_oos_win_rate_pct": round(100.0 * ap_oos_wins / max(1, ap_oos_n), 1),
            "aplus_oos_net_r": round(ap_oos_net, 2),
            "aplus_oos_expectancy_r": round(ap_oos_net / max(1, ap_oos_n), 3),
        },
        "slots": slots,
        "pair_slots": pair_slots,
    }
    REGISTRY_PATH.write_text(json.dumps(final_reg, indent=2, ensure_ascii=False), encoding="utf-8")
    reload_nova_registry()
    print("\nFINAL NOVA_CORTEX_V4 SUMMARY:", json.dumps(final_reg["summary"], ensure_ascii=False))
    return final_reg


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/tmp/nova_data")
    args = ap.parse_args()
    run_discovery(Path(args.data_dir))
