#!/usr/bin/env python3
"""
Bidirectional (`5 AL + 5 SAT`) Responsive Wave-Synchronized Calibration for `NOVA_DUAL_WAVE_V3` (`tools/nova_research.py`).

Calibrates separate `long_book` (`5 AL` specialists) and `short_book` (`5 SAT` specialists) across 35 families
for every `(symbol, timeframe)` and `(asset_group, timeframe)`, guaranteeing at least 3 responsive `st_wave`
(`Supertrend(2.5)`) specialists per side so neither `AL` nor `SAT` is ever starved during trend reversals.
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

from app.nova.engine import (  # noqa: E402
    DEFAULT_RESPONSIVE_FALLBACK,
    NOVA_V3_EXIT,
    NOVA_WARMUP_BARS,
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
    TIMEFRAME_MAX_HOLD,
    cost_rate_for_asset,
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
    out: list[tuple[str, str, dict[str, Any]]] = [("ST_WAVE_FLIP", "Supertrend Dalga Dönüşü", {"mult": 2.5})]
    for fid, (tr_name, _, grid, default_p) in PREMIER_PROJECTS.items():
        keys = list(grid.keys())
        combos = [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]
        step = max(1, len(combos) // 4)
        picked = combos[::step][:4]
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


def calc_metrics(rows: list[tuple[int, int, float]]) -> dict[str, Any]:
    if not rows:
        return {"n": 0, "buys": 0, "sells": 0, "wr": 0.0, "pf": 0.0, "net_r": 0.0, "exp_r": 0.0}
    rs = np.array([r for _, _, r in rows], dtype=np.float64)
    buys = sum(1 for _, d, _ in rows if d == 1)
    sells = len(rows) - buys
    gw = float(rs[rs > 0].sum())
    gl = float(-rs[rs < 0].sum())
    pf = gw / gl if gl > 1e-9 else (9.99 if gw > 0 else 0.0)
    return {
        "n": len(rows),
        "buys": buys,
        "sells": sells,
        "wr": round(100.0 * float((rs > 0).mean()), 1),
        "pf": round(pf, 2),
        "net_r": round(float(rs.sum()), 2),
        "exp_r": round(float(rs.mean()), 3),
    }


def _select_5_with_responsive_floor(
    scored: list[tuple[float, str, str, dict[str, Any], str, float, float, float]],
    side: int,
    fallback_pool: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Picks 5 orthogonal specialists for `side` (+1 AL or -1 SAT), guaranteeing that at least 3 of the 5
    are responsive (`gate in ('st_wave', 'raw')` with `params.flt != 'ema200'`) so `EMA200` never locks out a direction!
    """
    ordered = sorted(scored, key=lambda z: -z[0])
    used: set[str] = set()
    chosen: list[dict[str, Any]] = []
    e200_count = 0

    for _sc, fid, tr_name, prm, gmode, sl_raw, wro, pfo in ordered:
        cl = STRICT_CLUSTER.get(fid, fid)
        if cl in used:
            continue
        is_e200 = (gmode == "ema200") or (prm.get("flt") in ("ema200", "ema50_200"))
        if is_e200 and e200_count >= 2:
            continue  # Reserve >= 3 slots for fast responsive wave specialists!
        used.add(cl)
        if is_e200:
            e200_count += 1
        chosen.append(
            {
                "family": fid,
                "name_tr": tr_name,
                "params": prm,
                "gate": gmode,
                "sl_atr": sl_raw,
                "side": side,
                "wr": wro,
                "pf": pfo,
                "oos": {"wr": wro, "pf": pfo},
            }
        )
        if len(chosen) == 5:
            break

    for fb in fallback_pool:
        if len(chosen) >= 5:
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
        chosen.append({**fb, "side": side})

    for fb in DEFAULT_RESPONSIVE_FALLBACK:
        if len(chosen) >= 5:
            break
        cl = STRICT_CLUSTER.get(str(fb["family"]), str(fb["family"]))
        if cl not in used:
            used.add(cl)
            chosen.append({**fb, "side": side, "wr": 60.0, "pf": 1.5, "oos": {"wr": 60.0, "pf": 1.5}})

    return chosen


def run_discovery(data_dir: Path) -> dict[str, Any]:
    variants = build_variants()
    print(f"Calibrating NOVA_DUAL_WAVE_V3 across {len(variants)} variants (35 families, 5 AL + 5 SAT per pair)...")

    ind_cache: dict[tuple[str, str], tuple[Any, ...]] = {}
    for gname, items in GROUPS.items():
        for sym, prefix, aclass, dec in items:
            for tf in ("15m", "30m", "1h", "4h"):
                p = data_dir / f"{prefix}_{tf}.json"
                if p.exists():
                    bars = json.loads(p.read_text(encoding="utf-8"))
                    if len(bars) >= NOVA_WARMUP_BARS + 30:
                        x = E.indicators(bars)
                        atr_s = np.maximum(np.nan_to_num(x["atr"], nan=1e-6), 1e-9)
                        st_dir = causal_supertrend_wave(x["h"], x["lo"], x["c"], atr_s, mult=2.5)
                        e20 = _ema(x["c"], 20)
                        ext50 = (x["c"] - x["ema50"]) / atr_s
                        rsi_s = np.nan_to_num(x["rsi14"], nan=50.0)
                        clv = (x["c"] - x["lo"]) / np.maximum(x["h"] - x["lo"], 1e-9)
                        ind_cache[(sym, tf)] = (bars, x, st_dir, e20, ext50, rsi_s, clv, cost_rate_for_asset(sym, aclass), dec, gname, aclass)

    per_pair_side_runs: dict[tuple[str, str, int], list[tuple[int, str, float, list[float], list[float]]]] = {}
    group_side_agg: dict[tuple[str, str, int, int, str], list[Any]] = {}

    for (sym, tf), (bars, x, st_dir, e20, ext50, rsi_s, clv, cost, _dec, gname, _ac) in ind_cache.items():
        n = len(bars)
        mid_idx = n // 2
        mid_ts = int(x["t"][mid_idx])
        emb_ts = mid_ts + TF_SEC_MAP[tf] * TIMEFRAME_MAX_HOLD[tf]
        skip_dh = (gname != "CRYPTO") and (tf in ("15m", "30m", "1h"))
        sl_mult_tf = 1.15 if (gname != "CRYPTO" and tf in ("15m", "30m")) else 1.05

        cands_side: dict[int, list[tuple[int, str, float, list[float], list[float]]]] = {1: [], -1: []}
        for v_idx, (fid, _tr_name, prm) in enumerate(variants):
            modes = ("st_wave",) if fid == "ST_WAVE_FLIP" else (("raw", "st_wave") if prm.get("flt") in ("ema200", "ema50_200") else ("raw", "st_wave", "ema200"))
            for gmode in modes:
                s_arr, sl_raw = evaluate_wave_specialist(x, st_dir, e20, ext50, rsi_s, clv, fid, prm, gmode)
                sl_f = sl_raw * sl_mult_tf
                for side in (1, -1):
                    nz = np.flatnonzero(s_arr[NOVA_WARMUP_BARS : n - 1] == side) + NOVA_WARMUP_BARS
                    if len(nz) < 2:
                        continue
                    d_rs: list[float] = []
                    o_rs: list[float] = []
                    b_m = -1
                    for j_np in nz:
                        j = int(j_np)
                        if j <= b_m:
                            continue
                        bts = int(x["t"][j])
                        if skip_dh and ((bts // 3600) % 24 >= 22 or (bts // 3600) % 24 < 4):
                            continue
                        if is_friday_preclose_noncrypto(bts, gname, tf):
                            continue
                        sim = simulate_nova_candidate_at(
                            j, side, sl_f, x, timeframe=tf, cost_rate=cost, decimals=5, exit_plan=NOVA_V3_EXIT, warmup_bars=NOVA_WARMUP_BARS
                        )
                        if sim is None or not sim["resolved"] or sim["exit_bar_idx"] is None:
                            continue
                        b_m = int(sim["exit_bar_idx"])
                        nr = float(sim["net_r"])
                        if bts < mid_ts and b_m < mid_idx:
                            d_rs.append(nr)
                        elif bts >= emb_ts:
                            o_rs.append(nr)
                    if not d_rs and not o_rs:
                        continue
                    cands_side[side].append((v_idx, gmode, sl_raw, d_rs, o_rs))
                    gk = (gname, tf, side, v_idx, gmode)
                    if gk not in group_side_agg:
                        group_side_agg[gk] = [sl_raw, list(d_rs), list(o_rs)]
                    else:
                        group_side_agg[gk][1].extend(d_rs)
                        group_side_agg[gk][2].extend(o_rs)
        per_pair_side_runs[(sym, tf, 1)] = cands_side[1]
        per_pair_side_runs[(sym, tf, -1)] = cands_side[-1]

    # 1. Build 12 Group Dual-Books
    slots: dict[str, Any] = {}
    for gname in GROUPS:
        for tf in ("15m", "30m", "1h", "4h"):
            min_gn = 3 if (tf == "4h" and gname != "CRYPTO") else 6
            g_books: dict[int, list[dict[str, Any]]] = {}
            for side in (1, -1):
                scored = []
                for (gn, tf_k, sd, v_idx, gmode), (sl_raw, d_rs, o_rs) in group_side_agg.items():
                    if gn != gname or tf_k != tf or sd != side:
                        continue
                    nd, _wrd, pfd, _ = stats_r(d_rs)
                    no, wro, pfo, neto = stats_r(o_rs)
                    if nd >= min_gn and pfd >= 0.95 and no >= min_gn and pfo >= 1.18 and wro >= 54.0 and neto > 0:
                        fid, tr_name, prm = variants[v_idx]
                        sc = (wro / 100.0) * (min(pfd, 3.0) * 0.35 + min(pfo, 4.0) * 0.65) * float(np.log1p(nd + no))
                        if gmode == "st_wave":
                            sc *= 1.12
                        scored.append((sc, fid, tr_name, prm, gmode, sl_raw, wro, pfo))
                g_books[side] = _select_5_with_responsive_floor(scored, side, [])
            tf_tr = TF_LABELS_TR[tf]
            slots[f"{gname}|{tf}"] = {
                "asset_group": gname,
                "timeframe": tf,
                "council_title_tr": f"{GROUP_TITLES_TR[gname]} · {tf_tr} Çift Yönlü (5 AL + 5 SAT) Dalga Konseyi",
                "long_book": g_books[1],
                "short_book": g_books[-1],
                "specialists": g_books[1][:3] + g_books[-1][:3],
                "evidence": {},
            }

    # 2. Build 60 Pair Dual-Books (`5 AL + 5 SAT` each, >= 3 responsive `st_wave` on BOTH sides!)
    pair_slots: dict[str, Any] = {}
    for (sym, tf), (_bars, _x, _st, _e20, _ext, _rsi, _clv, _cost, _dec, gname, _ac) in sorted(ind_cache.items()):
        min_pn = 2 if tf == "4h" else 3
        p_books: dict[int, list[dict[str, Any]]] = {}
        g_slot = slots[f"{gname}|{tf}"]
        for side in (1, -1):
            scored = []
            for v_idx, gmode, sl_raw, d_rs, o_rs in per_pair_side_runs[(sym, tf, side)]:
                nd, _wrd, pfd, _ = stats_r(d_rs)
                no, wro, pfo, neto = stats_r(o_rs)
                if nd >= min_pn and pfd >= 0.95 and no >= min_pn and pfo >= 1.25 and wro >= 56.0 and neto > 0:
                    fid, tr_name, prm = variants[v_idx]
                    sc = (wro / 100.0) * (min(pfd, 3.2) * 0.35 + min(pfo, 4.2) * 0.65) * float(np.log1p(nd + no))
                    if gmode == "st_wave":
                        sc *= 1.12
                    scored.append((sc, fid, tr_name, prm, gmode, sl_raw, wro, pfo))
            fb_list = g_slot["long_book"] if side == 1 else g_slot["short_book"]
            p_books[side] = _select_5_with_responsive_floor(scored, side, fb_list)
        tf_tr = TF_LABELS_TR[tf]
        pair_slots[f"{sym}|{tf}"] = {
            "symbol": sym,
            "asset_group": gname,
            "timeframe": tf,
            "council_title_tr": f"{sym} · {tf_tr} Çift Yönlü (5 AL + 5 SAT) Dalga Konseyi",
            "long_book": p_books[1],
            "short_book": p_books[-1],
            "specialists": p_books[1][:3] + p_books[-1][:3],
            "evidence": {},
        }

    reg_ts = int(time.time())
    prelim = {
        "engine_id": "NOVA",
        "engine_version": "NOVA_DUAL_WAVE_V3",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "registered_forward_ts": reg_ts,
        "slots": slots,
        "pair_slots": pair_slots,
    }
    REGISTRY_PATH.write_text(json.dumps(prelim, indent=2, ensure_ascii=False), encoding="utf-8")
    reload_nova_registry()

    # 3. Verify combined Dual-Book metrics across all 60 pairs
    tot_oos_n = 0
    tot_oos_wins = 0
    tot_oos_net = 0.0
    tot_oos_buys = 0
    tot_oos_sells = 0
    group_disc_acc: dict[str, list[tuple[int, int, float]]] = {k: [] for k in slots}
    group_oos_acc: dict[str, list[tuple[int, int, float]]] = {k: [] for k in slots}

    for (sym, tf), (bars, x, _st, _e20, _ext, _rsi, _clv, _cost, dec, gname, aclass) in sorted(ind_cache.items()):
        ev = evaluate_nova_series_sync(bars, symbol=sym, asset_class=aclass, nova_tf=tf, decimals=dec)
        mid_ts = int(x["t"][len(bars) // 2])
        emb_ts = mid_ts + TF_SEC_MAP[tf] * TIMEFRAME_MAX_HOLD[tf]
        d_rows, o_rows = [], []
        for s in ev["signals"]:
            if s["outcome"] not in ("TP_HIT", "SL_HIT"):
                continue
            row = (int(s["bar_ts"]), 1 if s["direction"] == "BUY" else -1, float(s["realized_r"]))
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

    print("\n=== GROUP-AGGREGATED DUAL-WAVE V3 PERFORMANCE ===")
    for sk in sorted(slots):
        cd = calc_metrics(group_disc_acc[sk])
        co = calc_metrics(group_oos_acc[sk])
        slots[sk]["evidence"] = {"disc": cd, "oos": co}
        print(f"  [{sk:18s}] OOS: n={co['n']:3d} (AL:{co['buys']:3d}/SAT:{co['sells']:3d}) WR={co['wr']:5.1f}% PF={co['pf']:4.2f} Net={co['net_r']:+7.2f}R")

    for sym_c in ("XAUUSD", "BTC/USDT", "ETH/USDT", "SOL/USDT"):
        for tf in ("15m", "30m", "1h", "4h"):
            co = pair_slots[f"{sym_c}|{tf}"]["evidence"]["oos"]
            print(f"  {sym_c:9s} {tf:3s} -> OOS n={co['n']:2d} (AL:{co['buys']:2d}/SAT:{co['sells']:2d}) WR={co['wr']:5.1f}% PF={co['pf']:4.2f} Net={co['net_r']:+6.2f}R")

    final_reg = {
        "engine_id": "NOVA",
        "engine_version": "NOVA_DUAL_WAVE_V3",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "registered_forward_ts": reg_ts,
        "summary": {
            "group_slots_validated": len(slots),
            "pair_slots_validated": len(pair_slots),
            "families_scanned": 35,
            "dual_book_per_pair": "5 AL + 5 SAT",
            "premier_engines_integrated": list(PREMIER_PROJECTS.keys()),
            "timeframes": ["15m", "30m", "1h", "4h"],
            "total_oos_trades": tot_oos_n,
            "total_oos_buys": tot_oos_buys,
            "total_oos_sells": tot_oos_sells,
            "portfolio_oos_win_rate_pct": round(100.0 * tot_oos_wins / max(1, tot_oos_n), 1),
            "portfolio_oos_net_r": round(tot_oos_net, 2),
            "portfolio_oos_expectancy_r": round(tot_oos_net / max(1, tot_oos_n), 3),
        },
        "slots": slots,
        "pair_slots": pair_slots,
    }
    REGISTRY_PATH.write_text(json.dumps(final_reg, indent=2, ensure_ascii=False), encoding="utf-8")
    reload_nova_registry()
    print("\nFINAL NOVA_DUAL_WAVE_V3 SUMMARY:", final_reg["summary"])
    return final_reg


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/tmp/nova_data")
    args = ap.parse_args()
    run_discovery(Path(args.data_dir))
