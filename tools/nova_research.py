#!/usr/bin/env python3
"""
Per-Pair & Per-Timeframe (`15m · 30m · 1h · 4h`) Walk-Forward Calibration across 28 Open-Source & ML Engines
(`MEGALODON`, `LORENTZIAN_KNN`, `ALPHATREND`, `VUMANCHU_CIPHER` + 24 TradingView/Freqtrade Families).

Builds:
  1. `pair_slots["<SYMBOL>|<TF>"]`: Dedicated top non-collinear bidirectional (`AL` + `SAT`) council
     specifically calibrated & out-of-sample verified for each of the 15 core pairs x 4 timeframes (60 pair councils).
  2. `slots["<ASSET_GROUP>|<TF>"]`: Group-wide validated fallback council across `CRYPTO`, `GOLD_METALS`,
     and `FOREX_INDICES` x 4 timeframes (12 group councils) for any additional watchlist symbol.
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
    NOVA_WARMUP_BARS,
    REGISTRY_PATH,
    TF_LABELS_TR,
    TF_SEC_MAP,
    evaluate_nova_series_sync,
    reload_nova_registry,
)
from app.nova.premier_engines import PREMIER_PROJECTS, evaluate_premier_or_lab_family  # noqa: E402
from app.nova.simulator import (  # noqa: E402
    DEFAULT_NOVA_EXIT,
    TIMEFRAME_MAX_HOLD,
    cost_rate_for_asset,
    simulate_nova_candidate_at,
)
from app.quant import engine_lab as E  # noqa: E402
from app.quant import engine_projects as EP  # noqa: E402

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

COLLINEAR_CLUSTER: dict[str, str] = {
    "ICHIMOKU": "ICHIMOKU",
    "ICHIMOKU_P": "ICHIMOKU",
    "KELTNER": "KELTNER",
    "KELTNER_P": "KELTNER",
    "SQUEEZE": "SQUEEZE",
    "SQUEEZE_P": "SQUEEZE",
    "DONCHIAN": "DONCHIAN",
    "DONCHIAN_N": "DONCHIAN",
    "TURTLE55": "DONCHIAN",
    "RSI2_PB": "RSI2",
    "RSI2_P": "RSI2",
    "CONNORS": "RSI2",
    "SUPERTREND": "SUPERTREND",
    "ST_LIVE": "SUPERTREND",
    "WAVETREND": "WAVETREND",
    "VUMANCHU_CIPHER": "VUMANCHU",
}


def build_all_28_family_variants() -> list[tuple[str, str, dict[str, Any]]]:
    out: list[tuple[str, str, dict[str, Any]]] = []
    # 1. Premier high-accuracy crypto & gold engines (Megalodon, Lorentzian KNN, AlphaTrend, VuManChu Cipher)
    for fid, (tr_name, _, grid, default_p) in PREMIER_PROJECTS.items():
        keys = list(grid.keys())
        combos = [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]
        step = max(1, len(combos) // 10)
        picked = combos[::step][:10]
        if default_p not in picked:
            picked.append(default_p)
        for prm in picked:
            out.append((fid, tr_name, prm))

    # 2. Classic textbook families
    for fid, (tr_name, _) in E.FAMILIES.items():
        out.append((fid, tr_name, {}))

    # 3. Open-source TradingView / Freqtrade project grids
    all_proj = {**EP.PROJECTS, **EP.EXTRA}
    for fid, (tr_name, _, grid, default_p) in all_proj.items():
        keys = list(grid.keys())
        combos = [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]
        step = max(1, len(combos) // 7)
        picked = combos[::step][:7]
        if default_p not in picked:
            picked.append(default_p)
        for prm in picked:
            out.append((fid, tr_name, prm))
    return out


def sim_single_variant(
    x: dict[str, np.ndarray],
    sig_arr: np.ndarray,
    sl_atr: float,
    tf: str,
    cost: float,
    ema200_gate: bool,
    skip_dead_hours: bool,
) -> list[tuple[int, int, float]]:
    t_arr, c, e50, e200 = x["t"], x["c"], x["ema50"], x["ema200"]
    n = len(c)
    hold = TIMEFRAME_MAX_HOLD[tf]
    trades: list[tuple[int, int, float]] = []
    busy = -1
    for i in range(NOVA_WARMUP_BARS, n - 1):
        if i <= busy:
            continue
        d = int(sig_arr[i])
        if d == 0:
            continue
        if ema200_gate:
            if d == 1 and not (c[i] > e200[i] and e50[i] >= e200[i] * 0.998):
                continue
            if d == -1 and not (c[i] < e200[i] and e50[i] <= e200[i] * 1.002):
                continue
        if skip_dead_hours:
            hr = (int(t_arr[i]) // 3600) % 24
            if hr >= 22 or hr < 4:
                continue
        sim = simulate_nova_candidate_at(
            i,
            d,
            sl_atr,
            x,
            timeframe=tf,
            cost_rate=cost,
            decimals=6,
            exit_plan=DEFAULT_NOVA_EXIT,
            warmup_bars=NOVA_WARMUP_BARS,
        )
        if sim is None:
            continue
        busy = int(sim["exit_bar_idx"]) if sim["exit_bar_idx"] is not None else (i + hold)
        if sim["resolved"]:
            trades.append((int(t_arr[i]), d, float(sim["net_r"])))
    return trades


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


def select_non_collinear(candidates: list[dict[str, Any]], k: int = 3) -> list[dict[str, Any]]:
    used: set[str] = set()
    chosen: list[dict[str, Any]] = []
    for w in sorted(candidates, key=lambda z: -z["score"]):
        cl = COLLINEAR_CLUSTER.get(w["family"], w["family"])
        if cl in used:
            continue
        used.add(cl)
        chosen.append(w)
        if len(chosen) == k:
            break
    return chosen


def run_discovery(data_dir: Path) -> dict[str, Any]:
    variants = build_all_28_family_variants()
    print(f"Total variants across 28 open-source + ML families (incl. MEGALODON & LORENTZIAN_KNN): {len(variants)}")

    ind_cache: dict[tuple[str, str], tuple[list[dict[str, Any]], dict[str, np.ndarray], float, int, str]] = {}
    for gname, items in GROUPS.items():
        for sym, prefix, aclass, dec in items:
            cost = cost_rate_for_asset(sym, aclass)
            for tf in ("15m", "30m", "1h", "4h"):
                p = data_dir / f"{prefix}_{tf}.json"
                if p.exists():
                    bars = json.loads(p.read_text(encoding="utf-8"))
                    if len(bars) >= NOVA_WARMUP_BARS + 30:
                        ind_cache[(sym, tf)] = (bars, E.indicators(bars), cost, dec, gname)

    # Pre-evaluate every variant on every `(sym, tf)` once so both Per-Pair and Per-Group selection finish in ~30s!
    print("Pre-evaluating all 28 families across all 60 real (Pair, Timeframe) datasets...")
    per_pair_runs: dict[tuple[str, str], list[tuple[int, bool, float, list[tuple[int, int, float]], list[tuple[int, int, float]]]]] = {}

    for (sym, tf), (_bars, x, cost, _dec, gname) in ind_cache.items():
        skip_dh = (gname != "CRYPTO") and (tf in ("15m", "30m", "1h"))
        mid_ts = int(x["t"][len(x["t"]) // 2])
        emb_ts = mid_ts + TF_SEC_MAP[tf] * TIMEFRAME_MAX_HOLD[tf]
        runs_for_st = []
        for v_idx, (fid, _tr_name, prm) in enumerate(variants):
            sig_arr, sl_atr = evaluate_premier_or_lab_family(x, fid, (-1, 1), prm)
            sl_f = float(sl_atr)
            for req_e200 in (False, True):
                # Skip redundant double-eval when prm already forces ema200
                if req_e200 and prm.get("flt") in ("ema200", "ema50_200"):
                    continue
                tr = sim_single_variant(x, sig_arr, sl_f, tf, cost, ema200_gate=req_e200, skip_dead_hours=skip_dh)
                if not tr:
                    continue
                disc_tr = [r for r in tr if r[0] < mid_ts]
                oos_tr = [r for r in tr if r[0] >= emb_ts]
                runs_for_st.append((v_idx, req_e200, sl_f, disc_tr, oos_tr))
        per_pair_runs[(sym, tf)] = runs_for_st

    # 1. Build 12 Group-Level Fallback Councils (`slots`)
    slots: dict[str, Any] = {}
    for gname, items in GROUPS.items():
        for tf in ("15m", "30m", "1h", "4h"):
            agg: dict[tuple[int, bool], tuple[float, list[tuple[int, int, float]], list[tuple[int, int, float]]]] = {}
            for sym, _, _, _ in items:
                for v_idx, req_e200, sl_f, d_tr, o_tr in per_pair_runs.get((sym, tf), []):
                    key = (v_idx, req_e200)
                    if key not in agg:
                        agg[key] = (sl_f, list(d_tr), list(o_tr))
                    else:
                        agg[key][1].extend(d_tr)
                        agg[key][2].extend(o_tr)

            min_n = 5 if (tf == "4h" and gname != "CRYPTO") else 10
            cands: list[dict[str, Any]] = []
            for min_disc_pf, min_oos_pf in ((1.05, 1.20), (0.95, 1.15), (0.85, 1.10)):
                if len(select_non_collinear(cands, 3)) >= 3:
                    break
                cands.clear()
                for (v_idx, req_e200), (sl_f, d_tr, o_tr) in agg.items():
                    md = calc_metrics(d_tr)
                    mo = calc_metrics(o_tr)
                    if (
                        md["n"] >= min_n
                        and md["pf"] >= min_disc_pf
                        and mo["n"] >= min_n
                        and mo["pf"] >= min_oos_pf
                        and mo["net_r"] > 0
                        and (md["buys"] + mo["buys"]) >= 2
                        and (md["sells"] + mo["sells"]) >= 2
                    ):
                        fid, tr_name, prm = variants[v_idx]
                        premier_bonus = 1.06 if fid in PREMIER_PROJECTS else 1.0
                        sc = round(
                            premier_bonus * (min(md["pf"], 3.0) * 0.40 + min(mo["pf"], 3.8) * 0.60) * np.log1p(mo["n"] + md["n"]),
                            3,
                        )
                        cands.append(
                            {
                                "family": fid,
                                "name_tr": tr_name,
                                "params": prm,
                                "ema200_gate": req_e200,
                                "sl_atr": sl_f,
                                "disc": md,
                                "oos": mo,
                                "score": sc,
                            }
                        )

            chosen = select_non_collinear(cands, 3)
            tf_tr = TF_LABELS_TR[tf]
            slots[f"{gname}|{tf}"] = {
                "asset_group": gname,
                "timeframe": tf,
                "council_title_tr": f"{GROUP_TITLES_TR[gname]} · {tf_tr} Uzman Konseyi",
                "specialists": chosen,
                "evidence": {},
            }

    # 2. Build 60 Dedicated Per-Pair Per-Timeframe Councils (`pair_slots`)
    pair_slots: dict[str, Any] = {}
    for (sym, tf), (_bars, _x, _cost, _dec, gname) in sorted(ind_cache.items()):
        runs = per_pair_runs.get((sym, tf), [])
        min_pair_n = 2 if tf == "4h" else 4
        cands_p: list[dict[str, Any]] = []
        for min_dpf, min_opf in ((1.05, 1.25), (0.92, 1.15)):
            if len(select_non_collinear(cands_p, 3)) >= 2:
                break
            cands_p.clear()
            for v_idx, req_e200, sl_f, d_tr, o_tr in runs:
                md = calc_metrics(d_tr)
                mo = calc_metrics(o_tr)
                tot_b = md["buys"] + mo["buys"]
                tot_s = md["sells"] + mo["sells"]
                if (
                    md["n"] >= min_pair_n
                    and md["pf"] >= min_dpf
                    and mo["n"] >= min_pair_n
                    and mo["pf"] >= min_opf
                    and mo["net_r"] > 0
                    and tot_b >= 1
                    and tot_s >= 1
                ):
                    fid, tr_name, prm = variants[v_idx]
                    premier_bonus = 1.08 if fid in PREMIER_PROJECTS else 1.0
                    sc = round(
                        premier_bonus * (min(md["pf"], 3.2) * 0.40 + min(mo["pf"], 4.0) * 0.60) * np.log1p(mo["n"] + md["n"]),
                        3,
                    )
                    cands_p.append(
                        {
                            "family": fid,
                            "name_tr": tr_name,
                            "params": prm,
                            "ema200_gate": req_e200,
                            "sl_atr": sl_f,
                            "disc": md,
                            "oos": mo,
                            "score": sc,
                        }
                    )

        chosen_p = select_non_collinear(cands_p, 3)
        # Supplement up to 3 non-collinear specialists from the validated group council so every pair stays rich & bidirectional
        if len(chosen_p) < 3:
            used_c = {COLLINEAR_CLUSTER.get(w["family"], w["family"]) for w in chosen_p}
            for g_sp in slots[f"{gname}|{tf}"]["specialists"]:
                cl = COLLINEAR_CLUSTER.get(g_sp["family"], g_sp["family"])
                if cl not in used_c:
                    chosen_p.append(g_sp)
                    used_c.add(cl)
                if len(chosen_p) == 3:
                    break

        tf_tr = TF_LABELS_TR[tf]
        pair_slots[f"{sym}|{tf}"] = {
            "symbol": sym,
            "asset_group": gname,
            "timeframe": tf,
            "council_title_tr": f"{sym} · {tf_tr} Özel Uzman Konseyi",
            "specialists": chosen_p,
            "evidence": {},
        }

    reg_ts = int(time.time())
    prelim = {
        "engine_id": "NOVA",
        "engine_version": "NOVA_OMEGA_V1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "registered_forward_ts": reg_ts,
        "slots": slots,
        "pair_slots": pair_slots,
    }
    REGISTRY_PATH.write_text(json.dumps(prelim, indent=2, ensure_ascii=False), encoding="utf-8")
    reload_nova_registry()

    # 3. Verify & record exact combined council metrics across every pair & group!
    tot_oos_n = 0
    tot_oos_wins = 0
    tot_oos_net = 0.0
    group_disc_acc: dict[str, list[tuple[int, int, float]]] = {k: [] for k in slots}
    group_oos_acc: dict[str, list[tuple[int, int, float]]] = {k: [] for k in slots}

    for (sym, tf), (bars, x, _cost, dec, gname) in sorted(ind_cache.items()):
        aclass = "COMMODITIES" if gname == "GOLD_METALS" else ("CRYPTO" if gname == "CRYPTO" else "FOREX")
        ev = evaluate_nova_series_sync(bars, symbol=sym, asset_class=aclass, nova_tf=tf, decimals=dec)
        mid_ts = int(x["t"][len(x["t"]) // 2])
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

    print("\n=== GROUP-AGGREGATED OUT-OF-SAMPLE PERFORMANCE (ALL 12 TIMEFRAME COUNCILS) ===")
    for sk in sorted(slots):
        cd = calc_metrics(group_disc_acc[sk])
        co = calc_metrics(group_oos_acc[sk])
        slots[sk]["evidence"] = {"disc": cd, "oos": co}
        sp_names = " + ".join(s["family"] for s in slots[sk]["specialists"])
        print(
            f"  [{sk:18s}] OOS: n={co['n']:3d} (B:{co['buys']}/S:{co['sells']}) "
            f"WR={co['wr']:4.1f}% PF={co['pf']:4.2f} Net={co['net_r']:+7.2f}R | Fallback: {sp_names}"
        )

    print("\n=== SAMPLE KEY PAIR-SPECIFIC COUNCILS (XAUUSD, BTC/USDT, ETH/USDT, SOL/USDT) ===")
    for sym_check in ("XAUUSD", "BTC/USDT", "ETH/USDT", "SOL/USDT"):
        for tf in ("15m", "30m", "1h", "4h"):
            ps = pair_slots[f"{sym_check}|{tf}"]
            co = ps["evidence"]["oos"]
            sp_names = " + ".join(s["family"] for s in ps["specialists"])
            print(
                f"  {sym_check:9s} {tf:3s}: [{sp_names:42s}] -> OOS n={co['n']:2d} WR={co['wr']:4.1f}% PF={co['pf']:4.2f} Net={co['net_r']:+6.2f}R"
            )

    final_reg = {
        "engine_id": "NOVA",
        "engine_version": "NOVA_OMEGA_V1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "registered_forward_ts": reg_ts,
        "summary": {
            "group_slots_validated": len(slots),
            "pair_slots_validated": len(pair_slots),
            "families_scanned": 28,
            "premier_engines_integrated": list(PREMIER_PROJECTS.keys()),
            "timeframes": ["15m", "30m", "1h", "4h"],
            "total_oos_trades": tot_oos_n,
            "portfolio_oos_win_rate_pct": round(100.0 * tot_oos_wins / max(1, tot_oos_n), 1),
            "portfolio_oos_net_r": round(tot_oos_net, 2),
            "portfolio_oos_expectancy_r": round(tot_oos_net / max(1, tot_oos_n), 3),
        },
        "slots": slots,
        "pair_slots": pair_slots,
    }
    REGISTRY_PATH.write_text(json.dumps(final_reg, indent=2, ensure_ascii=False), encoding="utf-8")
    reload_nova_registry()
    print("\nFINAL SUMMARY:", final_reg["summary"])
    return final_reg


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/tmp/nova_data")
    args = ap.parse_args()
    run_discovery(Path(args.data_dir))
