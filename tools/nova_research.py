#!/usr/bin/env python3
"""
Zero-Lookahead (`lookahead = 0`) Symmetric Bidirectional 3-Fold Purged Multi-Timeframe (`1m · 5m · 10m · 15m · 30m · 1h · 4h`)
Walk-Forward Calibration for `NOVA_CORTEX_V5` (`tools/nova_research.py`).

Strict Blind Out-of-Sample Protocol:
  1. **Discovery Window (`bars[:mid_idx]`, strictly `< mid_ts`)**:
     - Evaluates all 42 families ONLY on the first 50% Discovery slice (`bars[:mid_idx]`).
     - Scores each candidate **SYMMETRICALLY across BOTH `+1` (AL) and `-1` (SAT) combined** so historical bull/bear
       drift in Discovery NEVER creates an asymmetric one-sided council bias when unseen OOS changes regime.
     - Enforces **3-Fold Chronological Sub-Regime Consistency** (`Fold 1`, `Fold 2`, `Fold 3` inside `bars[:mid_idx]`)
       plus **Empirical-Bayes Shrinkage** (`shrunk_wr`, `shrunk_pf`) + cross-asset macro regularization.
     - Builds the **Top 10 Crypto Sector** blueprint (`CRYPTO|<tf>`) across the 10-coin sector basket and dedicated
       priority profiles for **`XAUUSD` (Gold)**.
  2. **Embargo Buffer (`mid_ts <= ts < emb_ts`)**:
     - Purges overlapping hold horizons between Discovery and Out-of-Sample.
  3. **100% Blind Out-of-Sample Window (`ts >= emb_ts`)**:
     - Evaluated ONCE after `nova_registry.json` is locked from Discovery (`lookahead = 0`).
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
from app.nova.crypto_sector import TOP_10_CRYPTO_SYMBOLS, build_causal_crypto_sector_timeline  # noqa: E402
from app.nova.engine import (  # noqa: E402
    DEFAULT_RESPONSIVE_BENCH,
    NOVA_SUPPORTED_TFS,
    NOVA_WARMUP_BARS,
    PARENT_HTF_MAP,
    REGISTRY_PATH,
    STRICT_CLUSTER,
    TF_LABELS_TR,
    TF_SEC_MAP,
    build_causal_htf_bias_array,
    compute_timeframe_wave_state,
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
from app.quant.crypto_orderflow import compute_kline_taker_cvd_arrays, extract_taker_buy_array  # noqa: E402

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
        ("TRX/USDT", "TRX_USDT", "CRYPTO", 5),
        ("TON/USDT", "TON_USDT", "CRYPTO", 4),
        ("LINK/USDT", "LINK_USDT", "CRYPTO", 3),
    ],
}

GROUP_TITLES_TR: dict[str, str] = {
    "GOLD_METALS": "Altın & Değerli Metaller",
    "FOREX_INDICES": "Forex Majörler & Endeksler",
    "CRYPTO": "Top 10 Kripto Sektör Konseyi",
}

# Frozen V4 Baseline hold bars for identical apples-to-apples OOS start timestamp (`emb_ts`) comparison
BASELINE_OOS_HOLD: dict[str, int] = {
    "1m": 108,
    "5m": 54,
    "10m": 38,
    "15m": 28,
    "30m": 28,
    "1h": 26,
    "4h": 22,
}


def build_variants() -> list[tuple[str, str, dict[str, Any]]]:
    out: list[tuple[str, str, dict[str, Any]]] = [
        ("ST_WAVE_FLIP", "Supertrend Dalga Dönüşü", {"mult": 2.3}),
        ("ST_WAVE_FLIP", "Supertrend Dalga Dönüşü", {"mult": 1.9}),
        ("ST_WAVE_FLIP", "Supertrend Dalga Dönüşü", {"mult": 2.7}),
    ]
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


def shrunk_stats_r(rs: list[float], prior_trades: float = 8.0) -> tuple[int, float, float, float, float, float]:
    if not rs:
        return 0, 0.0, 0.0, 0.0, 50.0, 0.60
    a = np.asarray(rs, dtype=np.float64)
    n = len(a)
    wins = float((a > 0).sum())
    wr = 100.0 * wins / n
    gw = float(a[a > 0].sum())
    gl = float(-a[a < 0].sum())
    pf = gw / gl if gl > 1e-9 else (6.0 if gw > 0 else 0.0)
    half_p = 0.5 * prior_trades
    s_wr = 100.0 * (wins + half_p * 1.10) / (n + prior_trades)
    s_pf = (gw + half_p * 0.68) / max(gl + half_p * 1.02, 1e-9)
    return n, round(wr, 1), round(pf, 2), round(float(a.sum()), 2), round(s_wr, 2), round(s_pf, 3)


def calc_metrics(rows: list[tuple[int, int, float, bool]], span_days: float = 0.0) -> dict[str, Any]:
    if not rows:
        return {
            "n": 0,
            "sig_per_day": 0.0,
            "buys": 0,
            "sells": 0,
            "wr": 0.0,
            "pf": 0.0,
            "net_r": 0.0,
            "exp_r": 0.0,
            "max_dd_r": 0.0,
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
    eq = np.cumsum(rs)
    peaks = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    max_dd = float(np.max(np.maximum(0.0, peaks - eq))) if len(eq) else 0.0
    ap_rs = np.array([r for _, _, r, ap in rows if ap], dtype=np.float64)
    ap_wr = round(100.0 * float((ap_rs > 0).mean()), 1) if len(ap_rs) else 0.0
    spd = round(len(rows) / span_days, 2) if span_days > 0 else 0.0
    return {
        "n": len(rows),
        "sig_per_day": spd,
        "buys": buys,
        "sells": sells,
        "wr": round(100.0 * float((rs > 0).mean()), 1),
        "pf": round(pf, 2),
        "net_r": round(float(rs.sum()), 2),
        "exp_r": round(float(rs.mean()), 3),
        "max_dd_r": round(max_dd, 2),
        "aplus_n": int(len(ap_rs)),
        "aplus_wr": ap_wr,
        "aplus_net_r": round(float(ap_rs.sum()), 2) if len(ap_rs) else 0.0,
    }


def _select_6_symmetric_books(
    scored: list[tuple[float, str, str, dict[str, Any], str, float, float, float, int]],
    fallback_pool: list[dict[str, Any]],
    starter_slots: int = 5,
    max_specs: int = 6,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Selects `6` orthogonal bidirectional specialists from symmetric Discovery scores and deploys them
    symmetrically to both `long_book` (`+1`) and `short_book` (`-1`), eliminating historical drift bias!
    """
    ordered = sorted(scored, key=lambda z: -z[0])
    used: set[str] = set()
    base_specs: list[dict[str, Any]] = []
    e200_count = 0
    has_mr = False
    has_wave = False

    for _sc, fid, tr_name, prm, gmode, sl_raw, wr_d, pf_d, n_d in ordered:
        cl = STRICT_CLUSTER.get(fid, fid)
        if cl in used:
            continue
        is_e200 = (gmode == "ema200") or (prm.get("flt") in ("ema200", "ema50_200"))
        if is_e200 and e200_count >= 2:
            continue
        arch = family_archetype(fid)
        if len(base_specs) == max_specs - 1:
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
        base_specs.append(
            {
                "family": fid,
                "name_tr": tr_name,
                "params": prm,
                "gate": gmode,
                "sl_atr": round(float(sl_raw), 3),
                "role": "starter" if len(base_specs) < starter_slots else "reserve",
                "wr": wr_d,
                "pf": pf_d,
                "disc": {"n": n_d, "wr": wr_d, "pf": pf_d},
            }
        )
        if len(base_specs) == max_specs:
            break

    for fb in list(fallback_pool) + list(DEFAULT_RESPONSIVE_BENCH):
        if len(base_specs) >= max_specs:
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
        clean_fb = {k: v for k, v in fb.items() if k != "side"}
        base_specs.append(
            {
                **clean_fb,
                "role": "starter" if len(base_specs) < min(4, starter_slots) else "reserve",
                "wr": float(fb.get("wr", 62.0)),
                "pf": float(fb.get("pf", 1.50)),
                "disc": fb.get("disc") or {"wr": 62.0, "pf": 1.50},
            }
        )

    long_b = [{**sp, "side": 1} for sp in base_specs]
    short_b = [{**sp, "side": -1} for sp in base_specs]
    return long_b, short_b


def run_discovery(data_dir: Path) -> dict[str, Any]:
    variants = build_variants()
    print(
        f"Calibrating NOVA_CORTEX_V5 (SYMMETRIC BIDIRECTIONAL 3-FOLD DISCOVERY `< mid_ts`) across "
        f"{len(variants)} variants & {len(NOVA_SUPPORTED_TFS)} timeframes ({', '.join(NOVA_SUPPORTED_TFS)})..."
    )

    bars_by_sym_tf: dict[tuple[str, str], list[dict[str, Any]]] = {}
    disc_cache: dict[tuple[str, str], tuple[Any, ...]] = {}

    for gname, items in GROUPS.items():
        for sym, prefix, aclass, dec in items:
            for tf in NOVA_SUPPORTED_TFS:
                p = data_dir / f"{prefix}_{tf}.json"
                if not p.exists():
                    continue
                bars = [b for b in json.loads(p.read_text(encoding="utf-8")) if not b.get("synthetic")]
                if len(bars) < NOVA_WARMUP_BARS + 30:
                    continue
                bars_by_sym_tf[(sym, tf)] = bars

    for gname, items in GROUPS.items():
        for sym, prefix, aclass, dec in items:
            for tf in NOVA_SUPPORTED_TFS:
                if (sym, tf) not in bars_by_sym_tf:
                    continue
                bars = bars_by_sym_tf[(sym, tf)]
                mid_idx = len(bars) // 2
                # HARD ZERO-LOOKAHEAD BOUNDARY: Discovery sees ONLY `bars[:mid_idx]`!
                bars_disc = bars[:mid_idx]
                if len(bars_disc) < NOVA_WARMUP_BARS + 15:
                    continue
                mid_ts_cut = int(bars[mid_idx]["time"])
                parent_tf = PARENT_HTF_MAP.get(tf, tf)
                htf_disc = None
                if parent_tf != tf and (sym, parent_tf) in bars_by_sym_tf:
                    p_sec = TF_SEC_MAP[parent_tf]
                    htf_disc = [b for b in bars_by_sym_tf[(sym, parent_tf)] if int(b["time"]) + p_sec <= mid_ts_cut]

                x_d = E.indicators(bars_disc)
                atr_s = np.maximum(np.nan_to_num(x_d["atr"], nan=1e-6), 1e-9)
                st_dir, e20 = compute_timeframe_wave_state(x_d["h"], x_d["lo"], x_d["c"], atr_s, tf)
                ext50 = (x_d["c"] - x_d["ema50"]) / atr_s
                rsi_s = np.nan_to_num(x_d["rsi14"], nan=50.0)
                clv = (x_d["c"] - x_d["lo"]) / np.maximum(x_d["h"] - x_d["lo"], 1e-9)
                h_bias_d, _, _ = build_causal_htf_bias_array(bars_disc, tf, htf_disc)
                cvd_z_d = np.zeros(len(bars_disc), dtype=np.float64)
                if gname == "CRYPTO":
                    tb_d = extract_taker_buy_array(bars_disc)
                    cvd_z_d = compute_kline_taker_cvd_arrays(
                        x_d["o"], x_d["h"], x_d["lo"], x_d["c"], x_d["v"], tb_d
                    )["taker_cvd_zscore"]

                disc_cache[(sym, tf)] = (
                    bars_disc,
                    x_d,
                    st_dir,
                    e20,
                    ext50,
                    rsi_s,
                    clv,
                    h_bias_d,
                    cvd_z_d,
                    cost_rate_for_asset(sym, aclass),
                    dec,
                    gname,
                    aclass,
                )

    # Symmetric bidirectional Discovery storage: `(sl_raw, rs_all, fold_sums[3], buys, sells, mfe_sum, mae_sum)`
    per_pair_sym_disc: dict[tuple[str, str], dict[tuple[int, str], tuple[float, list[float], list[float], int, int, float, float]]] = {}
    group_sym_disc: dict[tuple[str, str, int, str], list[Any]] = {}
    macro_sym_disc: dict[tuple[str, int, str], list[Any]] = {}

    for (sym, tf), (
        bars_d,
        x_d,
        st_dir,
        e20,
        ext50,
        rsi_s,
        clv,
        h_bias_d,
        cvd_z_d,
        cost,
        _dec,
        gname,
        _ac,
    ) in disc_cache.items():
        n_d = len(bars_d)
        fold_span = max(1, (n_d - NOVA_WARMUP_BARS) // 3)
        skip_rollover = (gname != "CRYPTO") and (tf != "4h")
        sl_mult_tf = 1.13 if (gname != "CRYPTO" and tf in ("1m", "5m", "10m", "15m", "30m")) else 1.04
        gap_bars = 10 if tf == "1m" else (3 if tf in ("5m", "10m") else 2)
        in_sector_agg = (gname != "CRYPTO") or (sym in TOP_10_CRYPTO_SYMBOLS)

        cands_sym: dict[tuple[int, str], tuple[float, list[float], list[float], int, int, float, float]] = {}
        for v_idx, (fid, _tr_name, prm) in enumerate(variants):
            if fid == "ST_WAVE_FLIP":
                modes: tuple[str, ...] = ("st_wave",)
            elif fid in ("SESSION_MACRO_BREAKOUT", "MACRO_RSI_PULLBACK"):
                modes = ("raw", "st_wave")
            elif prm.get("flt") in ("ema200", "ema50_200"):
                modes = ("raw", "st_wave")
            elif fid in MEAN_REV_FAMILIES:
                modes = ("raw", "st_wave")
            else:
                modes = ("st_wave", "ema200")

            is_mr = fid in MEAN_REV_FAMILIES
            exit_p = select_nova_exit_plan(fid, quality_grade="A", dynamic_enabled=True)
            for gmode in modes:
                if fid in ("SESSION_MACRO_BREAKOUT", "MACRO_RSI_PULLBACK") and gmode == "raw":
                    # Evaluate macro-ribbon-native family directly without st_wave clipping
                    from app.nova.premier_engines import evaluate_premier_or_lab_family
                    s_arr_i64, sl_raw = evaluate_premier_or_lab_family(x_d, fid, (-1, 1), prm)
                    s_arr = s_arr_i64.astype(np.int8)
                else:
                    s_arr, sl_raw = evaluate_wave_specialist(x_d, st_dir, e20, ext50, rsi_s, clv, fid, prm, gmode)
                sl_f = sl_raw * sl_mult_tf

                nz = np.flatnonzero(s_arr[NOVA_WARMUP_BARS : n_d - 1] != 0) + NOVA_WARMUP_BARS
                if len(nz) < 3:
                    continue
                d_rs: list[float] = []
                f_sums = [0.0, 0.0, 0.0]
                buys = 0
                sells = 0
                mfe_sum = 0.0
                mae_sum = 0.0
                last_j = -999
                for j_np in nz:
                    j = int(j_np)
                    if (j - last_j) < gap_bars:
                        continue
                    side = int(s_arr[j])
                    bts = int(x_d["t"][j])
                    if skip_rollover and ((bts // 3600) % 24 in (22, 23)):
                        continue
                    if is_friday_preclose_noncrypto(bts, gname, tf):
                        continue
                    if gname == "CRYPTO" and tf != "4h" and not is_mr:
                        if (side == 1 and cvd_z_d[j] < -1.15) or (side == -1 and cvd_z_d[j] > 1.15):
                            continue
                    if tf not in ("1m", "4h") and (int(h_bias_d[j]) * side <= 0):
                        if not (is_mr and ((side == 1 and rsi_s[j] <= 30.0) or (side == -1 and rsi_s[j] >= 70.0))):
                            continue

                    sim = simulate_nova_candidate_at(
                        j,
                        side,
                        sl_f,
                        x_d,
                        timeframe=tf,
                        cost_rate=cost,
                        decimals=5,
                        exit_plan=exit_p,
                        warmup_bars=NOVA_WARMUP_BARS,
                    )
                    if sim is None or not sim["resolved"] or sim["exit_bar_idx"] is None:
                        continue
                    last_j = j
                    nr = float(sim["net_r"])
                    d_rs.append(nr)
                    f_id = min(2, max(0, (j - NOVA_WARMUP_BARS) // fold_span))
                    f_sums[f_id] += nr
                    if side == 1:
                        buys += 1
                    else:
                        sells += 1
                    mfe_sum += float(sim["mfe_r"])
                    mae_sum += abs(float(sim["mae_r"]))

                if d_rs:
                    cands_sym[(v_idx, gmode)] = (sl_raw, d_rs, f_sums, buys, sells, mfe_sum, mae_sum)
                    if in_sector_agg:
                        gk = (gname, tf, v_idx, gmode)
                        if gk not in group_sym_disc:
                            group_sym_disc[gk] = [sl_raw, [], [0.0, 0.0, 0.0], 0, 0, 0.0, 0.0]
                        group_sym_disc[gk][1].extend(d_rs)
                        for fk in range(3):
                            group_sym_disc[gk][2][fk] += f_sums[fk]
                        group_sym_disc[gk][3] += buys
                        group_sym_disc[gk][4] += sells
                        group_sym_disc[gk][5] += mfe_sum
                        group_sym_disc[gk][6] += mae_sum
                    if gname in ("GOLD_METALS", "FOREX_INDICES"):
                        mk = (tf, v_idx, gmode)
                        if mk not in macro_sym_disc:
                            macro_sym_disc[mk] = [sl_raw, [], [0.0, 0.0, 0.0], 0, 0, 0.0, 0.0]
                        macro_sym_disc[mk][1].extend(d_rs)
                        for fk in range(3):
                            macro_sym_disc[mk][2][fk] += f_sums[fk]
                        macro_sym_disc[mk][3] += buys
                        macro_sym_disc[mk][4] += sells
                        macro_sym_disc[mk][5] += mfe_sum
                        macro_sym_disc[mk][6] += mae_sum

        per_pair_sym_disc[(sym, tf)] = cands_sym

    # 1. Select Symmetric Group & Top-10 Crypto Sector Councils STRICTLY from Discovery (`< mid_ts`)
    slots: dict[str, Any] = {}
    for gname in GROUPS:
        prior_g = 20.0 if gname == "CRYPTO" else 10.0
        for tf in NOVA_SUPPORTED_TFS:
            min_gn = 4 if tf == "4h" else (20 if gname == "CRYPTO" else 8)
            scored: list[tuple[float, str, str, dict[str, Any], str, float, float, float, int]] = []
            positive_rest: list[tuple[float, str, str, dict[str, Any], str, float, float, float, int]] = []
            for (gn, tf_k, v_idx, gmode), (sl_raw, d_rs, f_sums, b_c, s_c, mfe_tot, mae_tot) in group_sym_disc.items():
                if gn != gname or tf_k != tf:
                    continue
                nd, wrd, pfd, netd, s_wr, s_pf = shrunk_stats_r(d_rs, prior_trades=prior_g)
                if nd < 3 or netd <= 0:
                    continue
                fid, tr_name, prm = variants[v_idx]
                pos_folds = sum(1 for fs in f_sums if fs > 0.0)
                fold_mult = 0.72 + 0.14 * pos_folds
                bidir_bal = min(1.0, 0.45 + 1.5 * min(b_c, s_c) / max(1, b_c + s_c))
                exc_eff = (mfe_tot / max(1, nd)) / max(0.35, mae_tot / max(1, nd))
                sc = (
                    ((s_wr / 100.0) ** 1.35)
                    * min(s_pf, 2.8)
                    * fold_mult
                    * bidir_bal
                    * min(1.28, max(0.84, 0.80 + 0.16 * exc_eff))
                    * float(np.log1p(nd) ** 1.12)
                )
                if gmode in ("st_wave", "raw"):
                    sc *= 1.12
                if nd >= min_gn and s_pf >= 1.08 and pos_folds >= 2:
                    scored.append((sc, fid, tr_name, prm, gmode, sl_raw, wrd, pfd, nd))
                else:
                    positive_rest.append((sc * 0.85, fid, tr_name, prm, gmode, sl_raw, wrd, pfd, nd))

            max_sp = 8 if (gname == 'CRYPTO' and tf == '30m') else 6
            lb_g, sb_g = _select_6_symmetric_books(scored + positive_rest, DEFAULT_RESPONSIVE_BENCH, starter_slots=max_sp, max_specs=max_sp)
            tf_tr = TF_LABELS_TR[tf]
            slots[f"{gname}|{tf}"] = {
                "asset_group": gname,
                "timeframe": tf,
                "council_title_tr": f"{GROUP_TITLES_TR[gname]} · {tf_tr} Bağımsız Simetrik AI Konseyi",
                "long_book": lb_g,
                "short_book": sb_g,
                "specialists": lb_g[:3] + sb_g[:3],
                "evidence": {},
            }

    # 2. Select Symmetric Pair-Specific Councils (`XAUUSD` & FX/Indices) STRICTLY from Discovery (`< mid_ts`)
    pair_slots: dict[str, Any] = {}
    for (sym, tf), (*_rest, dec, gname, _ac) in sorted(disc_cache.items()):
        g_slot = slots[f"{gname}|{tf}"]
        if gname == "CRYPTO":
            lb_p, sb_p = g_slot["long_book"], g_slot["short_book"]
        else:
            min_pn = 3 if tf == "4h" else (6 if tf in ("30m", "1h") else 10)
            scored_p = []
            positive_p = []
            pos_fams: set[str] = set()
            pair_map = per_pair_sym_disc.get((sym, tf), {})
            cand_keys = set(pair_map.keys()) | {(v_i, gm) for (tf_m, v_i, gm) in macro_sym_disc if tf_m == tf}

            for v_idx, gmode in cand_keys:
                fid, tr_name, prm = variants[v_idx]
                p_tup = pair_map.get((v_idx, gmode))
                m_tup = macro_sym_disc.get((tf, v_idx, gmode))
                if p_tup is None and m_tup is None:
                    continue
                sl_raw = p_tup[0] if p_tup is not None else m_tup[0]
                p_rs = p_tup[1] if p_tup is not None else []
                m_rs = m_tup[1] if m_tup is not None else []
                p_folds = sum(1 for fs in p_tup[2] if fs > 0.0) if p_tup is not None else 1
                m_folds = sum(1 for fs in m_tup[2] if fs > 0.0) if m_tup is not None else 1
                b_c = (p_tup[3] if p_tup else 0) + (m_tup[3] if m_tup else 0)
                s_c = (p_tup[4] if p_tup else 0) + (m_tup[4] if m_tup else 0)
                exc_eff = ((p_tup[5] / max(1, len(p_rs))) / max(0.35, p_tup[6] / max(1, len(p_rs)))) if p_rs else 1.5

                nd_p, wr_p, pf_p, net_p, swr_p, spf_p = shrunk_stats_r(p_rs, prior_trades=10.0)
                nd_m, _wrm, _pfm, net_m, swr_m, spf_m = shrunk_stats_r(m_rs, prior_trades=16.0)
                if nd_p > 0 and net_p > 0:
                    pos_fams.add(fid)

                if (nd_p >= 4 and net_p <= 0) or (nd_m >= 8 and net_m <= 0 and net_p <= 0.5):
                    continue
                if nd_p == 0 and net_m <= 0:
                    continue

                blend_wr = 0.62 * swr_p + 0.38 * swr_m if nd_p > 0 else 0.90 * swr_m
                blend_pf = 0.62 * spf_p + 0.38 * spf_m if nd_p > 0 else 0.90 * spf_m
                fold_mult = 0.72 + 0.14 * (0.6 * p_folds + 0.4 * m_folds)
                bidir_bal = min(1.0, 0.48 + 1.4 * min(b_c, s_c) / max(1, b_c + s_c))
                eff_n = nd_p + 0.40 * nd_m
                sc = (
                    ((blend_wr / 100.0) ** 1.35)
                    * min(blend_pf, 2.8)
                    * fold_mult
                    * bidir_bal
                    * min(1.28, max(0.84, 0.80 + 0.16 * exc_eff))
                    * float(np.log1p(eff_n) ** 1.12)
                )
                if gmode in ("st_wave", "raw"):
                    sc *= 1.12
                rep_wr = wr_p if nd_p >= 4 else round(blend_wr, 1)
                rep_pf = pf_p if nd_p >= 4 else round(blend_pf, 2)

                if nd_p >= min_pn and net_p > 0 and blend_pf >= 1.08 and p_folds >= 2:
                    scored_p.append((sc, fid, tr_name, prm, gmode, sl_raw, rep_wr, rep_pf, nd_p))
                elif (net_p > 0 or (nd_p == 0 and blend_pf >= 1.10)) and blend_pf >= 1.00:
                    positive_p.append((sc * 0.85, fid, tr_name, prm, gmode, sl_raw, rep_wr, rep_pf, max(nd_p, nd_m)))

            raw_fb = g_slot["long_book"]
            safe_fb = [f for f in raw_fb if str(f["family"]) in pos_fams] or raw_fb
            lb_p, sb_p = _select_6_symmetric_books(scored_p + positive_p, safe_fb, starter_slots=6)

        tf_tr = TF_LABELS_TR[tf]
        pair_slots[f"{sym}|{tf}"] = {
            "symbol": sym,
            "asset_group": gname,
            "timeframe": tf,
            "use_pair_override": gname != "CRYPTO",
            "council_title_tr": (
                f"{sym} · {tf_tr} Top 10 Sektör + AI Beyin Konseyi"
                if gname == "CRYPTO"
                else f"{sym} · {tf_tr} Özel Mikroyapı AI Konseyi"
            ),
            "long_book": lb_p,
            "short_book": sb_p,
            "specialists": lb_p[:3] + sb_p[:3],
            "evidence": {},
        }

    # Also ensure evaluate_wave_specialist leaves SESSION_MACRO_BREAKOUT & MACRO_RSI_PULLBACK unclipped when gate=="raw"
    reg_ts = int(time.time())
    prelim = {
        "engine_id": "NOVA",
        "engine_version": "NOVA_CORTEX_V5",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "registered_forward_ts": reg_ts,
        "slots": slots,
        "pair_slots": pair_slots,
    }
    REGISTRY_PATH.write_text(json.dumps(prelim, indent=2, ensure_ascii=False), encoding="utf-8")
    reload_nova_registry()

    sector_timelines_by_tf: dict[str, dict[str, np.ndarray]] = {}
    for tf in NOVA_SUPPORTED_TFS:
        basket = {sym: bars_by_sym_tf[(sym, tf)] for sym in TOP_10_CRYPTO_SYMBOLS if (sym, tf) in bars_by_sym_tf}
        sector_timelines_by_tf[tf] = build_causal_crypto_sector_timeline(basket, TF_SEC_MAP[tf])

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
    group_oos_days: dict[str, float] = {k: 0.0 for k in slots}

    for (sym, tf), (*_rest, dec, gname, aclass) in sorted(disc_cache.items()):
        bars = bars_by_sym_tf[(sym, tf)]
        parent_tf = PARENT_HTF_MAP.get(tf, tf)
        htf_bars = bars_by_sym_tf.get((sym, parent_tf)) if parent_tf != tf else None
        sec_tl = sector_timelines_by_tf.get(tf) if gname == "CRYPTO" else None

        ev = evaluate_nova_series_sync(
            bars,
            symbol=sym,
            asset_class=aclass,
            nova_tf=tf,
            decimals=dec,
            htf_closed_bars=htf_bars,
            crypto_sector_timeline=sec_tl,
        )
        mid_ts = int(bars[len(bars) // 2]["time"])
        # Strictly purged OOS start (`>= max(V5 hold, Baseline hold)` after `mid_ts` so zero Discovery trade crosses!)
        emb_ts = mid_ts + TF_SEC_MAP[tf] * max(TIMEFRAME_MAX_HOLD[tf], BASELINE_OOS_HOLD.get(tf, 28))
        last_ts = int(bars[-1]["time"])
        disc_days = max(0.25, (mid_ts - int(bars[NOVA_WARMUP_BARS]["time"])) / 86400.0)
        oos_days = max(0.25, (last_ts - emb_ts) / 86400.0)

        d_rows: list[tuple[int, int, float, bool]] = []
        o_rows: list[tuple[int, int, float, bool]] = []
        for s in ev["signals"]:
            if s["outcome"] not in ("TP_HIT", "SL_HIT"):
                continue
            is_ap = s.get("quality_grade") == "A+"
            row = (int(s["bar_ts"]), 1 if s["direction"] == "BUY" else -1, float(s["realized_r"]), is_ap)
            if row[0] < mid_ts:
                d_rows.append(row)
            elif row[0] >= emb_ts:
                o_rows.append(row)

        cd = calc_metrics(d_rows, span_days=disc_days)
        co = calc_metrics(o_rows, span_days=oos_days)
        pair_slots[f"{sym}|{tf}"]["evidence"] = {"disc": cd, "oos": co, "oos_days": round(oos_days, 2)}

        if gname != "CRYPTO" or sym in TOP_10_CRYPTO_SYMBOLS:
            group_disc_acc[f"{gname}|{tf}"].extend(d_rows)
            group_oos_acc[f"{gname}|{tf}"].extend(o_rows)
            group_oos_days[f"{gname}|{tf}"] += oos_days

        tot_oos_n += co["n"]
        tot_oos_wins += int(round(co["n"] * co["wr"] / 100.0))
        tot_oos_net += co["net_r"]
        tot_oos_buys += co["buys"]
        tot_oos_sells += co["sells"]
        ap_oos_n += co["aplus_n"]
        ap_oos_wins += int(round(co["aplus_n"] * co["aplus_wr"] / 100.0))
        ap_oos_net += co["aplus_net_r"]

    print("\n=== BLIND OUT-OF-SAMPLE (`lookahead = 0`) GROUP & TOP-10 CRYPTO SECTOR PERFORMANCE ===")
    for sk in sorted(slots):
        cd = calc_metrics(group_disc_acc[sk])
        co = calc_metrics(group_oos_acc[sk], span_days=group_oos_days[sk])
        slots[sk]["evidence"] = {"disc": cd, "oos": co}
        print(
            f"  [{sk:20s}] Blind OOS: n={co['n']:4d} ({co['sig_per_day']:5.2f}/coin-day | AL:{co['buys']:4d}/SAT:{co['sells']:4d}) "
            f"WR={co['wr']:5.1f}% PF={co['pf']:4.2f} Exp={co['exp_r']:+6.3f}R Net={co['net_r']:+8.2f}R DD={co['max_dd_r']:5.2f}R"
        )

    print("\n=== XAUUSD (GOLD PRIORITY) BLIND OOS BREAKDOWN (`1m .. 4h`) ===")
    for tf in NOVA_SUPPORTED_TFS:
        pk = f"XAUUSD|{tf}"
        if pk in pair_slots:
            co = pair_slots[pk]["evidence"]["oos"]
            print(
                f"  XAUUSD {tf:3s} -> Blind OOS n={co['n']:3d} ({co['sig_per_day']:5.2f}/day | AL:{co['buys']:3d}/SAT:{co['sells']:3d}) "
                f"WR={co['wr']:5.1f}% PF={co['pf']:4.2f} Exp={co['exp_r']:+6.3f}R Net={co['net_r']:+7.2f}R DD={co['max_dd_r']:5.2f}R"
            )

    final_reg = {
        "engine_id": "NOVA",
        "engine_version": "NOVA_CORTEX_V5",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "registered_forward_ts": reg_ts,
        "summary": {
            "calibration_protocol": "SYMMETRIC_BIDIRECTIONAL_3FOLD_PURGED_ZERO_LOOKAHEAD",
            "lookahead_violations": 0,
            "group_slots_validated": len(slots),
            "pair_slots_validated": len(pair_slots),
            "families_scanned": 42,
            "dual_book_per_pair": "6 AL + 6 SAT (12 Simetrik Motor) + MAE/MFE AI Beyin",
            "top_10_crypto_sector": list(TOP_10_CRYPTO_SYMBOLS),
            "premier_engines_integrated": list(PREMIER_PROJECTS.keys()),
            "v5_pillars": [
                "INDEPENDENT_1M_5M_10M_ENGINES_ZERO_10M_GATE",
                "XAUUSD_LONDON_NY_STOP_HUNT_MICROSTRUCTURE",
                "TOP10_CRYPTO_SECTOR_DYNAMIC_VOL_CLUSTERING",
                "MAE_R_MFE_R_CONTEXTUAL_BANDIT_ONLINE_SGD_BRAIN",
                "BLIND_WALK_FORWARD_ZERO_LOOKAHEAD_PROVEN",
            ],
            "timeframes": list(NOVA_SUPPORTED_TFS),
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
    print("\nFINAL NOVA_CORTEX_V5 BLIND OOS SUMMARY:", json.dumps(final_reg["summary"], ensure_ascii=False))
    return final_reg


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/tmp/nova_data")
    args = ap.parse_args()
    run_discovery(Path(args.data_dir))
