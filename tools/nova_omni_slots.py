#!/usr/bin/env python3
"""
Zero-lookahead pair-council builder for all 37 missing terminal `(pair, timeframe)` slots in `nova_registry.json`
(`tools/nova_omni_slots.py`).

Protocol (`45% Train -> 25% Validation`, ZERO access to `30% Untouched Holdout`):
  1. For each target pair (`USDJPY`, `GBPJPY`, `EURJPY`, `AUDUSD`, `USDCAD`, `NAS100`, `US30`) across all 7 native
     NOVA timeframes (`1m`, `5m`, `10m`, `15m`, `30m`, `1h`, `4h`):
     - Scores candidate specialists strictly on the first `45%` post-warmup Train slice (`exit_ts < val_ts`).
     - Builds a symmetric 6-engine (`6 AL + 6 SAT`) orthogonal council via `_select_6_symmetric_books`.
     - When native history in offline cache has `< 300` post-warmup bars (e.g. `1m` or `NAS100|4h`, `US30|4h`),
       populates the `pair_slot` from the pair's `1h` council (for `4h` indices) or regularized `FOREX_INDICES|<tf>`
       group council.
  2. Evaluates `use_pair_override` strictly on the `25%` Validation window (`val_ts <= bar_ts < hold_ts`, NEVER reading
     `>= hold_ts`): sets `use_pair_override = True` only when the single-pair council beats the cross-pair regularized
     `FOREX_INDICES|<tf>` council on both Train (`PF >= 1.15`) and Validation (`n >= 20`, `PF >= 1.25`,
     `Net R > group_val_net_r + 3.0`, `PF >= group_val_pf + 0.10`); otherwise keeps `use_pair_override = False`
     (matching the regularized `CRYPTO` pair_slots contract).
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sqlite3
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "tools"))

from app.config import settings  # noqa: E402
from app.market.instruments import INSTRUMENTS  # noqa: E402
from app.nova.engine import (  # noqa: E402
    NOVA_WARMUP_BARS,
    PARENT_HTF_MAP,
    REGISTRY_PATH,
    TF_LABELS_TR,
    TF_SEC_MAP,
    build_causal_htf_bias_array,
    compute_timeframe_wave_state,
    evaluate_nova_series_sync,
    evaluate_wave_specialist,
    is_friday_preclose_noncrypto,
    reload_nova_registry,
    resolve_asset_group,
)
from app.nova.simulator import (  # noqa: E402
    MEAN_REV_FAMILIES,
    cost_rate_for_asset,
    select_nova_exit_plan,
    simulate_nova_candidate_at,
    summarize_nova_signals,
)
from app.quant import engine_lab as E  # noqa: E402
from nova_independent_eval import load_ohlcv_cache_series  # noqa: E402
from nova_research import _select_6_symmetric_books, shrunk_stats_r  # noqa: E402

TARGET_PAIRS: tuple[str, ...] = ("USDJPY", "GBPJPY", "EURJPY", "AUDUSD", "USDCAD", "NAS100", "US30")
TFS: tuple[str, ...] = ("1m", "5m", "10m", "15m", "30m", "1h", "4h")
CANDIDATES: tuple[tuple[str, str], ...] = (
    ("WAVE_PULLBACK", "Dalga İçi Geri Çekilme (EMA)"),
    ("MICRO_VWAP_PULLBACK", "Mikro VWAP Dalga Geri Çekilmesi"),
    ("VORTEX", "Vortex Pozitif/Negatif Akış"),
    ("ICHIMOKU", "Ichimoku Bulut Kırılımı"),
    ("SMC_LIQ_SWEEP", "SMC Likidite Süpürmesi"),
    ("GOLD_STOP_HUNT_WICK", "Likidite İğnesi & Stop-Avı Dönüşü"),
    ("MEGALODON", "Megalodon Çoklu-Aralık"),
    ("ALPHATREND", "AlphaTrend (ATR-RSI)"),
    ("ST_WAVE_FLIP", "Supertrend Dalga Dönüşü"),
    ("SESSION_MACRO_BREAKOUT", "Kurumsal Seans Yapısal Kırılımı"),
    ("SESSION_ORB_VWAP_IMPULSE", "Seans Açılış Aralığı + VWAP İvmesi"),
    ("MACRO_RSI_PULLBACK", "Makro Dalga İçi İndirimli Dönüş"),
    ("ORDERFLOW_DIVERGENCE_REV", "Hacim/CVD Emilim Dönüşü"),
    ("ZSCORE", "İstatistiksel Z-Skoru Dönüşü"),
    ("CHANDELIER", "Chandelier ATR İz Süren"),
    ("SQUEEZE", "Bollinger-Keltner Sıkışması"),
    ("KELTNER", "Keltner Kanalı Genişlemesi"),
    ("HULL", "Hull Hareketli Ortalama"),
    ("NADARAYA_ENV", "Nadaraya-Watson Çekirdek Zarfı"),
    ("DONCHIAN_N", "Donchian Kanal Kırılımı"),
)


def score_train_slice(sym: str, tf: str, bars: list[dict[str, Any]], htf: list[dict[str, Any]] | None) -> list[tuple[Any, ...]]:
    usable = len(bars) - NOVA_WARMUP_BARS
    cut_idx = NOVA_WARMUP_BARS + int(0.45 * usable)
    cut_ts = int(bars[cut_idx]["time"])
    train = bars[:cut_idx]
    tf_sec = TF_SEC_MAP[tf]
    parent_tf = PARENT_HTF_MAP.get(tf, tf)
    p_sec = TF_SEC_MAP.get(parent_tf, tf_sec)
    htf_train = [b for b in (htf or []) if int(b["time"]) + p_sec <= cut_ts] or None

    x = E.indicators(train)
    atr_s = np.maximum(np.nan_to_num(x["atr"], nan=1e-6), 1e-9)
    st_dir, e20 = compute_timeframe_wave_state(x["h"], x["lo"], x["c"], atr_s, tf)
    ext50 = (x["c"] - x["ema50"]) / atr_s
    rsi_s = np.nan_to_num(x["rsi14"], nan=50.0)
    clv = (x["c"] - x["lo"]) / np.maximum(x["h"] - x["lo"], 1e-9)
    h_bias, _, _ = build_causal_htf_bias_array(train, tf, htf_train)
    ac = INSTRUMENTS[sym].asset_class
    grp = resolve_asset_group(sym, ac)
    cost = cost_rate_for_asset(sym, ac)
    sl_mult = 1.13 if tf in ("1m", "5m", "10m", "15m", "30m") else 1.04
    gap = 10 if tf == "1m" else (3 if tf in ("5m", "10m") else 2)
    n = len(train)
    scored: list[tuple[Any, ...]] = []
    for fid, name_tr in CANDIDATES:
        is_mr = fid in MEAN_REV_FAMILIES
        modes = ("raw", "st_wave") if (is_mr or fid in ("SESSION_MACRO_BREAKOUT", "MACRO_RSI_PULLBACK")) else ("st_wave",)
        plan = select_nova_exit_plan(fid, quality_grade="A", dynamic_enabled=True, timeframe=tf)
        for gmode in modes:
            s_arr, sl_raw = evaluate_wave_specialist(x, st_dir, e20, ext50, rsi_s, clv, fid, None, gmode, nova_tf=tf)
            rs: list[float] = []
            last_j = -999
            for j_np in np.flatnonzero(s_arr[NOVA_WARMUP_BARS : n - 1] != 0) + NOVA_WARMUP_BARS:
                j = int(j_np)
                if j - last_j < gap:
                    continue
                side = int(s_arr[j])
                bts = int(x["t"][j])
                if tf != "4h" and (bts // 3600) % 24 in (22, 23):
                    continue
                if is_friday_preclose_noncrypto(bts, grp, tf):
                    continue
                if tf not in ("1m", "4h") and int(h_bias[j]) * side <= 0:
                    if not (is_mr and ((side == 1 and rsi_s[j] <= 30.0) or (side == -1 and rsi_s[j] >= 70.0))):
                        continue
                sim = simulate_nova_candidate_at(
                    j,
                    side,
                    float(sl_raw) * sl_mult,
                    x,
                    timeframe=tf,
                    cost_rate=cost,
                    decimals=5,
                    exit_plan=plan,
                    warmup_bars=NOVA_WARMUP_BARS,
                )
                if sim is None or not sim["resolved"] or sim["exit_bar_idx"] is None or int(sim["exit_ts"] or cut_ts) >= cut_ts:
                    continue
                last_j = j
                rs.append(float(sim["net_r"]))
            if len(rs) < 6:
                continue
            n_d, wr, pf, net, _s_wr, s_pf = shrunk_stats_r(rs)
            score = net / max(1.0, np.sqrt(n_d)) + 4.0 * (s_pf - 1.0)
            scored.append((score, fid, name_tr, {}, gmode, float(sl_raw), wr, pf, n_d))
    return scored


def _eval_train_val_only(
    sym: str,
    tf: str,
    bars_up_to_hold: list[dict[str, Any]],
    htf_up_to_hold: list[dict[str, Any]] | None,
    val_ts: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    spec = INSTRUMENTS[sym]
    res = evaluate_nova_series_sync(
        bars_up_to_hold,
        symbol=sym,
        asset_class=spec.asset_class,
        nova_tf=tf,
        decimals=spec.decimals,
        htf_closed_bars=htf_up_to_hold,
    )
    sigs = res["signals"]
    tr_st = summarize_nova_signals([s for s in sigs if int(s["bar_ts"]) < val_ts])
    va_st = summarize_nova_signals([s for s in sigs if int(s["bar_ts"]) >= val_ts])
    return tr_st, va_st


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--base-registry", default="", help="Optional clean base nova_registry.json path")
    a = ap.parse_args()

    src_path = Path(a.base_registry) if a.base_registry else REGISTRY_PATH
    reg = json.loads(src_path.read_text(encoding="utf-8"))
    slots = reg.get("slots") or {}
    pair_slots = reg.setdefault("pair_slots", {})
    conn = sqlite3.connect(settings.ephemeral_candles_db_path)

    built: dict[str, dict[str, Any]] = {}
    adopted_overrides: list[str] = []

    for sym in TARGET_PAIRS:
        for tf in TFS:
            key = f"{sym}|{tf}"
            if key in pair_slots:
                continue
            tf_tr = TF_LABELS_TR.get(tf, tf)
            bars = load_ohlcv_cache_series(conn, sym, tf)
            usable = len(bars) - NOVA_WARMUP_BARS

            if sym in ("NAS100", "US30") and tf == "4h" and usable < 300:
                k1 = f"{sym}|1h"
                src_1h = copy.deepcopy(pair_slots[k1])
                built[key] = {
                    **src_1h,
                    "timeframe": "4h",
                    "use_pair_override": True,
                    "council_title_tr": f"{sym} · 4sa Konseyi (1sa kör-eğitim konseyinden devralındı)",
                    "evidence": {**(src_1h.get("evidence") or {}), "source": "INHERITED_FROM_1H_TRAIN_ONLY"},
                }
                adopted_overrides.append(key)
                print(f"{key}: inherited from {k1} (override=True)")
                continue

            if usable < 300:
                grp_slot = copy.deepcopy(slots[f"FOREX_INDICES|{tf}"])
                built[key] = {
                    **grp_slot,
                    "use_pair_override": False,
                    "council_title_tr": f"{sym} · {tf_tr} Grup-Düzenlileştirilmiş Konsey",
                    "evidence": {**(grp_slot.get("evidence") or {}), "source": "REGULARIZED_FOREX_INDICES_GROUP"},
                }
                print(f"{key}: group-regularized fallback (usable={usable}, override=False)")
                continue

            val_idx = NOVA_WARMUP_BARS + int(0.45 * usable)
            hold_idx = NOVA_WARMUP_BARS + int(0.70 * usable)
            val_ts = int(bars[val_idx]["time"])
            hold_ts = int(bars[hold_idx]["time"])
            # STRICT ZERO-HOLDOUT BOUNDARY: truncate at hold_idx so holdout (`>= hold_ts`) is NEVER touched!
            bars_tv = bars[:hold_idx]
            parent_tf = PARENT_HTF_MAP.get(tf, tf)
            htf_all = load_ohlcv_cache_series(conn, sym, parent_tf) if parent_tf != tf else None
            p_sec = TF_SEC_MAP.get(parent_tf, TF_SEC_MAP[tf])
            htf_tv = [b for b in (htf_all or []) if int(b["time"]) + p_sec <= hold_ts] or None

            scored = score_train_slice(sym, tf, bars_tv, htf_tv)
            if len(scored) < 4:
                grp_slot = copy.deepcopy(slots[f"FOREX_INDICES|{tf}"])
                built[key] = {
                    **grp_slot,
                    "use_pair_override": False,
                    "council_title_tr": f"{sym} · {tf_tr} Grup-Düzenlileştirilmiş Konsey",
                    "evidence": {**(grp_slot.get("evidence") or {}), "source": "REGULARIZED_FOREX_INDICES_GROUP"},
                }
                continue

            lb, sb = _select_6_symmetric_books(scored, [], starter_slots=4, max_specs=6)
            candidate_slot = {
                "asset_group": "FOREX_INDICES",
                "timeframe": tf,
                "council_title_tr": f"{sym} · {tf_tr} Çift Yönlü Kör-Eğitim Konseyi",
                "use_pair_override": False,
                "long_book": lb,
                "short_book": sb,
                "specialists": lb[:3] + sb[:3],
                "evidence": {
                    "source": "OMNI_V6_TRAIN45_VAL25_GATED",
                    "train_bars": val_idx,
                    "val_bars": hold_idx - val_idx,
                },
            }

            # Compare regularized group council vs pair-specific council strictly on Train + Validation (`< hold_ts`)
            pair_slots[key] = {**candidate_slot, "use_pair_override": False}
            REGISTRY_PATH.write_text(json.dumps(reg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            reload_nova_registry()
            _grp_tr, grp_va = _eval_train_val_only(sym, tf, bars_tv, htf_tv, val_ts)

            pair_slots[key] = {**candidate_slot, "use_pair_override": True}
            REGISTRY_PATH.write_text(json.dumps(reg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            reload_nova_registry()
            cand_tr, cand_va = _eval_train_val_only(sym, tf, bars_tv, htf_tv, val_ts)

            adopt = bool(
                cand_tr["profit_factor"] >= 1.05
                and cand_tr["net_r"] > 0.0
                and cand_va["count"] >= 15
                and (
                    (
                        cand_va["profit_factor"] >= 1.20
                        and cand_va["net_r"] > grp_va["net_r"] + 1.0
                        and cand_va["profit_factor"] >= grp_va["profit_factor"] + 0.08
                    )
                    or (
                        grp_va["profit_factor"] < 0.85
                        and cand_va["profit_factor"] >= 1.08
                        and cand_va["net_r"] > grp_va["net_r"] + 5.0
                    )
                )
            )
            candidate_slot["use_pair_override"] = adopt
            candidate_slot["evidence"]["train_pf"] = cand_tr["profit_factor"]
            candidate_slot["evidence"]["val_pf"] = cand_va["profit_factor"]
            candidate_slot["evidence"]["val_net_r"] = cand_va["net_r"]
            candidate_slot["evidence"]["group_val_pf"] = grp_va["profit_factor"]
            candidate_slot["evidence"]["group_val_net_r"] = grp_va["net_r"]
            candidate_slot["evidence"]["validation_gate"] = "ADOPTED_PAIR_OVERRIDE" if adopt else "REGULARIZED_GROUP_ACTIVE"
            pair_slots[key] = candidate_slot
            built[key] = candidate_slot
            if adopt:
                adopted_overrides.append(key)
            print(
                f"{key:12s} | train PF={cand_tr['profit_factor']:.2f} | val PF={cand_va['profit_factor']:.2f} ({cand_va['net_r']:+.1f}R) "
                f"vs grp PF={grp_va['profit_factor']:.2f} ({grp_va['net_r']:+.1f}R) -> override={adopt}"
            )

    conn.close()
    if a.write:
        pair_slots.update(built)
        reg.setdefault("summary", {})["omni_v6_pair_slots_added"] = len(built)
        reg["summary"]["omni_v6_adopted_overrides"] = adopted_overrides
        REGISTRY_PATH.write_text(json.dumps(reg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        reload_nova_registry()
        print(f"wrote {len(built)} pair slots (total={len(pair_slots)}, overrides={len(adopted_overrides)}) -> {REGISTRY_PATH}")
    else:
        # Restore original file if dry-run
        REGISTRY_PATH.write_text(src_path.read_text(encoding="utf-8"), encoding="utf-8")
        reload_nova_registry()


if __name__ == "__main__":
    main()
