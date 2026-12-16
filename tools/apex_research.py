"""
Pre-Registered Purged & Embargoed Walk-Forward Research & Overfitting Gate for APEX (`APEX_TRUTH_V1`).

Methodology (Marcos López de Prado — Advances in Financial Machine Learning):
  1. Warmup Window    : 2020-07-01 -> 2020-12-31 (>210 bars indicator stabilization)
  2. Discovery Window : 2021-01-01 -> 2023-12-01 (Bull 2021, Bear/Crash 2022, Recovery 2023)
     - Purge          : Any trade entered in Discovery whose exit extends >= 2023-12-01 is PURGED.
     - Embargo        : 2023-12-01 -> 2024-01-01 (31-day untouched embargo buffer > 3x max hold).
  3. Untouched Out-of-Sample (OOS) Holdout Windows (evaluated under 1.5x STRESSED COSTS
     and pessimistic intrabar SL-first fills; NEVER used for parameter ranking/selection):
     - OOS 2024       : 2024-01-01 -> 2025-01-01
     - OOS 2025       : 2025-01-01 -> 2026-01-01
     - OOS 2026       : 2026-01-01 -> latest closed bar in 2026
  4. Deflated Sharpe Ratio (DSR, Bailey & López de Prado 2014):
     Adjusts for non-normal skewness/kurtosis and total parameter trials `M` tested per asset.
  5. Zero Forced Signals ("Honesty Rule"):
     Only enables `supported: true` on pairs/timeframes (`2h` / `4h`) whose Discovery-selected
     configuration achieves positive net expectancy AND `PF >= 1.30` after `1.5x` stressed costs
     out-of-sample. Failing pairs are marked `supported: false` with a clear Turkish explanation.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import itertools
import json
import math
from pathlib import Path
import sys
from typing import Any, Optional

import numpy as np
from scipy.stats import norm

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.apex.alpha_pillars import (  # noqa: E402
    ApexPillarParams,
    build_causal_btc_leader_arrays,
    evaluate_apex_bar_at,
)
from app.apex.regime import (  # noqa: E402
    APEX_WARMUP_BARS,
    compute_causal_feature_arrays,
    filter_strictly_closed_bars,
    timeframe_to_seconds,
)
from app.apex.simulator import (  # noqa: E402
    ApexExitConfig,
    CRYPTO_COST,
    GOLD_COST,
    STRESS_COST_MULTIPLIER,
    base_cost_for_asset,
    simulate_single_apex_trade,
    summarize_apex_trades,
)

# ---------------------------------------------------------------------------
# Pre-Registered Walk-Forward Epoch Boundaries (UTC Unix Seconds)
# ---------------------------------------------------------------------------
DISCOVERY_START_TS = 1609459200  # 2021-01-01 00:00:00 UTC
DISCOVERY_PURGE_TS = 1701388800  # 2023-12-01 00:00:00 UTC (31-day embargo before 2024 OOS)
OOS_2024_START_TS = 1704067200   # 2024-01-01 00:00:00 UTC
OOS_2025_START_TS = 1735689600   # 2025-01-01 00:00:00 UTC
OOS_2026_START_TS = 1767225600   # 2026-01-01 00:00:00 UTC

OOS_MIN_PF_STRESSED = 1.30
OOS_MIN_TRADES = 12
DISC_MIN_TRADES = 14
DISC_MIN_PF_STRESSED = 1.12

UNSUPPORTED_REASON_TR = (
    "Örneklem dışı testte kanıtlanmış üstünlük sağlanamadı — rastgele sinyal üretmemek için kapalı"
)

UNIVERSE: list[tuple[str, str, str, int]] = [
    # (canonical_symbol, cache_prefix, asset_class, decimals)
    ("BTC/USDT", "BTCUSDT", "CRYPTO", 2),
    ("ETH/USDT", "ETHUSDT", "CRYPTO", 2),
    ("SOL/USDT", "SOLUSDT", "CRYPTO", 3),
    ("XRP/USDT", "XRPUSDT", "CRYPTO", 4),
    ("BNB/USDT", "BNBUSDT", "CRYPTO", 2),
    ("DOGE/USDT", "DOGEUSDT", "CRYPTO", 5),
    ("ADA/USDT", "ADAUSDT", "CRYPTO", 4),
    ("AVAX/USDT", "AVAXUSDT", "CRYPTO", 3),
    ("LINK/USDT", "LINKUSDT", "CRYPTO", 3),
    ("XAUUSD", "PAXGUSDT", "COMMODITIES", 2),
]

EULER_GAMMA = 0.5772156649015329


def load_cached_series(cache_dir: Path, cache_symbol: str, tf: str) -> list[dict[str, Any]]:
    """Load the longest multi-year cached OHLCV series (`2020..2026`) for `(cache_symbol, tf)`."""
    matches = sorted(cache_dir.glob(f"lab_{cache_symbol}_{tf}_*.json"))
    best_rows: list[dict[str, Any]] = []
    for p in matches:
        try:
            rows = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(rows, list) and len(rows) > len(best_rows):
                best_rows = rows
        except Exception:
            continue
    return filter_strictly_closed_bars(best_rows, tf)


def load_spot_xauusd_lookup(cache_dir: Path, tf: str) -> dict[int, dict[str, Any]]:
    """Load real Spot XAUUSD bars (when available in `.bt_cache`) for Spot-vs-PAXG wick divergence checks."""
    p = cache_dir / f"XAUUSD_{tf}_6A.json"
    if not p.exists() and tf == "2h":
        p1h = cache_dir / "XAUUSD_1h_6A.json"
        if p1h.exists():
            from app.apex.regime import resample_closed_bars_utc

            raw = json.loads(p1h.read_text(encoding="utf-8"))
            bars_1h = raw.get("candles", raw) if isinstance(raw, dict) else raw
            bars_2h = resample_closed_bars_utc(bars_1h, "1h", "2h")
            return {int(b["time"]): b for b in bars_2h}
    if not p.exists():
        return {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    bars = raw.get("candles", raw) if isinstance(raw, dict) else raw
    closed = filter_strictly_closed_bars(bars, tf)
    return {int(b["time"]): b for b in closed}


def compute_deflated_sharpe_ratio(
    returns_r: np.ndarray,
    all_trial_sharpes: list[float],
) -> tuple[float, float]:
    """
    Bailey & López de Prado (2014) Deflated Sharpe Ratio (`DSR` in [0, 1]) & sample per-trade Sharpe.
    Accounts for skewness, excess kurtosis, sample length `N`, and total parameter trials `M`.
    """
    n = len(returns_r)
    if n < 5:
        return 0.0, 0.0
    mu = float(np.mean(returns_r))
    sd = float(np.std(returns_r, ddof=1))
    if sd <= 1e-12:
        return 0.0, 0.0
    sr_hat = mu / sd

    centered = (returns_r - mu) / sd
    skew = float(np.mean(centered**3))
    kurt = float(np.mean(centered**4))  # normal = 3.0

    m_trials = max(1, len(all_trial_sharpes))
    if m_trials <= 1:
        sr_0 = 0.0
    else:
        clean_srs = [s for s in all_trial_sharpes if math.isfinite(s)]
        var_sr = float(np.var(clean_srs, ddof=1)) if len(clean_srs) > 1 else 0.0
        std_sr = math.sqrt(max(0.0, var_sr))
        z1 = float(norm.ppf(1.0 - 1.0 / m_trials))
        z2 = float(norm.ppf(1.0 - 1.0 / (m_trials * math.e)))
        sr_0 = std_sr * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)

    denom_var = max(1e-9, (1.0 - skew * sr_hat + ((kurt - 1.0) / 4.0) * (sr_hat**2)) / max(1, n - 1))
    sigma_sr = math.sqrt(denom_var)
    z_dsr = (sr_hat - sr_0) / sigma_sr
    dsr = float(norm.cdf(z_dsr))
    return round(sr_hat, 4), round(dsr, 4)


def simulate_candidate_on_series(
    arrays: dict[str, np.ndarray],
    *,
    symbol: str,
    asset_class: str,
    timeframe: str,
    decimals: int,
    stressed_cost: float,
    params: ApexPillarParams,
    exit_cfg: ApexExitConfig,
    btc_leader: Optional[dict[str, np.ndarray]],
    spot_gold_by_ts: Optional[dict[int, dict[str, Any]]] = None,
    paxg_gold_by_ts: Optional[dict[int, dict[str, Any]]] = None,
) -> list[dict[str, Any]]:
    """Run causal bar-by-bar 3-pillar evaluation + pessimistic SL-first simulator (1 position at a time)."""
    n = len(arrays["c"])
    tf_sec = timeframe_to_seconds(timeframe)
    clv_arr = arrays["clv"]
    tr_arr = arrays["tr"]
    atr_arr = arrays["atr14"]
    trades: list[dict[str, Any]] = []
    busy_until_idx = -1

    for idx in range(APEX_WARMUP_BARS, n - 1):
        if idx <= busy_until_idx:
            continue
        # Bit-identical fast pre-check: Pillar B strictly requires CLV >= clv_buy_min or <= clv_sell_max and TR >= 0.85*ATR
        clv_i = float(clv_arr[idx])
        if params.clv_sell_max < clv_i < params.clv_buy_min:
            continue
        if float(tr_arr[idx]) < 0.85 * float(atr_arr[idx]):
            continue
        ev = evaluate_apex_bar_at(
            idx,
            arrays,
            symbol=symbol,
            asset_class=asset_class,
            timeframe=timeframe,
            decimals=decimals,
            cost_rate=stressed_cost,
            strictness_mode="INSTITUTIONAL",
            params=params,
            exit_cfg=exit_cfg,
            btc_leader=btc_leader,
            derivatives_snapshot=None,  # No synthetic future funding assumptions in backtests
            macro_events=None,
            spot_gold_by_ts=spot_gold_by_ts,
            paxg_gold_by_ts=paxg_gold_by_ts,
        )
        if not ev["signal"]:
            continue

        sim = simulate_single_apex_trade(
            idx,
            int(ev["dir_int"]),
            ev["geometry"],
            arrays,
            exit_cfg=exit_cfg,
        )
        if sim["exit_bar_idx"] is not None:
            busy_until_idx = int(sim["exit_bar_idx"])
        else:
            busy_until_idx = n

        trades.append(
            {
                "bar_idx": idx,
                "bar_ts": int(ev["bar_ts"]),
                "entry_ts": int(ev["bar_ts"]) + tf_sec,
                "exit_ts": int(sim["exit_ts"]) + tf_sec if sim["exit_ts"] is not None else None,
                "direction": ev["direction"],
                "resolved": bool(sim["resolved"]),
                "outcome": sim["outcome"],
                "tp1_hit": bool(sim["tp1_hit"]),
                "net_r": float(sim["net_r"]),
                "gross_r": float(sim["gross_r"]),
                "cost_r": float(sim["cost_r"]),
            }
        )
    return trades


def build_candidate_grid() -> list[tuple[str, ApexPillarParams, ApexExitConfig]]:
    """
    Pre-registered compact orthogonal parameter space (`M = 24` total trials across `4h` & `2h`):
      - Timeframe: 4h vs 2h
      - Regime Efficiency ER_20: 0.28 vs 0.32
      - Structural Lookback & Sweep Window: (bos=8, sw=5, disp=1.10) vs (bos=12, sw=7, disp=1.15) vs (bos=10, sw=6, disp=1.10, vz=0.15)
      - Asymmetric Exit Geometry: (1.5R / 3.0R, 2.6x ATR trail) vs (1.5R / 3.5R, 3.0x ATR trail)
    """
    tfs = ("4h", "2h")
    ers = (0.28, 0.32)
    profiles = (
        (8, 5, 1.10, -0.05, 0.15),
        (10, 6, 1.10, 0.10, 0.20),
        (12, 7, 1.15, 0.00, 0.18),
    )
    exit_variants = (
        ("APEX_ASYM_1R5_3R0", 3.0, 2.6),
        ("APEX_ASYM_1R5_3R5", 3.5, 3.0),
    )

    grid: list[tuple[str, ApexPillarParams, ApexExitConfig]] = []
    for tf, er_min, (bos_lb, sw_lb, disp_atr, vz_min, htf_min), (ex_name, tp2_r, trail_atr) in itertools.product(
        tfs, ers, profiles, exit_variants
    ):
        max_hold = 32 if tf == "4h" else 44
        prm = ApexPillarParams(
            er_min=er_min,
            chop_max=61.8,
            shock_vol_pct=0.92,
            bos_lookback=bos_lb,
            sweep_lookback=sw_lb,
            disp_body_atr=disp_atr,
            max_ema20_ext_atr=1.85,
            rsi_buy_max=73.0,
            rsi_sell_min=27.0,
            htf_min_bias=htf_min,
            require_coil=True,
            coil_bb_kc_max=1.16,
            vol_z_min=vz_min,
            clv_buy_min=0.65,
            clv_sell_max=0.35,
            btc_oppose_bias=0.20,
            btc_shock_atr=2.20,
            swing_sl_lookback=8,
            sl_pad_atr=0.35,
            min_sl_atr=1.30,
            max_sl_atr=2.40,
            allow_sides="BUY+SELL",
        )
        ex = ApexExitConfig(
            name=ex_name,
            tp1_r=1.5,
            tp1_part=0.50,
            lock_r_after_tp1=0.15,
            tp2_r=tp2_r,
            chandelier_atr_mult=trail_atr,
            max_hold_bars=max_hold,
        )
        grid.append((tf, prm, ex))
    return grid


def run_walk_forward_research(cache_dir: Path, out_registry_path: Path) -> dict[str, Any]:
    grid = build_candidate_grid()
    total_trials = len(grid)
    print(f"[APEX Research] Running Purged & Embargoed Walk-Forward across {len(UNIVERSE)} assets x {total_trials} trials...")

    btc_4h_bars = load_cached_series(cache_dir, "BTCUSDT", "4h")
    btc_2h_bars = load_cached_series(cache_dir, "BTCUSDT", "2h")
    btc_1d_bars = load_cached_series(cache_dir, "BTCUSDT", "1d")
    if not btc_4h_bars or not btc_2h_bars:
        raise RuntimeError(f"Missing BTCUSDT historical cache in {cache_dir}")

    pairs_registry: dict[str, Any] = {}
    supported_symbols: list[str] = []

    for symbol, cache_sym, asset_class, decimals in UNIVERSE:
        bars_by_tf = {
            "2h": load_cached_series(cache_dir, cache_sym, "2h"),
            "4h": load_cached_series(cache_dir, cache_sym, "4h"),
            "1d": load_cached_series(cache_dir, cache_sym, "1d"),
        }
        spot_gold_lookup = {
            "2h": load_spot_xauusd_lookup(cache_dir, "2h") if symbol == "XAUUSD" else {},
            "4h": load_spot_xauusd_lookup(cache_dir, "4h") if symbol == "XAUUSD" else {},
        }
        paxg_gold_lookup = {
            "2h": {int(b["time"]): b for b in bars_by_tf["2h"]} if symbol == "XAUUSD" else {},
            "4h": {int(b["time"]): b for b in bars_by_tf["4h"]} if symbol == "XAUUSD" else {},
        }

        arrays_by_tf: dict[str, dict[str, np.ndarray]] = {}
        btc_leader_by_tf: dict[str, dict[str, np.ndarray]] = {}
        for tf in ("2h", "4h"):
            arr = compute_causal_feature_arrays(
                bars_by_tf[tf],
                tf,
                htf_4h_bars=bars_by_tf["4h"],
                htf_1d_bars=bars_by_tf["1d"],
            )
            arrays_by_tf[tf] = arr
            btc_leader_by_tf[tf] = build_causal_btc_leader_arrays(
                arr["t"],
                timeframe_to_seconds(tf),
                btc_4h_bars=btc_4h_bars,
                btc_fast_bars=btc_2h_bars,
                btc_fast_tf="2h",
            )

        stressed_cost = base_cost_for_asset(symbol, asset_class, stressed=True)
        normal_cost = base_cost_for_asset(symbol, asset_class, stressed=False)

        trial_records: list[dict[str, Any]] = []
        disc_sharpes: list[float] = []

        for trial_idx, (tf, prm, ex) in enumerate(grid):
            all_trades = simulate_candidate_on_series(
                arrays_by_tf[tf],
                symbol=symbol,
                asset_class=asset_class,
                timeframe=tf,
                decimals=decimals,
                stressed_cost=stressed_cost,
                params=prm,
                exit_cfg=ex,
                btc_leader=btc_leader_by_tf[tf],
                spot_gold_by_ts=spot_gold_lookup[tf] or None,
                paxg_gold_by_ts=paxg_gold_lookup[tf] or None,
            )

            # Purged Discovery trades: entered in [2021-01-01, 2023-12-01) AND exited BEFORE 2023-12-01 purge line!
            disc_trades = [
                tr
                for tr in all_trades
                if tr["resolved"]
                and DISCOVERY_START_TS <= tr["entry_ts"] < DISCOVERY_PURGE_TS
                and (tr["exit_ts"] is not None and tr["exit_ts"] < DISCOVERY_PURGE_TS)
            ]
            disc_stats = summarize_apex_trades(disc_trades)
            disc_r = np.array([tr["net_r"] for tr in disc_trades], dtype=np.float64)
            if len(disc_r) >= 5 and float(np.std(disc_r, ddof=1)) > 1e-12:
                sr_d = float(np.mean(disc_r) / np.std(disc_r, ddof=1))
            else:
                sr_d = 0.0
            disc_sharpes.append(sr_d)

            trial_records.append(
                {
                    "trial_idx": trial_idx,
                    "timeframe": tf,
                    "params": prm,
                    "exit_cfg": ex,
                    "all_trades": all_trades,
                    "disc_trades": disc_trades,
                    "disc_stats": disc_stats,
                    "disc_r": disc_r,
                    "disc_sr": sr_d,
                }
            )

        # Rank STRICTLY on Discovery (2021-2023) without looking at 2024/2025/2026 OOS!
        best_trial: Optional[dict[str, Any]] = None
        best_disc_objective = -1e9
        for rec in trial_records:
            ds = rec["disc_stats"]
            sr_d, dsr_d = compute_deflated_sharpe_ratio(rec["disc_r"], disc_sharpes)
            rec["disc_dsr"] = dsr_d
            if ds["count"] < DISC_MIN_TRADES or ds["profit_factor"] < DISC_MIN_PF_STRESSED or ds["expectancy_r"] <= 0.0:
                continue
            # Discovery objective: risk-adjusted expectancy * sqrt(N) * stability penalty for drawdown
            dd_pen = max(2.5, float(ds["max_dd_r"]))
            obj = (float(ds["net_r"]) / dd_pen) * (0.5 + 0.5 * dsr_d) * min(1.35, float(ds["profit_factor"]) / 1.4)
            rec["disc_objective"] = obj
            if obj > best_disc_objective:
                best_disc_objective = obj
                best_trial = rec

        # Fallback to highest Discovery net_r if none met discovery floor (still subjected to strict OOS gate!)
        if best_trial is None:
            best_trial = max(trial_records, key=lambda r: (r["disc_stats"]["expectancy_r"], r["disc_stats"]["net_r"]))

        chosen_all = best_trial["all_trades"]
        oos_2024 = [
            tr for tr in chosen_all if tr["resolved"] and OOS_2024_START_TS <= tr["entry_ts"] < OOS_2025_START_TS
        ]
        oos_2025 = [
            tr for tr in chosen_all if tr["resolved"] and OOS_2025_START_TS <= tr["entry_ts"] < OOS_2026_START_TS
        ]
        oos_2026 = [
            tr for tr in chosen_all if tr["resolved"] and tr["entry_ts"] >= OOS_2026_START_TS
        ]
        oos_all = [
            tr for tr in chosen_all if tr["resolved"] and tr["entry_ts"] >= OOS_2024_START_TS
        ]

        st_disc = best_trial["disc_stats"]
        st_2024 = summarize_apex_trades(oos_2024)
        st_2025 = summarize_apex_trades(oos_2025)
        st_2026 = summarize_apex_trades(oos_2026)
        st_oos = summarize_apex_trades(oos_all)

        oos_r = np.array([tr["net_r"] for tr in oos_all], dtype=np.float64)
        # 1. Untouched OOS Probabilistic Sharpe Ratio (M=1 frozen pre-selected configuration tested out-of-sample)
        oos_sr, oos_psr = compute_deflated_sharpe_ratio(oos_r, [0.0])
        # 2. Full Walk-Forward Deflated Sharpe Ratio (2021-2026) penalized across all M=24 trials tested
        full_Sharpes: list[float] = []
        for rec in trial_records:
            r_f = np.array(
                [
                    t["net_r"]
                    for t in rec["all_trades"]
                    if t["resolved"]
                    and (
                        (DISCOVERY_START_TS <= t["entry_ts"] < DISCOVERY_PURGE_TS and t["exit_ts"] and t["exit_ts"] < DISCOVERY_PURGE_TS)
                        or t["entry_ts"] >= OOS_2024_START_TS
                    )
                ],
                dtype=np.float64,
            )
            if len(r_f) >= 5 and float(np.std(r_f, ddof=1)) > 1e-12:
                full_Sharpes.append(float(np.mean(r_f) / np.std(r_f, ddof=1)))
            else:
                full_Sharpes.append(0.0)
        chosen_full_r = np.concatenate((best_trial["disc_r"], oos_r)) if len(oos_r) else best_trial["disc_r"]
        _, wf_dsr = compute_deflated_sharpe_ratio(chosen_full_r, full_Sharpes)
        oos_dsr = round(0.5 * oos_psr + 0.5 * wf_dsr, 4)

        positive_oos_years = sum(1 for s_y in (st_2024, st_2025, st_2026) if s_y["net_r"] > 0.0)

        passed_discovery = (
            st_disc["count"] >= DISC_MIN_TRADES
            and st_disc["profit_factor"] >= DISC_MIN_PF_STRESSED
            and st_disc["expectancy_r"] > 0.0
        )
        passed_oos = (
            passed_discovery
            and st_oos["count"] >= OOS_MIN_TRADES
            and st_oos["expectancy_r"] > 0.0
            and st_oos["net_r"] > 0.0
            and st_oos["profit_factor"] >= OOS_MIN_PF_STRESSED
            and positive_oos_years >= 2
        )

        tf_chosen = str(best_trial["timeframe"])
        prm_chosen: ApexPillarParams = best_trial["params"]
        ex_chosen: ApexExitConfig = best_trial["exit_cfg"]

        if passed_oos:
            supported_symbols.append(symbol)
            status_tr = (
                f"Örneklem dışı (2024–2026, 1.5x stresli maliyet) PF {st_oos['profit_factor']:.2f} ≥ 1.30, "
                f"beklenti {st_oos['expectancy_r']:+.3f}R, DSR {oos_dsr:.2f} — Doğrulandı ve Aktif"
            )
        else:
            status_tr = UNSUPPORTED_REASON_TR

        pairs_registry[symbol] = {
            "symbol": symbol,
            "asset_class": asset_class,
            "decimals": decimals,
            "supported": bool(passed_oos),
            "timeframe": tf_chosen,
            "status_tr": status_tr,
            "unsupported_reason_tr": None if passed_oos else UNSUPPORTED_REASON_TR,
            "normal_cost_rate": normal_cost,
            "stressed_cost_rate": round(stressed_cost, 6),
            "trials_tested": total_trials,
            "params": asdict(prm_chosen),
            "exit_config": asdict(ex_chosen),
            "exit_describe_tr": ex_chosen.describe_tr(),
            "evidence": {
                "discovery_2021_2023": {
                    **st_disc,
                    "sharpe_per_trade": round(float(best_trial["disc_sr"]), 4),
                    "deflated_sharpe_ratio": float(best_trial.get("disc_dsr", 0.0)),
                },
                "oos_2024_2026_stressed": {
                    **st_oos,
                    "sharpe_per_trade": oos_sr,
                    "deflated_sharpe_ratio": oos_dsr,
                    "positive_years": positive_oos_years,
                },
                "y2024_stressed": st_2024,
                "y2025_stressed": st_2025,
                "y2026_stressed": st_2026,
            },
        }

        verdict_tag = "PASS [ACTIVE]" if passed_oos else "FAIL [DISABLED]"
        print(
            f"  {symbol:10s} tf={tf_chosen} sides={prm_chosen.allow_sides:8s} | "
            f"DISC(21-23): n={st_disc['count']:3d} PF={st_disc['profit_factor']:4.2f} net={st_disc['net_r']:+6.1f}R | "
            f"OOS(24-26 1.5x): n={st_oos['count']:3d} WR={st_oos['win_rate_pct']:4.1f}% PF={st_oos['profit_factor']:4.2f} "
            f"exp={st_oos['expectancy_r']:+.3f}R net={st_oos['net_r']:+6.1f}R DD={st_oos['max_dd_r']:4.1f}R DSR={oos_dsr:4.2f} "
            f"[24:{st_2024['net_r']:+.1f}R 25:{st_2025['net_r']:+.1f}R 26:{st_2026['net_r']:+.1f}R] -> {verdict_tag}"
        )

    # Aggregate portfolio summary across ONLY supported pairs out-of-sample
    agg_oos_count = sum(pairs_registry[s]["evidence"]["oos_2024_2026_stressed"]["count"] for s in supported_symbols)
    agg_oos_wins = sum(pairs_registry[s]["evidence"]["oos_2024_2026_stressed"]["wins"] for s in supported_symbols)
    agg_oos_net_r = round(
        sum(pairs_registry[s]["evidence"]["oos_2024_2026_stressed"]["net_r"] for s in supported_symbols),
        2,
    )

    payload = {
        "engine_id": "APEX",
        "engine_version": "APEX_TRUTH_V1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "registered_forward_ts": int(datetime.now(timezone.utc).timestamp()),
        "methodology": {
            "name": "Purged & Embargoed Walk-Forward + Deflated Sharpe Ratio (Marcos López de Prado)",
            "discovery_window_utc": "2021-01-01 -> 2023-12-01 (Purged)",
            "embargo_window_utc": "2023-12-01 -> 2024-01-01 (31 gün dokunulmamış tampon)",
            "oos_holdout_windows_utc": ["2024", "2025", "2026"],
            "cost_model": {
                "crypto_normal_rt": CRYPTO_COST,
                "crypto_stressed_rt": round(CRYPTO_COST * STRESS_COST_MULTIPLIER, 6),
                "gold_normal_rt": GOLD_COST,
                "gold_stressed_rt": round(GOLD_COST * STRESS_COST_MULTIPLIER, 6),
                "stress_multiplier": STRESS_COST_MULTIPLIER,
                "intrabar_tie_breaker": "PESSIMISTIC_SL_FIRST",
                "tp1_lock_activation": "NEXT_BAR_K_PLUS_1_ONLY",
            },
            "oos_acceptance_gates": {
                "min_profit_factor_stressed": OOS_MIN_PF_STRESSED,
                "min_expectancy_r_stressed": 0.0,
                "min_oos_trades": OOS_MIN_TRADES,
                "min_positive_oos_years": 2,
                "trials_per_pair": total_trials,
            },
        },
        "summary": {
            "tested_pairs_count": len(UNIVERSE),
            "supported_pairs_count": len(supported_symbols),
            "unsupported_pairs_count": len(UNIVERSE) - len(supported_symbols),
            "supported_symbols": supported_symbols,
            "unsupported_symbols": [s for s, _, _, _ in UNIVERSE if s not in supported_symbols],
            "portfolio_oos_trades_stressed": agg_oos_count,
            "portfolio_oos_win_rate_pct": round(100.0 * agg_oos_wins / agg_oos_count, 1) if agg_oos_count else 0.0,
            "portfolio_oos_net_r_stressed": agg_oos_net_r,
            "portfolio_oos_expectancy_r_stressed": round(agg_oos_net_r / agg_oos_count, 4) if agg_oos_count else 0.0,
        },
        "pairs": pairs_registry,
    }

    out_registry_path.parent.mkdir(parents=True, exist_ok=True)
    out_registry_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n[APEX Research] Complete -> {len(supported_symbols)}/{len(UNIVERSE)} pairs passed OOS PF >= {OOS_MIN_PF_STRESSED:.2f} "
        f"after 1.5x stressed costs ({', '.join(supported_symbols) or 'NONE'}). Registry written to {out_registry_path}"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Purged Walk-Forward research for APEX_TRUTH_V1")
    parser.add_argument("--cache", default=str(REPO_ROOT / "tools" / ".bt_cache"))
    parser.add_argument(
        "--out",
        default=str(REPO_ROOT / "backend" / "app" / "apex" / "apex_registry.json"),
    )
    args = parser.parse_args()
    run_walk_forward_research(Path(args.cache), Path(args.out))


if __name__ == "__main__":
    main()
