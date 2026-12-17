"""
Pre-Registered Purged & Embargoed Walk-Forward Research & Overfitting Gate for APEX (`APEX_TRUTH_V1_2`).

Methodology (Marcos López de Prado — Advances in Financial Machine Learning):
  1. Warmup Window    : 2020-07-01 -> 2020-12-31 (>210 bars indicator stabilization)
  2. Discovery Window : 2021-01-01 -> 2023-12-01 (Bull 2021, Bear/Crash 2022, Recovery 2023)
     - Timeframes (`1h`, `2h`, `4h`), directional regimes (`allow_sides` in `BUY+SELL`, `BUY`, `SELL`),
       dual-archetype parameters (`COMPRESSION_BREAKOUT` + `TREND_VALUE_SWEEP`), and asymmetric exit
       geometries (`1.5R / 3.0R` vs `1.5R / 3.5R`) are ranked and selected STRICTLY inside Discovery.
     - Purge          : Any trade entered in Discovery whose exit extends >= 2023-12-01 is PURGED.
     - Embargo        : 2023-12-01 -> 2024-01-01 (31-day untouched embargo buffer > 3x max hold).
  3. Untouched Out-of-Sample (OOS) Holdout Windows (evaluated under 1.5x STRESSED COSTS
     and pessimistic intrabar SL-first fills; NEVER used for parameter or direction selection):
     - OOS 2024       : 2024-01-01 -> 2025-01-01
     - OOS 2025       : 2025-01-01 -> 2026-01-01
     - OOS 2026       : 2026-01-01 -> latest closed bar in 2026
  4. Deflated Sharpe Ratio (DSR, Bailey & López de Prado 2014):
     Adjusts for non-normal skewness/kurtosis and total parameter trials `M` tested per asset.
  5. Zero Forced Signals ("Honesty Rule"):
     Only enables `supported: true` on pairs/timeframes (`1h` / `2h` / `4h`) whose Discovery-selected
     configuration achieves `>= 18` OOS trades, `PF >= 1.30`, AND net expectancy `E[R] > +0.15R`
     after `1.5x` stressed costs out-of-sample. Pairs lacking multi-year (2021-2023 Discovery)
     intraday history or failing OOS gates are marked `supported: false` with clear Turkish reasons.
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
    resample_closed_bars_utc,
    timeframe_to_seconds,
)
from app.apex.simulator import (  # noqa: E402
    ApexExitConfig,
    CRYPTO_COST,
    FX_COST,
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
DISCOVERY_Y2022_TS = 1640995200  # 2022-01-01 00:00:00 UTC
DISCOVERY_Y2023_TS = 1672531200  # 2023-01-01 00:00:00 UTC
DISCOVERY_PURGE_TS = 1701388800  # 2023-12-01 00:00:00 UTC (31-day embargo before 2024 OOS)
OOS_2024_START_TS = 1704067200   # 2024-01-01 00:00:00 UTC
OOS_2025_START_TS = 1735689600   # 2025-01-01 00:00:00 UTC
OOS_2026_START_TS = 1767225600   # 2026-01-01 00:00:00 UTC

# Strict Untouched OOS Acceptance Gates (1.5x Stressed Costs + Pessimistic SL-First)
OOS_MIN_TRADES = 18
OOS_MIN_PF_STRESSED = 1.30
OOS_MIN_EXPECTANCY_R = 0.15

# Discovery Pre-Filter Floors (2021-2023 Purged Only)
DISC_MIN_TRADES = 18
DISC_MIN_PF_STRESSED = 1.15
DISC_MIN_EXPECTANCY_R = 0.10

UNSUPPORTED_OOS_REASON_TR = (
    "Örneklem dışı testte (2024–2026, 1.5x stresli maliyet) kanıtlanmış üstünlük kapısı "
    "(≥18 işlem, PF ≥ 1.30, E[R] > +0.15R) geçilemedi — rastgele sinyal üretmemek için kapalı"
)

INSUFFICIENT_HISTORY_REASON_TR = (
    "2021–2023 keşif penceresini kapsayan çok yıllı gerçek saatlik geçmiş verisi yetersiz "
    "(ücretsiz sağlayıcı sınırı ~730 gün / yalnızca 2024–2026 mevcut) — ileriye sızıntısız "
    "Walk-Forward doğrulaması yapılamadığı için kapalı"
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
    # Watchlist majors evaluated when multi-year (2021-2026) real intraday bars exist:
    ("XAGUSD", "XAGUSD", "COMMODITIES", 3),
    ("EURUSD", "EURUSD", "FOREX", 5),
    ("NAS100", "NAS100", "INDICES", 2),
    ("US30", "US30", "INDICES", 2),
]

EULER_GAMMA = 0.5772156649015329


def load_cached_series(cache_dir: Path, cache_symbol: str, tf: str) -> list[dict[str, Any]]:
    """
    Load the longest multi-year cached OHLCV series for `(cache_symbol, tf)`.
    Falls back to resampling cached `1h` bars (`lab_*_1h_*.json` or `yahoo_*_1h_730d.json`)
    when native `2h`/`4h`/`1d` files are absent.
    """
    matches = sorted(cache_dir.glob(f"lab_{cache_symbol}_{tf}_*.json"))
    best_rows: list[dict[str, Any]] = []
    for p in matches:
        try:
            rows = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(rows, list) and len(rows) > len(best_rows):
                best_rows = rows
        except Exception:
            continue

    if best_rows:
        return filter_strictly_closed_bars(best_rows, tf)

    # Check Yahoo 730d 1h cache for watchlist majors & real XAUUSD verification
    yahoo_1h = cache_dir / f"yahoo_{cache_symbol}_1h_730d.json"
    if yahoo_1h.exists():
        try:
            raw_1h = json.loads(yahoo_1h.read_text(encoding="utf-8"))
            if isinstance(raw_1h, list) and raw_1h:
                if tf == "1h":
                    return filter_strictly_closed_bars(raw_1h, "1h")
                if tf in ("2h", "4h", "1d"):
                    return resample_closed_bars_utc(raw_1h, "1h", tf)
        except Exception:
            pass

    # Fallback: resample from `lab_<cache_symbol>_1h_*.json` if present
    if tf in ("2h", "4h", "1d"):
        bars_1h = load_cached_series(cache_dir, cache_symbol, "1h")
        if bars_1h:
            return resample_closed_bars_utc(bars_1h, "1h", tf)
    return []


def load_spot_xauusd_lookup(cache_dir: Path, tf: str) -> dict[int, dict[str, Any]]:
    """Load real Spot XAUUSD bars (when available in `.bt_cache`) for Spot-vs-PAXG wick divergence checks."""
    p = cache_dir / f"XAUUSD_{tf}_6A.json"
    if not p.exists() and tf == "2h":
        p1h = cache_dir / "XAUUSD_1h_6A.json"
        if p1h.exists():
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
    """Run causal bar-by-bar dual-archetype evaluation + pessimistic SL-first simulator (1 position at a time)."""
    n = len(arrays["c"])
    tf_sec = timeframe_to_seconds(timeframe)
    clv_arr = arrays["clv"]
    tr_arr = arrays["tr"]
    atr_arr = arrays["atr14"]
    trades: list[dict[str, Any]] = []
    busy_until_idx = -1
    allow_s = params.allow_sides

    for idx in range(APEX_WARMUP_BARS, n - 1):
        if idx <= busy_until_idx:
            continue
        # Bit-identical fast pre-check: both archetypes strictly require CLV confirmation and TR >= 0.65 * ATR
        clv_i = float(clv_arr[idx])
        if allow_s == "BUY":
            if clv_i < params.clv_buy_min:
                continue
        elif allow_s == "SELL":
            if clv_i > params.clv_sell_max:
                continue
        else:
            if params.clv_sell_max < clv_i < params.clv_buy_min:
                continue

        if float(tr_arr[idx]) < 0.65 * float(atr_arr[idx]):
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
            derivatives_snapshot=None,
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
                "archetype": ev["trigger_type"],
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
    Pre-registered compact orthogonal parameter space (`M = 54` trials across `1h`, `2h`, `4h`):
      - Timeframe (`3`)       : `1h`, `2h`, `4h`
      - Directional side (`3`): `BUY+SELL`, `BUY`, `SELL` (chosen STRICTLY on 2021-2023 Discovery!)
      - Dual-Archetype (`3`)  : Balanced Dual-Archetype vs Tight Institutional vs Fast Equilibrium/Coil
      - Exit Geometry (`2`)   : (1.5R / 3.0R, 2.6x ATR trail) vs (1.5R / 3.5R, 3.0x ATR trail)
    """
    tfs = ("1h", "2h", "4h")
    sides = ("BUY+SELL", "BUY", "SELL")
    profiles = (
        # (er_min, bos_lb, sw_lb, disp_atr, sw_body_atr, coil_max, pb_ext, htf_min, vz_min, sw_vz_min, htf_no_opp)
        (0.25, 10, 5, 0.85, 0.38, 1.12, 1.30, 0.14, 0.00, -0.25, -0.05),
        (0.28, 12, 6, 0.95, 0.45, 1.08, 1.20, 0.18, 0.10, -0.15, -0.05),
        (0.23, 8, 4, 0.80, 0.35, 1.15, 1.35, 0.12, -0.05, -0.30, -0.05),
        (0.29, 12, 6, 1.05, 0.48, 1.04, 1.15, 0.20, 0.25, -0.05, 0.00),
    )
    exit_variants = (
        ("APEX_ASYM_1R5_3R0", 3.0, 2.6),
        ("APEX_ASYM_1R5_3R5", 3.5, 3.0),
    )
    max_hold_map = {"1h": 48, "2h": 42, "4h": 32}

    grid: list[tuple[str, ApexPillarParams, ApexExitConfig]] = []
    for (
        tf,
        allow_sides,
        (er_min, bos_lb, sw_lb, disp_atr, sw_body, coil_max, pb_ext, htf_min, vz_min, sw_vz_min, htf_no_opp),
        (ex_name, tp2_r, trail_atr),
    ) in itertools.product(tfs, sides, profiles, exit_variants):
        prm = ApexPillarParams(
            er_min=er_min,
            chop_max=61.8,
            shock_vol_pct=0.92,
            bos_lookback=bos_lb,
            sweep_lookback=sw_lb,
            disp_body_atr=disp_atr,
            sweep_body_atr=sw_body,
            max_ema20_ext_atr=2.05,
            pullback_max_ext_atr=pb_ext,
            rsi_buy_max=73.0,
            rsi_sell_min=27.0,
            htf_min_bias=htf_min,
            htf_non_oppose_min=htf_no_opp,
            require_coil=False,
            coil_bb_kc_max=coil_max,
            coil_vol_pct_max=0.36,
            vol_z_min=vz_min,
            sweep_vol_z_min=sw_vz_min,
            clv_buy_min=0.65,
            clv_sell_max=0.35,
            btc_oppose_bias=0.22,
            btc_shock_atr=2.20,
            swing_sl_lookback=8,
            sl_pad_atr=0.35,
            min_sl_atr=1.30,
            max_sl_atr=2.40,
            allow_sides=allow_sides,
        )
        ex = ApexExitConfig(
            name=ex_name,
            tp1_r=1.5,
            tp1_part=0.50,
            lock_r_after_tp1=0.15,
            tp2_r=tp2_r,
            chandelier_atr_mult=trail_atr,
            max_hold_bars=max_hold_map[tf],
        )
        grid.append((tf, prm, ex))
    return grid


def _build_insufficient_history_entry(
    symbol: str,
    asset_class: str,
    decimals: int,
    total_trials: int,
    avail_bars_1h: int,
    first_ts: Optional[int],
) -> dict[str, Any]:
    normal_cost = base_cost_for_asset(symbol, asset_class, stressed=False)
    stressed_cost = base_cost_for_asset(symbol, asset_class, stressed=True)
    default_prm = ApexPillarParams()
    default_ex = ApexExitConfig()
    empty_sc = summarize_apex_trades([])
    first_date = (
        datetime.fromtimestamp(first_ts, tz=timezone.utc).strftime("%Y-%m-%d")
        if first_ts
        else "yok"
    )
    reason = (
        f"2021–2023 keşif penceresini kapsayan çok yıllı gerçek saatlik geçmiş verisi yetersiz "
        f"(mevcut başlangıç: {first_date}, {avail_bars_1h} saatlik mum; sağlayıcı sınırı ~730 gün) — "
        f"ileriye sızıntısız Walk-Forward doğrulaması yapılamadığı için kapalı"
    )
    return {
        "symbol": symbol,
        "asset_class": asset_class,
        "decimals": decimals,
        "supported": False,
        "timeframe": "4h",
        "status_tr": reason,
        "unsupported_reason_tr": reason,
        "data_status": "INSUFFICIENT_DISCOVERY_HISTORY",
        "normal_cost_rate": normal_cost,
        "stressed_cost_rate": round(stressed_cost, 6),
        "trials_tested": total_trials,
        "params": asdict(default_prm),
        "exit_config": asdict(default_ex),
        "exit_describe_tr": default_ex.describe_tr(),
        "evidence": {
            "discovery_2021_2023": {**empty_sc, "sharpe_per_trade": 0.0, "deflated_sharpe_ratio": 0.0},
            "oos_2024_2026_stressed": {
                **empty_sc,
                "sharpe_per_trade": 0.0,
                "deflated_sharpe_ratio": 0.0,
                "positive_years": 0,
            },
            "y2024_stressed": empty_sc,
            "y2025_stressed": empty_sc,
            "y2026_stressed": empty_sc,
        },
    }


def _verify_real_xauusd_oos(
    cache_dir: Path,
    tf_chosen: str,
    prm_chosen: ApexPillarParams,
    ex_chosen: ApexExitConfig,
    stressed_cost: float,
) -> Optional[dict[str, Any]]:
    """
    Independent untouched verification of the Discovery-chosen XAUUSD setup on real Yahoo XAUUSD
    (`GC=F` 730-day 1h/2h/4h bars, 2024-07..2026-12) without any parameter tuning.
    """
    real_1h = load_cached_series(cache_dir, "XAUUSD", "1h")
    if len(real_1h) < APEX_WARMUP_BARS + 100:
        return None
    real_tf = real_1h if tf_chosen == "1h" else resample_closed_bars_utc(real_1h, "1h", tf_chosen)
    real_4h = resample_closed_bars_utc(real_1h, "1h", "4h")
    real_1d = resample_closed_bars_utc(real_1h, "1h", "1d")
    if len(real_tf) < APEX_WARMUP_BARS + 30:
        return None
    arr = compute_causal_feature_arrays(real_tf, tf_chosen, htf_4h_bars=real_4h, htf_1d_bars=real_1d)
    trades = simulate_candidate_on_series(
        arr,
        symbol="XAUUSD",
        asset_class="COMMODITIES",
        timeframe=tf_chosen,
        decimals=2,
        stressed_cost=stressed_cost,
        params=prm_chosen,
        exit_cfg=ex_chosen,
        btc_leader=None,
    )
    st = summarize_apex_trades(trades)
    return {
        "bars_evaluated": len(real_tf),
        "timeframe": tf_chosen,
        **st,
    }


def run_walk_forward_research(cache_dir: Path, out_registry_path: Path) -> dict[str, Any]:
    grid = build_candidate_grid()
    total_trials = len(grid)
    print(
        f"[APEX V1.2 Research] Running Purged & Embargoed Walk-Forward across "
        f"{len(UNIVERSE)} assets x {total_trials} trials (1h, 2h, 4h | BUY+SELL, BUY, SELL)..."
    )

    btc_1h_bars = load_cached_series(cache_dir, "BTCUSDT", "1h")
    btc_2h_bars = load_cached_series(cache_dir, "BTCUSDT", "2h")
    btc_4h_bars = load_cached_series(cache_dir, "BTCUSDT", "4h")
    if not btc_4h_bars or not btc_2h_bars:
        raise RuntimeError(f"Missing BTCUSDT historical cache in {cache_dir}")

    pairs_registry: dict[str, Any] = {}
    supported_symbols: list[str] = []

    for symbol, cache_sym, asset_class, decimals in UNIVERSE:
        bars_by_tf = {
            "1h": load_cached_series(cache_dir, cache_sym, "1h"),
            "2h": load_cached_series(cache_dir, cache_sym, "2h"),
            "4h": load_cached_series(cache_dir, cache_sym, "4h"),
            "1d": load_cached_series(cache_dir, cache_sym, "1d"),
        }

        # Check multi-year Discovery (2021-2023) + OOS (2024-2026) coverage before running Walk-Forward
        ref_4h = bars_by_tf["4h"]
        disc_bars_4h = sum(1 for b in ref_4h if int(b["time"]) < DISCOVERY_PURGE_TS)
        oos_bars_4h = sum(1 for b in ref_4h if int(b["time"]) >= OOS_2024_START_TS)

        if disc_bars_4h < APEX_WARMUP_BARS + 250 or oos_bars_4h < 250:
            avail_1h = len(bars_by_tf["1h"])
            first_ts = int(bars_by_tf["1h"][0]["time"]) if bars_by_tf["1h"] else None
            pairs_registry[symbol] = _build_insufficient_history_entry(
                symbol,
                asset_class,
                decimals,
                total_trials,
                avail_1h,
                first_ts,
            )
            print(
                f"  {symbol:10s} -> LOCKED [INSUFFICIENT 2021-2023 DISCOVERY HISTORY: "
                f"disc_4h={disc_bars_4h}, 1h_total={avail_1h}]"
            )
            continue

        spot_gold_lookup = {
            tf: load_spot_xauusd_lookup(cache_dir, tf) if symbol == "XAUUSD" else {}
            for tf in ("1h", "2h", "4h")
        }
        paxg_gold_lookup = {
            tf: {int(b["time"]): b for b in bars_by_tf[tf]} if symbol == "XAUUSD" else {}
            for tf in ("1h", "2h", "4h")
        }

        arrays_by_tf: dict[str, dict[str, np.ndarray]] = {}
        btc_leader_by_tf: dict[str, dict[str, np.ndarray]] = {}
        for tf in ("1h", "2h", "4h"):
            if len(bars_by_tf[tf]) < APEX_WARMUP_BARS + 100:
                continue
            arr = compute_causal_feature_arrays(
                bars_by_tf[tf],
                tf,
                htf_4h_bars=bars_by_tf["4h"],
                htf_1d_bars=bars_by_tf["1d"],
            )
            arrays_by_tf[tf] = arr
            fast_bars = btc_1h_bars if (tf == "1h" and btc_1h_bars) else btc_2h_bars
            fast_tf = "1h" if (tf == "1h" and btc_1h_bars) else "2h"
            btc_leader_by_tf[tf] = build_causal_btc_leader_arrays(
                arr["t"],
                timeframe_to_seconds(tf),
                btc_4h_bars=btc_4h_bars,
                btc_fast_bars=fast_bars,
                btc_fast_tf=fast_tf,
            )

        stressed_cost = base_cost_for_asset(symbol, asset_class, stressed=True)
        normal_cost = base_cost_for_asset(symbol, asset_class, stressed=False)

        trial_records: list[dict[str, Any]] = []
        disc_sharpes: list[float] = []

        for trial_idx, (tf, prm, ex) in enumerate(grid):
            if tf not in arrays_by_tf:
                disc_sharpes.append(0.0)
                continue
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

            # Year-by-year Discovery regime check (2021 Bull, 2022 Bear, 2023 Recovery — strictly inside Discovery!)
            disc_21 = [tr for tr in disc_trades if tr["entry_ts"] < DISCOVERY_Y2022_TS]
            disc_22 = [tr for tr in disc_trades if DISCOVERY_Y2022_TS <= tr["entry_ts"] < DISCOVERY_Y2023_TS]
            disc_23 = [tr for tr in disc_trades if tr["entry_ts"] >= DISCOVERY_Y2023_TS]
            net_21 = sum(tr["net_r"] for tr in disc_21)
            net_22 = sum(tr["net_r"] for tr in disc_22)
            net_23 = sum(tr["net_r"] for tr in disc_23)
            pos_disc_years = sum(1 for ny in (net_21, net_22, net_23) if ny > 0.0)
            # Single-side SELL lock must prove viability in bull 2021 & recovery 2023 (no 2022-crash-only artifacts);
            # BUY and BUY+SELL require >= 2 profitable Discovery years across {2021, 2022, 2023}.
            if prm.allow_sides == "SELL":
                regime_stationary_ok = bool(
                    len(disc_21) >= 5 and net_21 > 0.0 and len(disc_23) >= 5 and net_23 > 0.0
                )
            else:
                regime_stationary_ok = bool(pos_disc_years >= 2)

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
                    "pos_disc_years": pos_disc_years,
                    "bull_recovery_ok": regime_stationary_ok,
                }
            )

        # Rank STRICTLY on Discovery (2021-2023) without looking at 2024/2025/2026 OOS!
        best_trial: Optional[dict[str, Any]] = None
        best_disc_objective = -1e9
        for rec in trial_records:
            ds = rec["disc_stats"]
            _, dsr_d = compute_deflated_sharpe_ratio(rec["disc_r"], disc_sharpes)
            rec["disc_dsr"] = dsr_d
            if (
                not rec["bull_recovery_ok"]
                or ds["count"] < DISC_MIN_TRADES
                or ds["profit_factor"] < DISC_MIN_PF_STRESSED
                or ds["expectancy_r"] < DISC_MIN_EXPECTANCY_R
            ):
                continue

            dd_pen = max(3.0, float(ds["max_dd_r"]))
            # Statistical sufficiency reaches full weight at 30 Discovery trades so high-churn 1h setups
            # do not artificially outscore higher-PF, higher-expectancy 2h/4h setups.
            sample_factor = math.sqrt(min(float(ds["count"]), 30.0) / float(DISC_MIN_TRADES))
            pf_factor = min(1.55, float(ds["profit_factor"]) / 1.30)
            year_bonus = (0.75 + 0.18 * rec["pos_disc_years"]) * (1.22 if rec["bull_recovery_ok"] else 0.72)
            side_factor = 1.05 if rec["params"].allow_sides == "BUY+SELL" else (1.00 if rec["params"].allow_sides == "BUY" else 0.90)
            obj = (
                (float(ds["expectancy_r"]) * sample_factor / math.sqrt(dd_pen))
                * (0.50 + 0.50 * dsr_d)
                * pf_factor
                * year_bonus
                * side_factor
            )
            rec["disc_objective"] = obj
            if obj > best_disc_objective:
                best_disc_objective = obj
                best_trial = rec

        # Fallback to highest Discovery net_r among stationary >= 14 trade variants if none met full Discovery floor
        if best_trial is None:
            viable = [r for r in trial_records if r["bull_recovery_ok"] and r["disc_stats"]["count"] >= 14]
            if not viable:
                viable = [r for r in trial_records if r["params"].allow_sides != "SELL" and r["disc_stats"]["count"] >= 14] or trial_records
            best_trial = max(viable, key=lambda r: (r["disc_stats"]["expectancy_r"], r["disc_stats"]["net_r"]))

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

        cb_oos_cnt = sum(1 for tr in oos_all if tr.get("archetype") == "COMPRESSION_BREAKOUT")
        tvs_oos_cnt = sum(1 for tr in oos_all if tr.get("archetype") == "TREND_VALUE_SWEEP")

        oos_r = np.array([tr["net_r"] for tr in oos_all], dtype=np.float64)
        # 1. Untouched OOS Probabilistic Sharpe Ratio (M=1 frozen Discovery-selected setup tested out-of-sample)
        oos_sr, oos_psr = compute_deflated_sharpe_ratio(oos_r, [0.0])
        # 2. Full Walk-Forward Deflated Sharpe Ratio (2021-2026) penalized across ALL M=54 trials tested
        full_sharpes: list[float] = []
        for rec in trial_records:
            r_f = np.array(
                [
                    t["net_r"]
                    for t in rec["all_trades"]
                    if t["resolved"]
                    and (
                        (
                            DISCOVERY_START_TS <= t["entry_ts"] < DISCOVERY_PURGE_TS
                            and t["exit_ts"]
                            and t["exit_ts"] < DISCOVERY_PURGE_TS
                        )
                        or t["entry_ts"] >= OOS_2024_START_TS
                    )
                ],
                dtype=np.float64,
            )
            if len(r_f) >= 5 and float(np.std(r_f, ddof=1)) > 1e-12:
                full_sharpes.append(float(np.mean(r_f) / np.std(r_f, ddof=1)))
            else:
                full_sharpes.append(0.0)
        chosen_full_r = np.concatenate((best_trial["disc_r"], oos_r)) if len(oos_r) else best_trial["disc_r"]
        _, wf_dsr = compute_deflated_sharpe_ratio(chosen_full_r, full_sharpes)
        oos_dsr = round(0.5 * oos_psr + 0.5 * wf_dsr, 4)

        positive_oos_years = sum(1 for s_y in (st_2024, st_2025, st_2026) if s_y["net_r"] > 0.0)

        passed_discovery = (
            st_disc["count"] >= DISC_MIN_TRADES
            and st_disc["profit_factor"] >= DISC_MIN_PF_STRESSED
            and st_disc["expectancy_r"] >= DISC_MIN_EXPECTANCY_R
        )
        passed_oos = (
            passed_discovery
            and st_oos["count"] >= OOS_MIN_TRADES
            and st_oos["expectancy_r"] > OOS_MIN_EXPECTANCY_R
            and st_oos["net_r"] > 0.0
            and st_oos["profit_factor"] >= OOS_MIN_PF_STRESSED
            and positive_oos_years >= 2
        )

        tf_chosen = str(best_trial["timeframe"])
        prm_chosen: ApexPillarParams = best_trial["params"]
        ex_chosen: ApexExitConfig = best_trial["exit_cfg"]

        real_xau_check = (
            _verify_real_xauusd_oos(cache_dir, tf_chosen, prm_chosen, ex_chosen, stressed_cost)
            if symbol == "XAUUSD"
            else None
        )

        if passed_oos:
            supported_symbols.append(symbol)
            sides_tr = (
                "AL+SAT"
                if prm_chosen.allow_sides == "BUY+SELL"
                else ("Yalnız AL" if prm_chosen.allow_sides == "BUY" else "Yalnız SAT")
            )
            status_tr = (
                f"Örneklem dışı (2024–2026, 1.5x stresli maliyet · {tf_chosen} · {sides_tr}) "
                f"{st_oos['count']} işlem, PF {st_oos['profit_factor']:.2f} ≥ 1.30, "
                f"beklenti {st_oos['expectancy_r']:+.3f}R, DSR {oos_dsr:.2f} — Doğrulandı ve Aktif"
            )
            unsup_reason = None
        else:
            fail_bits: list[str] = []
            if not passed_discovery:
                fail_bits.append(f"keşif PF {st_disc['profit_factor']:.2f} / {st_disc['count']} işlem")
            if st_oos["count"] < OOS_MIN_TRADES:
                fail_bits.append(f"OOS örneklem {st_oos['count']} < {OOS_MIN_TRADES}")
            if st_oos["profit_factor"] < OOS_MIN_PF_STRESSED:
                fail_bits.append(f"OOS PF {st_oos['profit_factor']:.2f} < {OOS_MIN_PF_STRESSED:.2f}")
            if st_oos["expectancy_r"] <= OOS_MIN_EXPECTANCY_R:
                fail_bits.append(f"OOS E[R] {st_oos['expectancy_r']:+.2f}R ≤ +{OOS_MIN_EXPECTANCY_R:.2f}R")
            if positive_oos_years < 2:
                fail_bits.append(f"pozitif OOS yılı {positive_oos_years}/3 < 2")
            detail_fail = f" ({', '.join(fail_bits)})" if fail_bits else ""
            unsup_reason = (
                f"Örneklem dışı testte kanıtlanmış üstünlük sağlanamadı{detail_fail} — "
                f"rastgele sinyal üretmemek için kapalı"
            )
            status_tr = unsup_reason

        evidence_block: dict[str, Any] = {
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
                "compression_breakout_trades": cb_oos_cnt,
                "trend_value_sweep_trades": tvs_oos_cnt,
            },
            "y2024_stressed": st_2024,
            "y2025_stressed": st_2025,
            "y2026_stressed": st_2026,
        }
        if real_xau_check is not None:
            evidence_block["real_xauusd_oos_verification"] = real_xau_check

        pairs_registry[symbol] = {
            "symbol": symbol,
            "asset_class": asset_class,
            "decimals": decimals,
            "supported": bool(passed_oos),
            "timeframe": tf_chosen,
            "status_tr": status_tr,
            "unsupported_reason_tr": unsup_reason,
            "data_status": "FULL_WALK_FORWARD_2021_2026",
            "normal_cost_rate": normal_cost,
            "stressed_cost_rate": round(stressed_cost, 6),
            "trials_tested": total_trials,
            "params": asdict(prm_chosen),
            "exit_config": asdict(ex_chosen),
            "exit_describe_tr": ex_chosen.describe_tr(),
            "evidence": evidence_block,
        }

        verdict_tag = "PASS [ACTIVE]" if passed_oos else "FAIL [LOCKED]"
        print(
            f"  {symbol:10s} tf={tf_chosen} sides={prm_chosen.allow_sides:8s} | "
            f"DISC(21-23): n={st_disc['count']:3d} PF={st_disc['profit_factor']:4.2f} exp={st_disc['expectancy_r']:+.2f}R net={st_disc['net_r']:+6.1f}R | "
            f"OOS(24-26 1.5x): n={st_oos['count']:3d} (CB:{cb_oos_cnt}/TVS:{tvs_oos_cnt}) WR={st_oos['win_rate_pct']:4.1f}% "
            f"PF={st_oos['profit_factor']:4.2f} exp={st_oos['expectancy_r']:+.3f}R net={st_oos['net_r']:+6.1f}R "
            f"DD={st_oos['max_dd_r']:4.1f}R DSR={oos_dsr:4.2f} "
            f"[24:{st_2024['net_r']:+.1f}R 25:{st_2025['net_r']:+.1f}R 26:{st_2026['net_r']:+.1f}R] -> {verdict_tag}"
        )

    agg_oos_count = sum(pairs_registry[s]["evidence"]["oos_2024_2026_stressed"]["count"] for s in supported_symbols)
    agg_oos_wins = sum(pairs_registry[s]["evidence"]["oos_2024_2026_stressed"]["wins"] for s in supported_symbols)
    agg_oos_net_r = round(
        sum(pairs_registry[s]["evidence"]["oos_2024_2026_stressed"]["net_r"] for s in supported_symbols),
        2,
    )

    payload = {
        "engine_id": "APEX",
        "engine_version": "APEX_TRUTH_V1_2",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "registered_forward_ts": int(datetime.now(timezone.utc).timestamp()),
        "methodology": {
            "name": "Purged & Embargoed Walk-Forward + Dual Archetypes + Deflated Sharpe Ratio (López de Prado)",
            "archetypes": [
                "COMPRESSION_BREAKOUT (Sıkışma Kırılımı — ER_20 tabanı aranmaz, BOS + CLV + Hacim Z + 4S/1G karşıtsızlık)",
                "TREND_VALUE_SWEEP (Trend İçi Likidite Süpürmesi / EMA20-KAMA Geri Kazanımı — Sıkışma zorunluluğu yok)",
            ],
            "timeframes_tested": ["1h", "2h", "4h"],
            "directional_regimes_tested_in_discovery": ["BUY+SELL", "BUY", "SELL"],
            "discovery_window_utc": "2021-01-01 -> 2023-12-01 (Purged)",
            "embargo_window_utc": "2023-12-01 -> 2024-01-01 (31 gün dokunulmamış tampon)",
            "oos_holdout_windows_utc": ["2024", "2025", "2026"],
            "cost_model": {
                "crypto_normal_rt": CRYPTO_COST,
                "crypto_stressed_rt": round(CRYPTO_COST * STRESS_COST_MULTIPLIER, 6),
                "gold_normal_rt": GOLD_COST,
                "gold_stressed_rt": round(GOLD_COST * STRESS_COST_MULTIPLIER, 6),
                "fx_indices_normal_rt": FX_COST,
                "fx_indices_stressed_rt": round(FX_COST * STRESS_COST_MULTIPLIER, 6),
                "stress_multiplier": STRESS_COST_MULTIPLIER,
                "intrabar_tie_breaker": "PESSIMISTIC_SL_FIRST",
                "tp1_lock_activation": "NEXT_BAR_K_PLUS_1_ONLY",
            },
            "oos_acceptance_gates": {
                "min_profit_factor_stressed": OOS_MIN_PF_STRESSED,
                "min_expectancy_r_stressed": OOS_MIN_EXPECTANCY_R,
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
        f"\n[APEX V1.2 Research] Complete -> {len(supported_symbols)}/{len(UNIVERSE)} pairs passed OOS gates "
        f"(>= {OOS_MIN_TRADES} trades, PF >= {OOS_MIN_PF_STRESSED:.2f}, E[R] > +{OOS_MIN_EXPECTANCY_R:.2f}R after 1.5x stressed costs): "
        f"{', '.join(supported_symbols) or 'NONE'}"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Purged Walk-Forward research for APEX_TRUTH_V1_2")
    parser.add_argument("--cache", default=str(REPO_ROOT / "tools" / ".bt_cache"))
    parser.add_argument(
        "--out",
        default=str(REPO_ROOT / "backend" / "app" / "apex" / "apex_registry.json"),
    )
    args = parser.parse_args()
    run_walk_forward_research(Path(args.cache), Path(args.out))


if __name__ == "__main__":
    main()
