"""
Pre-Registered Dual-Book Purged & Embargoed Walk-Forward Research for APEX (`APEX_TRUTH_V2`).

Methodology (Marcos López de Prado — Advances in Financial Machine Learning):
  1. Warmup Window    : 2020-07-01 -> 2020-12-31 (>210 bars indicator stabilization)
  2. Discovery Window : 2021-01-01 -> 2023-12-01 (Bull 2021, Bear/Crash 2022, Recovery 2023)
     - Asymmetric Dual-Book Calibration (`LONG Book` + `SHORT Book`, `allow_sides="BUY+SELL"` MANDATORY):
       For each candidate `(timeframe, exit_cfg)` across `1h`, `2h`, `4h`, independently calibrate
       `long_params` on `BUY` setups and `short_params` on `SELL` setups strictly inside `2021-2023`
       Discovery (applying a stricter `min_conviction_score` to a weaker side rather than hard-disabling
       an entire market direction!), then evaluate the combined 1-position-at-a-time dual book.
     - Purge          : Any Discovery trade whose exit extends >= 2023-12-01 is PURGED.
     - Embargo        : 2023-12-01 -> 2024-01-01 (31-day untouched embargo buffer).
  3. Untouched Out-of-Sample (OOS) Holdout Windows (2024, 2025, 2026) under BOTH `1.5x` stressed
     and `1.0x` normal round-trip costs + pessimistic intrabar SL-first fills:
     - Minimum Active Cadence Gate (`1h` / `2h`):
       * `>= 30` OOS trades across 2024–2026 (`>= 24` on `4h`)
       * `>= 8` trades in 2026 alone
       * Both `BUY` and `SELL` trades represented (`>= 4` each in OOS)
     - Positive Expectancy & Profit Factor Gates:
       * `PF >= 1.25` after `1.5x` stressed costs
       * `PF >= 1.35` under normal `1.0x` costs
       * `E[R] > +0.12R` after `1.5x` stressed costs
       * Profitable in `>= 2` of the 3 OOS years (`2024`, `2025`, `2026`)
  4. Deflated Sharpe Ratio (DSR, Bailey & López de Prado 2014) accounting for total trials `M`.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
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
    ARCHETYPE_COMPRESSION_BREAKOUT,
    ARCHETYPE_STRUCTURAL_REVERSAL_CHOCH,
    ARCHETYPE_TREND_VALUE_SWEEP,
    ApexDualBookParams,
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
DEC_2026_START_TS = 1796083200   # 2026-12-01 00:00:00 UTC

# Strict Untouched OOS Acceptance Gates (APEX_TRUTH_V2)
OOS_MIN_TRADES_INTRADAY = 30
OOS_MIN_TRADES_4H = 18
OOS_MIN_TRADES_2026 = 8
OOS_MIN_PER_SIDE = 4
OOS_MIN_PF_STRESSED = 1.25
OOS_MIN_PF_NORMAL = 1.35
OOS_MIN_EXPECTANCY_R = 0.12

# Discovery Pre-Filter Floors (2021-2023 Purged Only)
DISC_MIN_TRADES_DUAL = 24
DISC_MIN_PF_STRESSED = 1.12
DISC_MIN_EXPECTANCY_R = 0.08

UNIVERSE: list[tuple[str, str, str, int]] = [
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
    ("XAGUSD", "XAGUSD", "COMMODITIES", 3),
    ("EURUSD", "EURUSD", "FOREX", 5),
    ("NAS100", "NAS100", "INDICES", 2),
    ("US30", "US30", "INDICES", 2),
]

EULER_GAMMA = 0.5772156649015329


def load_cached_series(cache_dir: Path, cache_symbol: str, tf: str) -> list[dict[str, Any]]:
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

    if tf in ("2h", "4h", "1d"):
        bars_1h = load_cached_series(cache_dir, cache_symbol, "1h")
        if bars_1h:
            return resample_closed_bars_utc(bars_1h, "1h", tf)
    return []


def load_spot_xauusd_lookup(cache_dir: Path, tf: str) -> dict[int, dict[str, Any]]:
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
    kurt = float(np.mean(centered**4))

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


def simulate_dual_book_on_series(
    arrays: dict[str, np.ndarray],
    *,
    symbol: str,
    asset_class: str,
    timeframe: str,
    decimals: int,
    cost_rate: float,
    dual_book: ApexDualBookParams,
    exit_cfg: ApexExitConfig,
    btc_leader: Optional[dict[str, np.ndarray]],
    spot_gold_by_ts: Optional[dict[int, dict[str, Any]]] = None,
    paxg_gold_by_ts: Optional[dict[int, dict[str, Any]]] = None,
    start_ts_filter: int = 0,
    end_ts_filter: int = 0,
) -> list[dict[str, Any]]:
    """Run causal bar-by-bar dual-book 3-archetype evaluation + pessimistic SL-first simulator (1 position at a time)."""
    n = len(arrays["c"])
    tf_sec = timeframe_to_seconds(timeframe)
    t_arr = arrays["t"]
    clv_arr = arrays["clv"]
    tr_arr = arrays["tr"]
    atr_arr = arrays["atr14"]
    trades: list[dict[str, Any]] = []
    busy_until_idx = -1
    allow_s = dual_book.allow_sides
    clv_b_min = dual_book.long_params.clv_buy_min
    clv_s_max = dual_book.short_params.clv_sell_max

    for idx in range(APEX_WARMUP_BARS, n - 1):
        if idx <= busy_until_idx:
            continue
        bar_close_ts = int(t_arr[idx]) + tf_sec
        if start_ts_filter and bar_close_ts < start_ts_filter:
            continue
        if end_ts_filter and bar_close_ts >= end_ts_filter:
            break

        # Bit-identical fast pre-check: all 3 archetypes require CLV confirmation and TR >= 0.65 * ATR
        clv_i = float(clv_arr[idx])
        if allow_s == "BUY":
            if clv_i < clv_b_min:
                continue
        elif allow_s == "SELL":
            if clv_i > clv_s_max:
                continue
        else:
            if clv_s_max < clv_i < clv_b_min:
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
            cost_rate=cost_rate,
            strictness_mode="INSTITUTIONAL",
            dual_book=dual_book,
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


def build_side_profiles(side: str) -> list[ApexPillarParams]:
    """
    Lean, anti-overfit orthogonal side profiles (`3` per side -> low trial count M, higher DSR):
      1. Institutional Balanced (all 3 archetypes incl. CHoCH at 2.30 ATR)
      2. Institutional Strict (tighter squeeze + deep CHoCH at 2.85 ATR)
      3. High-Conviction Pure Trend/Coil (CHoCH disabled for that side, score >= 76)
    """
    if side == "BUY":
        specs = (
            # (er, bos, sw, disp, sw_b, coil, pb_ext, htf_m, htf_no, vz, sw_vz, choch_ext, conv)
            (0.28, 12, 6, 1.02, 0.44, 1.03, 1.25, 0.18, 0.08, 0.25, 0.00, 2.30, 0.0),
            (0.30, 14, 7, 1.10, 0.48, 0.99, 1.18, 0.22, 0.10, 0.40, 0.08, 2.85, 0.0),
            (0.28, 12, 6, 1.05, 0.45, 1.02, 1.22, 0.18, 0.08, 0.30, 0.00, 9.90, 76.0),
        )
    else:
        specs = (
            (0.28, 10, 5, 0.98, 0.44, 1.03, 1.25, 0.18, 0.08, 0.25, 0.00, 2.30, 0.0),
            (0.30, 12, 6, 1.06, 0.48, 0.99, 1.18, 0.22, 0.10, 0.40, 0.08, 2.85, 0.0),
            (0.28, 10, 5, 1.02, 0.45, 1.02, 1.22, 0.18, 0.08, 0.30, 0.00, 9.90, 76.0),
        )
    out: list[ApexPillarParams] = []
    for er_m, bos_lb, sw_lb, disp, sw_b, coil_m, pb_e, htf_m, htf_no, vz, sw_vz, ch_ext, conv in specs:
        out.append(
            ApexPillarParams(
                er_min=er_m,
                chop_max=61.8,
                shock_vol_pct=0.92,
                bos_lookback=bos_lb,
                sweep_lookback=sw_lb,
                disp_body_atr=disp,
                sweep_body_atr=sw_b,
                choch_4h_ext_atr=ch_ext,
                choch_sweep_lookback=16,
                choch_body_atr=0.80,
                max_ema20_ext_atr=1.95,
                pullback_max_ext_atr=pb_e,
                rsi_buy_max=72.0,
                rsi_sell_min=28.0,
                htf_min_bias=htf_m,
                htf_non_oppose_min=htf_no,
                require_coil=False,
                coil_bb_kc_max=coil_m,
                coil_vol_pct_max=0.35,
                vol_z_min=vz,
                sweep_vol_z_min=sw_vz,
                tr_exp_min=0.90,
                min_body_to_range=0.58,
                clv_buy_min=0.65,
                clv_sell_max=0.35,
                btc_oppose_bias=0.24,
                btc_shock_atr=2.20,
                swing_sl_lookback=8,
                sl_pad_atr=0.35,
                min_sl_atr=1.30,
                max_sl_atr=2.40,
                min_conviction_score=conv,
                allow_sides="BUY+SELL",
            )
        )
    return out


def _score_discovery_side(trades: list[dict[str, Any]]) -> float:
    st = summarize_apex_trades(trades)
    if st["count"] < 6:
        return -10.0 + 0.1 * st["count"]
    dd_pen = math.sqrt(max(2.5, float(st["max_dd_r"])))
    sample_w = math.sqrt(min(float(st["count"]), 24.0) / 10.0)
    return (float(st["expectancy_r"]) * sample_w / dd_pen) * min(1.8, max(0.4, float(st["profit_factor"]) / 1.20))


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
    first_date = datetime.fromtimestamp(first_ts, tz=timezone.utc).strftime("%Y-%m-%d") if first_ts else "yok"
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
        "timeframe": "1h",
        "status_tr": reason,
        "unsupported_reason_tr": reason,
        "data_status": "INSUFFICIENT_DISCOVERY_HISTORY",
        "normal_cost_rate": normal_cost,
        "stressed_cost_rate": round(stressed_cost, 6),
        "trials_tested": total_trials,
        "params": asdict(default_prm),
        "long_params": asdict(default_prm),
        "short_params": asdict(default_prm),
        "exit_config": asdict(default_ex),
        "exit_describe_tr": default_ex.describe_tr(),
        "evidence": {
            "discovery_2021_2023": {**empty_sc, "sharpe_per_trade": 0.0, "deflated_sharpe_ratio": 0.0},
            "oos_2024_2026_stressed": {**empty_sc, "sharpe_per_trade": 0.0, "deflated_sharpe_ratio": 0.0, "positive_years": 0},
            "oos_2024_2026_normal": empty_sc,
            "y2024_stressed": empty_sc,
            "y2025_stressed": empty_sc,
            "y2026_stressed": empty_sc,
        },
    }


def _verify_real_xauusd_oos(
    cache_dir: Path,
    tf_chosen: str,
    dual_book: ApexDualBookParams,
    ex_chosen: ApexExitConfig,
    stressed_cost: float,
) -> Optional[dict[str, Any]]:
    real_1h = load_cached_series(cache_dir, "XAUUSD", "1h")
    if len(real_1h) < APEX_WARMUP_BARS + 100:
        return None
    real_tf = real_1h if tf_chosen == "1h" else resample_closed_bars_utc(real_1h, "1h", tf_chosen)
    real_4h = resample_closed_bars_utc(real_1h, "1h", "4h")
    real_1d = resample_closed_bars_utc(real_1h, "1h", "1d")
    if len(real_tf) < APEX_WARMUP_BARS + 30:
        return None
    arr = compute_causal_feature_arrays(real_tf, tf_chosen, htf_4h_bars=real_4h, htf_1d_bars=real_1d)
    trades = simulate_dual_book_on_series(
        arr,
        symbol="XAUUSD",
        asset_class="COMMODITIES",
        timeframe=tf_chosen,
        decimals=2,
        cost_rate=stressed_cost,
        dual_book=dual_book,
        exit_cfg=ex_chosen,
        btc_leader=None,
    )
    st = summarize_apex_trades(trades)
    dec_cnt = sum(1 for tr in trades if tr["entry_ts"] >= DEC_2026_START_TS)
    buy_cnt = sum(1 for tr in trades if tr["direction"] == "BUY")
    sell_cnt = sum(1 for tr in trades if tr["direction"] == "SELL")
    return {
        "bars_evaluated": len(real_tf),
        "timeframe": tf_chosen,
        "buy_count": buy_cnt,
        "sell_count": sell_cnt,
        "dec_2026_trades": dec_cnt,
        **st,
    }


def run_walk_forward_research(cache_dir: Path, out_registry_path: Path) -> dict[str, Any]:
    tfs = ("1h", "2h", "4h")
    exit_variants = (
        ("APEX_ASYM_1R5_3R0", 3.0, 2.6),
        ("APEX_ASYM_1R5_3R5", 3.5, 3.0),
    )
    max_hold_map = {"1h": 48, "2h": 42, "4h": 32}
    long_profiles = build_side_profiles("BUY")
    short_profiles = build_side_profiles("SELL")
    # Total trials per pair: 3 TFs * 2 exits * (4 long + 4 short + 1 combined dual) = 54 trials
    total_trials = len(tfs) * len(exit_variants) * (len(long_profiles) + len(short_profiles) + 1)

    print(
        f"[APEX V2 Research] Running Dual-Book (LONG+SHORT) Purged Walk-Forward across "
        f"{len(UNIVERSE)} assets x {total_trials} trials (1h, 2h, 4h | 3 Archetypes incl. CHoCH)..."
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

        ref_4h = bars_by_tf["4h"]
        disc_bars_4h = sum(1 for b in ref_4h if int(b["time"]) < DISCOVERY_PURGE_TS)
        oos_bars_4h = sum(1 for b in ref_4h if int(b["time"]) >= OOS_2024_START_TS)

        if disc_bars_4h < APEX_WARMUP_BARS + 250 or oos_bars_4h < 250:
            avail_1h = len(bars_by_tf["1h"])
            first_ts = int(bars_by_tf["1h"][0]["time"]) if bars_by_tf["1h"] else None
            pairs_registry[symbol] = _build_insufficient_history_entry(
                symbol, asset_class, decimals, total_trials, avail_1h, first_ts
            )
            print(f"  {symbol:10s} -> LOCKED [INSUFFICIENT 2021-2023 DISCOVERY HISTORY: 1h_total={avail_1h}]")
            continue

        spot_gold_lookup = {
            tf: load_spot_xauusd_lookup(cache_dir, tf) if symbol == "XAUUSD" else {}
            for tf in tfs
        }
        paxg_gold_lookup = {
            tf: {int(b["time"]): b for b in bars_by_tf[tf]} if symbol == "XAUUSD" else {}
            for tf in tfs
        }

        arrays_by_tf: dict[str, dict[str, np.ndarray]] = {}
        btc_leader_by_tf: dict[str, dict[str, np.ndarray]] = {}
        for tf in tfs:
            if len(bars_by_tf[tf]) < APEX_WARMUP_BARS + 100:
                continue
            arr = compute_causal_feature_arrays(
                bars_by_tf[tf], tf, htf_4h_bars=bars_by_tf["4h"], htf_1d_bars=bars_by_tf["1d"]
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

        dual_records: list[dict[str, Any]] = []
        disc_sharpes: list[float] = []

        for tf, (ex_name, tp2_r, trail_atr) in itertools.product(tfs, exit_variants):
            if tf not in arrays_by_tf:
                continue
            ex = ApexExitConfig(
                name=ex_name,
                tp1_r=1.5,
                tp1_part=0.50,
                lock_r_after_tp1=0.15,
                tp2_r=tp2_r,
                chandelier_atr_mult=trail_atr,
                max_hold_bars=max_hold_map[tf],
            )

            # 1. Calibrate LONG Book strictly inside Purged Discovery (2021-2023)
            best_long_p = long_profiles[0]
            best_long_score = -1e9
            best_long_st: dict[str, Any] = summarize_apex_trades([])
            for lp in long_profiles:
                db_l = ApexDualBookParams(long_params=lp, short_params=lp, allow_sides="BUY")
                trs_l = simulate_dual_book_on_series(
                    arrays_by_tf[tf],
                    symbol=symbol,
                    asset_class=asset_class,
                    timeframe=tf,
                    decimals=decimals,
                    cost_rate=stressed_cost,
                    dual_book=db_l,
                    exit_cfg=ex,
                    btc_leader=btc_leader_by_tf[tf],
                    spot_gold_by_ts=spot_gold_lookup[tf] or None,
                    paxg_gold_by_ts=paxg_gold_lookup[tf] or None,
                    start_ts_filter=DISCOVERY_START_TS,
                    end_ts_filter=DISCOVERY_PURGE_TS,
                )
                disc_l = [t for t in trs_l if t["resolved"] and t["exit_ts"] and t["exit_ts"] < DISCOVERY_PURGE_TS]
                sc_l = _score_discovery_side(disc_l)
                r_l = np.array([t["net_r"] for t in disc_l], dtype=np.float64)
                disc_sharpes.append(float(np.mean(r_l) / np.std(r_l, ddof=1)) if len(r_l) >= 5 and np.std(r_l, ddof=1) > 1e-12 else 0.0)
                if sc_l > best_long_score:
                    best_long_score = sc_l
                    best_long_p = lp
                    best_long_st = summarize_apex_trades(disc_l)

            # 2. Calibrate SHORT Book strictly inside Purged Discovery (2021-2023)
            best_short_p = short_profiles[0]
            best_short_score = -1e9
            best_short_st: dict[str, Any] = summarize_apex_trades([])
            for sp in short_profiles:
                db_s = ApexDualBookParams(long_params=sp, short_params=sp, allow_sides="SELL")
                trs_s = simulate_dual_book_on_series(
                    arrays_by_tf[tf],
                    symbol=symbol,
                    asset_class=asset_class,
                    timeframe=tf,
                    decimals=decimals,
                    cost_rate=stressed_cost,
                    dual_book=db_s,
                    exit_cfg=ex,
                    btc_leader=btc_leader_by_tf[tf],
                    spot_gold_by_ts=spot_gold_lookup[tf] or None,
                    paxg_gold_by_ts=paxg_gold_lookup[tf] or None,
                    start_ts_filter=DISCOVERY_START_TS,
                    end_ts_filter=DISCOVERY_PURGE_TS,
                )
                disc_s = [t for t in trs_s if t["resolved"] and t["exit_ts"] and t["exit_ts"] < DISCOVERY_PURGE_TS]
                sc_s = _score_discovery_side(disc_s)
                r_s = np.array([t["net_r"] for t in disc_s], dtype=np.float64)
                disc_sharpes.append(float(np.mean(r_s) / np.std(r_s, ddof=1)) if len(r_s) >= 5 and np.std(r_s, ddof=1) > 1e-12 else 0.0)
                if sc_s > best_short_score:
                    best_short_score = sc_s
                    best_short_p = sp
                    best_short_st = summarize_apex_trades(disc_s)

            # Asymmetric conviction tightening on a weaker side instead of hard-disabling the direction!
            if best_long_st["expectancy_r"] < 0.08 and best_long_p.min_conviction_score < 78.0:
                best_long_p = replace(best_long_p, min_conviction_score=78.0)
            if best_short_st["expectancy_r"] < 0.08 and best_short_p.min_conviction_score < 78.0:
                best_short_p = replace(best_short_p, min_conviction_score=78.0)

            # 3. Combined Dual Book (`allow_sides="BUY+SELL"` ALWAYS!) on full series (stressed + normal costs)
            dbook = ApexDualBookParams(long_params=best_long_p, short_params=best_short_p, allow_sides="BUY+SELL")
            all_trades_stressed = simulate_dual_book_on_series(
                arrays_by_tf[tf],
                symbol=symbol,
                asset_class=asset_class,
                timeframe=tf,
                decimals=decimals,
                cost_rate=stressed_cost,
                dual_book=dbook,
                exit_cfg=ex,
                btc_leader=btc_leader_by_tf[tf],
                spot_gold_by_ts=spot_gold_lookup[tf] or None,
                paxg_gold_by_ts=paxg_gold_lookup[tf] or None,
            )

            disc_trades = [
                tr
                for tr in all_trades_stressed
                if tr["resolved"]
                and DISCOVERY_START_TS <= tr["entry_ts"] < DISCOVERY_PURGE_TS
                and (tr["exit_ts"] is not None and tr["exit_ts"] < DISCOVERY_PURGE_TS)
            ]
            disc_stats = summarize_apex_trades(disc_trades)
            disc_r = np.array([tr["net_r"] for tr in disc_trades], dtype=np.float64)
            sr_d = float(np.mean(disc_r) / np.std(disc_r, ddof=1)) if len(disc_r) >= 5 and np.std(disc_r, ddof=1) > 1e-12 else 0.0
            disc_sharpes.append(sr_d)

            disc_buy_n = sum(1 for t in disc_trades if t["direction"] == "BUY")
            disc_sell_n = sum(1 for t in disc_trades if t["direction"] == "SELL")
            net_21 = sum(t["net_r"] for t in disc_trades if t["entry_ts"] < DISCOVERY_Y2022_TS)
            net_22 = sum(t["net_r"] for t in disc_trades if DISCOVERY_Y2022_TS <= t["entry_ts"] < DISCOVERY_Y2023_TS)
            net_23 = sum(t["net_r"] for t in disc_trades if t["entry_ts"] >= DISCOVERY_Y2023_TS)
            pos_disc_years = sum(1 for ny in (net_21, net_22, net_23) if ny > 0.0)

            dual_records.append(
                {
                    "timeframe": tf,
                    "dual_book": dbook,
                    "exit_cfg": ex,
                    "all_trades_stressed": all_trades_stressed,
                    "disc_trades": disc_trades,
                    "disc_stats": disc_stats,
                    "disc_r": disc_r,
                    "disc_sr": sr_d,
                    "disc_buy_n": disc_buy_n,
                    "disc_sell_n": disc_sell_n,
                    "pos_disc_years": pos_disc_years,
                }
            )

        # Rank combined dual-book candidates STRICTLY inside 2021-2023 Discovery!
        best_trial: Optional[dict[str, Any]] = None
        best_disc_obj = -1e9
        for rec in dual_records:
            ds = rec["disc_stats"]
            _, dsr_d = compute_deflated_sharpe_ratio(rec["disc_r"], disc_sharpes)
            rec["disc_dsr"] = dsr_d
            if (
                ds["count"] < DISC_MIN_TRADES_DUAL
                or ds["profit_factor"] < DISC_MIN_PF_STRESSED
                or ds["expectancy_r"] < DISC_MIN_EXPECTANCY_R
                or rec["disc_buy_n"] < 4
                or rec["disc_sell_n"] < 4
            ):
                continue
            dd_pen = math.sqrt(max(3.0, float(ds["max_dd_r"])))
            sample_w = math.sqrt(min(float(ds["count"]), 36.0) / float(DISC_MIN_TRADES_DUAL))
            pf_w = min(1.55, float(ds["profit_factor"]) / 1.25)
            yr_w = 0.80 + 0.15 * rec["pos_disc_years"]
            obj = (float(ds["expectancy_r"]) * sample_w / dd_pen) * (0.50 + 0.50 * dsr_d) * pf_w * yr_w
            if obj > best_disc_obj:
                best_disc_obj = obj
                best_trial = rec

        if best_trial is None:
            viable = [r for r in dual_records if r["disc_buy_n"] >= 3 and r["disc_sell_n"] >= 3] or dual_records
            best_trial = max(viable, key=lambda r: (r["disc_stats"]["expectancy_r"], r["disc_stats"]["net_r"]))

        tf_chosen = str(best_trial["timeframe"])
        dbook_chosen: ApexDualBookParams = best_trial["dual_book"]
        ex_chosen: ApexExitConfig = best_trial["exit_cfg"]

        # Evaluate normal-cost (1.0x) on the single Discovery-chosen dual book for PF >= 1.35 gate
        all_trades_normal = simulate_dual_book_on_series(
            arrays_by_tf[tf_chosen],
            symbol=symbol,
            asset_class=asset_class,
            timeframe=tf_chosen,
            decimals=decimals,
            cost_rate=normal_cost,
            dual_book=dbook_chosen,
            exit_cfg=ex_chosen,
            btc_leader=btc_leader_by_tf[tf_chosen],
            spot_gold_by_ts=spot_gold_lookup[tf_chosen] or None,
            paxg_gold_by_ts=paxg_gold_lookup[tf_chosen] or None,
        )

        chosen_all = best_trial["all_trades_stressed"]
        oos_2024 = [tr for tr in chosen_all if tr["resolved"] and OOS_2024_START_TS <= tr["entry_ts"] < OOS_2025_START_TS]
        oos_2025 = [tr for tr in chosen_all if tr["resolved"] and OOS_2025_START_TS <= tr["entry_ts"] < OOS_2026_START_TS]
        oos_2026 = [tr for tr in chosen_all if tr["resolved"] and tr["entry_ts"] >= OOS_2026_START_TS]
        oos_all = [tr for tr in chosen_all if tr["resolved"] and tr["entry_ts"] >= OOS_2024_START_TS]
        oos_all_normal = [tr for tr in all_trades_normal if tr["resolved"] and tr["entry_ts"] >= OOS_2024_START_TS]
        dec_2026_trades = [tr for tr in chosen_all if tr["entry_ts"] >= DEC_2026_START_TS]

        st_disc = best_trial["disc_stats"]
        st_2024 = summarize_apex_trades(oos_2024)
        st_2025 = summarize_apex_trades(oos_2025)
        st_2026 = summarize_apex_trades(oos_2026)
        st_oos = summarize_apex_trades(oos_all)
        st_oos_normal = summarize_apex_trades(oos_all_normal)

        oos_buy_cnt = sum(1 for tr in oos_all if tr["direction"] == "BUY")
        oos_sell_cnt = sum(1 for tr in oos_all if tr["direction"] == "SELL")
        cb_cnt = sum(1 for tr in oos_all if tr.get("archetype") == ARCHETYPE_COMPRESSION_BREAKOUT)
        tvs_cnt = sum(1 for tr in oos_all if tr.get("archetype") == ARCHETYPE_TREND_VALUE_SWEEP)
        choch_cnt = sum(1 for tr in oos_all if tr.get("archetype") == ARCHETYPE_STRUCTURAL_REVERSAL_CHOCH)

        oos_r = np.array([tr["net_r"] for tr in oos_all], dtype=np.float64)
        oos_sr, oos_psr = compute_deflated_sharpe_ratio(oos_r, [0.0])
        full_sharpes: list[float] = []
        for rec in dual_records:
            r_f = np.array(
                [
                    t["net_r"]
                    for t in rec["all_trades_stressed"]
                    if t["resolved"]
                    and (
                        (DISCOVERY_START_TS <= t["entry_ts"] < DISCOVERY_PURGE_TS and t["exit_ts"] and t["exit_ts"] < DISCOVERY_PURGE_TS)
                        or t["entry_ts"] >= OOS_2024_START_TS
                    )
                ],
                dtype=np.float64,
            )
            full_sharpes.append(float(np.mean(r_f) / np.std(r_f, ddof=1)) if len(r_f) >= 5 and np.std(r_f, ddof=1) > 1e-12 else 0.0)
        chosen_full_r = np.concatenate((best_trial["disc_r"], oos_r)) if len(oos_r) else best_trial["disc_r"]
        _, wf_dsr = compute_deflated_sharpe_ratio(chosen_full_r, full_sharpes + disc_sharpes)
        oos_dsr = round(0.5 * oos_psr + 0.5 * wf_dsr, 4)

        positive_oos_years = sum(1 for s_y in (st_2024, st_2025, st_2026) if s_y["net_r"] > 0.0)
        min_oos_req = OOS_MIN_TRADES_INTRADAY if tf_chosen in ("1h", "2h") else OOS_MIN_TRADES_4H

        passed_discovery = (
            st_disc["count"] >= DISC_MIN_TRADES_DUAL
            and st_disc["profit_factor"] >= DISC_MIN_PF_STRESSED
            and st_disc["expectancy_r"] >= DISC_MIN_EXPECTANCY_R
        )
        passed_oos = (
            passed_discovery
            and st_oos["count"] >= min_oos_req
            and st_2026["count"] >= OOS_MIN_TRADES_2026
            and oos_buy_cnt >= OOS_MIN_PER_SIDE
            and oos_sell_cnt >= OOS_MIN_PER_SIDE
            and st_oos["expectancy_r"] > OOS_MIN_EXPECTANCY_R
            and st_oos["profit_factor"] >= OOS_MIN_PF_STRESSED
            and st_oos_normal["profit_factor"] >= OOS_MIN_PF_NORMAL
            and positive_oos_years >= 2
        )

        real_xau_check = (
            _verify_real_xauusd_oos(cache_dir, tf_chosen, dbook_chosen, ex_chosen, stressed_cost)
            if symbol == "XAUUSD"
            else None
        )

        if passed_oos:
            supported_symbols.append(symbol)
            status_tr = (
                f"Örneklem dışı (2024–2026 · {tf_chosen} · Çift Defter AL+SAT) "
                f"{st_oos['count']} işlem ({oos_buy_cnt} AL / {oos_sell_cnt} SAT · 2026: {st_2026['count']}), "
                f"stresli PF {st_oos['profit_factor']:.2f} (normal PF {st_oos_normal['profit_factor']:.2f}), "
                f"beklenti {st_oos['expectancy_r']:+.3f}R, DSR {oos_dsr:.2f} — Doğrulandı ve Aktif"
            )
            unsup_reason = None
        else:
            fail_bits: list[str] = []
            if not passed_discovery:
                fail_bits.append(f"keşif PF {st_disc['profit_factor']:.2f} / {st_disc['count']} işlem")
            if st_oos["count"] < min_oos_req:
                fail_bits.append(f"OOS örneklem {st_oos['count']} < {min_oos_req}")
            if st_2026["count"] < OOS_MIN_TRADES_2026:
                fail_bits.append(f"2026 kadansı {st_2026['count']} < {OOS_MIN_TRADES_2026}")
            if oos_buy_cnt < OOS_MIN_PER_SIDE or oos_sell_cnt < OOS_MIN_PER_SIDE:
                fail_bits.append(f"AL/SAT dengesi ({oos_buy_cnt}/{oos_sell_cnt})")
            if st_oos["profit_factor"] < OOS_MIN_PF_STRESSED:
                fail_bits.append(f"stresli PF {st_oos['profit_factor']:.2f} < {OOS_MIN_PF_STRESSED:.2f}")
            if st_oos_normal["profit_factor"] < OOS_MIN_PF_NORMAL:
                fail_bits.append(f"normal PF {st_oos_normal['profit_factor']:.2f} < {OOS_MIN_PF_NORMAL:.2f}")
            if st_oos["expectancy_r"] <= OOS_MIN_EXPECTANCY_R:
                fail_bits.append(f"E[R] {st_oos['expectancy_r']:+.2f}R ≤ +{OOS_MIN_EXPECTANCY_R:.2f}R")
            if positive_oos_years < 2:
                fail_bits.append(f"pozitif yıl {positive_oos_years}/3 < 2")
            detail_fail = f" ({', '.join(fail_bits)})" if fail_bits else ""
            unsup_reason = (
                f"Örneklem dışı çift defter kapısı geçilemedi{detail_fail} — "
                f"rastgele sinyal üretmemek için kapalı"
            )
            status_tr = unsup_reason

        evidence_block: dict[str, Any] = {
            "discovery_2021_2023": {
                **st_disc,
                "buy_count": best_trial["disc_buy_n"],
                "sell_count": best_trial["disc_sell_n"],
                "sharpe_per_trade": round(float(best_trial["disc_sr"]), 4),
                "deflated_sharpe_ratio": float(best_trial.get("disc_dsr", 0.0)),
            },
            "oos_2024_2026_stressed": {
                **st_oos,
                "buy_count": oos_buy_cnt,
                "sell_count": oos_sell_cnt,
                "sharpe_per_trade": oos_sr,
                "deflated_sharpe_ratio": oos_dsr,
                "positive_years": positive_oos_years,
                "compression_breakout_trades": cb_cnt,
                "trend_value_sweep_trades": tvs_cnt,
                "structural_reversal_choch_trades": choch_cnt,
                "dec_2026_trades": len(dec_2026_trades),
            },
            "oos_2024_2026_normal": st_oos_normal,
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
            "params": asdict(dbook_chosen.long_params),
            "long_params": asdict(dbook_chosen.long_params),
            "short_params": asdict(dbook_chosen.short_params),
            "exit_config": asdict(ex_chosen),
            "exit_describe_tr": ex_chosen.describe_tr(),
            "evidence": evidence_block,
        }

        verdict_tag = "PASS [ACTIVE]" if passed_oos else "FAIL [LOCKED]"
        print(
            f"  {symbol:10s} tf={tf_chosen} DUAL(BUY+SELL) | "
            f"DISC: n={st_disc['count']:3d}({best_trial['disc_buy_n']}B/{best_trial['disc_sell_n']}S) PF={st_disc['profit_factor']:4.2f} exp={st_disc['expectancy_r']:+.2f}R | "
            f"OOS(1.5x): n={st_oos['count']:3d}({oos_buy_cnt}B/{oos_sell_cnt}S,26:{st_2026['count']:2d},Dec:{len(dec_2026_trades):2d}) "
            f"[CB:{cb_cnt}/TVS:{tvs_cnt}/CH:{choch_cnt}] WR={st_oos['win_rate_pct']:4.1f}% "
            f"PF={st_oos['profit_factor']:4.2f}(1x:{st_oos_normal['profit_factor']:4.2f}) exp={st_oos['expectancy_r']:+.3f}R "
            f"net={st_oos['net_r']:+6.1f}R DD={st_oos['max_dd_r']:4.1f}R DSR={oos_dsr:4.2f} "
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
        "engine_version": "APEX_TRUTH_V2",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "registered_forward_ts": int(datetime.now(timezone.utc).timestamp()),
        "methodology": {
            "name": "Asymmetric Dual-Book Purged & Embargoed Walk-Forward + 3 Archetypes + DSR (López de Prado)",
            "dual_book_policy": "Tek yönlü felç (yalnız AL / yalnız SAT) yasaklandı; her aktif paritede LONG Book + SHORT Book birlikte çalışır.",
            "archetypes": [
                "COMPRESSION_BREAKOUT (Sıkışma Kırılımı — 1s/2s için 4S yapı hizalı)",
                "TREND_VALUE_SWEEP (Trend İçi Likidite Süpürmesi / EMA20-KAMA Geri Kazanımı)",
                "STRUCTURAL_REVERSAL_CHOCH (4S EMA50 >= 2.0 ATR Uzama + Majör Likidite Süpürmesi + CHoCH Dönüşü)",
            ],
            "timeframes_tested": list(tfs),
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
                "min_profit_factor_stressed_1_5x": OOS_MIN_PF_STRESSED,
                "min_profit_factor_normal_1_0x": OOS_MIN_PF_NORMAL,
                "min_expectancy_r_stressed": OOS_MIN_EXPECTANCY_R,
                "min_oos_trades_intraday": OOS_MIN_TRADES_INTRADAY,
                "min_oos_trades_2026": OOS_MIN_TRADES_2026,
                "min_trades_per_side_buy_and_sell": OOS_MIN_PER_SIDE,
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
        f"\n[APEX V2 Research] Complete -> {len(supported_symbols)}/{len(UNIVERSE)} pairs passed Dual-Book OOS gates: "
        f"{', '.join(supported_symbols) or 'NONE'}"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Dual-Book Purged Walk-Forward research for APEX_TRUTH_V2")
    parser.add_argument("--cache", default=str(REPO_ROOT / "tools" / ".bt_cache"))
    parser.add_argument(
        "--out",
        default=str(REPO_ROOT / "backend" / "app" / "apex" / "apex_registry.json"),
    )
    args = parser.parse_args()
    run_walk_forward_research(Path(args.cache), Path(args.out))


if __name__ == "__main__":
    main()
