# Frozen verbatim from commit 1d31f59 (Anti-Gravity V6) for the XAUUSD fallback engine; only import paths
# were rewritten to this package. DO NOT EDIT: the V12 Gold tournament proves this code reproduces V6.
"""
Dedicated XAUUSD (Gold) Microstructure & Liquidity Profile (`backend/app/nova/gold_microstructure.py`).

Strictly causal (`0..i` closed candles only, `lookahead = 0`) microstructure profiling tuned specifically for Gold:
  1. Institutional Session Liquidity Curve:
     - London/NY Overlap (`12:00–16:30 UTC`): peak liquidity (`1.24x` momentum/orb boost, rapid continuation spacing).
     - London Open (`07:00–12:00 UTC`) & NY Core (`16:30–19:30 UTC`): active directional liquidity (`1.12x`).
     - Asian Session (`00:00–07:00 UTC`): dynamically rotates council weights toward Stop-Hunt Wick Rejections &
       Kernel/VWAP Mean-Reversion (`1.28x`) while damping raw breakout chases (`0.72x`) — preserving signal frequency
       without getting chopped in Asian ranges.
     - CME Daily Maintenance Rollover (`22:00–23:59 UTC`): spread-widening guard.
  2. Stop-Hunt Wick Rejection Microstructure:
     - Measures lower/upper liquidity sweep wicks piercing prior N-bar swing highs/lows or causal session VWAP bands
       with strong Close Location Value (`CLV >= 0.60` bull / `<= 0.40` bear).
  3. Spread/ATR Dynamics & Macro News Shock Resilience:
     - Computes `shock_ratio = max_tr_3bar / slow_atr_48`. During macro shock spikes (`shock_ratio >= 1.9`),
       dynamically scales structural stop buffer (`1.06x .. 1.26x`) and requires wick/CLV stabilization instead of
       entering blindly mid-whipsaw or freezing signal emission.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from app.nova.gold_v6.nfi_freqcore_v12 import _ema, _rolling_max, _rolling_min, _rolling_mean


def compute_gold_microstructure_arrays(
    times: np.ndarray,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    volumes: np.ndarray,
    atr14: np.ndarray,
    timeframe: str = "15m",
    metal_beta_scale: float = 1.0,
) -> dict[str, np.ndarray]:
    """
    Computes strictly causal (`0..i`) XAUUSD microstructure vectors across `n` closed candles.
    Zero future data (`> i`) is ever accessed.

    `metal_beta_scale > 1.0` (e.g. `1.22` for `XAGUSD`) raises the shock threshold proportionally and tightens the
    wick-rejection close requirement (`CLV >= 0.60` / `<= 0.40`) for higher-beta metals. With the default `1.0`
    every output is bit-identical to the original XAUUSD profile.
    """
    n = len(closes)
    session_code = np.zeros(n, dtype=np.int8)  # 0=Asia, 1=London, 2=Lon/NY Overlap, 3=NY Aft, -1=Rollover
    trend_mult = np.ones(n, dtype=np.float64)
    mr_mult = np.ones(n, dtype=np.float64)
    sl_shock_buf = np.ones(n, dtype=np.float64)
    wick_bull_score = np.zeros(n, dtype=np.float64)
    wick_bear_score = np.zeros(n, dtype=np.float64)
    shock_stabilized_bull = np.ones(n, dtype=bool)
    shock_stabilized_bear = np.ones(n, dtype=bool)
    vwap_dist_atr = np.zeros(n, dtype=np.float64)

    if n == 0:
        return {
            "session_code": session_code,
            "trend_mult": trend_mult,
            "mr_mult": mr_mult,
            "sl_shock_buf": sl_shock_buf,
            "wick_bull_score": wick_bull_score,
            "wick_bear_score": wick_bear_score,
            "shock_stabilized_bull": shock_stabilized_bull,
            "shock_stabilized_bear": shock_stabilized_bear,
            "vwap_dist_atr": vwap_dist_atr,
        }

    atr_s = np.maximum(np.nan_to_num(atr14, nan=1e-6), 1e-9)
    atr_slow = np.maximum(_rolling_mean(atr_s, 48), 1e-9)

    # Causal True Range & 3-bar macro shock ratio
    prev_c = np.empty(n, dtype=np.float64)
    prev_c[0] = closes[0]
    if n > 1:
        prev_c[1:] = closes[:-1]
    tr = np.maximum(highs - lows, np.maximum(np.abs(highs - prev_c), np.abs(lows - prev_c)))
    tr_max3 = _rolling_max(tr, 3)
    shock_ratio = tr_max3 / atr_slow

    lb_swing = 18 if timeframe in ("1m", "5m") else (14 if timeframe == "10m" else 12)
    swing_lo = _rolling_min(lows, lb_swing)
    swing_hi = _rolling_max(highs, lb_swing)

    # Causal UTC-day anchored session VWAP
    beta = max(1.0, float(metal_beta_scale))
    clv_bull_req = 0.56 if beta <= 1.0 else 0.60
    clv_bear_req = 0.44 if beta <= 1.0 else 0.40
    shock_thr = 1.85 * beta
    cur_day = -1
    cum_pv = 0.0
    cum_v = 0.0

    for i in range(n):
        ts_i = int(times[i])
        day_k = ts_i // 86400
        hr = (ts_i // 3600) % 24
        mn = (ts_i % 3600) // 60
        hr_frac = hr + mn / 60.0

        o_i, h_i, l_i, c_i = float(opens[i]), float(highs[i]), float(lows[i]), float(closes[i])
        v_i = max(float(volumes[i]), 1.0)
        a_i = float(atr_s[i])

        if day_k != cur_day:
            cur_day = day_k
            cum_pv = 0.0
            cum_v = 0.0

        tp_i = (h_i + l_i + c_i) / 3.0
        cum_pv += tp_i * v_i
        cum_v += v_i
        svwap = cum_pv / max(cum_v, 1e-9)
        vwap_dist_atr[i] = (c_i - svwap) / a_i

        # 1. Session classification & dynamic archetype multipliers
        if hr >= 22:
            session_code[i] = -1
            trend_mult[i] = 0.65
            mr_mult[i] = 0.65
        elif 12.0 <= hr_frac < 16.5:
            # Prime London / New York Overlap (peak global XAUUSD liquidity!)
            session_code[i] = 2
            trend_mult[i] = 1.24
            mr_mult[i] = 1.12
        elif 7.0 <= hr_frac < 12.0:
            # London Session Open & Morning Drive
            session_code[i] = 1
            trend_mult[i] = 1.15
            mr_mult[i] = 1.08
        elif 16.5 <= hr_frac < 20.5:
            # NY Afternoon Session
            session_code[i] = 3
            trend_mult[i] = 1.04
            mr_mult[i] = 1.14
        else:
            # Asian Range & Late-NY Transition: favor stop-hunt wick & envelope reversion over breakout chasing
            session_code[i] = 0
            trend_mult[i] = 0.76
            mr_mult[i] = 1.26

        # 2. Stop-Hunt Wick Rejection Scoring
        rng = max(h_i - l_i, 1e-9)
        clv = (c_i - l_i) / rng
        lower_wick_frac = (min(o_i, c_i) - l_i) / rng
        upper_wick_frac = (h_i - max(o_i, c_i)) / rng

        prev_sw_lo = float(swing_lo[i - 1]) if i >= 1 and math.isfinite(float(swing_lo[i - 1])) else l_i
        prev_sw_hi = float(swing_hi[i - 1]) if i >= 1 and math.isfinite(float(swing_hi[i - 1])) else h_i

        swept_lo = (l_i <= prev_sw_lo + 0.08 * a_i) or (vwap_dist_atr[i] <= -1.15)
        swept_hi = (h_i >= prev_sw_hi - 0.08 * a_i) or (vwap_dist_atr[i] >= 1.15)

        if lower_wick_frac >= 0.38 and clv >= clv_bull_req and rng >= 0.55 * a_i:
            wick_bull_score[i] = min(2.0, 0.75 + lower_wick_frac + (0.45 if swept_lo and c_i > prev_sw_lo else 0.0))
        if upper_wick_frac >= 0.38 and clv <= clv_bear_req and rng >= 0.55 * a_i:
            wick_bear_score[i] = min(2.0, 0.75 + upper_wick_frac + (0.45 if swept_hi and c_i < prev_sw_hi else 0.0))

        # 3. Macro Shock Resilience (`shock_ratio`)
        sr = float(shock_ratio[i]) if math.isfinite(float(shock_ratio[i])) else 1.0
        if sr >= shock_thr:
            sl_shock_buf[i] = min(1.26 * beta, 1.0 + 0.12 * (sr / beta - 1.55) * beta)
            # During violent shock expansion, require candle close stabilization (avoid catching mid-collapse knife)
            cur_tr_ratio = float(tr[i]) / max(float(atr_slow[i]), 1e-9)
            if cur_tr_ratio >= 2.30:
                shock_stabilized_bull[i] = (clv >= 0.55) and (c_i >= o_i)
                shock_stabilized_bear[i] = (clv <= 0.45) and (c_i <= o_i)

    return {
        "session_code": session_code,
        "trend_mult": trend_mult,
        "mr_mult": mr_mult,
        "sl_shock_buf": sl_shock_buf,
        "wick_bull_score": wick_bull_score,
        "wick_bear_score": wick_bear_score,
        "shock_stabilized_bull": shock_stabilized_bull,
        "shock_stabilized_bear": shock_stabilized_bear,
        "vwap_dist_atr": vwap_dist_atr,
    }


def gold_session_label_tr(code: int) -> str:
    if code == 2:
        return "Londra/NY Kesişimi (Zirve Altın Likiditesi)"
    if code == 1:
        return "Londra Kurumsal Seansı"
    if code == 3:
        return "New York Öğleden Sonra Seansı"
    if code == -1:
        return "CME Günlük Seans Devir / Spread Koruması"
    return "Asya Likidite & İğne Dönüş Rejimi"
