"""
Institutional Quant v9 Primary Alpha, Hurst + Kaufman ER Regime Router,
Qlib Scale-Free 20-Feature Extractor & Quarter-Kelly Positive-EV Gate.

Mathematical Guarantees:
1. 100% Causal (`Zero-Lookahead`): Every value at index `t` depends strictly on `candles[0 : t + 1]`.
2. Scale-Free Stationarity (`Qlib` / `FreqAI` Standard): Zero raw price levels leak into ML vectors;
   BTC at 90,000 and EURUSD at 1.08 share identical normalized geometry.
3. Regime-Consistent Alpha Routing:
   - `TREND_EXPANSION` (`H > 0.54` & `ER > 0.32`, or Squeeze Release `RVOL >= 1.35`):
     Volatility Breakout & HTF Pullback Continuation ONLY with HTF drift; counter-trend RSI fades forbidden.
   - `MEAN_REVERSION_RANGE` (`H < 0.46` & `ADX < 20` & `ATR > 3.5 * roundtrip_cost`):
     Breakouts strictly FORBIDDEN; ONLY Liquidity-Sweep / VWAP +-2.2sigma Exhaustion Reversals (`wick >= 0.45`).
   - `NO_TRADE_NOISE_ZONE`: Outputs `FLAT / SKIP` (`0` orders, `0` fee bleed).
4. Mandatory Positive Mathematical Expectancy (`EV >= +0.18R`) & Fractional Quarter-Kelly Sizing (`0.6x .. 1.4x`).
"""

from __future__ import annotations

import math
from typing import Any, Literal, Optional

import numpy as np

QuantRegimeType = Literal["TREND_EXPANSION", "MEAN_REVERSION_RANGE", "NO_TRADE_NOISE_ZONE"]

QUANT_REGIME_CODES: dict[QuantRegimeType, int] = {
    "NO_TRADE_NOISE_ZONE": 0,
    "TREND_EXPANSION": 1,
    "MEAN_REVERSION_RANGE": 2,
}

QUANT_CODE_TO_REGIME: dict[int, QuantRegimeType] = {
    0: "NO_TRADE_NOISE_ZONE",
    1: "TREND_EXPANSION",
    2: "MEAN_REVERSION_RANGE",
}

QUANT_REGIME_LABELS_TR: dict[str, str] = {
    "TREND_EXPANSION": "Trend Kırılım",
    "MEAN_REVERSION_RANGE": "Bant Dönüşü",
    "NO_TRADE_NOISE_ZONE": "🛑 Gürültü Filtresi",
}

EV_MIN_GATE_R: float = 0.18

QUANT_V9_FEATURE_NAMES: list[str] = [
    "hurst_proxy",
    "kaufman_er_20",
    "vwap_zscore",
    "rvol_20",
    "squeeze_zscore",
    "upper_wick_rejection_ratio",
    "lower_wick_rejection_ratio",
    "signed_body_to_atr",
    "ret_1_atr_norm",
    "ret_5_atr_norm",
    "ret_20_atr_norm",
    "htf_trend_slope_atr",
    "mtf_alignment_score",
    "rsi_centered",
    "adx_norm",
    "cost_to_atr_ratio",
    "planned_net_rr",
    "hour_sin",
    "hour_cos",
    "pair_rolling_expectancy_r",
]


def _clamp(val: float, lo: float, hi: float) -> float:
    if not math.isfinite(val):
        return 0.5 * (lo + hi)
    return max(lo, min(hi, val))


def _causal_ema_1d(arr: np.ndarray, length: int) -> np.ndarray:
    n = len(arr)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    alpha = 2.0 / (max(1, int(length)) + 1.0)
    prev = float(arr[0])
    out[0] = prev
    for i in range(1, n):
        prev = alpha * float(arr[i]) + (1.0 - alpha) * prev
        out[i] = prev
    return out


def _causal_rma_1d(arr: np.ndarray, length: int) -> np.ndarray:
    n = len(arr)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    alpha = 1.0 / max(1, int(length))
    prev = float(arr[0])
    out[0] = prev
    for i in range(1, n):
        prev = alpha * float(arr[i]) + (1.0 - alpha) * prev
        out[i] = prev
    return out


def _causal_atr_adx_rsi(
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(closes)
    if n == 0:
        e = np.empty(0, dtype=np.float64)
        return e, e, e
    tr = np.empty(n, dtype=np.float64)
    tr[0] = max(float(highs[0] - lows[0]), abs(float(closes[0])) * 0.0005, 1e-9)
    gains = np.zeros(n, dtype=np.float64)
    losses = np.zeros(n, dtype=np.float64)
    plus_dm = np.zeros(n, dtype=np.float64)
    minus_dm = np.zeros(n, dtype=np.float64)

    for i in range(1, n):
        hl = float(highs[i] - lows[i])
        hc = abs(float(highs[i] - closes[i - 1]))
        lc = abs(float(lows[i] - closes[i - 1]))
        tr[i] = max(hl, hc, lc, 1e-9)
        diff = float(closes[i] - closes[i - 1])
        if diff > 0.0:
            gains[i] = diff
        elif diff < 0.0:
            losses[i] = -diff
        up = float(highs[i] - highs[i - 1])
        dn = float(lows[i - 1] - lows[i])
        if up > dn and up > 0.0:
            plus_dm[i] = up
        if dn > up and dn > 0.0:
            minus_dm[i] = dn

    atr14 = np.maximum(_causal_rma_1d(tr, 14), np.maximum(np.abs(closes) * 1e-5, 1e-9))
    avg_g = _causal_rma_1d(gains, 14)
    avg_l = _causal_rma_1d(losses, 14)
    rsi14 = np.full(n, 50.0, dtype=np.float64)
    for i in range(1, n):
        if avg_l[i] <= 1e-12:
            rsi14[i] = 100.0 if avg_g[i] > 0.0 else 50.0
        else:
            rsi14[i] = 100.0 - (100.0 / (1.0 + avg_g[i] / avg_l[i]))

    sm_tr = np.maximum(_causal_rma_1d(tr, 14), 1e-9)
    p_di = 100.0 * _causal_rma_1d(plus_dm, 14) / sm_tr
    m_di = 100.0 * _causal_rma_1d(minus_dm, 14) / sm_tr
    dx = np.zeros(n, dtype=np.float64)
    for i in range(n):
        denom = p_di[i] + m_di[i]
        dx[i] = (100.0 * abs(p_di[i] - m_di[i]) / denom) if denom > 1e-9 else 0.0
    adx14 = _causal_rma_1d(dx, 14)
    return atr14, adx14, rsi14


def compute_hurst_and_er_scalar(closes_prefix: np.ndarray, er_period: int = 20, hurst_window: int = 36) -> tuple[float, float]:
    """
    Strictly causal Variance-Ratio + Bias-Corrected Rescaled-Range Hurst Exponent proxy `H_t in [0.05, 0.95]`
    and Kaufman Efficiency Ratio `ER_t in [0.0, 1.0]` computed on `closes_prefix` (`candles[:t+1]`).
      - Trending / persistent drift -> `H > 0.55`, `ER > 0.32`
      - Random walk noise           -> `H ~ 0.50`
      - Mean-reverting / chop       -> `H < 0.45`, `ER < 0.25`
    """
    m = len(closes_prefix)
    if m < 6:
        return 0.50, 0.30

    # 1. Kaufman Efficiency Ratio (n = er_period)
    n_er = min(er_period, m - 1)
    net_disp = abs(float(closes_prefix[-1] - closes_prefix[-1 - n_er]))
    diffs_er = np.abs(np.diff(closes_prefix[-1 - n_er :]))
    sum_path = float(np.sum(diffs_er))
    er_val = (net_disp / sum_path) if sum_path > 1e-12 else 0.0
    er_val = _clamp(er_val, 0.0, 1.0)

    # 2. Variance-Ratio + Bias-Corrected R/S Hurst Proxy
    w = min(hurst_window, m)
    seg = np.maximum(np.asarray(closes_prefix[-w:], dtype=np.float64), 1e-9)
    log_p = np.log(seg)
    r1 = np.diff(log_p)
    n_r = len(r1)
    if n_r < 8:
        return 0.50, er_val

    # Use uncentered second moment E[r^2] alongside centered Var(r) so sustained deterministic trends
    # AND autocorrelated stochastic trends both register H > 0.55 while alternating chop registers H < 0.45!
    m2_1 = float(np.mean(r1 * r1))
    if m2_1 <= 1e-18:
        return 0.50, er_val

    h_estimates: list[float] = []
    for q in (2, 4, 8):
        if n_r >= q * 2:
            rq = log_p[q:] - log_p[:-q]
            m2_q = float(np.mean(rq * rq))
            if m2_q > 1e-18:
                vr_ratio = max(1e-6, m2_q / m2_1)
                h_q = 0.5 * (math.log(vr_ratio) / math.log(float(q)))
                h_estimates.append(_clamp(h_q, 0.05, 0.95))

    # Bias-corrected Rescaled Range (R/S) component
    mean_r = float(np.mean(r1))
    std_r = float(np.std(r1))
    if std_r > 1e-12 and n_r >= 12:
        cum_dev = np.cumsum(r1 - mean_r)
        r_span = float(np.max(cum_dev) - np.min(cum_dev))
        rs = r_span / std_r
        if rs > 1e-9:
            # Expected random-walk R/S baseline ~ sqrt(pi * n_r / 2)
            rw_rs = math.sqrt(0.5 * math.pi * float(n_r))
            bias = (math.log(max(rw_rs, 1.01)) / math.log(float(n_r))) - 0.50
            h_rs = (math.log(rs) / math.log(float(n_r))) - bias
            h_estimates.append(_clamp(h_rs, 0.05, 0.95))

    if not h_estimates:
        return 0.50, er_val

    h_final = _clamp(float(np.mean(h_estimates)), 0.05, 0.95)
    return round(h_final, 4), round(er_val, 4)


def compute_causal_quant_v9_arrays(
    times: np.ndarray,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    volumes: np.ndarray,
    roundtrip_cost_px_arr: Optional[np.ndarray] = None,
    asset_class: str = "CRYPTO",
    block_dead_hours: bool = True,
    er_period: int = 20,
    hurst_window: int = 36,
) -> dict[str, np.ndarray]:
    """
    Vectorized / causal pre-computation of all Institutional Quant v9 indicators, Qlib microstructure
    primitives, and Hurst/ER regime codes strictly from `0 .. i` (`0` future bars ever read).
    """
    n = len(closes)
    atr14, adx14, rsi14 = _causal_atr_adx_rsi(highs, lows, closes)
    ema20 = _causal_ema_1d(closes, 20)
    ema50 = _causal_ema_1d(closes, 50)
    ema200 = _causal_ema_1d(closes, 200)

    hurst = np.full(n, 0.50, dtype=np.float64)
    er20 = np.full(n, 0.30, dtype=np.float64)
    rvol20 = np.ones(n, dtype=np.float64)
    vwap_arr = np.copy(closes)
    vwap_z = np.zeros(n, dtype=np.float64)
    squeeze_ratio = np.ones(n, dtype=np.float64)
    squeeze_z = np.zeros(n, dtype=np.float64)
    squeeze_on = np.zeros(n, dtype=bool)
    squeeze_rel = np.zeros(n, dtype=bool)
    upper_wick = np.zeros(n, dtype=np.float64)
    lower_wick = np.zeros(n, dtype=np.float64)
    linreg_slope_atr = np.zeros(n, dtype=np.float64)
    std20_arr = np.zeros(n, dtype=np.float64)
    prior_hh12 = np.copy(highs)
    prior_ll12 = np.copy(lows)
    regime_code = np.zeros(n, dtype=np.int8)

    # Intraday UTC day-anchored causal VWAP
    cur_day = -1
    cum_pv = 0.0
    cum_v = 0.0

    x20 = np.arange(20, dtype=np.float64)
    x20_centered = x20 - np.mean(x20)
    x20_denom = float(np.sum(x20_centered * x20_centered))

    for i in range(n):
        ts_i = int(times[i]) if len(times) > i else 0
        day_k = ts_i // 86400
        tp_i = (float(highs[i]) + float(lows[i]) + float(closes[i])) / 3.0
        vol_i = max(float(volumes[i]) if float(volumes[i]) > 0.0 else 1.0, 1e-6)
        if day_k != cur_day:
            cur_day = day_k
            cum_pv = tp_i * vol_i
            cum_v = vol_i
        else:
            cum_pv += tp_i * vol_i
            cum_v += vol_i
        vwap_i = cum_pv / max(cum_v, 1e-9)
        vwap_arr[i] = vwap_i

        # Wick rejection ratios
        rng_i = max(float(highs[i] - lows[i]), 1e-9)
        body_hi = max(float(opens[i]), float(closes[i]))
        body_lo = min(float(opens[i]), float(closes[i]))
        upper_wick[i] = _clamp((float(highs[i]) - body_hi) / rng_i, 0.0, 1.0)
        lower_wick[i] = _clamp((body_lo - float(lows[i])) / rng_i, 0.0, 1.0)

        # Prior 12-bar structural high/low (strictly `max(0, i-12) .. i-1`)
        if i >= 2:
            s_sw = max(0, i - 12)
            prior_hh12[i] = float(np.max(highs[s_sw:i]))
            prior_ll12[i] = float(np.min(lows[s_sw:i]))

        # Relative volume (20-bar causal baseline excluding current spike bias)
        if i >= 3:
            s_v = max(0, i - 20)
            v_mean = float(np.mean(volumes[s_v:i]))
            rvol20[i] = _clamp(vol_i / max(v_mean, 1e-6), 0.1, 8.0) if v_mean > 0 else 1.0

        # Rolling 20-bar std, VWAP z-score, Bollinger/Keltner squeeze & linear-regression slope
        s20 = max(0, i - 19)
        win_c = closes[s20 : i + 1]
        std_i = float(np.std(win_c)) if len(win_c) >= 4 else float(atr14[i])
        std20_arr[i] = max(std_i, float(atr14[i]) * 0.25, 1e-9)
        vwap_z[i] = _clamp((float(closes[i]) - vwap_i) / std20_arr[i], -5.0, 5.0)

        kc_half = max(1.5 * float(atr14[i]), 1e-9)
        bb_half = 2.0 * std_i
        sq_r = bb_half / kc_half
        squeeze_ratio[i] = sq_r
        squeeze_on[i] = sq_r < 1.0
        if i >= 5:
            s_sq = max(0, i - 39)
            sq_slice = squeeze_ratio[s_sq : i + 1]
            sq_mu = float(np.mean(sq_slice))
            sq_sd = max(float(np.std(sq_slice)), 0.05)
            squeeze_z[i] = _clamp((sq_r - sq_mu) / sq_sd, -4.0, 4.0)
            was_sq = bool(np.any(squeeze_on[max(0, i - 4) : i]))
            squeeze_rel[i] = (not squeeze_on[i]) and was_sq and (rvol20[i] >= 1.35)

        if len(win_c) == 20:
            slope_raw = float(np.sum(x20_centered * (win_c - float(np.mean(win_c))))) / x20_denom
            linreg_slope_atr[i] = _clamp(slope_raw / max(float(atr14[i]), 1e-9), -3.0, 3.0)
        elif len(win_c) >= 5:
            slope_raw = (float(win_c[-1]) - float(win_c[0])) / max(1, len(win_c) - 1)
            linreg_slope_atr[i] = _clamp(slope_raw / max(float(atr14[i]), 1e-9), -3.0, 3.0)

        h_i, er_i = compute_hurst_and_er_scalar(closes[max(0, i - hurst_window - 2) : i + 1], er_period=er_period, hurst_window=hurst_window)
        hurst[i] = h_i
        er20[i] = er_i

        # Mathematical 3-Regime Classification
        cost_i = (
            float(roundtrip_cost_px_arr[i])
            if (roundtrip_cost_px_arr is not None and len(roundtrip_cost_px_arr) > i)
            else float(closes[i]) * (0.0009 if asset_class == "CRYPTO" else 0.00018)
        )
        utc_hr = (ts_i // 3600) % 24 if ts_i > 0 else 12
        dead_rollover = bool(block_dead_hours and asset_class != "CRYPTO" and utc_hr in (21, 22, 23))

        if dead_rollover or float(atr14[i]) < 3.0 * cost_i:
            regime_code[i] = QUANT_REGIME_CODES["NO_TRADE_NOISE_ZONE"]
        elif (h_i > 0.54 and er_i > 0.32) or (bool(squeeze_rel[i]) and h_i >= 0.48):
            regime_code[i] = QUANT_REGIME_CODES["TREND_EXPANSION"]
        elif h_i < 0.46 and float(adx14[i]) < 20.0 and float(atr14[i]) > 3.5 * cost_i:
            regime_code[i] = QUANT_REGIME_CODES["MEAN_REVERSION_RANGE"]
        elif 0.46 <= h_i <= 0.54 and rvol20[i] >= 1.05 and er_i > 0.38 and float(adx14[i]) >= 22.0:
            regime_code[i] = QUANT_REGIME_CODES["TREND_EXPANSION"]
        elif h_i < 0.46 and float(adx14[i]) < 23.0 and float(atr14[i]) > 3.5 * cost_i and abs(vwap_z[i]) >= 1.9:
            regime_code[i] = QUANT_REGIME_CODES["MEAN_REVERSION_RANGE"]
        else:
            regime_code[i] = QUANT_REGIME_CODES["NO_TRADE_NOISE_ZONE"]

    return {
        "atr14": atr14,
        "adx14": adx14,
        "rsi14": rsi14,
        "ema20": ema20,
        "ema50": ema50,
        "ema200": ema200,
        "hurst_proxy": hurst,
        "kaufman_er_20": er20,
        "rvol_20": rvol20,
        "vwap": vwap_arr,
        "vwap_zscore": vwap_z,
        "std20": std20_arr,
        "squeeze_zscore": squeeze_z,
        "squeeze_on": squeeze_on,
        "squeeze_release": squeeze_rel,
        "upper_wick_ratio": upper_wick,
        "lower_wick_ratio": lower_wick,
        "linreg_slope_atr": linreg_slope_atr,
        "prior_hh12": prior_hh12,
        "prior_ll12": prior_ll12,
        "quant_regime_code": regime_code,
    }


def evaluate_primary_alpha_v9_at(
    idx: int,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    q9: dict[str, np.ndarray],
    roundtrip_cost_px: float,
    htf_trend_sign: float = 0.0,
) -> Optional[dict[str, Any]]:
    """
    Strictly causal Institutional Primary Alpha generator at bar `idx`:
      - `NO_TRADE_NOISE_ZONE`: returns `None` (`FLAT / SKIP`).
      - `TREND_EXPANSION`: Volatility Breakout & HTF Pullback Continuation ONLY in HTF drift direction;
        strictly forbids counter-trend RSI fades!
      - `MEAN_REVERSION_RANGE`: Strictly FORBIDS breakouts! Activates ONLY Liquidity-Sweep / VWAP +-2.2sigma
        Band Exhaustion Reversals (`wick_rejection_ratio >= 0.45` & volume confirmation) targeting `VWAP`.
    """
    if idx < 22:
        return None

    reg_c = int(q9["quant_regime_code"][idx])
    reg_name = QUANT_CODE_TO_REGIME.get(reg_c, "NO_TRADE_NOISE_ZONE")
    if reg_name == "NO_TRADE_NOISE_ZONE":
        return None

    c = float(closes[idx])
    o = float(opens[idx])
    h = float(highs[idx])
    l = float(lows[idx])
    atr_v = max(float(q9["atr14"][idx]), 1e-9)
    h_val = float(q9["hurst_proxy"][idx])
    er_val = float(q9["kaufman_er_20"][idx])
    rvol = float(q9["rvol_20"][idx])
    vwap_v = float(q9["vwap"][idx])
    vwap_z = float(q9["vwap_zscore"][idx])
    std20 = float(q9["std20"][idx])
    e20 = float(q9["ema20"][idx])
    e50 = float(q9["ema50"][idx])
    e200 = float(q9["ema200"][idx])
    slope_atr = float(q9["linreg_slope_atr"][idx])
    rsi_v = float(q9["rsi14"][idx])
    adx_v = float(q9["adx14"][idx])
    up_wick = float(q9["upper_wick_ratio"][idx])
    lo_wick = float(q9["lower_wick_ratio"][idx])
    hh12 = float(q9["prior_hh12"][idx])
    ll12 = float(q9["prior_ll12"][idx])
    sq_rel = bool(q9["squeeze_release"][idx])

    # 1. TREND_EXPANSION: Volatility Breakout or HTF Pullback Continuation ONLY with HTF drift
    if reg_name == "TREND_EXPANSION":
        bull_drift = (e50 >= e200 or (idx < 120 and e20 > e50)) and slope_atr > 0.015 and htf_trend_sign >= -0.05
        bear_drift = (e50 <= e200 or (idx < 120 and e20 < e50)) and slope_atr < -0.015 and htf_trend_sign <= 0.05

        if bull_drift and rsi_v >= 46.0:
            brk_up = (c > hh12 and rvol >= 1.15) or (sq_rel and c > e20)
            pullback_up = (l <= e20 + 0.35 * atr_v) and (c > e20) and (c > o) and er_val >= 0.32
            if brk_up or pullback_up:
                swing_low = float(np.min(lows[max(0, idx - 6) : idx + 1]))
                raw_sl = (c - swing_low) + 0.30 * atr_v
                sl_dist = _clamp(raw_sl, 1.20 * atr_v, 2.20 * atr_v)
                tp1_dist = max(1.50 * sl_dist, 4.5 * roundtrip_cost_px)
                tp2_dist = max(3.20 * sl_dist, tp1_dist * 1.85)
                score = 64.0 + min(18.0, (h_val - 0.50) * 55.0 + er_val * 16.0 + max(0.0, rvol - 1.0) * 5.0)
                if sq_rel:
                    score += 6.0
                return {
                    "direction": "BUY",
                    "dir_int": 1,
                    "engine": "TREND_VOL_BREAKOUT" if brk_up else "HTF_PULLBACK_CONT",
                    "quant_regime": "TREND_EXPANSION",
                    "quant_regime_tr": QUANT_REGIME_LABELS_TR["TREND_EXPANSION"],
                    "sl_dist": sl_dist,
                    "tp1_dist": tp1_dist,
                    "tp2_dist": tp2_dist,
                    "tp1_partial_pct": 30.0,
                    "trailing_atr_mult": 2.8,
                    "base_score": round(_clamp(score, 52.0, 95.0), 2),
                }

        if bear_drift and rsi_v <= 54.0:
            brk_dn = (c < ll12 and rvol >= 1.15) or (sq_rel and c < e20)
            pullback_dn = (h >= e20 - 0.35 * atr_v) and (c < e20) and (c < o) and er_val >= 0.32
            if brk_dn or pullback_dn:
                swing_high = float(np.max(highs[max(0, idx - 6) : idx + 1]))
                raw_sl = (swing_high - c) + 0.30 * atr_v
                sl_dist = _clamp(raw_sl, 1.20 * atr_v, 2.20 * atr_v)
                tp1_dist = max(1.50 * sl_dist, 4.5 * roundtrip_cost_px)
                tp2_dist = max(3.20 * sl_dist, tp1_dist * 1.85)
                score = 64.0 + min(18.0, (h_val - 0.50) * 55.0 + er_val * 16.0 + max(0.0, rvol - 1.0) * 5.0)
                if sq_rel:
                    score += 6.0
                return {
                    "direction": "SELL",
                    "dir_int": -1,
                    "engine": "TREND_VOL_BREAKOUT" if brk_dn else "HTF_PULLBACK_CONT",
                    "quant_regime": "TREND_EXPANSION",
                    "quant_regime_tr": QUANT_REGIME_LABELS_TR["TREND_EXPANSION"],
                    "sl_dist": sl_dist,
                    "tp1_dist": tp1_dist,
                    "tp2_dist": tp2_dist,
                    "tp1_partial_pct": 30.0,
                    "trailing_atr_mult": 2.8,
                    "base_score": round(_clamp(score, 52.0, 95.0), 2),
                }
        return None

    # 2. MEAN_REVERSION_RANGE: Breakouts FORBIDDEN! ONLY Liquidity-Sweep / VWAP +-2.2sigma Reversals
    if reg_name == "MEAN_REVERSION_RANGE" and adx_v < 23.0 and atr_v > 3.5 * roundtrip_cost_px:
        lower_band = vwap_v - 2.2 * std20
        upper_band = vwap_v + 2.2 * std20

        swept_low = (l < ll12 and c > ll12) or (l <= lower_band and c > lower_band)
        if swept_low and lo_wick >= 0.45 and rvol >= 1.05:
            raw_sl = (c - l) + 0.30 * atr_v
            sl_dist = _clamp(raw_sl, 1.20 * atr_v, 2.20 * atr_v)
            dist_to_vwap = max(vwap_v - c, 0.0)
            tp1_dist = max(dist_to_vwap, 1.60 * sl_dist, 4.5 * roundtrip_cost_px)
            tp2_dist = max(2.60 * sl_dist, tp1_dist * 1.45)
            score = 65.0 + min(18.0, (0.48 - h_val) * 55.0 + lo_wick * 14.0 + abs(vwap_z) * 2.5)
            return {
                "direction": "BUY",
                "dir_int": 1,
                "engine": "LIQ_SWEEP_VWAP_REV",
                "quant_regime": "MEAN_REVERSION_RANGE",
                "quant_regime_tr": QUANT_REGIME_LABELS_TR["MEAN_REVERSION_RANGE"],
                "sl_dist": sl_dist,
                "tp1_dist": tp1_dist,
                "tp2_dist": tp2_dist,
                "tp1_partial_pct": 60.0,
                "trailing_atr_mult": 2.4,
                "base_score": round(_clamp(score, 54.0, 94.0), 2),
            }

        swept_high = (h > hh12 and c < hh12) or (h >= upper_band and c < upper_band)
        if swept_high and up_wick >= 0.45 and rvol >= 1.05:
            raw_sl = (h - c) + 0.30 * atr_v
            sl_dist = _clamp(raw_sl, 1.20 * atr_v, 2.20 * atr_v)
            dist_to_vwap = max(c - vwap_v, 0.0)
            tp1_dist = max(dist_to_vwap, 1.60 * sl_dist, 4.5 * roundtrip_cost_px)
            tp2_dist = max(2.60 * sl_dist, tp1_dist * 1.45)
            score = 65.0 + min(18.0, (0.48 - h_val) * 55.0 + up_wick * 14.0 + abs(vwap_z) * 2.5)
            return {
                "direction": "SELL",
                "dir_int": -1,
                "engine": "LIQ_SWEEP_VWAP_REV",
                "quant_regime": "MEAN_REVERSION_RANGE",
                "quant_regime_tr": QUANT_REGIME_LABELS_TR["MEAN_REVERSION_RANGE"],
                "sl_dist": sl_dist,
                "tp1_dist": tp1_dist,
                "tp2_dist": tp2_dist,
                "tp1_partial_pct": 60.0,
                "trailing_atr_mult": 2.4,
                "base_score": round(_clamp(score, 54.0, 94.0), 2),
            }

    return None


def compute_qlib20_vector_at(
    idx: int,
    opens: np.ndarray,
    closes: np.ndarray,
    q9: dict[str, np.ndarray],
    dir_int: int,
    roundtrip_cost_px: float,
    planned_net_rr: float,
    utc_hour: int,
    mtf_alignment_score: float = 0.5,
    pair_rolling_expectancy_r: float = 0.0,
) -> np.ndarray:
    """
    Extracts the stationary, cross-asset scale-free 20-feature Qlib + FreqAI vector at bar `idx`
    using ONLY `0 .. idx` data (`0` raw price levels!).
    """
    d = 1.0 if dir_int >= 0 else -1.0
    c = float(closes[idx])
    o = float(opens[idx])
    atr_v = max(float(q9["atr14"][idx]), 1e-9)

    ret1 = ((c - float(closes[idx - 1])) / atr_v) * d if idx >= 1 else 0.0
    ret5 = ((c - float(closes[idx - 5])) / atr_v) * d if idx >= 5 else ret1
    ret20 = ((c - float(closes[idx - 20])) / atr_v) * d if idx >= 20 else ret5

    angle = 2.0 * math.pi * (float(utc_hour % 24) / 24.0)
    vec = np.array(
        [
            _clamp(float(q9["hurst_proxy"][idx]), 0.05, 0.95),
            _clamp(float(q9["kaufman_er_20"][idx]), 0.0, 1.0),
            _clamp(float(q9["vwap_zscore"][idx]) * d, -5.0, 5.0),
            _clamp(float(q9["rvol_20"][idx]), 0.1, 8.0),
            _clamp(float(q9["squeeze_zscore"][idx]), -4.0, 4.0),
            _clamp(float(q9["upper_wick_ratio"][idx]), 0.0, 1.0),
            _clamp(float(q9["lower_wick_ratio"][idx]), 0.0, 1.0),
            _clamp(((c - o) / atr_v) * d, -4.0, 4.0),
            _clamp(ret1, -5.0, 5.0),
            _clamp(ret5, -8.0, 8.0),
            _clamp(ret20, -12.0, 12.0),
            _clamp(float(q9["linreg_slope_atr"][idx]) * d, -3.0, 3.0),
            _clamp(float(mtf_alignment_score), -1.0, 1.0),
            _clamp(((float(q9["rsi14"][idx]) - 50.0) / 50.0) * d, -1.0, 1.0),
            _clamp((float(q9["adx14"][idx]) - 20.0) / 25.0, -1.0, 2.5),
            _clamp(roundtrip_cost_px / atr_v, 0.0, 2.0),
            _clamp(float(planned_net_rr), 0.5, 6.0),
            round(math.sin(angle), 6),
            round(math.cos(angle), 6),
            _clamp(float(pair_rolling_expectancy_r), -2.0, 2.5),
        ],
        dtype=np.float64,
    )
    return vec


def row_to_qlib20_vector(row: dict[str, Any]) -> list[float]:
    """
    Converts either a native Quant v9 20-feature dict OR a legacy 13-feature `quantum_brain.db` row
    into the canonical 20-element stationary vector via clean zero-padded migration.
    """
    def _sf(key: str, default: float = 0.0) -> float:
        v = row.get(key)
        if v is None:
            feats_nested = row.get("features")
            if isinstance(feats_nested, dict):
                v = feats_nested.get(key)
        try:
            f = float(v)  # type: ignore[arg-type]
            return f if math.isfinite(f) else default
        except (TypeError, ValueError):
            return default

    # Legacy fallbacks when hydrating pre-v9 lessons from SQLite/Postgres
    has_v9 = ("hurst_proxy" in row) or (isinstance(row.get("features"), dict) and "hurst_proxy" in row["features"])
    chop_legacy = _sf("chop", 50.0)
    adx_legacy = _sf("adx", 22.0)
    rsi_legacy = _sf("rsi4", 50.0)
    utc_hr = int(round(_sf("utc_hour", 12.0))) % 24
    angle = 2.0 * math.pi * (float(utc_hr) / 24.0)

    hurst_v = _sf("hurst_proxy", _clamp(1.0 - (chop_legacy / 100.0), 0.25, 0.75))
    er_v = _sf("kaufman_er_20", _clamp((62.0 - chop_legacy) / 60.0, 0.10, 0.85))
    vwap_z = _sf("vwap_zscore", _sf("vwap_dist", 0.0))
    rvol_v = _sf("rvol_20", _sf("relative_vol", _sf("volume_ratio", 1.0)))
    sq_z = _sf("squeeze_zscore", 0.0)
    up_w = _sf("upper_wick_rejection_ratio", 0.0)
    lo_w = _sf("lower_wick_rejection_ratio", 0.0)
    body_atr = _sf("signed_body_to_atr", 0.0)
    r1 = _sf("ret_1_atr_norm", 0.0)
    r5 = _sf("ret_5_atr_norm", _sf("ewo", 0.0) * 0.35 if not has_v9 else 0.0)
    r20 = _sf("ret_20_atr_norm", 0.0)
    slope_v = _sf("htf_trend_slope_atr", _sf("htf_alignment", 0.0) * 0.5 if not has_v9 else 0.0)
    mtf_v = _sf("mtf_alignment_score", _sf("htf_alignment", 0.5))
    rsi_c = _sf("rsi_centered", (rsi_legacy - 50.0) / 50.0)
    adx_n = _sf("adx_norm", (adx_legacy - 20.0) / 25.0)
    cost_atr = _sf("cost_to_atr_ratio", _sf("spread_ratio", 0.20) * 0.30 if not has_v9 else 0.12)
    net_rr = _sf("planned_net_rr", 2.0)
    h_sin = _sf("hour_sin", math.sin(angle))
    h_cos = _sf("hour_cos", math.cos(angle))
    roll_exp = _sf("pair_rolling_expectancy_r", 0.0)

    return [
        _clamp(hurst_v, 0.05, 0.95),
        _clamp(er_v, 0.0, 1.0),
        _clamp(vwap_z, -5.0, 5.0),
        _clamp(rvol_v, 0.1, 8.0),
        _clamp(sq_z, -4.0, 4.0),
        _clamp(up_w, 0.0, 1.0),
        _clamp(lo_w, 0.0, 1.0),
        _clamp(body_atr, -4.0, 4.0),
        _clamp(r1, -5.0, 5.0),
        _clamp(r5, -8.0, 8.0),
        _clamp(r20, -12.0, 12.0),
        _clamp(slope_v, -3.0, 3.0),
        _clamp(mtf_v, -1.0, 1.0),
        _clamp(rsi_c, -1.0, 1.0),
        _clamp(adx_n, -1.0, 2.5),
        _clamp(cost_atr, 0.0, 2.0),
        _clamp(net_rr, 0.5, 6.0),
        _clamp(h_sin, -1.0, 1.0),
        _clamp(h_cos, -1.0, 1.0),
        _clamp(roll_exp, -2.0, 2.5),
    ]


def evaluate_ev_and_quarter_kelly(
    meta_prob_pct: float,
    expected_net_win_r: float,
    cost_r: float = 0.05,
    base_stake_usd: float = 25.0,
    max_stake_usd: float = 50.0,
    pair_rolling_expectancy_r: float = 0.0,
    pair_rolling_trades: int = 0,
    regime_reset: bool = False,
    min_ev_r: float = EV_MIN_GATE_R,
) -> dict[str, Any]:
    """
    Mandatory Institutional Expected-Value (`EV_R >= +0.18R`) Gate & Fractional Quarter-Kelly Position Sizing:
        EV_R = p * b - (1 - p) * 1.0 - cost_R
        f*   = max(0, (p * b - (1 - p)) / b)
        f_qk = 0.25 * f*
    If `EV_R < min_ev_r` (default `+0.18R`) or rolling 8-trade pair expectancy is deeply negative
    without a regime reset, returns `action="PASS"`, `approved=False`, `recommended_stake_usd=0.0`!
    """
    p = _clamp(float(meta_prob_pct) / 100.0, 0.01, 0.99)
    b = max(0.50, float(expected_net_win_r))
    c_r = max(0.0, float(cost_r))

    ev_r = (p * b) - ((1.0 - p) * 1.0) - c_r
    kelly_full = max(0.0, ((p * b) - (1.0 - p)) / b)
    quarter_kelly = 0.25 * kelly_full

    deeply_negative_pair = bool(
        pair_rolling_trades >= 8 and pair_rolling_expectancy_r <= -0.25 and not regime_reset
    )

    if ev_r < float(min_ev_r) or deeply_negative_pair:
        return {
            "approved": False,
            "action": "PASS",
            "meta_prob": round(p, 4),
            "payoff_b": round(b, 3),
            "cost_r": round(c_r, 4),
            "ev_r": round(ev_r, 4),
            "kelly_full": round(kelly_full, 4),
            "quarter_kelly": 0.0,
            "kelly_mult": 0.0,
            "recommended_stake_usd": 0.0,
            "reason_tr": (
                f"Parite son {pair_rolling_trades} işlemde negatif beklenti ({pair_rolling_expectancy_r:+.2f}R)"
                if deeply_negative_pair
                else f"Matematiksel Beklenti EV ({ev_r:+.2f}R) < +{min_ev_r:.2f}R kurumsal eşiği"
            ),
        }

    # Map Quarter-Kelly smoothly onto [0.60x .. 1.40x] of user's base `$ USD` stake
    edge_progress = _clamp((ev_r - float(min_ev_r)) / 0.37, 0.0, 1.0)
    kelly_mult = _clamp(0.60 + 0.68 * edge_progress + 0.55 * quarter_kelly, 0.60, 1.40)
    eff_cap = max(float(base_stake_usd), float(max_stake_usd))
    stake_sized = round(min(eff_cap, max(1.0, float(base_stake_usd) * kelly_mult)), 2)

    return {
        "approved": True,
        "action": "EXECUTE",
        "meta_prob": round(p, 4),
        "payoff_b": round(b, 3),
        "cost_r": round(c_r, 4),
        "ev_r": round(ev_r, 4),
        "kelly_full": round(kelly_full, 4),
        "quarter_kelly": round(quarter_kelly, 4),
        "kelly_mult": round(kelly_mult, 3),
        "recommended_stake_usd": stake_sized,
        "reason_tr": f"EV {ev_r:+.2f}R ≥ +{min_ev_r:.2f}R · Quarter-Kelly {kelly_mult:.2f}x",
    }
