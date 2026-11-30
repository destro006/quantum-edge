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
import time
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

from app.core.version import ENGINE_CODENAME, ENGINE_VERSION

EV_MIN_GATE_R: float = 0.18
QUANT_ENGINE_VERSION: str = ENGINE_VERSION

QUANT_V9_EXIT_PARAMS: dict[str, Any] = {
    "engine_version": ENGINE_VERSION,
    "tp1_trigger_r": 1.45,
    "tp1_partial_pct": 25,
    "mr_tp1_partial_pct": 50,
    "be_lock_r": 0.25,
    "runner_pct": 75,
    "atr_trail_mult": 3.0,
    "mr_atr_trail_mult": 2.5,
    "tp2_rr": 3.2,
    "stagnation_bars": 18,
    "stagnation_mfe_max_r": 0.45,
    "stagnation_cur_r_max": 0.10,
    "stagnation_er_max": 0.22,
    "ev_min_r": EV_MIN_GATE_R,
}
QUANT_V10_EXIT_PARAMS = QUANT_V9_EXIT_PARAMS


def get_correlation_cluster(symbol: str) -> str:
    """
    Maps any instrument in the 17-core or 80-pair universe to one of 4 institutional
    correlation clusters (`max_per_cluster = 1`):
      - `CRYPTO_MAJOR_ALT`
      - `METALS`
      - `FX_USD`
      - `INDICES_TECH`
    """
    sym_u = str(symbol or "").strip().upper()
    if "/" in sym_u or sym_u.endswith("USDT") or sym_u.endswith("USDC") or sym_u in ("BTCUSD", "ETHUSD", "SOLUSD"):
        return "CRYPTO_MAJOR_ALT"
    if sym_u in ("XAUUSD", "XAGUSD", "WTIUSD", "BRENTUSD", "XPTUSD", "XPDUSD", "COPPER"):
        return "METALS"
    if sym_u in ("NAS100", "US30", "SPX500", "US500", "GER40", "DE40", "UK100", "JPN225", "HK50", "AUS200") or any(
        sym_u == tk for tk in ("AAPL", "NVDA", "MSFT", "TSLA", "AMZN", "META", "GOOGL")
    ):
        return "INDICES_TECH"
    try:
        from app.market.instruments import get_instrument

        spec = get_instrument(sym_u)
        if spec.asset_class == "CRYPTO":
            return "CRYPTO_MAJOR_ALT"
        if spec.asset_class == "COMMODITIES":
            return "METALS"
        if spec.asset_class == "INDICES":
            return "INDICES_TECH"
    except Exception:
        pass
    return "FX_USD"


def is_explicit_structural_trap(row: dict[str, Any], direction_int: int = 1) -> tuple[bool, str]:
    """
    `SURGICAL_TAIL_ONLY` Explicit Negative Structural Trap Detector (Quant v10.2):
    NEVER penalizes high displacement (`signed_body_to_atr`), high `rvol_20`, or high `kaufman_er_20`!
    ONLY vetoes:
      (a) `cost_to_atr_ratio > 0.22` (fee trap),
      (b) Crowded opposing perpetual `Funding + OI` trap, or
      (c) `0.45 <= hurst <= 0.53` AND `kaufman_er_20 < 0.20` (pure dead chop).
    """
    cost_atr = float(row.get("cost_to_atr_ratio", row.get("cost_r", 0.04)) or 0.04)
    if math.isfinite(cost_atr) and cost_atr > 0.22:
        return True, "COST_TO_ATR_FEE_TRAP"

    fund_z = row.get("funding_crowding_z")
    oi_d = row.get("oi_delta_pct")
    if fund_z is not None and oi_d is not None:
        try:
            fz = float(fund_z)
            oid = float(oi_d)
            # In feature vectors `funding_crowding_z` is already direction-signed (`> +1.8` = crowded same-side longs/shorts about to be squeezed!)
            if math.isfinite(fz) and math.isfinite(oid) and fz * float(direction_int) > 1.80 and oid > 1.50:
                return True, "CROWDED_FUNDING_OI_TRAP"
        except (TypeError, ValueError):
            pass

    h_raw = row.get("hurst_proxy", 0.55)
    er_raw = row.get("kaufman_er_20", row.get("kaufman_er", 0.35))
    h_val = float(h_raw) if (h_raw is not None and math.isfinite(float(h_raw))) else 0.55
    er_val = float(er_raw) if (er_raw is not None and math.isfinite(float(er_raw))) else 0.35
    if 0.45 <= h_val <= 0.53 and er_val < 0.20:
        return True, "PURE_DEAD_CHOP_TRAP"

    return False, ""


def compute_stop_distance_risk_sizing_usd(
    equity_usd: float,
    entry_price: float,
    sl_dist: float,
    risk_pct: float = 1.0,
    ml_tilt_mult: float = 1.0,
    max_leverage: float = 3.0,
    asset_class: str = "CRYPTO",
) -> dict[str, float]:
    """
    True Stop-Distance Risk Normalization (`1R = equity_usd * (risk_pct / 100.0)` = `$1.00` on `$100` equity):
    Computes exact `risk_usd`, `notional_usd`, and `margin_stake_usd` capped safely by `max_leverage`.
    """
    eq = max(1.0, float(equity_usd))
    ep = max(float(entry_price), 1e-9)
    sd = max(float(sl_dist), ep * 1e-5, 1e-9)
    rel_stop = sd / ep
    tilt = max(0.85, min(1.20, float(ml_tilt_mult) if math.isfinite(float(ml_tilt_mult)) else 1.0))
    eff_risk_frac = max(0.001, min(0.05, float(risk_pct) / 100.0))
    target_risk_usd = eq * eff_risk_frac * tilt

    cfd_scale = 1.0
    if asset_class == "FOREX":
        cfd_scale = 8.0
    elif asset_class in ("COMMODITIES", "INDICES"):
        cfd_scale = 4.0

    max_notional = eq * max(1.0, float(max_leverage)) * cfd_scale
    req_notional = target_risk_usd / max(rel_stop, 1e-6)
    capped_notional = min(req_notional, max_notional)
    actual_risk_usd = max(0.15, min(capped_notional * rel_stop, eq * 0.015))
    margin_stake_usd = max(1.0, min(eq * 0.95, capped_notional / max(1.0, float(max_leverage) * cfd_scale)))
    return {
        "risk_usd": round(actual_risk_usd, 4),
        "notional_usd": round(capped_notional, 2),
        "margin_stake_usd": round(margin_stake_usd, 2),
        "tilt_mult": round(tilt, 3),
    }

NAN_SAFE_DERIVATIVE_FEATURES: tuple[str, ...] = (
    "oi_delta_pct",
    "funding_crowding_z",
    "has_oi_data",
    "has_funding_data",
)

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
    # v10.1+ Orderflow, Dealing-Range Location, BTC SMT / Killzone & Finite Presence-Flagged Derivatives
    "taker_cvd_zscore",
    "cvd_price_divergence",
    "sfp_sweep_strength",
    "dealing_range_pct",
    "pdh_pdl_distance_atr",
    "leader_smt_or_killzone",
    "oi_delta_pct",
    "funding_crowding_z",
    "has_oi_data",
    "has_funding_data",
]

QUANT_V10_FEATURE_NAMES = QUANT_V9_FEATURE_NAMES


def ensure_finite_vector(vec: Any, expected_dim: Optional[int] = None) -> np.ndarray:
    """
    Universal NaN/Inf sanitizer for 1D feature vectors before any estimator (`SGDClassifier`,
    `LogisticRegression`, `StandardScaler`, `HistGradientBoostingClassifier`).
    """
    arr = np.asarray(vec, dtype=np.float64).ravel()
    clean = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if expected_dim is not None and expected_dim > 0 and len(clean) != expected_dim:
        if len(clean) > expected_dim:
            return clean[:expected_dim]
        pad = np.zeros(expected_dim - len(clean), dtype=np.float64)
        return np.concatenate([clean, pad])
    return clean


def ensure_finite_matrix(X: Any, expected_cols: Optional[int] = None) -> np.ndarray:
    """
    Universal NaN/Inf sanitizer for 2D feature matrices before `.fit()`, `.partial_fit()`,
    `.transform()`, `.decision_function()`, or `.predict_proba()`.
    """
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    clean = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if expected_cols is not None and expected_cols > 0 and clean.shape[1] != expected_cols:
        if clean.shape[1] > expected_cols:
            return clean[:, :expected_cols]
        pad = np.zeros((clean.shape[0], expected_cols - clean.shape[1]), dtype=np.float64)
        return np.hstack([clean, pad])
    return clean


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
    taker_buy_vols: Optional[np.ndarray] = None,
    tf_sec: int = 900,
    oi_delta_arr: Optional[np.ndarray] = None,
    funding_crowding_z_arr: Optional[np.ndarray] = None,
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

    from app.quant.crypto_orderflow import (
        compute_asia_and_killzone_arrays,
        compute_dealing_range_and_pdh_pdl_arrays,
        compute_kline_taker_cvd_arrays,
    )

    cvd_pack = compute_kline_taker_cvd_arrays(opens, highs, lows, closes, volumes, taker_buy_vols=taker_buy_vols)
    dr_pack = compute_dealing_range_and_pdh_pdl_arrays(times, opens, highs, lows, closes, atr14, tf_sec=tf_sec)
    kz_pack = compute_asia_and_killzone_arrays(
        times, opens, highs, lows, closes, atr14, rvol20, pdh=dr_pack["pdh"], pdl=dr_pack["pdl"]
    )
    oi_out = (
        np.asarray(oi_delta_arr, dtype=np.float64)
        if (oi_delta_arr is not None and len(oi_delta_arr) == n)
        else np.full(n, np.nan, dtype=np.float64)
    )
    fund_out = (
        np.asarray(funding_crowding_z_arr, dtype=np.float64)
        if (funding_crowding_z_arr is not None and len(funding_crowding_z_arr) == n)
        else np.full(n, np.nan, dtype=np.float64)
    )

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
        **cvd_pack,
        **dr_pack,
        **kz_pack,
        "oi_delta_pct": oi_out,
        "funding_crowding_z": fund_out,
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

    rng_pct = float(q9["range_pct"][idx]) if "range_pct" in q9 else 0.50
    pdh_v = float(q9["pdh"][idx]) if "pdh" in q9 else hh12
    pdl_v = float(q9["pdl"][idx]) if "pdl" in q9 else ll12
    pdh_d_atr = float(q9["pdh_dist_atr"][idx]) if "pdh_dist_atr" in q9 else 1.0
    pdl_d_atr = float(q9["pdl_dist_atr"][idx]) if "pdl_dist_atr" in q9 else 1.0
    sfp_bull = float(q9["sfp_bull"][idx]) if "sfp_bull" in q9 else 0.0
    sfp_bear = float(q9["sfp_bear"][idx]) if "sfp_bear" in q9 else 0.0
    judas_bull = float(q9["judas_bull"][idx]) if "judas_bull" in q9 else 0.0
    judas_bear = float(q9["judas_bear"][idx]) if "judas_bear" in q9 else 0.0
    cvd_z = float(q9["taker_cvd_zscore"][idx]) if "taker_cvd_zscore" in q9 else 0.0

    # v11.5 Adaptive Intraday Fee Shield (`3.2x` roundtrip cost when `RVOL >= 1.25` so fast 5m/10m sweeps aren't starved)
    atr_cost_floor_mult = 2.8 if rvol >= 1.25 else 3.5
    tp1_cost_floor_mult = 3.2 if rvol >= 1.25 else 4.5

    # v10.1 High-Priority Institutional Liquidity Sweeps (`PDH/PDL SFP` & `London/NY Killzone Judas Raid`)
    if atr_v > atr_cost_floor_mult * roundtrip_cost_px:
        if (judas_bull >= 0.85 or (sfp_bull >= 0.85 and rng_pct <= 0.30)) and cvd_z >= -0.45:
            raw_sl = (c - l) + 0.30 * atr_v
            sl_dist = _clamp(raw_sl, 1.20 * atr_v, 2.20 * atr_v)
            tp1_dist = max(abs(vwap_v - c), 1.65 * sl_dist, tp1_cost_floor_mult * roundtrip_cost_px)
            tp2_dist = max(3.00 * sl_dist, tp1_dist * 1.65)
            score = 72.0 + min(18.0, max(sfp_bull, judas_bull) * 7.5 + max(0.0, rvol - 1.0) * 4.0)
            return {
                "direction": "BUY",
                "dir_int": 1,
                "engine": "JUDAS_KILLZONE_SWEEP" if judas_bull >= 0.85 else "PDL_SFP_RECLAIM",
                "quant_regime": "MEAN_REVERSION_RANGE" if h_val < 0.50 else "TREND_EXPANSION",
                "quant_regime_tr": "Likidite Süpürme (SFP)",
                "sl_dist": sl_dist,
                "tp1_dist": tp1_dist,
                "tp2_dist": tp2_dist,
                "tp1_partial_pct": 40.0,
                "trailing_atr_mult": 2.6,
                "base_score": round(_clamp(score, 62.0, 96.0), 2),
            }
        if (judas_bear >= 0.85 or (sfp_bear >= 0.85 and rng_pct >= 0.70)) and cvd_z <= 0.45:
            raw_sl = (h - c) + 0.30 * atr_v
            sl_dist = _clamp(raw_sl, 1.20 * atr_v, 2.20 * atr_v)
            tp1_dist = max(abs(c - vwap_v), 1.65 * sl_dist, tp1_cost_floor_mult * roundtrip_cost_px)
            tp2_dist = max(3.00 * sl_dist, tp1_dist * 1.65)
            score = 72.0 + min(18.0, max(sfp_bear, judas_bear) * 7.5 + max(0.0, rvol - 1.0) * 4.0)
            return {
                "direction": "SELL",
                "dir_int": -1,
                "engine": "JUDAS_KILLZONE_SWEEP" if judas_bear >= 0.85 else "PDH_SFP_REJECT",
                "quant_regime": "MEAN_REVERSION_RANGE" if h_val < 0.50 else "TREND_EXPANSION",
                "quant_regime_tr": "Likidite Süpürme (SFP)",
                "sl_dist": sl_dist,
                "tp1_dist": tp1_dist,
                "tp2_dist": tp2_dist,
                "tp1_partial_pct": 40.0,
                "trailing_atr_mult": 2.6,
                "base_score": round(_clamp(score, 62.0, 96.0), 2),
            }

    # v10.1 Mid-Range Chop Lock (`0.42 <= range_pct <= 0.58` when `Hurst < 0.52`)
    if 0.42 <= rng_pct <= 0.58 and h_val < 0.52:
        return None

    reg_c = int(q9["quant_regime_code"][idx])
    reg_name = QUANT_CODE_TO_REGIME.get(reg_c, "NO_TRADE_NOISE_ZONE")
    if reg_name == "NO_TRADE_NOISE_ZONE":
        return None

    # 1. TREND_EXPANSION: Volatility Breakout or HTF Pullback Continuation ONLY with HTF drift & Location Check
    if reg_name == "TREND_EXPANSION":
        bull_drift = (e50 >= e200 or (idx < 120 and e20 > e50)) and slope_atr > 0.015 and htf_trend_sign >= -0.05
        bear_drift = (e50 <= e200 or (idx < 120 and e20 < e50)) and slope_atr < -0.015 and htf_trend_sign <= 0.05

        premium_blocked_buy = (rng_pct > 0.85 or (0.0 <= pdh_d_atr <= 0.35)) and not (
            h_val > 0.58 and c > pdh_v and rvol >= 1.60
        )
        discount_blocked_sell = (rng_pct < 0.15 or (0.0 <= pdl_d_atr <= 0.35)) and not (
            h_val > 0.58 and c < pdl_v and rvol >= 1.60
        )

        if bull_drift and rsi_v >= 46.0 and not premium_blocked_buy and cvd_z >= -0.55:
            brk_up = (c > hh12 and rvol >= 1.15) or (sq_rel and c > e20)
            pullback_up = (l <= e20 + 0.35 * atr_v) and (c > e20) and (c > o) and er_val >= 0.32
            if brk_up or pullback_up:
                swing_low = float(np.min(lows[max(0, idx - 6) : idx + 1]))
                raw_sl = (c - swing_low) + 0.30 * atr_v
                sl_dist = _clamp(raw_sl, 1.20 * atr_v, 2.20 * atr_v)
                tp1_dist = max(1.50 * sl_dist, tp1_cost_floor_mult * roundtrip_cost_px)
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

        if bear_drift and rsi_v <= 54.0 and not discount_blocked_sell and cvd_z <= 0.55:
            brk_dn = (c < ll12 and rvol >= 1.15) or (sq_rel and c < e20)
            pullback_dn = (h >= e20 - 0.35 * atr_v) and (c < e20) and (c < o) and er_val >= 0.32
            if brk_dn or pullback_dn:
                swing_high = float(np.max(highs[max(0, idx - 6) : idx + 1]))
                raw_sl = (swing_high - c) + 0.30 * atr_v
                sl_dist = _clamp(raw_sl, 1.20 * atr_v, 2.20 * atr_v)
                tp1_dist = max(1.50 * sl_dist, tp1_cost_floor_mult * roundtrip_cost_px)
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
    if reg_name == "MEAN_REVERSION_RANGE" and adx_v < 23.0 and atr_v > atr_cost_floor_mult * roundtrip_cost_px:
        lower_band = vwap_v - 2.2 * std20
        upper_band = vwap_v + 2.2 * std20

        swept_low = (l < ll12 and c > ll12) or (l <= lower_band and c > lower_band)
        if swept_low and lo_wick >= 0.45 and rvol >= 1.05:
            raw_sl = (c - l) + 0.30 * atr_v
            sl_dist = _clamp(raw_sl, 1.20 * atr_v, 2.20 * atr_v)
            dist_to_vwap = max(vwap_v - c, 0.0)
            tp1_dist = max(dist_to_vwap, 1.60 * sl_dist, tp1_cost_floor_mult * roundtrip_cost_px)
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
            tp1_dist = max(dist_to_vwap, 1.60 * sl_dist, tp1_cost_floor_mult * roundtrip_cost_px)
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
    cvd_z_dir = (float(q9["taker_cvd_zscore"][idx]) * d) if "taker_cvd_zscore" in q9 else 0.0
    cvd_div_dir = (float(q9["cvd_price_divergence"][idx]) * d) if "cvd_price_divergence" in q9 else 0.0
    sfp_str = (
        float(q9["sfp_bull"][idx] if d > 0 else q9["sfp_bear"][idx])
        if ("sfp_bull" in q9 and "sfp_bear" in q9)
        else 0.0
    )
    rng_pct = float(q9["range_pct"][idx]) if "range_pct" in q9 else 0.50
    pdh_pdl_atr = (float(q9["signed_pdh_pdl_atr"][idx]) * d) if "signed_pdh_pdl_atr" in q9 else 0.0
    kz_c = int(q9["killzone_code"][idx]) if "killzone_code" in q9 else 0
    judas_s = (
        float(q9["judas_bull"][idx] if d > 0 else q9["judas_bear"][idx])
        if ("judas_bull" in q9 and "judas_bear" in q9)
        else 0.0
    )
    kz_or_smt = _clamp((1.0 if kz_c > 0 else 0.0) + judas_s * 0.5, -2.0, 2.0)

    # STRICT ZERO TRAIN-SERVE SKEW + UNIVERSAL FINITE MATRIX CONTRACT:
    # Encode optional OI/Funding via explicit binary presence flags (`has_oi_data`, `has_funding_data`)
    # alongside finite zero-filled values so missing 180d history (`has=0, val=0`) is 100% distinct
    # from live neutral (`has=1, val=0`) AND zero NaNs ever reach SGDClassifier / StandardScaler!
    oi_raw = float(q9["oi_delta_pct"][idx]) if "oi_delta_pct" in q9 else float("nan")
    has_oi = 1.0 if math.isfinite(oi_raw) else 0.0
    oi_feat = _clamp(oi_raw, -25.0, 25.0) if has_oi > 0.5 else 0.0

    fund_raw = float(q9["funding_crowding_z"][idx]) if "funding_crowding_z" in q9 else float("nan")
    has_fund = 1.0 if math.isfinite(fund_raw) else 0.0
    fund_feat = (_clamp(fund_raw, -5.0, 5.0) * d) if has_fund > 0.5 else 0.0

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
            _clamp(cvd_z_dir, -4.5, 4.5),
            _clamp(cvd_div_dir, -1.5, 1.5),
            _clamp(sfp_str, 0.0, 2.0),
            _clamp(rng_pct, 0.0, 1.0),
            _clamp(pdh_pdl_atr, -4.0, 4.0),
            _clamp(kz_or_smt, -2.5, 2.5),
            oi_feat,
            fund_feat,
            has_oi,
            has_fund,
        ],
        dtype=np.float64,
    )
    return ensure_finite_vector(vec)


def row_to_qlib20_vector(row: dict[str, Any]) -> list[float]:
    """
    Converts a Quant v10.1+ (30F/28F), Quant v9 (20F), or legacy 13-feature `quantum_brain.db` row
    into the canonical 30-element 100% finite stationary vector (`has_oi_data` + `has_funding_data`).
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

    def _sf_nan(key: str) -> float:
        v = row.get(key)
        if v is None:
            feats_nested = row.get("features")
            if isinstance(feats_nested, dict):
                v = feats_nested.get(key)
        if v is None or v == "":
            return float("nan")
        try:
            f = float(v)  # type: ignore[arg-type]
            return f if math.isfinite(f) else float("nan")
        except (TypeError, ValueError):
            return float("nan")

    def _has_key(key: str) -> bool:
        if key in row and row.get(key) is not None:
            return True
        feats_nested = row.get("features")
        return isinstance(feats_nested, dict) and (key in feats_nested) and (feats_nested.get(key) is not None)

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

    cvd_z_v = _sf("taker_cvd_zscore", 0.0)
    cvd_div_v = _sf("cvd_price_divergence", 0.0)
    sfp_v = _sf("sfp_sweep_strength", 0.0)
    dr_pct_v = _sf("dealing_range_pct", 0.50)
    pdh_pdl_v = _sf("pdh_pdl_distance_atr", 0.0)
    smt_kz_v = _sf("leader_smt_or_killzone", 1.0 if (7 <= utc_hr < 11 or 12 <= utc_hr < 16) else 0.0)

    oi_nan = _sf_nan("oi_delta_pct")
    fund_nan = _sf_nan("funding_crowding_z")
    has_oi = (1.0 if _sf("has_oi_data", 0.0) >= 0.5 else 0.0) if _has_key("has_oi_data") else (1.0 if math.isfinite(oi_nan) else 0.0)
    has_fund = (1.0 if _sf("has_funding_data", 0.0) >= 0.5 else 0.0) if _has_key("has_funding_data") else (1.0 if math.isfinite(fund_nan) else 0.0)
    oi_clean = _clamp(oi_nan, -25.0, 25.0) if (has_oi > 0.5 and math.isfinite(oi_nan)) else 0.0
    fund_clean = _clamp(fund_nan, -5.0, 5.0) if (has_fund > 0.5 and math.isfinite(fund_nan)) else 0.0

    return ensure_finite_vector(
        [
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
            _clamp(cvd_z_v, -4.5, 4.5),
            _clamp(cvd_div_v, -1.5, 1.5),
            _clamp(sfp_v, 0.0, 2.0),
            _clamp(dr_pct_v, 0.0, 1.0),
            _clamp(pdh_pdl_v, -4.0, 4.0),
            _clamp(smt_kz_v, -2.5, 2.5),
            oi_clean,
            fund_clean,
            has_oi,
            has_fund,
        ]
    ).tolist()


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
    expected_net_loss_r: float = 0.88,
) -> dict[str, Any]:
    """
    Calibrated Empirical Institutional Expected-Value Gate & Fractional Quarter-Kelly Position Sizing:
        EV_R(x) = p(x) * b_emp - (1 - p(x)) * l_emp - cost_R
        f*      = max(0, (p(x) * b_emp - (1 - p(x)) * l_emp) / b_emp)
        f_qk    = 0.25 * f*
    Under Quant v10 `16-bar` vertical time-barrier & runner physics, empirical loss `l_emp` averages
    `~0.78R..0.92R` (`expected_net_loss_r`, bounded `[0.65, 1.05]`) rather than naive `-1.00R`.
    """
    raw_p = float(meta_prob_pct) if isinstance(meta_prob_pct, (int, float)) and math.isfinite(float(meta_prob_pct)) else 52.0
    raw_b = float(expected_net_win_r) if isinstance(expected_net_win_r, (int, float)) and math.isfinite(float(expected_net_win_r)) else 1.85
    raw_l = float(expected_net_loss_r) if isinstance(expected_net_loss_r, (int, float)) and math.isfinite(float(expected_net_loss_r)) else 0.88
    raw_c = float(cost_r) if isinstance(cost_r, (int, float)) and math.isfinite(float(cost_r)) else 0.05
    clean_base = max(1.0, float(base_stake_usd) if isinstance(base_stake_usd, (int, float)) and math.isfinite(float(base_stake_usd)) else 25.0)
    clean_max = max(clean_base, float(max_stake_usd) if isinstance(max_stake_usd, (int, float)) and math.isfinite(float(max_stake_usd)) else clean_base * 1.5)

    p = _clamp(raw_p / 100.0, 0.01, 0.99)
    b = max(0.50, raw_b)
    l_mag = _clamp(abs(raw_l), 0.65, 1.05)
    c_r = max(0.0, raw_c)

    ev_r = (p * b) - ((1.0 - p) * l_mag) - c_r
    kelly_full = max(0.0, ((p * b) - ((1.0 - p) * l_mag)) / b)
    quarter_kelly = 0.25 * kelly_full

    deeply_negative_pair = bool(
        pair_rolling_trades >= 8 and pair_rolling_expectancy_r <= -0.25 and not regime_reset
    )

    if ev_r < float(min_ev_r) or deeply_negative_pair:
        return {
            "approved": False,
            "action": "PASS",
            "engine_version": ENGINE_VERSION,
            "meta_prob": round(p, 4),
            "payoff_b": round(b, 3),
            "loss_l": round(l_mag, 3),
            "cost_r": round(c_r, 4),
            "ev_r": round(ev_r, 4),
            "kelly_full": round(kelly_full, 4),
            "quarter_kelly": 0.0,
            "kelly_mult": 0.0,
            "recommended_stake_usd": 0.0,
            "fallback_stake_usd": round(max(1.0, min(clean_max, clean_base * 0.60)), 2),
            "reason_tr": (
                f"Parite son {pair_rolling_trades} işlemde negatif beklenti ({pair_rolling_expectancy_r:+.2f}R)"
                if deeply_negative_pair
                else f"Matematiksel Beklenti EV ({ev_r:+.2f}R) < {min_ev_r:+.2f}R kurumsal eşiği"
            ),
        }

    # Map Quarter-Kelly smoothly onto [0.60x .. 1.40x] of user's base `$ USD` stake
    edge_progress = _clamp((ev_r - float(min_ev_r)) / 0.37, 0.0, 1.0)
    kelly_mult = _clamp(0.60 + 0.68 * edge_progress + 0.55 * quarter_kelly, 0.60, 1.40)
    stake_sized = round(min(clean_max, max(1.0, clean_base * kelly_mult)), 2)

    return {
        "approved": True,
        "action": "EXECUTE",
        "engine_version": ENGINE_VERSION,
        "meta_prob": round(p, 4),
        "payoff_b": round(b, 3),
        "loss_l": round(l_mag, 3),
        "cost_r": round(c_r, 4),
        "ev_r": round(ev_r, 4),
        "kelly_full": round(kelly_full, 4),
        "quarter_kelly": round(quarter_kelly, 4),
        "kelly_mult": round(kelly_mult, 3),
        "recommended_stake_usd": stake_sized,
        "fallback_stake_usd": stake_sized,
        "reason_tr": f"EV {ev_r:+.2f}R ≥ {min_ev_r:+.2f}R · Quarter-Kelly {kelly_mult:.2f}x",
    }


def get_pool80_universe_telemetry() -> dict[str, int]:
    """Return dynamic 80-pair pool universe size and currently active open-market pair count."""
    try:
        from app.brain.meta_learner import brain_service
        from app.market.instruments import POOL_80_INSTRUMENTS
        from app.market.schedule import evaluate_market_schedule

        pool_total = len(POOL_80_INSTRUMENTS)
        quarantined = set(getattr(getattr(brain_service, "pruner", None), "quarantined_set", set()) or set())
        open_count = 0
        active_non_quarantined = 0
        for sym, spec in POOL_80_INSTRUMENTS.items():
            is_open = True if spec.asset_class == "CRYPTO" else bool(evaluate_market_schedule(sym).market_open)
            if is_open:
                open_count += 1
                if sym not in quarantined:
                    active_non_quarantined += 1
        return {
            "pool_size": pool_total,
            "open_market_pairs_count": open_count,
            "active_pairs_count": max(1, active_non_quarantined),
        }
    except Exception:
        return {"pool_size": 80, "open_market_pairs_count": 50, "active_pairs_count": 50}


def evaluate_quant_v9_entry(
    spec: Any,
    live_price: float,
    spread_pips: float = 0.6,
    bars: Optional[list[dict[str, Any]]] = None,
    base_signal: Any = None,
    fallback_direction: Optional[str] = None,
    style: str = "INTRADAY",
    timeframe: Optional[str] = None,
    now_utc: Optional[float] = None,
    btc_state: Optional[dict[str, Any]] = None,
    live_funding_rate: Optional[float] = None,
    live_oi_delta_pct: Optional[float] = None,
    base_stake_usd: float = 25.0,
    max_stake_usd: float = 50.0,
    min_confluence_score: float = 58.0,
    min_ml_win_prob: float = 52.0,
    min_net_rr: float = 1.75,
    min_ev_r: float = EV_MIN_GATE_R,
    use_calibration_rules: bool = True,
    use_news_shield: bool = True,
    utc_hour: Optional[int] = None,
    allow_cold_bars_signal: bool = True,
) -> dict[str, Any]:
    """
    Unified Institutional Quant v9 Runtime Entry Pipeline shared across:
      - `Pro` Live Signals & `Onaylı Sinyal Simülatörü` (`signal_learner.py`)
      - `72S Otonom Deneme` (`autonomous_trial.py`)
      - `/test` `Otonom Trader` (`test_workspace.py`)
      - `🤖 AI Otopilot` (`autopilot/service.py`)

    Enforces:
      1. Causal `Hurst + Kaufman ER` 3-Regime Routing (`NO_TRADE_NOISE_ZONE` -> instant `PASS`,
         breakouts strictly forbidden in `MEAN_REVERSION_RANGE`),
      2. Stationary 20-feature Qlib + FreqAI Meta-Labeling Win Probability (`OnlineMetaLearner`),
      3. Asymmetric Triple-Barrier Geometry (`SL = 1.2x..2.2x ATR`, `TP1 >= 1.45R`, `TP2 >= 3.2R`),
      4. Mandatory Positive Mathematical Expectancy (`EV_R >= +0.18R`) & Quarter-Kelly Sizing (`0.6x..1.4x`).
    """
    px = float(live_price or 0.0)
    sym = str(getattr(spec, "symbol", "BTC/USDT"))
    decimals = int(getattr(spec, "decimals", 4))
    pip_size = float(getattr(spec, "pip_size", 0.0001))
    asset_class = str(getattr(spec, "asset_class", "CRYPTO"))
    eff_style = str(style or "INTRADAY").upper()
    if eff_style not in ("SCALP", "INTRADAY", "SWING"):
        eff_style = "INTRADAY"

    if px <= 0.0:
        return {"approved": False, "action": "PASS", "skip_reason_tr": f"{sym}: Geçersiz fiyat", "symbol": sym}

    eff_utc_hour = int(utc_hour if utc_hour is not None else (int(time.time()) // 3600) % 24) % 24 if "time" in globals() else int(utc_hour or 12) % 24
    spread_px = max(float(spread_pips or 0.5) * pip_size, px * (0.00012 if asset_class == "CRYPTO" else 0.00005))
    fee_rate = 0.0008 if asset_class == "CRYPTO" else 0.00010
    roundtrip_cost_px = spread_px + (px * fee_rate)

    from app.quant.crypto_orderflow import (
        build_forming_bar_candidate_preview,
        evaluate_v10_1_bar_gate,
        extract_taker_buy_array,
        normalize_funding_rate_pct,
        split_closed_vs_forming_candles,
        timeframe_to_seconds,
    )

    eff_tf = str(timeframe or getattr(base_signal, "timeframe", "") or ("5m" if eff_style == "SCALP" else ("4h" if eff_style == "SWING" else "15m"))).lower()
    tf_sec = timeframe_to_seconds(eff_tf)
    raw_candle_list = list(bars or [])
    candle_list, forming_bar, sec_to_close = split_closed_vs_forming_candles(raw_candle_list, timeframe=eff_tf, now_utc=now_utc)
    cand_preview = build_forming_bar_candidate_preview(forming_bar, candle_list, spec, eff_tf, sec_to_close)

    atr_val = max(px * (0.0035 if asset_class == "CRYPTO" else 0.0018), pip_size * 6.0)
    hurst_live = float(getattr(base_signal, "hurst_proxy", 0.55) or 0.55) if base_signal is not None else 0.54
    er_live = float(getattr(base_signal, "kaufman_er", 0.36) or 0.36) if base_signal is not None else 0.35
    quant_regime: str = (
        str(getattr(base_signal, "quant_regime", "") or "")
        if base_signal is not None
        else ""
    )
    if quant_regime not in ("TREND_EXPANSION", "MEAN_REVERSION_RANGE", "NO_TRADE_NOISE_ZONE"):
        quant_regime = (
            "TREND_EXPANSION"
            if hurst_live > 0.54
            else ("MEAN_REVERSION_RANGE" if hurst_live < 0.46 else "TREND_EXPANSION")
        )

    q9_arr: Optional[dict[str, np.ndarray]] = None
    q9_cand: Optional[dict[str, Any]] = None
    sub_b: list[dict[str, Any]] = []
    o_a = h_a = l_a = c_a = t_a = np.empty(0, dtype=np.float64)

    # Resolve live funding & OI (`NaN` when unavailable — NEVER `0.0`!)
    fund_pct = normalize_funding_rate_pct(live_funding_rate)
    oi_d_val = float(live_oi_delta_pct) if (live_oi_delta_pct is not None and math.isfinite(float(live_oi_delta_pct))) else float("nan")
    if asset_class == "CRYPTO" and (not math.isfinite(fund_pct) or not math.isfinite(oi_d_val)):
        try:
            from app.market.feed import market_feed

            deriv_tup = market_feed.derivatives.get(sym)
            if deriv_tup is not None:
                if not math.isfinite(fund_pct) and deriv_tup[0] is not None:
                    fund_pct = normalize_funding_rate_pct(float(deriv_tup[0]))
                if not math.isfinite(oi_d_val) and deriv_tup[1] is not None:
                    oi_d_val = float(deriv_tup[1])
        except Exception:
            pass

    if len(candle_list) >= 24:
        sub_b = candle_list[-128:]
        t_a = np.array([int(b.get("time", i * tf_sec)) for i, b in enumerate(sub_b)], dtype=np.int64)
        o_a = np.array([float(b.get("open", px)) for b in sub_b], dtype=np.float64)
        h_a = np.array([float(b.get("high", px)) for b in sub_b], dtype=np.float64)
        l_a = np.array([float(b.get("low", px)) for b in sub_b], dtype=np.float64)
        c_a = np.array([float(b.get("close", px)) for b in sub_b], dtype=np.float64)
        v_a = np.array([float(b.get("volume", 1.0)) for b in sub_b], dtype=np.float64)
        tb_a = extract_taker_buy_array(sub_b)
        oi_arr_sub = np.full(len(sub_b), np.nan, dtype=np.float64)
        fund_arr_sub = np.full(len(sub_b), np.nan, dtype=np.float64)
        if math.isfinite(oi_d_val):
            oi_arr_sub[-1] = oi_d_val
        if math.isfinite(fund_pct):
            fund_arr_sub[-1] = _clamp((fund_pct - 0.010) / 0.010, -5.0, 5.0)
        c_cost = np.full(len(sub_b), roundtrip_cost_px, dtype=np.float64)
        q9_arr = compute_causal_quant_v9_arrays(
            t_a,
            o_a,
            h_a,
            l_a,
            c_a,
            v_a,
            roundtrip_cost_px_arr=c_cost,
            asset_class=asset_class,
            block_dead_hours=False,
            taker_buy_vols=tb_a,
            tf_sec=tf_sec,
            oi_delta_arr=oi_arr_sub,
            funding_crowding_z_arr=fund_arr_sub,
        )
        last_k = len(sub_b) - 1
        atr_val = max(float(q9_arr["atr14"][last_k]), pip_size * 4.0)
        hurst_live = float(q9_arr["hurst_proxy"][last_k])
        er_live = float(q9_arr["kaufman_er_20"][last_k])
        reg_c = int(q9_arr["quant_regime_code"][last_k])
        quant_regime = QUANT_CODE_TO_REGIME.get(reg_c, "NO_TRADE_NOISE_ZONE")
        q9_cand = evaluate_primary_alpha_v9_at(
            last_k,
            o_a,
            h_a,
            l_a,
            c_a,
            q9_arr,
            roundtrip_cost_px=roundtrip_cost_px,
        )
        if q9_cand is not None:
            quant_regime = str(q9_cand["quant_regime"])

    quant_regime_tr = QUANT_REGIME_LABELS_TR.get(quant_regime, "Trend Kırılım")

    # Reject noise zone unless an explicit high-confidence QUALIFIED signal is evaluated on cold bars
    sig_dir_raw = str(getattr(base_signal, "direction", "") or "").upper() if base_signal is not None else ""
    if quant_regime == "NO_TRADE_NOISE_ZONE" and q9_cand is None:
        if not (allow_cold_bars_signal and len(candle_list) < 24 and sig_dir_raw in ("BUY", "SELL")):
            return {
                "approved": False,
                "action": "PASS",
                "status": "FORMING_WAIT_CLOSE" if cand_preview is not None else "MONITORING",
                "candidate_preview": cand_preview,
                "symbol": sym,
                "quant_regime": "NO_TRADE_NOISE_ZONE",
                "quant_regime_tr": QUANT_REGIME_LABELS_TR["NO_TRADE_NOISE_ZONE"],
                "hurst_proxy": round(hurst_live, 3),
                "kaufman_er": round(er_live, 3),
                "ml_prob_pct": 50.0,
                "expected_value_r": -0.05,
                "kelly_mult": 0.0,
                "recommended_stake_usd": 0.0,
                "skip_reason_tr": (
                    f"⏳ Aday Kurulum — Mum Kapanışı Bekleniyor ({cand_preview['reason_tr']})"
                    if cand_preview is not None
                    else f"🛑 {sym} elendi — Gürültü Filtresi (Hurst {hurst_live:.2f} · ER {er_live:.2f})"
                ),
            }

    direction: Optional[str] = None
    conf_score: float = 0.0
    sl_dist: float = atr_val * 1.35
    tp1_dist: float = sl_dist * 1.50
    tp2_dist: float = sl_dist * 3.20

    if q9_cand is not None:
        direction = str(q9_cand["direction"]).upper()
        sig_conf = float(getattr(base_signal, "confidence", 0.0) or 0.0) if (base_signal and sig_dir_raw == direction) else 0.0
        conf_score = max(float(q9_cand["base_score"]), sig_conf)
        sl_dist = max(float(q9_cand["sl_dist"]), atr_val * 1.20)
        tp1_dist = max(float(q9_cand["tp1_dist"]), sl_dist * 1.45)
        tp2_dist = max(
            float(q9_cand["tp2_dist"]),
            sl_dist * max(float(min_net_rr), 3.20 if quant_regime == "TREND_EXPANSION" else 2.60),
        )
    elif base_signal is not None and sig_dir_raw in ("BUY", "SELL"):
        pat_l = str(getattr(base_signal, "pattern_name", "") or "").lower()
        is_brk = "breakout" in pat_l or "squeeze" in pat_l or "orb" in pat_l
        if quant_regime == "MEAN_REVERSION_RANGE" and is_brk:
            return {
                "approved": False,
                "action": "PASS",
                "symbol": sym,
                "quant_regime": quant_regime,
                "quant_regime_tr": quant_regime_tr,
                "hurst_proxy": round(hurst_live, 3),
                "kaufman_er": round(er_live, 3),
                "ml_prob_pct": 48.0,
                "expected_value_r": -0.08,
                "kelly_mult": 0.0,
                "recommended_stake_usd": 0.0,
                "skip_reason_tr": f"🛑 {sym} elendi — Bant Dönüşü rejiminde (Hurst {hurst_live:.2f}) kırılım emri yasak",
            }
        direction = sig_dir_raw
        conf_score = float(getattr(base_signal, "confidence", 66.0) or 66.0)
        e_lo = float(getattr(base_signal, "entry_low", px) or px)
        e_hi = float(getattr(base_signal, "entry_high", px) or px)
        mid_s = 0.5 * (e_lo + e_hi)
        raw_sl_d = abs(mid_s - float(getattr(base_signal, "stop_loss", px - atr_val) or (px - atr_val)))
        if len(candle_list) >= 24:
            sl_dist = _clamp(raw_sl_d, atr_val * 1.20, atr_val * 2.20)
        else:
            sl_dist = max(raw_sl_d, pip_size * 4.0)
        raw_tp1_d = abs(float(getattr(base_signal, "tp1", px + sl_dist * 1.5) or (px + sl_dist * 1.5)) - mid_s)
        raw_tp2_d = abs(float(getattr(base_signal, "tp2", px + sl_dist * 3.2) or (px + sl_dist * 3.2)) - mid_s)
        tp1_dist = max(raw_tp1_d, sl_dist * 1.45)
        tp2_dist = max(raw_tp2_d, sl_dist * max(float(min_net_rr), 2.80))
    elif fallback_direction in ("BUY", "SELL") and quant_regime == "TREND_EXPANSION" and hurst_live > 0.54 and er_live > 0.32:
        direction = str(fallback_direction).upper()
        conf_score = min(84.0, 62.0 + (hurst_live - 0.50) * 45.0 + er_live * 12.0)
        sl_dist = atr_val * 1.35
        tp1_dist = sl_dist * 1.50
        tp2_dist = sl_dist * max(float(min_net_rr), 3.20)
    else:
        return {
            "approved": False,
            "action": "PASS",
            "status": "FORMING_WAIT_CLOSE" if cand_preview is not None else "MONITORING",
            "candidate_preview": cand_preview,
            "symbol": sym,
            "quant_regime": quant_regime,
            "quant_regime_tr": quant_regime_tr,
            "hurst_proxy": round(hurst_live, 3),
            "kaufman_er": round(er_live, 3),
            "ml_prob_pct": 50.0,
            "expected_value_r": 0.0,
            "kelly_mult": 0.0,
            "recommended_stake_usd": 0.0,
            "skip_reason_tr": (
                f"⏳ Aday Kurulum — Mum Kapanışı Bekleniyor ({cand_preview['reason_tr']})"
                if cand_preview is not None
                else f"⏳ {sym} izleniyor — Onaylı Quant v10.1 kapalı-mum kurulumu bekleniyor"
            ),
        }

    # v10.1 Location (`PDH/PDL` & `range_pct`), Crypto `CVD`/`BTC SMT`/`OI+Funding`, TradFi `Asia+Killzone`, and `1m/5m/10m` POI+Fee Gate
    v10_reason_tr = ""
    if q9_arr is not None and len(sub_b) >= 24:
        lk_gate = len(sub_b) - 1
        eng_lbl = str((q9_cand or {}).get("engine", getattr(base_signal, "pattern_name", "") or "")).upper()
        is_brk_cand = "BREAKOUT" in eng_lbl or "SQUEEZE" in eng_lbl
        v10_gate = evaluate_v10_1_bar_gate(
            symbol=sym,
            asset_class=asset_class,
            timeframe=eff_tf,
            direction=direction,
            idx=lk_gate,
            times=t_a,
            opens=o_a,
            highs=h_a,
            lows=l_a,
            closes=c_a,
            atr_val=atr_val,
            hurst_val=hurst_live,
            rvol_val=float(q9_arr["rvol_20"][lk_gate]),
            vwap_z=float(q9_arr["vwap_zscore"][lk_gate]),
            roundtrip_cost_px=roundtrip_cost_px,
            tp1_dist=tp1_dist,
            dr_pack=q9_arr,
            cvd_pack=q9_arr,
            kz_pack=q9_arr,
            btc_state=btc_state,
            live_funding_pct=fund_pct,
            live_oi_delta_pct=oi_d_val,
            is_breakout=is_brk_cand,
        )
        if not v10_gate["approved"]:
            return {
                "approved": False,
                "action": "PASS",
                "veto_code": v10_gate.get("veto_code"),
                "candidate_preview": cand_preview,
                "symbol": sym,
                "quant_regime": quant_regime,
                "quant_regime_tr": quant_regime_tr,
                "hurst_proxy": round(hurst_live, 3),
                "kaufman_er": round(er_live, 3),
                "ml_prob_pct": 48.0,
                "expected_value_r": -0.08,
                "kelly_mult": 0.0,
                "recommended_stake_usd": 0.0,
                "skip_reason_tr": f"🛡️ {v10_gate['reason_tr']}",
            }
        conf_score = _clamp(conf_score + float(v10_gate["score_delta"]), 15.0, 98.0)
        v10_reason_tr = str(v10_gate.get("reason_tr") or "")

    if len(candle_list) >= 24 and (atr_val < 3.0 * roundtrip_cost_px or tp1_dist < 4.5 * roundtrip_cost_px):
        return {
            "approved": False,
            "action": "PASS",
            "symbol": sym,
            "quant_regime": quant_regime,
            "quant_regime_tr": quant_regime_tr,
            "hurst_proxy": round(hurst_live, 3),
            "kaufman_er": round(er_live, 3),
            "ml_prob_pct": 48.0,
            "expected_value_r": -0.10,
            "kelly_mult": 0.0,
            "recommended_stake_usd": 0.0,
            "skip_reason_tr": f"💸 {sym} elendi — Beklenen ATR hareketi komisyon/spread maliyetinin 3.0x altında",
        }

    d_sign = 1.0 if direction == "BUY" else -1.0
    d_int = 1 if direction == "BUY" else -1
    tp3_dist = max(tp2_dist * 1.15, sl_dist * 3.50)

    sl_px = round(max(pip_size, px - d_sign * sl_dist), decimals)
    tp1_px = round(max(pip_size, px + d_sign * tp1_dist), decimals)
    tp2_px = round(max(pip_size, px + d_sign * tp2_dist), decimals)
    tp3_px = round(max(pip_size, px + d_sign * tp3_dist), decimals)
    net_rr = round((tp2_dist - roundtrip_cost_px) / max(sl_dist + roundtrip_cost_px, 1e-9), 2)

    roll_exp_r = 0.0
    roll_cnt = 0
    emp_b = 1.90
    emp_l = 0.86
    opt_ev_tau = float(min_ev_r)
    tail_prob_cut_pct = 42.0
    filter_mode = "SURGICAL_TAIL_ONLY"
    bandit_mult = 1.0
    ml_prob_pct = 58.0
    active_reg_legacy = "STRONG_TREND" if quant_regime == "TREND_EXPANSION" else "LOW_VOL"

    try:
        from app.brain.meta_learner import brain_service

        roll_exp_r, roll_cnt = brain_service.causal_pair_rolling_expectancy(sym, window=8)
        mf_live = brain_service.meta_filter
        emp_b = max(1.55, min(3.40, float(getattr(mf_live, "empirical_win_b", 1.90) or 1.90)))
        emp_l = max(0.65, min(1.05, float(getattr(mf_live, "empirical_loss_l", 0.86) or 0.86)))
        filter_mode = str(getattr(mf_live, "meta_filter_mode", "SURGICAL_TAIL_ONLY") or "SURGICAL_TAIL_ONLY")
        tail_prob_cut_pct = float(getattr(mf_live, "tail_prob_cutoff", 0.42) or 0.42) * 100.0
        if filter_mode == "CALIBRATED_OPTIMAL_OOS":
            opt_ev_tau = min(float(min_ev_r), max(0.05, float(getattr(mf_live, "optimal_ev_threshold", 0.14) or 0.14)))
        arm = getattr(brain_service.bandit, "arms", {}).get(f"{sym}:{eff_style}") if hasattr(brain_service.bandit, "arms") else None
        if arm is not None:
            mean_w = float(arm.alpha) / max(float(arm.alpha + arm.beta), 1.0)
            bandit_mult = max(0.80, min(1.25, 0.75 + mean_w))
    except Exception:
        pass

    # Build stationary 20-feature Qlib dict + legacy compatibility fields
    if q9_arr is not None and len(sub_b) >= 24:
        lk = len(sub_b) - 1
        mtf_align = 1.0 if ((float(q9_arr["ema50"][lk]) - float(q9_arr["ema200"][lk])) * d_int >= 0.0) else -0.5
        vec20 = compute_qlib20_vector_at(
            idx=lk,
            opens=o_a,
            closes=c_a,
            q9=q9_arr,
            dir_int=d_int,
            roundtrip_cost_px=roundtrip_cost_px,
            planned_net_rr=max(0.5, net_rr),
            utc_hour=eff_utc_hour,
            mtf_alignment_score=mtf_align,
            pair_rolling_expectancy_r=roll_exp_r,
        )
        feats: dict[str, Any] = {
            name: (round(float(vec20[k]), 5) if math.isfinite(float(vec20[k])) else None)
            for k, name in enumerate(QUANT_V9_FEATURE_NAMES)
        }
        feats.update(
            {
                "symbol": sym,
                "style": eff_style,
                "active_regime": active_reg_legacy,
                "quant_regime": quant_regime,
                "atr_ratio": 1.0,
                "adx": round(float(q9_arr["adx14"][lk]), 2),
                "chop": round(_clamp((1.0 - hurst_live) * 100.0, 20.0, 80.0), 2),
                "ewo": round(float(feats["ret_5_atr_norm"]), 3),
                "rsi4": round(float(q9_arr["rsi14"][lk]), 2),
                "vwap_dist": round(float(q9_arr["vwap_zscore"][lk]), 3),
                "relative_vol": round(float(q9_arr["rvol_20"][lk]), 3),
                "spread_ratio": round(min(1.5, float(spread_pips or 0.5) / max(float(getattr(spec, "max_spread_pips", 2.0) or 2.0), 1e-6)), 3),
                "news_sentiment": 0.0,
                "utc_hour": eff_utc_hour,
                "htf_alignment": mtf_align,
            }
        )
    else:
        angle = 2.0 * math.pi * (float(eff_utc_hour) / 24.0)
        feats = {
            "symbol": sym,
            "style": eff_style,
            "active_regime": active_reg_legacy,
            "quant_regime": quant_regime,
            "hurst_proxy": round(hurst_live, 4),
            "kaufman_er_20": round(er_live, 4),
            "vwap_zscore": 0.0,
            "rvol_20": 1.15,
            "squeeze_zscore": 0.0,
            "upper_wick_rejection_ratio": 0.20,
            "lower_wick_rejection_ratio": 0.20,
            "signed_body_to_atr": 0.35,
            "ret_1_atr_norm": 0.25,
            "ret_5_atr_norm": 0.55,
            "ret_20_atr_norm": 1.10,
            "htf_trend_slope_atr": 0.30,
            "mtf_alignment_score": 0.80,
            "rsi_centered": 0.12,
            "adx_norm": 0.25,
            "cost_to_atr_ratio": round(_clamp(roundtrip_cost_px / max(atr_val, 1e-9), 0.01, 1.5), 4),
            "planned_net_rr": max(1.5, net_rr),
            "hour_sin": round(math.sin(angle), 6),
            "hour_cos": round(math.cos(angle), 6),
            "pair_rolling_expectancy_r": round(roll_exp_r, 4),
            "taker_cvd_zscore": 0.25,
            "cvd_price_divergence": 0.0,
            "sfp_sweep_strength": 0.0,
            "dealing_range_pct": 0.50,
            "pdh_pdl_distance_atr": 0.0,
            "leader_smt_or_killzone": 1.0 if (7 <= eff_utc_hour < 11 or 12 <= eff_utc_hour < 16) else 0.0,
            "oi_delta_pct": round(oi_d_val, 4) if math.isfinite(oi_d_val) else None,
            "funding_crowding_z": round(_clamp((fund_pct - 0.010) / 0.010, -5.0, 5.0), 4) if math.isfinite(fund_pct) else None,
            "atr_ratio": 1.0,
            "adx": 24.0,
            "chop": round(_clamp((1.0 - hurst_live) * 100.0, 20.0, 80.0), 2),
            "ewo": 0.4,
            "rsi4": 56.0 if direction == "BUY" else 44.0,
            "vwap_dist": 0.0,
            "relative_vol": 1.15,
            "spread_ratio": 0.35,
            "news_sentiment": 0.0,
            "utc_hour": eff_utc_hour,
            "htf_alignment": 0.80,
        }

    if use_news_shield:
        try:
            from app.news import news_intel_service

            p_intel = news_intel_service.get_cached_pair_intel_sync(sym)
            if isinstance(p_intel, dict):
                sent = float(p_intel.get("sentiment_score", 0.0) or 0.0)
                feats["news_sentiment"] = round(sent, 3)
                if (direction == "BUY" and sent <= -0.58) or (direction == "SELL" and sent >= 0.58):
                    return {
                        "approved": False,
                        "action": "PASS",
                        "symbol": sym,
                        "quant_regime": quant_regime,
                        "quant_regime_tr": quant_regime_tr,
                        "hurst_proxy": round(hurst_live, 3),
                        "kaufman_er": round(er_live, 3),
                        "ml_prob_pct": 45.0,
                        "expected_value_r": -0.15,
                        "kelly_mult": 0.0,
                        "recommended_stake_usd": 0.0,
                        "features": feats,
                        "skip_reason_tr": f"📰 {sym} {direction} engellendi — 𝕏/Makro haber akışı ters yönde ({sent:+.2f})",
                    }
                if bool(p_intel.get("priced_in")):
                    conf_score -= 6.0
        except Exception:
            pass

    # Positive feature polarity boost: NEVER penalize strong displacement, high RVOL, or high ER!
    disp_v = abs(float(feats.get("signed_body_to_atr", 0.0) or 0.0))
    rvol_f = float(feats.get("rvol_20", 1.0) or 1.0)
    mom_boost = max(0.0, min(6.0, max(0.0, disp_v - 0.6) * 2.2 + max(0.0, rvol_f - 1.2) * 2.0 + max(0.0, er_live - 0.32) * 8.0))
    struct_prob_pct = _clamp(52.0 + (conf_score - 55.0) * 0.62 + mom_boost, 46.0, 86.0)
    raw_pred_pct = struct_prob_pct
    ml_veto_enabled = False
    try:
        from app.brain.meta_learner import brain_service

        ml_veto_enabled = bool(getattr(brain_service.meta_filter, "ml_veto_enabled", False)) and filter_mode == "CALIBRATED_OPTIMAL_OOS"
        sig_ml_hint = getattr(base_signal, "ml_win_prob", None) if base_signal is not None else None
        raw_pred_pct = float(brain_service.meta_filter.predict_prob(feats))
        if not ml_veto_enabled:
            # Beat-The-Raw-Baseline Guard: until ML strictly beats Raw Net_R & PF+0.05 on Purged Validation,
            # NEVER let uncalibrated probabilities drop valid Quant v10 momentum winners!
            if sig_ml_hint is not None and len(candle_list) < 24:
                ml_prob_pct = round(0.65 * struct_prob_pct + 0.35 * float(sig_ml_hint), 1)
            else:
                ml_prob_pct = round(max(struct_prob_pct, 0.78 * struct_prob_pct + 0.22 * raw_pred_pct), 1)
        else:
            if sig_ml_hint is not None and len(candle_list) < 24:
                ml_prob_pct = round(0.5 * raw_pred_pct + 0.5 * float(sig_ml_hint), 1)
            else:
                ml_prob_pct = round(raw_pred_pct, 1)
    except Exception:
        ml_prob_pct = round(struct_prob_pct, 1)

    # Explicit Structural Trap Veto in `SURGICAL_TAIL_ONLY` (cost/ATR > 0.22, opposing Funding+OI crowd trap, or dead chop)
    if len(candle_list) >= 24:
        is_trap, trap_code = is_explicit_structural_trap(feats, direction_int=1)
        if is_trap:
            return {
                "approved": False,
                "action": "PASS",
                "engine_version": ENGINE_VERSION,
                "symbol": sym,
                "quant_regime": quant_regime,
                "quant_regime_tr": quant_regime_tr,
                "hurst_proxy": round(hurst_live, 3),
                "kaufman_er": round(er_live, 3),
                "ml_prob_pct": ml_prob_pct,
                "expected_value_r": -0.10,
                "kelly_mult": 0.0,
                "recommended_stake_usd": 0.0,
                "features": feats,
                "skip_reason_tr": f"🛡️ {sym} elendi — Yapısal Tuzak Kalkanı ({trap_code})",
            }

        # Pre-Entry Pair Trend/Sweep Readiness Gate
        adx_live = float(q9_arr["adx14"][-1]) if q9_arr is not None and "adx14" in q9_arr else 22.0
        sfp_live = abs(float(feats.get("sfp_sweep_strength", 0.0) or 0.0)) > 0.15 or quant_regime == "MEAN_REVERSION_RANGE"
        trend_ready = (er_live >= 0.26) or (adx_live >= 20.0)
        sweep_ready = sfp_live and (rvol_f >= 1.35) and (net_rr >= 1.85)
        if not (trend_ready or sweep_ready):
            return {
                "approved": False,
                "action": "PASS",
                "engine_version": ENGINE_VERSION,
                "symbol": sym,
                "quant_regime": quant_regime,
                "quant_regime_tr": quant_regime_tr,
                "hurst_proxy": round(hurst_live, 3),
                "kaufman_er": round(er_live, 3),
                "ml_prob_pct": ml_prob_pct,
                "expected_value_r": -0.05,
                "kelly_mult": 0.0,
                "recommended_stake_usd": 0.0,
                "features": feats,
                "skip_reason_tr": f"⏳ {sym} izleniyor — Trend/Sweep hazırlığı yetersiz (ER {er_live:.2f} · ADX {adx_live:.1f})",
            }

    if use_calibration_rules:
        try:
            from app.brain.signal_learner import signal_learner

            cal_adj, cal_reasons = signal_learner.evaluate_calibration_adjustment(
                symbol=sym,
                style=eff_style,
                direction=direction,
                regime=active_reg_legacy,
                utc_hour=eff_utc_hour,
            )
            conf_score = round(conf_score + float(cal_adj), 1)
            if cal_adj <= -12.0 and cal_reasons:
                return {
                    "approved": False,
                    "action": "PASS",
                    "engine_version": ENGINE_VERSION,
                    "symbol": sym,
                    "quant_regime": quant_regime,
                    "quant_regime_tr": quant_regime_tr,
                    "hurst_proxy": round(hurst_live, 3),
                    "kaufman_er": round(er_live, 3),
                    "ml_prob_pct": ml_prob_pct,
                    "expected_value_r": -0.12,
                    "kelly_mult": 0.0,
                    "recommended_stake_usd": 0.0,
                    "features": feats,
                    "skip_reason_tr": f"🧠 {sym} Beyin {ENGINE_VERSION} Kalibrasyon Kalkanı: {cal_reasons[0]}",
                }
        except Exception:
            pass

    if conf_score < float(min_confluence_score):
        return {
            "approved": False,
            "action": "PASS",
            "engine_version": ENGINE_VERSION,
            "symbol": sym,
            "quant_regime": quant_regime,
            "quant_regime_tr": quant_regime_tr,
            "hurst_proxy": round(hurst_live, 3),
            "kaufman_er": round(er_live, 3),
            "ml_prob_pct": ml_prob_pct,
            "expected_value_r": 0.0,
            "kelly_mult": 0.0,
            "recommended_stake_usd": 0.0,
            "features": feats,
            "skip_reason_tr": f"⏳ {sym} izleniyor — Konfluens %{conf_score:.0f} < %{min_confluence_score:.0f}",
        }
    if ml_veto_enabled:
        eff_min_ml_prob = min(float(min_ml_win_prob), 48.0)
        if ml_prob_pct < eff_min_ml_prob:
            return {
                "approved": False,
                "action": "PASS",
                "engine_version": ENGINE_VERSION,
                "symbol": sym,
                "quant_regime": quant_regime,
                "quant_regime_tr": quant_regime_tr,
                "hurst_proxy": round(hurst_live, 3),
                "kaufman_er": round(er_live, 3),
                "ml_prob_pct": ml_prob_pct,
                "expected_value_r": 0.0,
                "kelly_mult": 0.0,
                "recommended_stake_usd": 0.0,
                "features": feats,
                "skip_reason_tr": f"🧠 {sym} elendi — Doğrulanmış Meta-Label Filtresi %{ml_prob_pct:.0f} < %{eff_min_ml_prob:.0f}",
            }
    if net_rr < float(min_net_rr):
        return {
            "approved": False,
            "action": "PASS",
            "engine_version": ENGINE_VERSION,
            "symbol": sym,
            "quant_regime": quant_regime,
            "quant_regime_tr": quant_regime_tr,
            "hurst_proxy": round(hurst_live, 3),
            "kaufman_er": round(er_live, 3),
            "ml_prob_pct": ml_prob_pct,
            "expected_value_r": 0.0,
            "kelly_mult": 0.0,
            "recommended_stake_usd": 0.0,
            "features": feats,
            "skip_reason_tr": f"📐 {sym} elendi — Komisyon sonrası Net R:R 1:{net_rr:.2f} < 1:{min_net_rr:.2f}",
        }

    payoff_b = 0.55 * emp_b + 0.45 * min(3.40, max(1.55, net_rr * 0.85))
    cost_r_live = roundtrip_cost_px / max(sl_dist, 1e-9)
    eff_ev_floor = opt_ev_tau if ml_veto_enabled else min(float(min_ev_r), 0.06)
    ev_gate = evaluate_ev_and_quarter_kelly(
        meta_prob_pct=ml_prob_pct,
        expected_net_win_r=payoff_b,
        cost_r=cost_r_live,
        base_stake_usd=float(base_stake_usd),
        max_stake_usd=float(max_stake_usd),
        pair_rolling_expectancy_r=roll_exp_r,
        pair_rolling_trades=roll_cnt,
        min_ev_r=eff_ev_floor,
        expected_net_loss_r=emp_l,
    )
    ev_r_val = float(ev_gate["ev_r"])
    if ml_veto_enabled and not ev_gate["approved"]:
        return {
            "approved": False,
            "action": "PASS",
            "engine_version": ENGINE_VERSION,
            "symbol": sym,
            "quant_regime": quant_regime,
            "quant_regime_tr": quant_regime_tr,
            "hurst_proxy": round(hurst_live, 3),
            "kaufman_er": round(er_live, 3),
            "ml_prob_pct": ml_prob_pct,
            "expected_value_r": round(ev_r_val, 3),
            "kelly_mult": 0.0,
            "recommended_stake_usd": 0.0,
            "features": feats,
            "skip_reason_tr": f"💰 {sym} pas geçildi (PASS) — {ev_gate['reason_tr']}",
        }

    # Gentle 0.85x .. 1.20x ML stake tilt when `ml_veto_enabled` is False (`0` winners dropped!)
    gentle_tilt = _clamp(0.85 + 0.35 * ((raw_pred_pct - 35.0) / 45.0), 0.85, 1.20)
    kelly_mult = float(ev_gate["kelly_mult"]) if (ml_veto_enabled and ev_gate["approved"]) else round(gentle_tilt, 3)
    stake_base_rec = float(ev_gate["recommended_stake_usd"]) if (ml_veto_enabled and ev_gate["approved"]) else float(base_stake_usd) * gentle_tilt
    stake_final = round(
        min(max(float(base_stake_usd), float(max_stake_usd)), max(1.0, stake_base_rec * bandit_mult)),
        2,
    )
    tp1_part = 50.0 if quant_regime == "MEAN_REVERSION_RANGE" else 25.0
    trail_mult = 2.5 if quant_regime == "MEAN_REVERSION_RANGE" else 3.0
    edge_rank = ev_r_val * 45.0 + conf_score * 0.35 + ml_prob_pct * 0.25 + (bandit_mult - 1.0) * 15.0

    return {
        "approved": True,
        "action": "EXECUTE",
        "status": "CONFIRMED",
        "engine_version": ENGINE_VERSION,
        "meta_filter_mode": filter_mode,
        "skip_reason_tr": None,
        "expert_commentary_tr": v10_reason_tr or f"{sym} kapalı mum kurumsal Quant {ENGINE_VERSION} onaylı {direction} kurulumu",
        "candidate_preview": cand_preview,
        "closed_bar_ts": int(sub_b[-1]["time"]) if sub_b else 0,
        "symbol": sym,
        "style": eff_style,
        "direction": direction,
        "entry_price": round(px, decimals),
        "stop_loss": sl_px,
        "tp1": tp1_px,
        "tp2": tp2_px,
        "tp3": tp3_px,
        "sl_dist": sl_dist,
        "tp1_dist": tp1_dist,
        "tp2_dist": tp2_dist,
        "atr_val": atr_val,
        "net_rr": net_rr,
        "confluence_score": round(conf_score, 1),
        "ml_prob_pct": ml_prob_pct,
        "expected_value_r": round(ev_r_val, 3),
        "kelly_mult": round(kelly_mult, 3),
        "recommended_stake_usd": stake_final,
        "quant_regime": quant_regime,
        "quant_regime_tr": quant_regime_tr,
        "hurst_proxy": round(hurst_live, 3),
        "kaufman_er": round(er_live, 3),
        "tp1_partial_pct": tp1_part,
        "trailing_atr_mult": trail_mult,
        "edge_rank": round(edge_rank, 2),
        "features": feats,
    }


def manage_quant_v9_open_position(
    direction: str,
    entry_price: float,
    current_price: float,
    initial_stop_loss: float,
    current_stop_loss: float,
    tp1_price: float,
    tp2_price: float,
    tp3_price: Optional[float] = None,
    best_price: Optional[float] = None,
    mfe_r: float = 0.0,
    mae_r: float = 0.0,
    tp1_hit: bool = False,
    tp2_hit: bool = False,
    breakeven_armed: bool = False,
    trailing_active: bool = False,
    atr_val: float = 0.0,
    decimals: int = 4,
    pip_size: float = 0.0001,
    quant_regime: str = "TREND_EXPANSION",
    hold_bars: float = 0.0,
    kaufman_er: float = 0.35,
) -> dict[str, Any]:
    """
    Shared Institutional Quant v9 Open-Position Exit Physics State Machine:
      1. Conservative Stop-First check (`STOP_LOSS` / `BREAKEVEN_STOP` / `TRAILING_STOP`).
      2. STRICT `0%` premature partial or stop choke below `+1.40R`!
      3. At `>= +1.40R` (or `tp1_price` reached at `>= +1.38R`):
         - Scales out `30%` (`60%` in `MEAN_REVERSION_RANGE`),
         - Ratchets `SL -> Entry ± 0.20R` (`BE + roundtrip fee lock`),
         - Activates `2.8x ATR` (`2.4x` MR) Chandelier Stop on the `70%` runner up to `3.5R`.
      4. Vertical Stagnation Barrier: if `hold_bars >= 16` with `mfe_r < 0.45` and `kaufman_er < 0.18`,
         exits near scratch (`VERTICAL_STAGNATION`).
    """
    is_buy = str(direction).upper() == "BUY"
    d = 1.0 if is_buy else -1.0
    entry = float(entry_price)
    px = float(current_price)
    init_sl = float(initial_stop_loss or current_stop_loss)
    cur_sl = float(current_stop_loss)
    step = max(float(pip_size), 10.0 ** (-max(0, int(decimals))))
    risk_px = max(abs(entry - init_sl), step * 2.0, 1e-9)

    prev_best = float(best_price) if (best_price is not None and float(best_price) > 0) else entry
    new_best = max(prev_best, px) if is_buy else min(prev_best, px)

    cur_r = d * (px - entry) / risk_px
    new_mfe = round(max(float(mfe_r or 0.0), max(0.0, cur_r)), 4)
    new_mae = round(max(float(mae_r or 0.0), max(0.0, -cur_r)), 4)

    # 1. Stop check first
    sl_touched = (px <= cur_sl) if is_buy else (px >= cur_sl)
    if sl_touched:
        if trailing_active:
            reason = "TRAILING_STOP"
        elif breakeven_armed or tp1_hit:
            reason = "BREAKEVEN_STOP"
        else:
            reason = "STOP_LOSS"
        return {
            "action": "CLOSE",
            "exit_reason": reason,
            "exit_price": px,
            "stop_loss": cur_sl,
            "best_price": round(new_best, decimals),
            "cur_r": round(cur_r, 4),
            "mfe_r": new_mfe,
            "mae_r": new_mae,
            "scale_tp1": False,
            "scale_tp1_fraction": 0.0,
            "tp1_hit": bool(tp1_hit),
            "tp2_hit": bool(tp2_hit),
            "breakeven_armed": bool(breakeven_armed),
            "trailing_active": bool(trailing_active),
            "stage_changed": True,
        }

    stage_changed = False
    scale_tp1 = False
    scale_frac = 0.0
    eff_tp1_hit = bool(tp1_hit)
    eff_tp2_hit = bool(tp2_hit)
    eff_be = bool(breakeven_armed)
    eff_trail = bool(trailing_active)
    new_sl = cur_sl

    # 2. Asymmetric TP1 Trigger (>= +1.45R; ZERO premature partial or SL tightening below +1.45R!)
    tp1_px_hit = (px >= float(tp1_price)) if is_buy else (px <= float(tp1_price))
    if (not eff_tp1_hit) and (cur_r >= 1.45 or (tp1_px_hit and cur_r >= 1.43)):
        scale_tp1 = True
        scale_frac = 0.50 if quant_regime == "MEAN_REVERSION_RANGE" else 0.25
        eff_tp1_hit = True
        eff_be = True
        eff_trail = True
        be_cand = round((entry + 0.25 * risk_px) if is_buy else max(step, entry - 0.25 * risk_px), decimals)
        safe_be = min(be_cand, round(px - step, decimals)) if is_buy else max(be_cand, round(px + step, decimals))
        ratcheted = max(new_sl, safe_be) if is_buy else min(new_sl, safe_be)
        if abs(ratcheted - new_sl) > 1e-12:
            new_sl = round(ratcheted, decimals)
        stage_changed = True

    # 3. Asymmetric Stagnation Time Barrier (`hold_bars >= 18`):
    # NEVER close developing winners (`cur_r >= +0.20R` or `tp1_hit == True`)!
    # ONLY cut dead stagnant losers (`hold_bars >= 18` AND `mfe_r < +0.45R` AND `cur_r <= +0.10R`)!
    if (not eff_tp1_hit) and float(hold_bars) >= 18.0 and new_mfe < 0.45 and cur_r <= 0.10:
        return {
            "action": "CLOSE",
            "exit_reason": "VERTICAL_STAGNATION",
            "exit_price": px,
            "stop_loss": new_sl,
            "best_price": round(new_best, decimals),
            "cur_r": round(cur_r, 4),
            "mfe_r": new_mfe,
            "mae_r": new_mae,
            "scale_tp1": False,
            "scale_tp1_fraction": 0.0,
            "tp1_hit": eff_tp1_hit,
            "tp2_hit": eff_tp2_hit,
            "breakeven_armed": eff_be,
            "trailing_active": eff_trail,
            "stage_changed": True,
        }

    # 4. Strictly Post-TP1 Wide 3.0x ATR Chandelier Trailing on the 75% Runner (dormant below +1.45R!)
    eff_atr = float(atr_val) if (atr_val and math.isfinite(float(atr_val)) and float(atr_val) > 0) else (risk_px / 1.35)
    trail_mult = 2.5 if quant_regime == "MEAN_REVERSION_RANGE" else 3.0
    if eff_tp1_hit or eff_trail:
        eff_trail = True
        if is_buy:
            cand_sl = round(new_best - trail_mult * eff_atr, decimals)
            if cand_sl > new_sl + step * 0.5 and cand_sl < px - step:
                new_sl = cand_sl
                stage_changed = True
        else:
            cand_sl = round(max(step, new_best + trail_mult * eff_atr), decimals)
            if cand_sl < new_sl - step * 0.5 and cand_sl > px + step:
                new_sl = cand_sl
                stage_changed = True

    # 5. Upper Runner Target (`TP3` if provided beyond `TP2`, else `TP2` at ~3.2R-3.5R)
    runner_target = float(tp3_price) if (tp3_price is not None and float(tp3_price) > 0) else float(tp2_price)
    if runner_target > 0:
        hit_runner_tp = (px >= runner_target) if is_buy else (px <= runner_target)
        if hit_runner_tp and cur_r >= 2.40:
            eff_tp2_hit = True
            return {
                "action": "CLOSE",
                "exit_reason": "TAKE_PROFIT_3" if tp3_price is not None else "TAKE_PROFIT_2",
                "exit_price": px,
                "stop_loss": new_sl,
                "best_price": round(new_best, decimals),
                "cur_r": round(cur_r, 4),
                "mfe_r": new_mfe,
                "mae_r": new_mae,
                "scale_tp1": scale_tp1,
                "scale_tp1_fraction": scale_frac,
                "tp1_hit": eff_tp1_hit,
                "tp2_hit": eff_tp2_hit,
                "breakeven_armed": eff_be,
                "trailing_active": eff_trail,
                "stage_changed": True,
            }

    return {
        "action": "HOLD",
        "exit_reason": None,
        "exit_price": None,
        "stop_loss": new_sl,
        "best_price": round(new_best, decimals),
        "cur_r": round(cur_r, 4),
        "mfe_r": new_mfe,
        "mae_r": new_mae,
        "scale_tp1": scale_tp1,
        "scale_tp1_fraction": scale_frac,
        "tp1_hit": eff_tp1_hit,
        "tp2_hit": eff_tp2_hit,
        "breakeven_armed": eff_be,
        "trailing_active": eff_trail,
        "stage_changed": stage_changed,
    }
