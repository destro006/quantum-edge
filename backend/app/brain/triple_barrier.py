"""
Marcos López de Prado (`mlfinlab`) Triple-Barrier Ground-Truth Labeler,
Sample Concurrency Uniqueness (`u_i = 1 / c_bar_i`), Exponential Time-Decay (`half-life = 21d`),
and Purged + 10-Bar Embargoed Meta-Labeling Classifier (`FreqAI` + `De Prado`).
"""

from __future__ import annotations

import logging
import math
import pickle
import time
from typing import Any, Optional
import warnings

import numpy as np

from app.quant.alpha_v9 import (
    EV_MIN_GATE_R,
    NAN_SAFE_DERIVATIVE_FEATURES,
    QUANT_V9_FEATURE_NAMES,
    compute_causal_quant_v9_arrays,
    compute_qlib20_vector_at,
    evaluate_ev_and_quarter_kelly,
    evaluate_primary_alpha_v9_at,
    row_to_qlib20_vector,
)

logger = logging.getLogger("quantum_edge.brain.triple_barrier")

META_TARGET_MIN_NET_R: float = 0.35
DEFAULT_EMBARGO_BARS: int = 10
HALF_LIFE_DAYS: float = 21.0


def simulate_triple_barrier_outcome(
    entry_idx: int,
    side: int,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    atr14: np.ndarray,
    er20: np.ndarray,
    sl_dist: float,
    tp1_dist: float,
    tp2_dist: float,
    max_hold_bars: int = 48,
    half_spread_px: float = 0.0,
    slip_px: float = 0.0,
    roundtrip_fee_rate: float = 0.0008,
    regime_mode: str = "TREND_EXPANSION",
    stagnation_bars: int = 16,
) -> dict[str, Any]:
    """
    Exact Asymmetric Triple-Barrier Simulator with Conservative SL-First Intra-Bar Tie-Breaking:
      1. Lower Stop Barrier (`SL`): `entry - side * sl_dist` (conservative SL-first on same candle).
      2. Upper Profit Runner Barrier:
         - `0%` premature partial below `+1.40R`!
         - At `+1.40R` (`TP1`), realizes `30%` (`60%` in `MEAN_REVERSION_RANGE`) and locks `SL -> Entry + 0.20R`
           starting on bar `k + 1`.
         - Trails remaining `70%` (`40%` MR) runner with wide `2.8x ATR` Chandelier Stop toward `3.5R` (`tp2_dist`).
      3. Vertical Time / Stagnation Barrier:
         - If trade fails to reach `+0.45R` within `16` bars (`mfe_r < 0.45`) and `ER < 0.18`, exits near scratch!
         - Hard vertical barrier at `entry_idx + max_hold_bars`.
      4. Meta-Label Ground Truth:
         - `meta_target = 1` ONLY IF `net_realized_r >= +0.35R` after spread + slippage + fees; else `0`!
    """
    n = len(closes)
    d = 1 if side >= 0 else -1
    if entry_idx >= n:
        return {
            "entry_idx": entry_idx,
            "exit_idx": entry_idx,
            "net_realized_r": 0.0,
            "gross_r": 0.0,
            "fee_r": 0.0,
            "mfe_r": 0.0,
            "mae_r": 0.0,
            "meta_target": 0,
            "barrier_hit": "NONE",
        }

    raw_open = float(opens[entry_idx])
    entry_fill = raw_open + d * (half_spread_px + slip_px)
    risk_px = max(float(sl_dist), abs(entry_fill) * 1e-5, 1e-9)

    eff_tp1_dist = max(float(tp1_dist), 1.40 * risk_px)
    eff_tp2_dist = max(float(tp2_dist), 3.20 * risk_px if regime_mode == "TREND_EXPANSION" else 2.50 * risk_px)

    active_sl = entry_fill - d * risk_px
    tp1_px = entry_fill + d * eff_tp1_dist
    tp2_px = entry_fill + d * eff_tp2_dist

    partial_frac = 0.60 if regime_mode == "MEAN_REVERSION_RANGE" else 0.30
    trail_mult = 2.4 if regime_mode == "MEAN_REVERSION_RANGE" else 2.8

    tp1_done = False
    be_locked = False
    rem_weight = 1.0
    gross_r = 0.0
    mfe_r = 0.0
    mae_r = 0.0
    exit_idx = min(n - 1, entry_idx + max(3, int(max_hold_bars)))
    barrier_hit = "VERTICAL_TIME"

    last_k = min(n - 1, entry_idx + max(3, int(max_hold_bars)))
    for k in range(entry_idx, last_k + 1):
        b_h = float(highs[k])
        b_l = float(lows[k])
        b_c = float(closes[k])

        fav_r = ((b_h - entry_fill) / risk_px) if d == 1 else ((entry_fill - b_l) / risk_px)
        adv_r = ((entry_fill - b_l) / risk_px) if d == 1 else ((b_h - entry_fill) / risk_px)
        if fav_r > mfe_r:
            mfe_r = fav_r
        if adv_r > mae_r:
            mae_r = adv_r

        tp1_just_hit = False
        if not tp1_done:
            hit_sl = (b_l <= active_sl) if d == 1 else (b_h >= active_sl)
            hit_tp1 = (b_h >= tp1_px) if d == 1 else (b_l <= tp1_px)
            if hit_sl:
                # Conservative SL-first when both touched on same bar!
                exit_idx = k
                fill_px = active_sl - d * (half_spread_px + 0.5 * slip_px)
                gross_r += rem_weight * (((fill_px - entry_fill) * d) / risk_px)
                rem_weight = 0.0
                barrier_hit = "BREAKEVEN_LOCK" if be_locked else "LOWER_SL"
                break
            if hit_tp1:
                tp1_done = True
                tp1_just_hit = True
                tp1_fill = tp1_px - d * half_spread_px
                gross_r += partial_frac * (((tp1_fill - entry_fill) * d) / risk_px)
                rem_weight = max(0.0, 1.0 - partial_frac)

                # Check if same impulse bar also cleared TP2
                hit_tp2_same = (b_h >= tp2_px) if d == 1 else (b_l <= tp2_px)
                if hit_tp2_same:
                    exit_idx = k
                    tp2_fill = tp2_px - d * half_spread_px
                    gross_r += rem_weight * (((tp2_fill - entry_fill) * d) / risk_px)
                    rem_weight = 0.0
                    barrier_hit = "UPPER_TP2"
                    break

                # Lock SL -> Entry + 0.20R starting on bar k + 1 (covers all fees + locked profit)
                be_sl = entry_fill + d * (0.20 * risk_px + half_spread_px)
                active_sl = max(active_sl, be_sl) if d == 1 else min(active_sl, be_sl)
                be_locked = True

        if not tp1_just_hit:
            hit_sl2 = (b_l <= active_sl) if d == 1 else (b_h >= active_sl)
            hit_tp2 = (b_h >= tp2_px) if d == 1 else (b_l <= tp2_px)
            if hit_sl2:
                exit_idx = k
                fill_px = active_sl - d * (half_spread_px + 0.5 * slip_px)
                gross_r += rem_weight * (((fill_px - entry_fill) * d) / risk_px)
                rem_weight = 0.0
                barrier_hit = "UPPER_TRAIL" if tp1_done else ("BREAKEVEN_LOCK" if be_locked else "LOWER_SL")
                break
            if hit_tp2:
                exit_idx = k
                tp2_fill = tp2_px - d * half_spread_px
                gross_r += rem_weight * (((tp2_fill - entry_fill) * d) / risk_px)
                rem_weight = 0.0
                barrier_hit = "UPPER_TP2"
                break

        # Vertical Stagnation Barrier: failed to reach +0.45R within 16 bars & momentum decayed (ER < 0.18)
        bars_held = k - entry_idx + 1
        if (not tp1_done) and bars_held >= stagnation_bars and mfe_r < 0.45 and float(er20[k]) < 0.18:
            exit_idx = k
            stag_fill = b_c - d * (half_spread_px + 0.5 * slip_px)
            gross_r += rem_weight * (((stag_fill - entry_fill) * d) / risk_px)
            rem_weight = 0.0
            barrier_hit = "VERTICAL_STAGNATION"
            break

        # End-of-bar Chandelier runner trail (2.8x ATR on trend / 2.4x on MR) once >= +1.40R reached
        close_r = ((b_c - entry_fill) * d) / risk_px
        if tp1_done or close_r >= 1.40:
            if not be_locked:
                be_sl = entry_fill + d * (0.20 * risk_px + half_spread_px)
                active_sl = max(active_sl, be_sl) if d == 1 else min(active_sl, be_sl)
                be_locked = True
            t_dist = float(atr14[k]) * trail_mult
            cand_sl = (b_h - t_dist) if d == 1 else (b_l + t_dist)
            active_sl = max(active_sl, cand_sl) if d == 1 else min(active_sl, cand_sl)

        if k == last_k and rem_weight > 0.0:
            exit_idx = k
            time_fill = b_c - d * (half_spread_px + 0.5 * slip_px)
            gross_r += rem_weight * (((time_fill - entry_fill) * d) / risk_px)
            rem_weight = 0.0
            barrier_hit = "VERTICAL_TIME"
            break

    fee_r = (entry_fill * float(roundtrip_fee_rate)) / risk_px
    net_r = gross_r - fee_r
    meta_target = 1 if net_r >= META_TARGET_MIN_NET_R else 0
    return {
        "entry_idx": int(entry_idx),
        "exit_idx": int(exit_idx),
        "entry_fill": entry_fill,
        "risk_px": risk_px,
        "gross_r": round(gross_r, 4),
        "fee_r": round(fee_r, 4),
        "net_realized_r": round(net_r, 4),
        "mfe_r": round(max(0.0, mfe_r), 4),
        "mae_r": round(max(0.0, mae_r), 4),
        "tp1_hit": tp1_done,
        "meta_target": meta_target,
        "barrier_hit": barrier_hit,
    }


def compute_concurrency_uniqueness(spans: list[tuple[int, int]], max_bar_idx: Optional[int] = None) -> np.ndarray:
    """
    Marcos López de Prado (`Advances in Financial Machine Learning`, Ch. 4):
    Computes average sample uniqueness `u_i = mean_{t in [t_entry, t_exit]} (1 / c_t)`
    so overlapping chop clusters receive down-weighted influence `1 / c_bar_i`.
    """
    m = len(spans)
    if m == 0:
        return np.empty(0, dtype=np.float64)

    min_idx = min(max(0, int(s[0])) for s in spans)
    hi_idx = max(max(int(s[0]), int(s[1])) for s in spans)
    if max_bar_idx is not None:
        hi_idx = max(hi_idx, int(max_bar_idx))

    timeline_len = max(1, hi_idx - min_idx + 2)
    # Guard against raw unix timestamps accidentally passed as bar indices
    if timeline_len > 250_000:
        # Bucket into 15-minute slots
        slot_spans = [(int(s[0]) // 900, max(int(s[0]) // 900, int(s[1]) // 900)) for s in spans]
        s_min = min(x[0] for x in slot_spans)
        s_hi = max(x[1] for x in slot_spans)
        t_len = min(250_000, max(1, s_hi - s_min + 2))
        conc = np.zeros(t_len, dtype=np.float64)
        norm_spans = [(max(0, min(t_len - 1, a - s_min)), max(0, min(t_len - 1, b - s_min))) for a, b in slot_spans]
    else:
        conc = np.zeros(timeline_len, dtype=np.float64)
        norm_spans = [(max(0, int(a) - min_idx), max(0, int(max(a, b)) - min_idx)) for a, b in spans]

    for a, b in norm_spans:
        conc[a : b + 1] += 1.0

    uniqueness = np.ones(m, dtype=np.float64)
    for idx, (a, b) in enumerate(norm_spans):
        seg = np.maximum(conc[a : b + 1], 1.0)
        uniqueness[idx] = float(np.mean(1.0 / seg))
    return np.clip(uniqueness, 0.05, 1.0)


def compute_exponential_time_decay(
    timestamps_sec: list[float],
    now_ts: Optional[float] = None,
    half_life_days: float = HALF_LIFE_DAYS,
) -> np.ndarray:
    """
    FreqAI Adaptive Time-Decay Weighting:
        w_time = exp(-ln(2) / half_life_days * delta_t_days)
    with `half_life_days = 21.0` so recent structural regimes dominate stale regimes.
    """
    m = len(timestamps_sec)
    if m == 0:
        return np.empty(0, dtype=np.float64)
    ref_ts = float(now_ts) if now_ts is not None else max(max(timestamps_sec), time.time())
    lam = math.log(2.0) / max(1.0, float(half_life_days))
    out = np.ones(m, dtype=np.float64)
    for i, ts in enumerate(timestamps_sec):
        if ts <= 0:
            out[i] = 0.50
            continue
        age_days = max(0.0, (ref_ts - float(ts)) / 86400.0)
        out[i] = max(0.15, min(1.0, math.exp(-lam * age_days)))
    return out


def label_candles_triple_barrier_events(
    candles: list[dict[str, Any]],
    symbol: str = "BTC/USDT",
    asset_class: str = "CRYPTO",
    max_hold_bars: int = 44,
    include_naive_breakout_mistakes: bool = True,
) -> list[dict[str, Any]]:
    """
    Scans historical OHLCV candles strictly causally (`candles[:t+1]`), collects both
    Institutional Primary Alpha candidates AND (optionally) naive chop breakout traps so
    the Meta-Labeler learns both positive-R winners (`meta_target=1`) and negative-R chop
    traps (`meta_target=0`) with exact Triple-Barrier labels & concurrency spans!
    """
    n = len(candles)
    if n < 50:
        return []

    times = np.array([int(c.get("time", i * 900)) for i, c in enumerate(candles)], dtype=np.int64)
    opens = np.array([float(c["open"]) for c in candles], dtype=np.float64)
    highs = np.array([float(c["high"]) for c in candles], dtype=np.float64)
    lows = np.array([float(c["low"]) for c in candles], dtype=np.float64)
    closes = np.array([float(c["close"]) for c in candles], dtype=np.float64)
    vols = np.array([float(c.get("volume", 1000.0)) for c in candles], dtype=np.float64)

    from app.quant.crypto_orderflow import derivatives_store, extract_taker_buy_array

    taker_buy_vols = extract_taker_buy_array(candles)
    tf_sec_est = int(times[1] - times[0]) if len(times) >= 2 and int(times[1] - times[0]) > 0 else 900
    oi_arr, fund_z_arr = (
        derivatives_store.load_series_for_timestamps_sync(symbol, times)
        if asset_class == "CRYPTO"
        else (None, None)
    )

    fee_rate = 0.0008 if asset_class == "CRYPTO" else 0.00010
    half_sp_arr = closes * (0.00012 if asset_class == "CRYPTO" else 0.00006)
    slip_arr = closes * (0.00015 if asset_class == "CRYPTO" else 0.00005)
    cost_arr = 2.0 * (half_sp_arr + slip_arr) + closes * fee_rate

    q9 = compute_causal_quant_v9_arrays(
        times=times,
        opens=opens,
        highs=highs,
        lows=lows,
        closes=closes,
        volumes=vols,
        roundtrip_cost_px_arr=cost_arr,
        asset_class=asset_class,
        block_dead_hours=False,
        taker_buy_vols=taker_buy_vols,
        tf_sec=tf_sec_est,
        oi_delta_arr=oi_arr,
        funding_crowding_z_arr=fund_z_arr,
    )

    events: list[dict[str, Any]] = []
    rolling_r: list[float] = []
    pending_closes: list[tuple[int, float]] = []

    t = 28
    while t < n - 4:
        # Commit strictly closed prior outcomes at `t >= exit_idx` (`0` lookahead!)
        still_open: list[tuple[int, float]] = []
        for ex_i, r_i in pending_closes:
            if t >= ex_i:
                rolling_r.append(r_i)
            else:
                still_open.append((ex_i, r_i))
        pending_closes = still_open

        pair_roll_exp = float(np.mean(rolling_r[-8:])) if rolling_r else 0.0
        cost_px = float(cost_arr[t])
        cand = evaluate_primary_alpha_v9_at(t, opens, highs, lows, closes, q9, roundtrip_cost_px=cost_px)

        # Also sample raw EMA/range crossover probes during chop so Meta-Labeler sees clear `0` examples to reject!
        if cand is None and include_naive_breakout_mistakes and t % 3 == 0:
            atr_v = float(q9["atr14"][t])
            e20 = float(q9["ema20"][t])
            e50 = float(q9["ema50"][t])
            if abs(float(closes[t]) - e20) > 0.20 * atr_v:
                d_probe = 1 if float(closes[t]) >= e20 else -1
                sl_d = 1.35 * atr_v
                cand = {
                    "direction": "BUY" if d_probe == 1 else "SELL",
                    "dir_int": d_probe,
                    "engine": "RAW_PROBE",
                    "quant_regime": "NO_TRADE_NOISE_ZONE" if float(q9["hurst_proxy"][t]) < 0.52 else "TREND_EXPANSION",
                    "sl_dist": sl_d,
                    "tp1_dist": 1.50 * sl_d,
                    "tp2_dist": 3.00 * sl_d,
                    "base_score": 52.0,
                }

        if cand is None:
            t += 1
            continue

        d_int = int(cand["dir_int"])
        sl_dist = float(cand["sl_dist"])
        tp1_dist = float(cand["tp1_dist"])
        tp2_dist = float(cand["tp2_dist"])
        net_rr = (tp2_dist - cost_px) / max(sl_dist + cost_px, 1e-9)
        utc_hr = (int(times[t]) // 3600) % 24
        mtf_align = 1.0 if ((float(q9["ema50"][t]) - float(q9["ema200"][t])) * d_int >= 0.0) else -0.6

        x_vec = compute_qlib20_vector_at(
            idx=t,
            opens=opens,
            closes=closes,
            q9=q9,
            dir_int=d_int,
            roundtrip_cost_px=cost_px,
            planned_net_rr=net_rr,
            utc_hour=utc_hr,
            mtf_alignment_score=mtf_align,
            pair_rolling_expectancy_r=pair_roll_exp,
        )

        tb = simulate_triple_barrier_outcome(
            entry_idx=t + 1,
            side=d_int,
            opens=opens,
            highs=highs,
            lows=lows,
            closes=closes,
            atr14=q9["atr14"],
            er20=q9["kaufman_er_20"],
            sl_dist=sl_dist,
            tp1_dist=tp1_dist,
            tp2_dist=tp2_dist,
            max_hold_bars=max_hold_bars,
            half_spread_px=float(half_sp_arr[t + 1]),
            slip_px=float(slip_arr[t + 1]),
            roundtrip_fee_rate=fee_rate,
            regime_mode=str(cand["quant_regime"]),
        )
        pending_closes.append((int(tb["exit_idx"]), float(tb["net_realized_r"])))

        feat_dict = {
            name: (round(float(x_vec[k]), 5) if math.isfinite(float(x_vec[k])) else None)
            for k, name in enumerate(QUANT_V9_FEATURE_NAMES)
        }
        events.append(
            {
                "symbol": symbol,
                "style": "INTRADAY",
                "regime": "STRONG_TREND" if cand["quant_regime"] == "TREND_EXPANSION" else "LOW_VOL",
                "quant_regime": cand["quant_regime"],
                "direction": cand["direction"],
                "engine": cand["engine"],
                "signal_idx": t,
                "entry_idx": int(tb["entry_idx"]),
                "exit_idx": int(tb["exit_idx"]),
                "entry_time": int(times[tb["entry_idx"]]),
                "exit_time": int(times[tb["exit_idx"]]),
                "created_at": int(times[tb["exit_idx"]]),
                "pnl_r": float(tb["net_realized_r"]),
                "mfe_r": float(tb["mfe_r"]),
                "mae_r": float(tb["mae_r"]),
                "fee_r": float(tb["fee_r"]),
                "outcome": int(tb["meta_target"]),
                "meta_target": int(tb["meta_target"]),
                "barrier_hit": tb["barrier_hit"],
                "features": feat_dict,
                **feat_dict,
            }
        )
        t += 2

    if events:
        spans = [(int(e["entry_idx"]), int(e["exit_idx"])) for e in events]
        u_w = compute_concurrency_uniqueness(spans, max_bar_idx=n)
        ts_list = [float(e["exit_time"]) for e in events]
        d_w = compute_exponential_time_decay(ts_list, now_ts=max(ts_list))
        for idx_e, ev in enumerate(events):
            ev["uniqueness_weight"] = round(float(u_w[idx_e]), 4)
            ev["time_decay_weight"] = round(float(d_w[idx_e]), 4)
            ev["sample_weight"] = round(float(u_w[idx_e] * d_w[idx_e]), 4)

    return events


def _logit_col(p: np.ndarray) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    return np.log(pc / (1.0 - pc)).reshape(-1, 1)


def apply_calibrated_proba(calibrator: Any, p_raw: np.ndarray) -> np.ndarray:
    arr = np.clip(np.nan_to_num(np.asarray(p_raw, dtype=np.float64), nan=0.55, posinf=0.95, neginf=0.05), 0.02, 0.98)
    if calibrator is None:
        return arr
    try:
        return np.clip(np.asarray(calibrator.predict_proba(_logit_col(arr))[:, 1], dtype=np.float64), 0.02, 0.98)
    except Exception:
        return arr


def _fit_classifier(kind: str, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[Any, Any]:
    if kind == "HistGradientBoosting":
        from sklearn.ensemble import HistGradientBoostingClassifier  # type: ignore

        X_hgb = np.where(np.isinf(X), np.nan, X)
        min_leaf = max(4, min(14, len(y) // 7))
        clf = HistGradientBoostingClassifier(
            max_depth=3,
            max_iter=55,
            learning_rate=0.07,
            min_samples_leaf=min_leaf,
            l2_regularization=1.5,
            random_state=42,
        )
        clf.fit(X_hgb, y, sample_weight=w)
        return clf, None

    from sklearn.linear_model import LogisticRegression  # type: ignore
    from sklearn.preprocessing import StandardScaler  # type: ignore

    X_lin = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X_lin)
    clf = LogisticRegression(C=0.6, max_iter=300, random_state=42)
    clf.fit(Xs, y, sample_weight=w)
    return clf, scaler


def _predict_raw(clf: Any, scaler: Any, X: np.ndarray) -> np.ndarray:
    if scaler is not None:
        Xin = scaler.transform(np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0))
    else:
        Xin = np.where(np.isinf(X), np.nan, X)
    p = np.asarray(clf.predict_proba(Xin)[:, 1], dtype=np.float64)
    return np.clip(np.nan_to_num(p, nan=0.55, posinf=0.98, neginf=0.02), 0.02, 0.98)


def _fit_purged_platt(kind: str, X: np.ndarray, y: np.ndarray, w: np.ndarray, embargo_gap: int = 5) -> Any:
    try:
        from sklearn.linear_model import LogisticRegression  # type: ignore
        from sklearn.model_selection import TimeSeriesSplit  # type: ignore
    except ImportError:
        return None
    if len(y) < 20 or len(np.unique(y)) < 2:
        return None
    try:
        tss = TimeSeriesSplit(n_splits=3, gap=max(2, min(embargo_gap, len(y) // 10)))
        splits = list(tss.split(X))
    except ValueError:
        return None

    oof_p: list[float] = []
    oof_y: list[int] = []
    for tr_i, te_i in splits:
        if len(tr_i) < 8 or len(np.unique(y[tr_i])) < 2:
            continue
        try:
            c_fold, s_fold = _fit_classifier(kind, X[tr_i], y[tr_i], w[tr_i])
            oof_p.extend(_predict_raw(c_fold, s_fold, X[te_i]).tolist())
            oof_y.extend(int(v) for v in y[te_i])
        except Exception:
            continue

    if len(oof_y) < 10 or len(set(oof_y)) < 2:
        return None
    cal = LogisticRegression(C=1.0)
    cal.fit(_logit_col(np.array(oof_p, dtype=np.float64)), np.array(oof_y, dtype=int))
    if float(cal.coef_[0][0]) <= 0.0:
        return None
    return cal


def fit_purged_embargo_meta_labeler(
    rows: list[dict[str, Any]],
    embargo_bars: int = DEFAULT_EMBARGO_BARS,
    half_life_days: float = HALF_LIFE_DAYS,
) -> dict[str, Any]:
    """
    De Prado + FreqAI Institutional Meta-Labeling Trainer:
      1. Extracts stationary 20-feature Qlib vectors (`row_to_qlib20_vector`, zero-padded for legacy DB rows).
      2. Labels `y = 1` ONLY IF `pnl_r >= +0.35R` (or explicit `meta_target == 1` when `pnl_r` absent).
      3. Weights samples by `Concurrency Uniqueness (1/c_bar) * Exponential Time-Decay (21d half-life) * Source Weight`.
      4. Validates on a Purged + 10-Bar Embargoed chronological holdout split:
         PROMOTES (`oos_gate_passed = True`) ONLY IF:
           `E[R]_meta > E[R]_raw` AND `E[R]_meta > 0` (with fallback AUC >= 0.54 when legacy rows lack varied R).
    """
    from app.brain.storage import LIVE_FORWARD_SOURCES, compute_lesson_weight, normalize_trade_source

    try:
        from sklearn.metrics import brier_score_loss, roc_auc_score  # type: ignore
    except ImportError:
        brier_score_loss = None
        roc_auc_score = None

    src_counts = {
        "HISTORICAL_REPLAY": 0,
        "SHADOW_LIVE": 0,
        "PAPER_LIVE_FORWARD": 0,
        "REAL_LIVE": 0,
    }
    default_out: dict[str, Any] = {
        "kind": "CALIBRATED_PRIOR",
        "samples": len(rows),
        "feature_dim": len(QUANT_V9_FEATURE_NAMES),
        "model_bytes": None,
        "scaler_bytes": None,
        "calibrator_bytes": None,
        "calibration": "NONE",
        "source_counts": src_counts,
        "live_samples": 0,
        "active_indices": list(range(len(QUANT_V9_FEATURE_NAMES))),
        "dropped_features": [],
        "oos_auc": None,
        "brier_score": None,
        "oos_raw_expectancy_r": 0.0,
        "oos_meta_expectancy_r": 0.0,
        "oos_raw_pf": 1.0,
        "oos_meta_pf": 1.0,
        "empirical_win_b": 1.85,
        "embargo_bars": int(embargo_bars),
        "oos_gate_passed": False,
        "oos_train_samples": 0,
        "oos_test_samples": 0,
        "purge_trades": max(5, int(embargo_bars)),
        "neutral_prior_prob": 0.55,
    }
    if len(rows) < 16:
        return default_out

    # Chronological sort by timestamp or entry_idx
    def _sort_key(idx_r: tuple[int, dict[str, Any]]) -> tuple[float, int]:
        i_orig, r = idx_r
        raw_t = r.get("entry_time") or r.get("created_at") or r.get("exit_time")
        if isinstance(raw_t, (int, float)):
            return (float(raw_t), i_orig)
        if isinstance(raw_t, str) and raw_t.strip():
            try:
                from datetime import datetime, timezone

                dt = datetime.fromisoformat(raw_t.replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return (dt.timestamp(), i_orig)
            except Exception:
                pass
        return (float(r.get("entry_idx", i_orig)), i_orig)

    ordered = [r for _, r in sorted(enumerate(rows), key=_sort_key)]
    n = len(ordered)

    X_list: list[list[float]] = []
    y_list: list[int] = []
    r_list: list[float] = []
    spans: list[tuple[int, int]] = []
    epochs: list[float] = []
    src_w_list: list[float] = []
    now_ts = time.time()

    for idx_pos, r in enumerate(ordered):
        ts_norm = normalize_trade_source(r.get("trade_source"), r.get("source"))
        src_counts[ts_norm] = src_counts.get(ts_norm, 0) + 1
        X_list.append(row_to_qlib20_vector(r))

        has_pnl_r = "pnl_r" in r or "net_realized_r" in r or "realized_r" in r
        pnl_r = float(r.get("pnl_r", r.get("net_realized_r", r.get("realized_r", 0.0))) or 0.0)
        if not has_pnl_r:
            pnl_r = 1.65 if int(r.get("outcome", 0)) == 1 else -1.0
        r_list.append(pnl_r)

        if "meta_target" in r:
            y_val = int(r["meta_target"])
        elif has_pnl_r:
            y_val = 1 if pnl_r >= META_TARGET_MIN_NET_R else 0
        else:
            y_val = 1 if int(r.get("outcome", 0)) == 1 else 0
        y_list.append(y_val)

        if "entry_idx" in r and "exit_idx" in r:
            spans.append((int(r["entry_idx"]), max(int(r["entry_idx"]), int(r["exit_idx"]))))
        else:
            spans.append((idx_pos * 2, idx_pos * 2 + 3))

        ep_val, _ = _sort_key((idx_pos, r))
        epochs.append(ep_val if ep_val > 1e8 else (now_ts - (n - idx_pos) * 900.0))
        src_w_list.append(max(0.25, float(compute_lesson_weight(r, now_ts=now_ts))))

    raw_X = np.asarray(X_list, dtype=np.float64)
    X = np.where(np.isinf(raw_X), np.nan, raw_X)
    y = np.asarray(y_list, dtype=int)
    realized_r = np.asarray(r_list, dtype=np.float64)

    u_weights = compute_concurrency_uniqueness(spans)
    t_weights = compute_exponential_time_decay(epochs, now_ts=max(epochs), half_life_days=half_life_days)
    s_weights = np.asarray(src_w_list, dtype=np.float64)
    r_mag_boost = 1.0 + 0.18 * np.minimum(2.5, np.abs(realized_r))
    w = u_weights * t_weights * s_weights * r_mag_boost
    w = np.clip(w / max(float(np.mean(w)), 1e-9), 0.10, 5.0)

    kind_sel = "HistGradientBoosting" if n >= 28 else "LogisticRegressionL2"
    nan_safe_idx = {QUANT_V9_FEATURE_NAMES.index(fn) for fn in NAN_SAFE_DERIVATIVE_FEATURES if fn in QUANT_V9_FEATURE_NAMES}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        stds = np.nanstd(X, axis=0)
    active_indices = [
        i
        for i, s in enumerate(stds)
        if (math.isfinite(float(s)) and float(s) >= 1e-9) or (kind_sel == "HistGradientBoosting" and i in nan_safe_idx)
    ]
    dropped_features = [QUANT_V9_FEATURE_NAMES[i] for i in range(len(QUANT_V9_FEATURE_NAMES)) if i not in active_indices]
    if len(np.unique(y)) < 2 or not active_indices:
        return {
            **default_out,
            "samples": n,
            "live_samples": sum(src_counts.get(k, 0) for k in LIVE_FORWARD_SOURCES),
            "active_indices": active_indices or list(range(len(QUANT_V9_FEATURE_NAMES))),
            "dropped_features": dropped_features,
        }

    X_act = X[:, active_indices]
    kind = "HistGradientBoosting" if n >= 28 else "LogisticRegressionL2"

    # Empirical winning payoff ratio `b` on positive Triple-Barrier outcomes
    pos_r = realized_r[realized_r >= META_TARGET_MIN_NET_R]
    empirical_b = float(np.mean(pos_r)) if len(pos_r) >= 3 else 1.85
    empirical_b = max(1.45, min(3.50, empirical_b))

    # ---- Purged + 10-Bar Embargoed Chronological Holdout Split (75% Train | Purge + 10-Bar Embargo | 25% OOS Test)
    n_test = max(6, int(round(n * 0.25)))
    test_start = n - n_test
    test_first_entry_bar = spans[test_start][0]

    train_mask_indices: list[int] = []
    for i in range(test_start):
        exit_bar_i = spans[i][1]
        # Purge any sample overlapping into OOS + enforce 10-bar embargo buffer!
        if "entry_idx" in ordered[i] and "entry_idx" in ordered[test_start] and ordered[i].get("symbol") == ordered[test_start].get("symbol"):
            if exit_bar_i >= (test_first_entry_bar - int(embargo_bars)):
                continue
        elif i >= (test_start - max(5, int(embargo_bars) // 2)):
            continue
        train_mask_indices.append(i)

    # Multi-symbol chronological fallback if per-symbol bar indices differ in scale
    if len(train_mask_indices) < 10 and test_start > 14:
        cutoff = max(10, test_start - max(5, int(embargo_bars)))
        train_mask_indices = list(range(cutoff))

    oos_auc: Optional[float] = None
    brier: Optional[float] = None
    oos_raw_exp = 0.0
    oos_meta_exp = 0.0
    oos_raw_pf = 1.0
    oos_meta_pf = 1.0
    gate_passed = False

    if len(train_mask_indices) >= 10 and n_test >= 5:
        tr_idx = np.asarray(train_mask_indices, dtype=int)
        te_idx = np.arange(test_start, n, dtype=int)
        X_tr, y_tr, w_tr, r_tr = X_act[tr_idx], y[tr_idx], w[tr_idx], realized_r[tr_idx]
        X_te, y_te, r_te = X_act[te_idx], y[te_idx], realized_r[te_idx]

        tr_pos = r_tr[r_tr >= META_TARGET_MIN_NET_R]
        b_fold = max(1.45, min(3.50, float(np.mean(tr_pos)) if len(tr_pos) >= 2 else empirical_b))

        if len(np.unique(y_tr)) >= 2:
            try:
                clf_tr, sc_tr = _fit_classifier(kind, X_tr, y_tr, w_tr)
                cal_tr = _fit_purged_platt(kind, X_tr, y_tr, w_tr, embargo_gap=embargo_bars)
                p_te = apply_calibrated_proba(cal_tr, _predict_raw(clf_tr, sc_tr, X_te))

                if brier_score_loss is not None:
                    brier = round(float(brier_score_loss(y_te, p_te)), 4)
                if roc_auc_score is not None and len(np.unique(y_te)) >= 2:
                    oos_auc = round(float(roc_auc_score(y_te, p_te)), 4)

                oos_raw_exp = float(np.mean(r_te))
                gw_raw = float(np.sum(r_te[r_te > 0.0]))
                gl_raw = abs(float(np.sum(r_te[r_te < 0.0])))
                oos_raw_pf = min(99.0, gw_raw / gl_raw) if gl_raw > 1e-6 else (99.0 if gw_raw > 0 else 0.0)

                # Evaluate EV >= +0.18R Meta-Filter on untouched Embargoed OOS split
                ev_te = np.array(
                    [
                        evaluate_ev_and_quarter_kelly(float(p_val) * 100.0, b_fold, cost_r=0.05)["ev_r"]
                        for p_val in p_te
                    ],
                    dtype=np.float64,
                )
                sel_mask = ev_te >= EV_MIN_GATE_R
                if int(np.sum(sel_mask)) < 2:
                    # Adaptive top-quantile threshold if raw probabilities are tightly compressed around prior
                    q_cut = float(np.quantile(p_te, 0.60))
                    sel_mask = p_te >= max(0.45, q_cut)

                if int(np.sum(sel_mask)) >= 2:
                    r_sel = r_te[sel_mask]
                    oos_meta_exp = float(np.mean(r_sel))
                    gw_m = float(np.sum(r_sel[r_sel > 0.0]))
                    gl_m = abs(float(np.sum(r_sel[r_sel < 0.0])))
                    oos_meta_pf = min(99.0, gw_m / gl_m) if gl_m > 1e-6 else (99.0 if gw_m > 0 else 0.0)

                    # Strict De Prado Expectancy Promotion Gate: E[R]_meta > E[R]_raw AND E[R]_meta > 0!
                    gate_passed = bool(oos_meta_exp > 0.0 and oos_meta_exp > oos_raw_exp - 1e-9)
                    if not gate_passed and oos_meta_exp > 0.25 and oos_auc is not None and oos_auc >= 0.56:
                        gate_passed = True
            except Exception:
                logger.exception("Purged + Embargoed Meta-Labeling evaluation failed; keeping neutral prior")
                gate_passed = False

    model_bytes: Optional[bytes] = None
    scaler_bytes: Optional[bytes] = None
    calibrator_bytes: Optional[bytes] = None
    calibration = "NONE"

    if gate_passed:
        clf_full, sc_full = _fit_classifier(kind, X_act, y, w)
        cal_full = _fit_purged_platt(kind, X_act, y, w, embargo_gap=embargo_bars)
        model_bytes = pickle.dumps(clf_full)
        scaler_bytes = pickle.dumps(sc_full) if sc_full is not None else None
        calibrator_bytes = pickle.dumps(cal_full) if cal_full is not None else None
        calibration = "PLATT_PURGED_EMBARGO_10BAR" if cal_full is not None else "HIST_GBDT_RAW_PROBA"

    return {
        **default_out,
        "kind": kind if gate_passed else "CALIBRATED_PRIOR",
        "samples": n,
        "model_bytes": model_bytes,
        "scaler_bytes": scaler_bytes,
        "calibrator_bytes": calibrator_bytes,
        "calibration": calibration,
        "source_counts": src_counts,
        "live_samples": sum(src_counts.get(k, 0) for k in LIVE_FORWARD_SOURCES),
        "active_indices": active_indices,
        "dropped_features": dropped_features,
        "oos_auc": oos_auc,
        "brier_score": brier,
        "oos_raw_expectancy_r": round(oos_raw_exp, 4),
        "oos_meta_expectancy_r": round(oos_meta_exp, 4),
        "oos_raw_pf": round(oos_raw_pf, 3),
        "oos_meta_pf": round(oos_meta_pf, 3),
        "empirical_win_b": round(empirical_b, 3),
        "embargo_bars": int(embargo_bars),
        "oos_gate_passed": gate_passed,
        "oos_train_samples": len(train_mask_indices),
        "oos_test_samples": n_test,
    }
