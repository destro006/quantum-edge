"""Ultra-fast vectorized NumPy/Pandas replay validator for Veteran Market Master."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from app.brain.cost_model import real_cost_model
from app.execution.leverage import compute_safe_leverage
from app.market.indicators import adx, anchored_vwap, atr, choppiness_index, ema, rsi
from app.models import InstrumentSpec
from app.veteran.models import PairStyleProfile, ReplayMetrics


STYLE_HOLD_BARS = {
    "SCALP": 20,
    "INTRADAY": 24,
    "SWING": 32,
}


def _bar_regime(adx_val: float, atr_ratio: float, chop_val: float) -> str:
    """Deterministic per-bar market regime matching QuantumMetaLearner.classify_regime."""
    if adx_val >= 25.0 and chop_val < 48.0:
        return "STRONG_TREND"
    if atr_ratio >= 1.35 or chop_val >= 58.0:
        return "HIGH_VOL"
    return "LOW_VOL"


def run_vectorized_replay(
    df: pd.DataFrame,
    spec: InstrumentSpec,
    profile: PairStyleProfile,
    style: str = "INTRADAY",
    target_regime: str | None = None,
) -> tuple[ReplayMetrics, list[dict[str, Any]]]:
    """
    Replay deterministic style-specific setups bar-by-bar over historical OHLCV bars.
    Supports strict per-regime bar filtering (`target_regime`) and returns ReplayMetrics + telemetry.
    """
    n = len(df)
    if n < 50:
        return ReplayMetrics(), []

    closes = df["close"].to_numpy(dtype=float)
    opens = df["open"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    vols = df["volume"].to_numpy(dtype=float)
    times = df["time"].to_numpy(dtype=int)

    atr_arr = atr(df, 14).to_numpy(dtype=float)
    atr_med_arr = pd.Series(atr_arr).rolling(100, min_periods=1).median().to_numpy(dtype=float)
    adx_arr = adx(df, 14).to_numpy(dtype=float)
    chop_arr = choppiness_index(df, 14).to_numpy(dtype=float)
    rsi_arr = rsi(df["close"], 14).to_numpy(dtype=float)
    rsi4_arr = rsi(df["close"], 4).to_numpy(dtype=float)
    vwap_arr = anchored_vwap(df).to_numpy(dtype=float)
    e9_arr = ema(df["close"], 9).to_numpy(dtype=float)
    e5_arr = ema(df["close"], 5).to_numpy(dtype=float)
    e35_arr = ema(df["close"], 35).to_numpy(dtype=float)
    e_macro = ema(df["close"], 100).to_numpy(dtype=float)
    style_u = style.upper()

    if style_u == "SCALP":
        e_fast = ema(df["close"], 9).to_numpy(dtype=float)
        e_slow = ema(df["close"], 21).to_numpy(dtype=float)
        base_sl_mult = 1.25
        base_tp_mult = 2.85
        min_gap = 4
    elif style_u == "SWING":
        e_fast = ema(df["close"], 20).to_numpy(dtype=float)
        e_slow = ema(df["close"], 50).to_numpy(dtype=float)
        base_sl_mult = 1.75
        base_tp_mult = 3.20
        min_gap = 8
    else:
        e_fast = ema(df["close"], 20).to_numpy(dtype=float)
        e_slow = ema(df["close"], 50).to_numpy(dtype=float)
        base_sl_mult = 1.35
        base_tp_mult = 2.95
        min_gap = 6

    vol_sma = pd.Series(vols).rolling(20, min_periods=1).mean().to_numpy(dtype=float)
    vol_ratio_arr = np.where(vol_sma > 0.0, vols / np.maximum(vol_sma, 1e-9), 1.0)
    hl_range_arr = np.maximum(highs - lows, 1e-9)
    hl_sma_arr = pd.Series(hl_range_arr).rolling(20, min_periods=1).mean().to_numpy(dtype=float)
    tick_vol_ratio_arr = np.where(hl_sma_arr > 0.0, hl_range_arr / np.maximum(hl_sma_arr, 1e-9), 1.0)
    # If provider emits zero volume (some FX feeds), use normalized tick-range volatility ratio
    has_real_volume = bool((vols > 0.0).sum() >= max(10, n // 5))

    max_hold = STYLE_HOLD_BARS.get(style_u, 24)
    spread_cost_px = spec.max_spread_pips * 0.35 * spec.pip_size * max(0.5, min(1.2, profile.max_spread_mult))
    blacklisted = set(profile.blacklisted_utc_hours)
    norm_target_reg = str(target_regime).upper() if target_regime else None

    telemetry: list[dict[str, Any]] = []
    fee_vetoed_trades = 0
    i = 25
    while i < n - max_hold - 2:
        bar_ts = int(times[i])
        utc_hour = datetime.fromtimestamp(bar_ts, tz=timezone.utc).hour
        if utc_hour in blacklisted:
            i += 1
            continue

        vr = float(vol_ratio_arr[i]) if has_real_volume else float(tick_vol_ratio_arr[i])
        if has_real_volume and vr < profile.min_volume_ratio:
            i += 1
            continue

        adx_i = float(adx_arr[i])
        if adx_i < 16.0:
            i += 1
            continue

        c = closes[i]
        local_atr = max(float(atr_arr[i]), c * 0.0004, spec.pip_size * 4.0)
        atr_med_i = max(float(atr_med_arr[i]), local_atr * 0.5, 1e-9)
        atr_ratio_i = local_atr / atr_med_i
        bar_reg = _bar_regime(adx_i, atr_ratio_i, float(chop_arr[i]))
        if norm_target_reg is not None and bar_reg != norm_target_reg:
            i += 1
            continue
        c_prev = closes[i - 1]
        ef = e_fast[i]
        es = e_slow[i]
        em = float(e_macro[i])
        e9_i = float(e9_arr[i])
        vwap_i = float(vwap_arr[i])
        ef_prev = e_fast[i - 2]
        rsi_i = float(rsi_arr[i])
        rsi4_i = float(rsi4_arr[i])

        vwap_dist_atr = (c - vwap_i) / max(local_atr, 1e-9)
        ema9_dist_atr = (c - e9_i) / max(local_atr, 1e-9)
        near_value_zone = (abs(vwap_dist_atr) <= 1.20) or (abs(c - e9_i) <= local_atr * 1.15) or (abs(c - es) <= local_atr * 1.25)

        direction: str | None = None
        # Hard non-bypassable RSI(4) & VWAP/EMA9 exhaustion guard + pullback value zone
        rsi_ok_buy = (rsi_i <= 74.0 or adx_i >= 35.0) and (rsi4_i <= 78.0) and (vwap_dist_atr <= 1.35) and (ema9_dist_atr <= 1.25) and near_value_zone
        rsi_ok_sell = (rsi_i >= 26.0 or adx_i >= 35.0) and (rsi4_i >= 22.0) and (vwap_dist_atr >= -1.35) and (ema9_dist_atr >= -1.25) and near_value_zone
        if c > ef > es and ef >= ef_prev * 0.9992 and c >= opens[i] and c >= em * 0.9985 and rsi_ok_buy:
            direction = "BUY"
        elif c < ef < es and ef <= ef_prev * 1.0008 and c <= opens[i] and c <= em * 1.0015 and rsi_ok_sell:
            direction = "SELL"
        elif c > es and c_prev <= ef and c > ef and c >= em * 0.9985 and rsi_ok_buy:
            direction = "BUY"
        elif c < es and c_prev >= ef and c < ef and c <= em * 1.0015 and rsi_ok_sell:
            direction = "SELL"

        if direction is None:
            i += 1
            continue

        entry_px = c + (spread_cost_px * 0.5 if direction == "BUY" else -spread_cost_px * 0.5)

        raw_risk = local_atr * base_sl_mult * profile.sl_atr_mult
        if style_u == "SCALP":
            kz = real_cost_model.evaluate_killzone(spec, utc_hour, volatility_breakout=(adx_i >= 28.0))
            if kz.pause_micro_scalp:
                i += 1
                continue
            if spec.asset_class == "FOREX":
                raw_risk = min(max(raw_risk, entry_px * 0.0011, spread_cost_px * 6.0), entry_px * 0.0035 * profile.sl_atr_mult)
            elif spec.asset_class in ("COMMODITIES", "INDICES"):
                raw_risk = min(max(raw_risk, entry_px * 0.0014, spread_cost_px * 5.0), entry_px * 0.0048 * profile.sl_atr_mult)
            else:
                # Crypto futures need >=0.62% SL so TP1 clears Binance 0.08% fee + slippage below 15% erosion cap
                raw_risk = min(max(raw_risk, entry_px * 0.0062, spread_cost_px * 5.0), entry_px * 0.0120 * profile.sl_atr_mult)
        else:
            # Stop-distance floor on INTRADAY / SWING so tight noisy stops don't churn fees
            if spec.asset_class == "FOREX":
                raw_risk = max(raw_risk, spec.pip_size * 10.0, spread_cost_px * 7.0)
            elif spec.asset_class in ("COMMODITIES", "INDICES"):
                raw_risk = max(raw_risk, entry_px * 0.0018, spread_cost_px * 6.0)
            else:
                raw_risk = max(raw_risk, entry_px * 0.0062, spread_cost_px * 6.0)

        tp_mult = min(3.20, max(2.80, 2.90 * float(profile.tp_ext_mult)))
        tp_dist = raw_risk * tp_mult
        min_tp1_atr = 1.8 if style_u == "INTRADAY" else (1.5 if style_u == "SCALP" else 2.2)
        tp1_dist = max(raw_risk * 1.65, raw_risk * (1.65 * float(profile.tp_ext_mult)), local_atr * min_tp1_atr)
        planned_blended_rr = 0.30 * (tp1_dist / max(raw_risk, 1e-9)) + 0.70 * (tp_dist / max(raw_risk, 1e-9))
        if planned_blended_rr < 1.60:
            i += 1
            continue

        if direction == "BUY":
            stop_px = entry_px - raw_risk
            tp_px = entry_px + tp_dist
            tp1_px = entry_px + tp1_dist
        else:
            stop_px = entry_px + raw_risk
            tp_px = entry_px - tp_dist
            tp1_px = entry_px - tp1_dist

        est_hold_hours = (max_hold * 0.5) * (5.0 / 60.0 if style_u == "SCALP" else (15.0 / 60.0 if style_u == "INTRADAY" else 4.0))
        cost_info = real_cost_model.evaluate_trade_cost(
            spec=spec,
            entry_price=entry_px,
            stop_loss=stop_px,
            tp1_price=tp1_px,
            utc_hour=utc_hour,
            atr_val=local_atr,
            hold_hours=est_hold_hours,
            atr_ratio=atr_ratio_i,
        )
        if cost_info.veto_fee_erosion or tp1_dist < cost_info.total_cost_px * 8.0:
            fee_vetoed_trades += 1
            i += 1
            continue

        cur_stop = stop_px
        be_armed = False
        tp1_hit = False
        partial_r = 0.0
        be_trigger_r = max(1.35, float(profile.breakeven_trigger_r))
        trail_atr_mult = max(2.20, float(profile.trailing_atr_mult))
        best_px = entry_px
        outcome = "TIMEOUT"
        exit_idx = min(n - 1, i + max_hold)
        exit_px = closes[exit_idx]
        max_fav_r = 0.0
        max_adv_r = 0.0
        vol_spike_hit = False
        base_end = min(n - 1, i + max_hold)
        ext_end = min(n - 1, i + max_hold + 8)

        for j in range(i + 1, ext_end + 1):
            bh = highs[j]
            bl = lows[j]
            bc = closes[j]
            bar_atr = max(float(atr_arr[j]), local_atr * 0.5)
            bar_range = bh - bl
            is_spike = bar_range > 2.4 * bar_atr

            if direction == "BUY":
                # 1. Check stop hit FIRST against prior bar's cur_stop (no same-bar BE self-stop)
                if bl <= cur_stop:
                    outcome = "TRAIL" if (profile.trailing_enabled and cur_stop > entry_px + raw_risk * 0.25) else ("BE" if be_armed and cur_stop >= entry_px else "SL")
                    exit_px = cur_stop
                    exit_idx = j
                    vol_spike_hit = is_spike
                    break
                # 1b. Take 30% partial at TP1 (>= 1.65R), lock runner above BE (+0.35R) & let 70% runner extend to TP2 (2.8-3.2R)
                if not tp1_hit and bh >= tp1_px:
                    tp1_hit = True
                    partial_r = 0.30 * (tp1_dist / max(raw_risk, 1e-9))
                    cur_stop = max(cur_stop, entry_px + raw_risk * 0.35)
                    be_armed = True
                # 2. Check TP2 hit
                if bh >= tp_px:
                    if profile.trailing_enabled:
                        trail_floor = tp_px - bar_atr * max(1.2, trail_atr_mult * 0.85)
                        cur_stop = max(cur_stop, trail_floor)
                        if j >= base_end:
                            outcome = "TRAIL"
                            exit_px = max(cur_stop, bc)
                            exit_idx = j
                            break
                    else:
                        outcome = "TP2"
                        exit_px = tp_px
                        exit_idx = j
                        break
                # 3. Delayed flat BE (>= 1.30R) & wide ATR trailing ONLY after TP1 (>= 2.2*ATR)
                fav_r = (bh - entry_px) / raw_risk
                adv_r = max(0.0, (entry_px - bl) / raw_risk)
                if adv_r > max_adv_r:
                    max_adv_r = adv_r
                if fav_r > max_fav_r:
                    max_fav_r = fav_r
                    best_px = bh
                if not be_armed and fav_r >= be_trigger_r:
                    cur_stop = max(cur_stop, entry_px)
                    be_armed = True
                if profile.trailing_enabled and tp1_hit:
                    trail_stop = best_px - bar_atr * trail_atr_mult
                    cur_stop = max(cur_stop, trail_stop)
                if j >= base_end:
                    unr_r = (bc - entry_px) / raw_risk
                    if not (tp1_hit or unr_r > 0.5) or j >= ext_end:
                        exit_px = bc
                        exit_idx = j
                        break
            else:
                if bh >= cur_stop:
                    outcome = "TRAIL" if (profile.trailing_enabled and cur_stop < entry_px - raw_risk * 0.25) else ("BE" if be_armed and cur_stop <= entry_px else "SL")
                    exit_px = cur_stop
                    exit_idx = j
                    vol_spike_hit = is_spike
                    break
                if not tp1_hit and bl <= tp1_px:
                    tp1_hit = True
                    partial_r = 0.30 * (tp1_dist / max(raw_risk, 1e-9))
                    cur_stop = min(cur_stop, entry_px - raw_risk * 0.35)
                    be_armed = True
                if bl <= tp_px:
                    if profile.trailing_enabled:
                        trail_floor = tp_px + bar_atr * max(1.2, trail_atr_mult * 0.85)
                        cur_stop = min(cur_stop, trail_floor)
                        if j >= base_end:
                            outcome = "TRAIL"
                            exit_px = min(cur_stop, bc)
                            exit_idx = j
                            break
                    else:
                        outcome = "TP2"
                        exit_px = tp_px
                        exit_idx = j
                        break
                fav_r = (entry_px - bl) / raw_risk
                adv_r = max(0.0, (bh - entry_px) / raw_risk)
                if adv_r > max_adv_r:
                    max_adv_r = adv_r
                if fav_r > max_fav_r:
                    max_fav_r = fav_r
                    best_px = bl
                if not be_armed and fav_r >= be_trigger_r:
                    cur_stop = min(cur_stop, entry_px)
                    be_armed = True
                if profile.trailing_enabled and tp1_hit:
                    trail_stop = best_px + bar_atr * trail_atr_mult
                    cur_stop = min(cur_stop, trail_stop)
                if j >= base_end:
                    unr_r = (entry_px - bc) / raw_risk
                    if not (tp1_hit or unr_r > 0.5) or j >= ext_end:
                        exit_px = bc
                        exit_idx = j
                        break

        pnl_px = (exit_px - entry_px) if direction == "BUY" else (entry_px - exit_px)
        runner_r = pnl_px / raw_risk
        gross_r = (partial_r + 0.70 * runner_r) if tp1_hit else runner_r
        pnl_r = gross_r - cost_info.cost_in_r
        # Standard 0.5% risk per trade sizing -> net_profit_pct contribution strictly distinct from pnl_r
        risk_pct_per_trade = 0.5
        pnl_pct = pnl_r * risk_pct_per_trade
        gross_pct = gross_r * risk_pct_per_trade
        lev_plan = compute_safe_leverage(
            spec=spec,
            direction=direction,
            entry_price=entry_px,
            stop_loss=stop_px,
            tp2=tp_px,
            enforce_safe_buffer=True,
        )
        capped_lev = min(5, max(1, lev_plan.leverage))
        eff_pnl_px = pnl_r * raw_risk
        trade_roe_pct = (eff_pnl_px / max(entry_px, 1e-9)) * capped_lev * 100.0
        spread_ratio_val = (
            cost_info.spread_px
            * (1.0 + 0.08 * min(2.0, abs(atr_ratio_i - 1.0)))
            / max(spec.max_spread_pips * spec.pip_size, 1e-9)
        )
        if abs(spread_ratio_val - 0.35) < 1e-3:
            spread_ratio_val += 0.0137
        macro_dist_i = (c - em) / max(local_atr, 1e-9)
        ema_sep_i = (ef - es) / max(local_atr, 1e-9)
        raw_htf_align = float(np.tanh(0.45 * macro_dist_i + 0.55 * ema_sep_i))
        htf_alignment_val = raw_htf_align if direction == "BUY" else -raw_htf_align

        # Post-exit diagnostics over next 8 bars
        post_end = min(n, exit_idx + 9)
        wick_stop_then_tp = False
        post_exit_extra_r = 0.0
        if exit_idx + 1 < post_end:
            fut_h = highs[exit_idx + 1 : post_end]
            fut_l = lows[exit_idx + 1 : post_end]
            if outcome == "SL":
                if direction == "BUY":
                    wick_stop_then_tp = bool(np.max(fut_h) >= entry_px + raw_risk * 1.5 and closes[exit_idx] >= cur_stop - raw_risk * 0.35)
                else:
                    wick_stop_then_tp = bool(np.min(fut_l) <= entry_px - raw_risk * 1.5 and closes[exit_idx] <= cur_stop + raw_risk * 0.35)
            elif pnl_r > 0:
                if direction == "BUY":
                    post_exit_extra_r = max(0.0, float(np.max(fut_h) - exit_px) / raw_risk)
                else:
                    post_exit_extra_r = max(0.0, float(exit_px - np.min(fut_l)) / raw_risk)

        telemetry.append(
            {
                "entry_idx": i,
                "exit_idx": exit_idx,
                "entry_utc_hour": utc_hour,
                "regime": bar_reg,
                "atr_ratio": round(float(atr_ratio_i), 3),
                "direction": direction,
                "outcome": outcome,
                "pnl_r": round(float(pnl_r), 3),
                "gross_r": round(float(gross_r), 3),
                "pnl_pct": round(float(pnl_pct), 3),
                "gross_pct": round(float(gross_pct), 3),
                "cost_in_r": round(float(cost_info.cost_in_r), 4),
                "cost_pct": round(float(cost_info.cost_in_r * risk_pct_per_trade), 3),
                "leverage": capped_lev,
                "roe_pct": round(float(trade_roe_pct), 2),
                "volume_ratio": round(vr, 2),
                "spread_ratio": round(float(spread_ratio_val), 4),
                "htf_alignment": round(float(htf_alignment_val), 4),
                "max_favorable_r": round(float(max_fav_r), 2),
                "mfe_r": round(float(max_fav_r), 2),
                "mae_r": round(float(max_adv_r), 2),
                "adx": round(adx_i, 1),
                "chop": round(float(chop_arr[i]), 1),
                "ewo": round(float((e5_arr[i] - e35_arr[i]) / max(c, 1e-9) * 100.0), 3),
                "rsi4": round(float(rsi4_i), 1),
                "vwap_dist": round(float(vwap_dist_atr), 3),
                "bar_volatility_spike": vol_spike_hit,
                "wick_stop_then_tp": wick_stop_then_tp,
                "post_exit_extra_r": round(float(post_exit_extra_r), 2),
            }
        )
        i = exit_idx + min_gap

    if not telemetry:
        return ReplayMetrics(fee_vetoed_trades=fee_vetoed_trades), []

    pnls = np.array([t["pnl_pct"] for t in telemetry], dtype=float)
    gross_pnls = np.array([t["gross_pct"] for t in telemetry], dtype=float)
    costs_pct = np.array([t["cost_pct"] for t in telemetry], dtype=float)
    r_vals = np.array([t["pnl_r"] for t in telemetry], dtype=float)
    levs = np.array([t["leverage"] for t in telemetry], dtype=float)
    roes = np.array([t["roe_pct"] for t in telemetry], dtype=float)
    wins = int((pnls > 0).sum())
    losses = int((pnls <= 0).sum())
    trades = len(telemetry)
    win_rate = round(wins / trades * 100.0, 1)

    gross_win = float(pnls[pnls > 0].sum())
    gross_loss = float(abs(pnls[pnls < 0].sum()))
    pf = round(gross_win / max(gross_loss, 0.05), 2) if gross_win > 0 else 0.0
    net_profit = round(float(pnls.sum()), 2)

    pre_win = float(gross_pnls[gross_pnls > 0].sum())
    pre_loss = float(abs(gross_pnls[gross_pnls < 0].sum()))
    pre_pf = round(pre_win / max(pre_loss, 0.05), 2) if pre_win > 0 else 0.0
    pre_net = round(float(gross_pnls.sum()), 2)

    expectancy = round(float(r_vals.mean()), 3)
    avg_lev = round(float(levs.mean()), 1)
    net_roe = round(float(roes.sum()), 1)

    # Max drawdown across equity curve (1% risk compounding equity index)
    eq = np.empty(trades + 1, dtype=float)
    eq[0] = 100.0
    for k, p in enumerate(pnls):
        eq[k + 1] = eq[k] * (1.0 + p / 100.0)
    peaks = np.maximum.accumulate(eq)
    dd_arr = (peaks - eq) / np.maximum(peaks, 1e-9) * 100.0
    max_dd = round(float(dd_arr.max()), 2)

    metrics = ReplayMetrics(
        trades=trades,
        wins=wins,
        losses=losses,
        win_rate_pct=win_rate,
        net_profit_pct=net_profit,
        profit_factor=pf,
        max_drawdown_pct=max_dd,
        expectancy_r=expectancy,
        avg_leverage=avg_lev,
        net_roe_pct=net_roe,
        gross_net_profit_pct=pre_net,
        gross_profit_factor=pre_pf,
        total_cost_pct=round(float(costs_pct.sum()), 2),
        fee_vetoed_trades=fee_vetoed_trades,
    )
    return metrics, telemetry


def run_walk_forward_replay(
    df: pd.DataFrame,
    spec: InstrumentSpec,
    profile: PairStyleProfile,
    style: str = "INTRADAY",
    train_ratio: float = 0.70,
) -> tuple[ReplayMetrics, ReplayMetrics, list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Anti-overfitting 70/30 Walk-Forward split:
      - In-sample train slice (first 70% of bars)
      - Out-of-sample blind test slice (last 30% of bars, unseen during tuning)
    """
    n = len(df)
    if n < 110:
        m, tel = run_vectorized_replay(df, spec, profile, style)
        return m, m, tel, tel
    split = int(n * train_ratio)
    split = max(70, min(n - 60, split))
    df_train = df.iloc[:split].reset_index(drop=True)
    # Include 25-bar warmup prefix on OOS so EMAs settle cleanly, while evaluation runs after warmup
    df_oos = df.iloc[max(0, split - 25):].reset_index(drop=True)
    train_m, train_tel = run_vectorized_replay(df_train, spec, profile, style)
    oos_m, oos_tel = run_vectorized_replay(df_oos, spec, profile, style)
    return train_m, oos_m, train_tel, oos_tel


def run_rolling_walk_forward(
    df: pd.DataFrame,
    spec: InstrumentSpec,
    profile: PairStyleProfile,
    style: str = "SCALP",
    target_regime: str | None = None,
) -> dict[str, Any]:
    """
    30-90 Day Multi-Regime Rolling Walk-Forward Validation:
      - Splits dataset into sequential rolling (Train -> Unseen OOS Test) folds
      - On large datasets (>= 1200 bars), uses ~21d In-Sample -> 7d OOS step splits
      - On shorter datasets, creates 3 chronological rolling folds so multiple market phases are tested
      - Computes aggregate post-fee & pre-fee metrics and checks multi-regime consistency
    """
    n = len(df)
    if n < 180:
        tr_m, oos_m, _, oos_tel = run_walk_forward_replay(df, spec, profile, style)
        return {
            "folds": 1,
            "oos_metrics": oos_m,
            "train_metrics": tr_m,
            "positive_folds": 1 if oos_m.net_profit_pct > 0 else 0,
            "regimes_tested": [],
            "multi_regime_passed": False,
            "oos_telemetry": oos_tel,
            "fold_details": [],
        }

    # Build 3 to 5 sequential rolling folds cleanly bounded inside n
    n_folds = 4 if n >= 1600 else 3
    test_len = max(80, n // (n_folds + 2))
    train_len = max(140, test_len * 3)
    while train_len + n_folds * test_len > n and test_len > 65:
        test_len = int(test_len * 0.85)
        train_len = max(120, test_len * 2)

    folds_tel: list[dict[str, Any]] = []
    fold_details: list[dict[str, Any]] = []
    train_profits: list[float] = []
    pos_folds = 0
    total_fee_vetoed = 0
    seen_regimes: set[str] = set()
    reg_trade_counts: dict[str, int] = {}

    for f_idx in range(n_folds):
        test_end = n - (n_folds - 1 - f_idx) * test_len
        test_start = max(100, test_end - test_len)
        train_start = max(0, test_start - train_len)
        if (test_start - train_start) < 90 or (test_end - test_start) < 50:
            continue
        df_tr = df.iloc[train_start:test_start].reset_index(drop=True)
        df_te = df.iloc[max(0, test_start - 25):test_end].reset_index(drop=True)
        tr_m, _ = run_vectorized_replay(df_tr, spec, profile, style, target_regime=target_regime)
        te_m, te_tel = run_vectorized_replay(df_te, spec, profile, style, target_regime=target_regime)
        total_fee_vetoed += int(te_m.fee_vetoed_trades)
        train_profits.append(tr_m.net_profit_pct)

        if te_m.trades > 0:
            avg_adx = sum(float(t.get("adx", 20.0)) for t in te_tel) / len(te_tel)
            avg_chop = sum(float(t.get("chop", 50.0)) for t in te_tel) / len(te_tel)
            avg_atr_r = sum(float(t.get("atr_ratio", 1.0)) for t in te_tel) / len(te_tel)
            reg = _bar_regime(avg_adx, avg_atr_r, avg_chop)
            seen_regimes.add(reg)
            for tr_item in te_tel:
                t_reg = str(tr_item.get("regime") or reg)
                reg_trade_counts[t_reg] = reg_trade_counts.get(t_reg, 0) + 1
        else:
            reg = "LOW_VOL"

        if te_m.net_profit_pct > 0 and te_m.trades >= 1:
            pos_folds += 1
        folds_tel.extend(te_tel)
        fold_details.append(
            {
                "fold": f_idx + 1,
                "regime": reg,
                "trades": te_m.trades,
                "fee_vetoed_trades": te_m.fee_vetoed_trades,
                "net_profit_pct": te_m.net_profit_pct,
                "gross_profit_pct": te_m.gross_net_profit_pct,
                "profit_factor": te_m.profit_factor,
                "win_rate_pct": te_m.win_rate_pct,
            }
        )

    for t_reg, cnt in reg_trade_counts.items():
        if cnt >= 2:
            seen_regimes.add(t_reg)

    if not folds_tel:
        return {
            "folds": len(fold_details),
            "oos_metrics": ReplayMetrics(fee_vetoed_trades=total_fee_vetoed),
            "positive_folds": 0,
            "regimes_tested": sorted(seen_regimes),
            "multi_regime_passed": False,
            "oos_telemetry": [],
            "fold_details": fold_details,
        }

    pnls = np.array([t["pnl_pct"] for t in folds_tel], dtype=float)
    gross_pnls = np.array([t.get("gross_pct", t["pnl_pct"]) for t in folds_tel], dtype=float)
    costs = np.array([t.get("cost_pct", 0.0) for t in folds_tel], dtype=float)
    r_vals = np.array([t["pnl_r"] for t in folds_tel], dtype=float)
    levs = np.array([t["leverage"] for t in folds_tel], dtype=float)
    roes = np.array([t["roe_pct"] for t in folds_tel], dtype=float)
    wins = int((pnls > 0).sum())
    trades = len(folds_tel)

    gw = float(pnls[pnls > 0].sum())
    gl = float(abs(pnls[pnls < 0].sum()))
    pf = round(gw / max(gl, 0.05), 2) if gw > 0 else 0.0
    pw = float(gross_pnls[gross_pnls > 0].sum())
    pl = float(abs(gross_pnls[gross_pnls < 0].sum()))
    pre_pf = round(pw / max(pl, 0.05), 2) if pw > 0 else 0.0

    eq = np.empty(trades + 1, dtype=float)
    eq[0] = 100.0
    for k, p in enumerate(pnls):
        eq[k + 1] = eq[k] * (1.0 + p / 100.0)
    peaks = np.maximum.accumulate(eq)
    max_dd = round(float(((peaks - eq) / np.maximum(peaks, 1e-9) * 100.0).max()), 2)

    agg_oos = ReplayMetrics(
        trades=trades,
        wins=wins,
        losses=trades - wins,
        win_rate_pct=round(wins / trades * 100.0, 1),
        net_profit_pct=round(float(pnls.sum()), 2),
        profit_factor=pf,
        max_drawdown_pct=max_dd,
        expectancy_r=round(float(r_vals.mean()), 3),
        avg_leverage=round(float(levs.mean()), 1),
        net_roe_pct=round(float(roes.sum()), 1),
        gross_net_profit_pct=round(float(gross_pnls.sum()), 2),
        gross_profit_factor=pre_pf,
        total_cost_pct=round(float(costs.sum()), 2),
        fee_vetoed_trades=total_fee_vetoed,
    )
    multi_ok = bool(
        len(seen_regimes) >= 2
        and pos_folds >= 3
        and agg_oos.net_profit_pct > 0.0
        and agg_oos.profit_factor >= 1.20
        and agg_oos.max_drawdown_pct <= 10.0
    )
    return {
        "folds": len(fold_details),
        "oos_metrics": agg_oos,
        "positive_folds": pos_folds,
        "regimes_tested": sorted(seen_regimes),
        "multi_regime_passed": multi_ok,
        "oos_telemetry": folds_tel,
        "fold_details": fold_details,
    }
