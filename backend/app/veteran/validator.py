"""Ultra-fast vectorized NumPy/Pandas replay validator for Veteran Market Master."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from app.execution.leverage import compute_safe_leverage
from app.market.indicators import adx, atr, choppiness_index, ema, rsi
from app.models import InstrumentSpec
from app.veteran.models import PairStyleProfile, ReplayMetrics


STYLE_HOLD_BARS = {
    "SCALP": 20,
    "INTRADAY": 24,
    "SWING": 32,
}


def run_vectorized_replay(
    df: pd.DataFrame,
    spec: InstrumentSpec,
    profile: PairStyleProfile,
    style: str = "INTRADAY",
) -> tuple[ReplayMetrics, list[dict[str, Any]]]:
    """
    Replay deterministic style-specific setups bar-by-bar over historical OHLCV bars.
    Returns accurate ReplayMetrics + rich trade-level telemetry for Veteran leak auditing.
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
    adx_arr = adx(df, 14).to_numpy(dtype=float)
    chop_arr = choppiness_index(df, 14).to_numpy(dtype=float)
    rsi_arr = rsi(df["close"], 14).to_numpy(dtype=float)
    rsi4_arr = rsi(df["close"], 4).to_numpy(dtype=float)
    e5_arr = ema(df["close"], 5).to_numpy(dtype=float)
    e35_arr = ema(df["close"], 35).to_numpy(dtype=float)
    e_macro = ema(df["close"], 100).to_numpy(dtype=float)
    style_u = style.upper()

    if style_u == "SCALP":
        e_fast = ema(df["close"], 9).to_numpy(dtype=float)
        e_slow = ema(df["close"], 21).to_numpy(dtype=float)
        base_sl_mult = 1.20
        base_tp_mult = 2.10
        min_gap = 4
    elif style_u == "SWING":
        e_fast = ema(df["close"], 20).to_numpy(dtype=float)
        e_slow = ema(df["close"], 50).to_numpy(dtype=float)
        base_sl_mult = 1.75
        base_tp_mult = 2.8
        min_gap = 8
    else:
        e_fast = ema(df["close"], 20).to_numpy(dtype=float)
        e_slow = ema(df["close"], 50).to_numpy(dtype=float)
        base_sl_mult = 1.35
        base_tp_mult = 2.3
        min_gap = 6

    vol_sma = pd.Series(vols).rolling(20, min_periods=1).mean().to_numpy(dtype=float)
    vol_ratio_arr = np.where(vol_sma > 0.0, vols / np.maximum(vol_sma, 1e-9), 1.0)
    # If provider emits zero volume (some FX feeds), neutralize volume gating so valid FX replays still run
    has_real_volume = bool((vols > 0.0).sum() >= max(10, n // 5))

    max_hold = STYLE_HOLD_BARS.get(style_u, 24)
    spread_cost_px = spec.max_spread_pips * 0.35 * spec.pip_size * max(0.5, min(1.2, profile.max_spread_mult))
    blacklisted = set(profile.blacklisted_utc_hours)

    telemetry: list[dict[str, Any]] = []
    i = 25
    while i < n - max_hold - 2:
        bar_ts = int(times[i])
        utc_hour = datetime.fromtimestamp(bar_ts, tz=timezone.utc).hour
        if utc_hour in blacklisted:
            i += 1
            continue

        vr = float(vol_ratio_arr[i]) if has_real_volume else 1.15
        if has_real_volume and vr < profile.min_volume_ratio:
            i += 1
            continue

        adx_i = float(adx_arr[i])
        if adx_i < 16.0:
            i += 1
            continue

        c = closes[i]
        c_prev = closes[i - 1]
        ef = e_fast[i]
        es = e_slow[i]
        em = float(e_macro[i])
        ef_prev = e_fast[i - 2]
        rsi_i = float(rsi_arr[i])

        direction: str | None = None
        rsi_ok_buy = rsi_i <= 74.0 or adx_i >= 35.0
        rsi_ok_sell = rsi_i >= 26.0 or adx_i >= 35.0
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

        local_atr = max(float(atr_arr[i]), c * 0.0004, spec.pip_size * 4.0)

        entry_px = c + (spread_cost_px * 0.5 if direction == "BUY" else -spread_cost_px * 0.5)

        raw_risk = local_atr * base_sl_mult * profile.sl_atr_mult
        if style_u == "SCALP":
            if spec.asset_class == "FOREX":
                raw_risk = min(max(raw_risk, entry_px * 0.0008, spread_cost_px * 6.0), entry_px * 0.0030 * profile.sl_atr_mult)
            elif spec.asset_class in ("COMMODITIES", "INDICES"):
                raw_risk = min(max(raw_risk, entry_px * 0.0012, spread_cost_px * 5.0), entry_px * 0.0045 * profile.sl_atr_mult)
            else:
                raw_risk = min(max(raw_risk, entry_px * 0.0018, spread_cost_px * 5.0), entry_px * 0.0055 * profile.sl_atr_mult)

        tp_dist = raw_risk * base_tp_mult * profile.tp_ext_mult

        if direction == "BUY":
            stop_px = entry_px - raw_risk
            tp_px = entry_px + tp_dist
        else:
            stop_px = entry_px + raw_risk
            tp_px = entry_px - tp_dist

        cur_stop = stop_px
        be_armed = False
        best_px = entry_px
        outcome = "TIMEOUT"
        exit_idx = min(n - 1, i + max_hold)
        exit_px = closes[exit_idx]
        max_fav_r = 0.0
        max_adv_r = 0.0
        vol_spike_hit = False

        for j in range(i + 1, min(n, i + max_hold + 1)):
            bh = highs[j]
            bl = lows[j]
            bc = closes[j]
            bar_atr = max(float(atr_arr[j]), local_atr * 0.5)
            bar_range = bh - bl
            is_spike = bar_range > 2.4 * bar_atr

            if direction == "BUY":
                # 1. Check stop hit FIRST against prior bar's cur_stop (no same-bar BE self-stop)
                if bl <= cur_stop:
                    outcome = "TRAIL" if (profile.trailing_enabled and cur_stop > entry_px + raw_risk * 0.15) else ("BE" if be_armed and cur_stop >= entry_px else "SL")
                    exit_px = cur_stop
                    exit_idx = j
                    vol_spike_hit = is_spike
                    break
                # 2. Check TP hit
                if bh >= tp_px:
                    if profile.trailing_enabled:
                        trail_floor = tp_px - bar_atr * max(0.8, profile.trailing_atr_mult * 0.75)
                        cur_stop = max(cur_stop, trail_floor)
                        if j == min(n - 1, i + max_hold):
                            outcome = "TRAIL"
                            exit_px = max(cur_stop, bc)
                            exit_idx = j
                            break
                    else:
                        outcome = "TP2"
                        exit_px = tp_px
                        exit_idx = j
                        break
                # 3. Update MFE/MAE & arm BE/Trail for NEXT bar with spread-clearing cushion
                fav_r = (bh - entry_px) / raw_risk
                adv_r = max(0.0, (entry_px - bl) / raw_risk)
                if adv_r > max_adv_r:
                    max_adv_r = adv_r
                if fav_r > max_fav_r:
                    max_fav_r = fav_r
                    best_px = bh
                if not be_armed and fav_r >= profile.breakeven_trigger_r:
                    cur_stop = max(cur_stop, entry_px + max(raw_risk * 0.12, spread_cost_px * 1.5))
                    be_armed = True
                if profile.trailing_enabled and fav_r >= 1.1:
                    trail_stop = best_px - bar_atr * profile.trailing_atr_mult
                    cur_stop = max(cur_stop, trail_stop)
            else:
                if bh >= cur_stop:
                    outcome = "TRAIL" if (profile.trailing_enabled and cur_stop < entry_px - raw_risk * 0.15) else ("BE" if be_armed and cur_stop <= entry_px else "SL")
                    exit_px = cur_stop
                    exit_idx = j
                    vol_spike_hit = is_spike
                    break
                if bl <= tp_px:
                    if profile.trailing_enabled:
                        trail_floor = tp_px + bar_atr * max(0.8, profile.trailing_atr_mult * 0.75)
                        cur_stop = min(cur_stop, trail_floor)
                        if j == min(n - 1, i + max_hold):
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
                if not be_armed and fav_r >= profile.breakeven_trigger_r:
                    cur_stop = min(cur_stop, entry_px - max(raw_risk * 0.12, spread_cost_px * 1.5))
                    be_armed = True
                if profile.trailing_enabled and fav_r >= 1.1:
                    trail_stop = best_px + bar_atr * profile.trailing_atr_mult
                    cur_stop = min(cur_stop, trail_stop)

        pnl_px = (exit_px - entry_px) if direction == "BUY" else (entry_px - exit_px)
        pnl_r = (pnl_px - spread_cost_px * 0.5) / raw_risk
        # Standard 1.0% risk per trade sizing -> net_profit_pct contribution is directly pnl_r * 1.0
        pnl_pct = pnl_r * 1.0
        lev_plan = compute_safe_leverage(
            spec=spec,
            direction=direction,
            entry_price=entry_px,
            stop_loss=stop_px,
            tp2=tp_px,
            enforce_safe_buffer=True,
        )
        eff_pnl_px = pnl_r * raw_risk
        trade_roe_pct = (eff_pnl_px / max(entry_px, 1e-9)) * lev_plan.leverage * 100.0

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
                "direction": direction,
                "outcome": outcome,
                "pnl_r": round(float(pnl_r), 3),
                "pnl_pct": round(float(pnl_pct), 3),
                "leverage": lev_plan.leverage,
                "roe_pct": round(float(trade_roe_pct), 2),
                "volume_ratio": round(vr, 2),
                "max_favorable_r": round(float(max_fav_r), 2),
                "mfe_r": round(float(max_fav_r), 2),
                "mae_r": round(float(max_adv_r), 2),
                "adx": round(adx_i, 1),
                "chop": round(float(chop_arr[i]), 1),
                "ewo": round(float((e5_arr[i] - e35_arr[i]) / max(c, 1e-9) * 100.0), 3),
                "rsi4": round(float(rsi4_arr[i]), 1),
                "vwap_dist": round(float((c - ef) / max(local_atr, 1e-9)), 3),
                "bar_volatility_spike": vol_spike_hit,
                "wick_stop_then_tp": wick_stop_then_tp,
                "post_exit_extra_r": round(float(post_exit_extra_r), 2),
            }
        )
        i = exit_idx + min_gap

    if not telemetry:
        return ReplayMetrics(), []

    pnls = np.array([t["pnl_pct"] for t in telemetry], dtype=float)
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
