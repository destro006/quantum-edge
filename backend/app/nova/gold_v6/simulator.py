# Frozen verbatim from commit 1d31f59 (Anti-Gravity V6) for the XAUUSD fallback engine; only import paths
# were rewritten to this package. DO NOT EDIT: the V12 Gold tournament proves this code reproduces V6.
"""
Pessimistic SL-first asymmetric simulator & AI-adaptive exit router for NOVA (`NOVA_CORTEX_V5`).

Guarantees:
1. Signal on closed bar `i` enters at bar `i + 1 + entry_delay_bars` open (zero intrabar lookahead).
2. Stop-Loss is checked FIRST on every bar `k >= entry_bar_idx` (pessimistic intrabar tie-breaker).
3. Breakeven/fee-lock after `TP1` activates strictly at the END of bar `k`
   (protecting bars `k + 1 .. end`, never assuming optimistic same-bar bounce survival).
4. Timeframe-calibrated structural volatility scaling (`1m`, `5m`, `10m`, `15m`, `30m`, `1h`, `4h`)
   matched to round-trip venue transaction costs (`cost_rate_for_asset`), adverse slippage (`slippage_bps`),
   and fee-erosion protection.
5. Tracks strictly positive `mae_r` (`>= 0.0` adverse R magnitude), `mfe_r`, `mfe_before_sl_r`,
   and `bars_held` for the Self-Learning `MAE_R / MFE_R` Contextual Bandit Brain.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class NovaExitPlan:
    tp1_r: float = 0.92
    tp1_part: float = 0.64
    lock_r_after_tp1: float = 0.18
    tp2_r: float = 2.48
    trail_atr_mult: float = 1.90
    max_fee_to_tp1_ratio: float = 0.19
    profile_code: str = "TREND"
    profile_label_tr: str = "Standart Dalga Çıkışı"

    def describe_tr(self) -> str:
        p_pct = int(round(self.tp1_part * 100))
        r_pct = 100 - p_pct
        return (
            f"{self.profile_label_tr}: +{self.tp1_r:.2f}R'de %{p_pct} kısmi kâr al, sonraki mumda stop "
            f"+{self.lock_r_after_tp1:.2f}R kâr kilidine çekilir; kalan %{r_pct} için +{self.tp2_r:.2f}R hedef + "
            f"{self.trail_atr_mult:.1f}x ATR iz süren stop"
        )


DEFAULT_NOVA_EXIT = NovaExitPlan(
    tp1_r=0.92,
    tp1_part=0.64,
    lock_r_after_tp1=0.18,
    tp2_r=2.48,
    trail_atr_mult=1.90,
    max_fee_to_tp1_ratio=0.19,
    profile_code="TREND",
    profile_label_tr="Trend Dalga Çıkışı (A)",
)

APLUS_TREND_NOVA_EXIT = NovaExitPlan(
    tp1_r=0.98,
    tp1_part=0.60,
    lock_r_after_tp1=0.20,
    tp2_r=2.80,
    trail_atr_mult=2.05,
    max_fee_to_tp1_ratio=0.19,
    profile_code="TREND_APLUS",
    profile_label_tr="A+ Konfluans Trend Çıkışı",
)

MEAN_REV_NOVA_EXIT = NovaExitPlan(
    tp1_r=0.86,
    tp1_part=0.66,
    lock_r_after_tp1=0.18,
    tp2_r=2.15,
    trail_atr_mult=1.75,
    max_fee_to_tp1_ratio=0.19,
    profile_code="MEAN_REV",
    profile_label_tr="Ortalamaya Dönüş Hızlı Kilit Çıkışı",
)

FAST_HARVEST_NOVA_EXIT = NovaExitPlan(
    tp1_r=0.83,
    tp1_part=0.66,
    lock_r_after_tp1=0.18,
    tp2_r=2.10,
    trail_atr_mult=1.75,
    max_fee_to_tp1_ratio=0.195,
    profile_code="AI_FAST_HARVEST",
    profile_label_tr="AI Hızlı Kâr Kilidi (Kârdan Dönüş Koruması)",
)

MICRO_1M_TREND_NOVA_EXIT = NovaExitPlan(
    tp1_r=0.78,
    tp1_part=0.68,
    lock_r_after_tp1=0.22,
    tp2_r=2.20,
    trail_atr_mult=1.80,
    max_fee_to_tp1_ratio=0.21,
    profile_code="MICRO_1M_TREND",
    profile_label_tr="1dk Mikro Dalga Kâr Kilidi Çıkışı",
)

MICRO_1M_MR_NOVA_EXIT = NovaExitPlan(
    tp1_r=0.76,
    tp1_part=0.70,
    lock_r_after_tp1=0.20,
    tp2_r=2.05,
    trail_atr_mult=1.70,
    max_fee_to_tp1_ratio=0.215,
    profile_code="MICRO_1M_MR",
    profile_label_tr="1dk Mikro İndirim Dönüşü Hızlı Kilit",
)

# ---- NOVA_OMNI_APEX_V6 asset-profile exits (never used for GOLD_SPOT / FX profiles) ----
CRYPTO_ASYMMETRIC_TREND_EXIT = NovaExitPlan(
    tp1_r=1.10,
    tp1_part=0.50,
    lock_r_after_tp1=0.25,
    tp2_r=2.65,
    trail_atr_mult=2.10,
    max_fee_to_tp1_ratio=0.18,
    profile_code="CRYPTO_APEX_TREND",
    profile_label_tr="Kripto Asimetrik Dalga Çıkışı",
)

CRYPTO_SWEEP_MR_EXIT = NovaExitPlan(
    tp1_r=1.02,
    tp1_part=0.55,
    lock_r_after_tp1=0.24,
    tp2_r=2.25,
    trail_atr_mult=1.88,
    max_fee_to_tp1_ratio=0.185,
    profile_code="CRYPTO_APEX_SWEEP",
    profile_label_tr="Kripto Likidite Süpürme Çıkışı",
)

INDEX_MOMENTUM_EXIT = NovaExitPlan(
    tp1_r=1.00,
    tp1_part=0.55,
    lock_r_after_tp1=0.22,
    tp2_r=2.75,
    trail_atr_mult=2.05,
    max_fee_to_tp1_ratio=0.19,
    profile_code="INDEX_MOMENTUM",
    profile_label_tr="Endeks/Yüksek Beta Momentum Çıkışı",
)

MEAN_REV_FAMILIES: frozenset[str] = frozenset(
    {
        "ZSCORE",
        "CCI",
        "RSI2_PB",
        "RSI2_P",
        "CONNORS",
        "ROUTER",
        "WAVETREND",
        "VUMANCHU_CIPHER",
        "BB_RANGE",
        "ELLIOT",
        "NADARAYA_ENV",
        "SMC_LIQ_SWEEP",
        "GOLD_STOP_HUNT_WICK",
        "ORDERFLOW_DIVERGENCE_REV",
        "FISHER_EXTREME",
        "MFI_PIVOT_REV",
        "STOCHRSI",
    }
)


def select_nova_exit_plan(
    family: str,
    *,
    quality_grade: str = "A",
    dynamic_enabled: bool = True,
    ai_fast_harvest: bool = False,
    brain_runner_boost: float = 0.0,
    fallback_plan: NovaExitPlan = DEFAULT_NOVA_EXIT,
    timeframe: str = "1h",
    micro_profile: str = "OTHER",
    profile_exits_enabled: bool = True,
) -> NovaExitPlan:
    if not dynamic_enabled:
        return fallback_plan
    fam_u = str(family or "").strip().upper()
    prof = str(micro_profile or "OTHER").upper()
    if profile_exits_enabled and prof in ("CRYPTO_MAJOR", "CRYPTO_ALT") and timeframe in ("1m", "3m", "5m", "10m", "15m"):
        # Commission-positive asymmetric crypto exits: TP1 >= 1.02R so the 10 bps round trip is cleared comfortably.
        if ai_fast_harvest or fam_u in MEAN_REV_FAMILIES:
            return CRYPTO_SWEEP_MR_EXIT
        return CRYPTO_ASYMMETRIC_TREND_EXIT
    if profile_exits_enabled and prof in ("SILVER_HIGH_BETA", "US_EQUITY_INDEX") and timeframe != "1m":
        if not ai_fast_harvest and fam_u not in MEAN_REV_FAMILIES:
            return INDEX_MOMENTUM_EXIT
    if timeframe == "1m":
        base = MICRO_1M_MR_NOVA_EXIT if (ai_fast_harvest or fam_u in MEAN_REV_FAMILIES) else MICRO_1M_TREND_NOVA_EXIT
        if brain_runner_boost > 0.02:
            boosted_tp2 = round(min(2.75, base.tp2_r + brain_runner_boost), 2)
            return replace(base, tp2_r=boosted_tp2)
        return base
    if ai_fast_harvest:
        return FAST_HARVEST_NOVA_EXIT
    if fam_u in MEAN_REV_FAMILIES:
        base = MEAN_REV_NOVA_EXIT
    elif quality_grade == "A+":
        base = APLUS_TREND_NOVA_EXIT
    else:
        base = DEFAULT_NOVA_EXIT

    if brain_runner_boost > 0.02:
        boosted_tp2 = round(min(3.15, base.tp2_r + brain_runner_boost), 2)
        return replace(base, tp2_r=boosted_tp2)
    return base


def describe_v2_exit_matrix_tr() -> str:
    return (
        "AI Dinamik Çıkış Matrisi (1dk–4sa): 1dk Mikro Dalga +0.78R (%68 kilit) / +2.20R; "
        "Ortalamaya dönüşte +0.86R (%66 kilit) / +2.15R; "
        "Dalga Trend (A) +0.92R (%64 kilit) / +2.48R; A+ Konfluans +0.98R / +2.80R; "
        "AI MAE/MFE Öğrenmeli Kârdan Dönüş Korumasında +0.83R (%66 hızlı kilit)"
    )


TIMEFRAME_MAX_HOLD: dict[str, int] = {
    "1m": 320,
    "3m": 150,
    "5m": 120,
    "10m": 84,
    "15m": 62,
    "30m": 44,
    "1h": 30,
    "2h": 26,
    "4h": 24,
}

# Timeframe-calibrated structural swing scale so 1m/5m/10m achieve viable fee-to-target ratios (`cost_r ~ 0.07–0.14R`)
TF_STRUCTURAL_ATR_SCALE: dict[str, float] = {
    "1m": 7.20,
    "3m": 5.00,
    "5m": 4.20,
    "10m": 2.90,
    "15m": 2.25,
    "30m": 1.35,
    "1h": 1.15,
    "2h": 1.05,
    "4h": 1.00,
}


def cost_rate_for_asset(symbol: str, asset_class: str) -> float:
    sym_u = str(symbol or "").upper()
    ac_u = str(asset_class or "").upper()
    if sym_u == "XAUUSD":
        return 0.00045
    if sym_u == "XAGUSD" or ac_u == "COMMODITIES":
        return 0.00055
    if ac_u == "FOREX":
        return 0.00012
    if ac_u in ("INDICES", "STOCKS", "EQUITIES"):
        return 0.00028
    return 0.00100


def simulate_nova_candidate_at(
    idx: int,
    direction_int: int,
    sl_atr_mult: float,
    x: dict[str, np.ndarray],
    *,
    timeframe: str,
    cost_rate: float,
    decimals: int = 4,
    exit_plan: NovaExitPlan = DEFAULT_NOVA_EXIT,
    warmup_bars: int = 210,
    slippage_bps: float = 0.0,
    entry_delay_bars: int = 0,
    own_atr_sl_bounds: tuple[float, float] | None = None,
    entry_mode: str = "MARKET",
    entry_frac: float = 0.0,
    entry_wait_bars: int = 3,
) -> dict[str, Any] | None:
    """
    Simulate one trade signaled at closed bar `idx` (`0` .. `n - 1`).
    If `idx + 1 + entry_delay_bars >= n` (the latest just-closed bar with no fill bar yet), emits an `OPEN` live signal
    anchored to `close[idx]` with causal `ATR[idx]` geometry.
    """
    t_arr, o, h, lo, c, atr = x["t"], x["o"], x["h"], x["lo"], x["c"], x["atr"]
    n = len(c)
    if idx < warmup_bars or idx >= n or direction_int not in (-1, 1):
        return None
    atr_val = float(atr[idx])
    if not (math.isfinite(atr_val) and atr_val > 0):
        return None

    d = int(direction_int)
    delay = max(0, int(entry_delay_bars))
    fill_idx = idx + 1 + delay
    slip_rate = max(0.0, float(slippage_bps)) * 1e-4

    base_entry = float(o[fill_idx]) if (fill_idx < n) else float(c[idx])
    if not (math.isfinite(base_entry) and base_entry > 0):
        return None
    entry_raw = base_entry * (1.0 + d * slip_rate)

    tf_scale = TF_STRUCTURAL_ATR_SCALE.get(timeframe, 1.0)
    struct_atr_px = atr_val * tf_scale
    raw_struct_risk = float(sl_atr_mult) * struct_atr_px
    if own_atr_sl_bounds is not None:
        lo_m, hi_m = float(own_atr_sl_bounds[0]), float(own_atr_sl_bounds[1])
        lo_px = max(1e-9, lo_m * atr_val)
        hi_px = max(lo_px, hi_m * atr_val)
        raw_struct_risk = min(hi_px, max(lo_px, raw_struct_risk))
        struct_atr_px = min(struct_atr_px, raw_struct_risk)
    eff_cost_rate = max(0.0, float(cost_rate)) + slip_rate
    cost_px = eff_cost_rate * entry_raw
    min_viable_risk = cost_px / max(exit_plan.tp1_r * (exit_plan.max_fee_to_tp1_ratio - 0.005), 1e-9)
    # Skip dead flatline micro-bars where volatility is < 50% of viable fee-clearing swing
    if raw_struct_risk < 0.50 * min_viable_risk:
        return None

    risk = max(raw_struct_risk, min_viable_risk)
    if own_atr_sl_bounds is not None:
        hi_px = max(1e-9, float(own_atr_sl_bounds[1]) * atr_val)
        if min_viable_risk > hi_px:
            return None
        risk = min(risk, hi_px)
    eff_trail_scale = min(tf_scale, risk / max(atr_val, 1e-9)) if own_atr_sl_bounds is not None else tf_scale
    fee_ratio = cost_px / max(exit_plan.tp1_r * risk, 1e-12)
    if fee_ratio > exit_plan.max_fee_to_tp1_ratio:
        return None

    sl_initial = entry_raw - d * risk
    mode_u = str(entry_mode or "MARKET").upper()
    first_bar_no_fav = False
    ref_entry = entry_raw
    if mode_u in ("BODY_CLOSE_STRICT", "LIMIT_PULLBACK_STRICT") and fill_idx < n:
        wait = max(1, min(int(entry_wait_bars or 3), 6))
        frac = min(max(float(entry_frac or 0.0), 0.05), 0.7) if mode_u == "LIMIT_PULLBACK_STRICT" else 0.0
        sig_close = float(c[idx])
        window_end = fill_idx + wait - 1
        last_k = min(n - 1, window_end)
        limit = ref_entry - d * frac * risk
        strict_fill: tuple[int, float | None, bool] | None = None
        for k_w in range(fill_idx, last_k + 1):
            if mode_u == "LIMIT_PULLBACK_STRICT":
                if (d == 1 and float(lo[k_w]) <= limit) or (d == -1 and float(h[k_w]) >= limit):
                    px_f = min(float(o[k_w]), limit) if d == 1 else max(float(o[k_w]), limit)
                    strict_fill = (k_w, px_f, True)
                    break
            else:
                if (d == 1 and float(lo[k_w]) <= sl_initial) or (d == -1 and float(h[k_w]) >= sl_initial):
                    return None
                if (float(c[k_w]) - sig_close) * d > 0:
                    strict_fill = (k_w + 1, None, False)
                    break
        if strict_fill is None:
            if window_end <= n - 1:
                return None
            fill_idx = n
        else:
            f_idx, px_f, is_lim = strict_fill
            if f_idx >= n:
                fill_idx = n
            else:
                fill_idx = f_idx
                entry_raw = float(px_f) if px_f is not None else float(o[f_idx]) * (1.0 + d * slip_rate)
                first_bar_no_fav = bool(is_lim)
                risk = (entry_raw - sl_initial) * d
                if risk <= 0:
                    return None
                cost_px = eff_cost_rate * entry_raw
                fee_ratio = cost_px / max(exit_plan.tp1_r * risk, 1e-12)
                if fee_ratio > exit_plan.max_fee_to_tp1_ratio:
                    return None

    tp1_price = entry_raw + d * exit_plan.tp1_r * risk
    tp2_price = entry_raw + d * exit_plan.tp2_r * risk
    cost_r = cost_px / risk
    max_hold = TIMEFRAME_MAX_HOLD.get(timeframe, 28)

    if fill_idx >= n:
        return {
            "bar_idx": idx,
            "bar_ts": int(t_arr[idx]),
            "entry_bar_idx": idx,
            "exit_bar_idx": None,
            "exit_ts": None,
            "bars_held": 0,
            "dir_int": d,
            "direction": "BUY" if d == 1 else "SELL",
            "entry_price": round(entry_raw, decimals),
            "sl_price": round(sl_initial, decimals),
            "tp1_price": round(tp1_price, decimals),
            "tp2_price": round(tp2_price, decimals),
            "tp1_part": exit_plan.tp1_part,
            "lock_r_after_tp1": exit_plan.lock_r_after_tp1,
            "trail_atr_mult": exit_plan.trail_atr_mult,
            "structural_atr_px": round(struct_atr_px, decimals + 2),
            "sl_dist": risk,
            "cost_r": round(cost_r, 4),
            "fee_tp1_pct": round(fee_ratio * 100.0, 2),
            "tp1_hit": False,
            "mfe_r": 0.0,
            "mfe_before_sl_r": 0.0,
            "mae_r": 0.0,
            "resolved": False,
            "outcome": "OPEN",
            "exit_reason": "OPEN",
            "gross_r": 0.0,
            "net_r": 0.0,
        }

    sl = sl_initial
    part_done = False
    banked = 0.0
    rem = 1.0
    best = entry_raw
    exit_r: float | None = None
    exit_reason = "OPEN"
    k_limit = fill_idx + max_hold
    k_end = min(n - 1, k_limit)
    k_exit = k_end
    max_mfe_r = 0.0
    mfe_before_sl_r = 0.0
    max_mae_r = 0.0

    for k in range(fill_idx, k_end + 1):
        ok, hk, lk = float(o[k]), float(h[k]), float(lo[k])
        adv = lk if d == 1 else hk
        cur_mae = max(0.0, (entry_raw - adv) * d / risk)
        if cur_mae > max_mae_r:
            max_mae_r = cur_mae

        # 1. Pessimistic SL check FIRST (before counting bar k's favorable wick!)
        if (d == 1 and lk <= sl) or (d == -1 and hk >= sl):
            fill = (min(ok, sl) if d == 1 else max(ok, sl)) if k > fill_idx else sl
            fill_slipped = fill - d * (base_entry * slip_rate * 0.5)
            exit_r = (fill_slipped - entry_raw) * d / risk
            exit_reason = "TRAIL_LOCK_HIT" if part_done else "SL_HIT"
            k_exit = k
            mfe_before_sl_r = max_mfe_r
            break

        if first_bar_no_fav and k == fill_idx:
            continue
        fav = hk if d == 1 else lk
        mfe = max(0.0, (fav - entry_raw) * d / risk)
        if mfe > max_mfe_r:
            max_mfe_r = mfe

        # 2. Full TP2 target reached
        if mfe >= exit_plan.tp2_r:
            if not part_done:
                banked = exit_plan.tp1_part * exit_plan.tp1_r
                rem = 1.0 - exit_plan.tp1_part
                part_done = True
            exit_r = exit_plan.tp2_r
            exit_reason = "TP2_HIT"
            k_exit = k
            break

        # 3. TP1 partial reached — stop moves to fee-covered breakeven for bar k+1 onward
        if not part_done and mfe >= exit_plan.tp1_r:
            part_done = True
            banked = exit_plan.tp1_part * exit_plan.tp1_r
            rem = 1.0 - exit_plan.tp1_part
            lock_sl = entry_raw + d * exit_plan.lock_r_after_tp1 * risk
            sl = max(sl, lock_sl) if d == 1 else min(sl, lock_sl)
            best = fav
            continue

        # 4. Chandelier ATR runner trail on bars after TP1
        if part_done and exit_plan.trail_atr_mult > 0:
            atr_k = float(atr[k]) if (math.isfinite(atr[k]) and atr[k] > 0) else atr_val
            best = max(best, fav) if d == 1 else min(best, fav)
            tr_sl = best - d * exit_plan.trail_atr_mult * atr_k * eff_trail_scale
            sl = max(sl, tr_sl) if d == 1 else min(sl, tr_sl)

    resolved = True
    if exit_r is None:
        resolved = k_limit <= (n - 1)
        exit_r = (float(c[k_end]) - entry_raw) * d / risk
        k_exit = k_end
        exit_reason = "TIME_EXIT" if resolved else "OPEN"
        mfe_before_sl_r = max_mfe_r

    gross_r = banked + rem * float(exit_r)
    net_r = gross_r - cost_r
    if not resolved:
        outcome = "OPEN"
    else:
        outcome = "TP_HIT" if net_r > 0 else "SL_HIT"

    return {
        "bar_idx": idx,
        "bar_ts": int(t_arr[idx]),
        "entry_bar_idx": fill_idx,
        "exit_bar_idx": k_exit if resolved else None,
        "exit_ts": int(t_arr[k_exit]) if resolved else None,
        "bars_held": int(k_exit - idx),
        "dir_int": d,
        "direction": "BUY" if d == 1 else "SELL",
        "entry_price": round(entry_raw, decimals),
        "sl_price": round(sl_initial, decimals),
        "tp1_price": round(tp1_price, decimals),
        "tp2_price": round(tp2_price, decimals),
        "tp1_part": exit_plan.tp1_part,
        "lock_r_after_tp1": exit_plan.lock_r_after_tp1,
        "trail_atr_mult": exit_plan.trail_atr_mult,
        "structural_atr_px": round(struct_atr_px, decimals + 2),
        "sl_dist": risk,
        "cost_r": round(cost_r, 4),
        "fee_tp1_pct": round(fee_ratio * 100.0, 2),
        "tp1_hit": part_done,
        "mfe_r": round(max_mfe_r, 3),
        "mfe_before_sl_r": round(mfe_before_sl_r, 3),
        "mae_r": round(abs(max_mae_r), 3),
        "resolved": resolved,
        "outcome": outcome,
        "exit_reason": exit_reason,
        "gross_r": round(gross_r, 4),
        "net_r": round(net_r, 4),
    }


def summarize_nova_signals(signals: Sequence[dict[str, Any]]) -> dict[str, Any]:
    done = [s for s in signals if s.get("outcome") in ("TP_HIT", "SL_HIT")]
    open_cnt = sum(1 for s in signals if s.get("outcome") == "OPEN")
    aplus_done = [s for s in done if s.get("quality_grade") == "A+"]
    aplus_wins = sum(1 for s in aplus_done if float(s.get("realized_r", s.get("net_r", 0.0))) > 0)
    aplus_wr = round(100.0 * aplus_wins / len(aplus_done), 1) if aplus_done else 0.0

    if not done:
        return {
            "count": 0,
            "open_count": open_cnt,
            "buys": 0,
            "sells": 0,
            "wins": 0,
            "losses": 0,
            "win_rate_pct": 0.0,
            "profit_factor": 0.0,
            "net_r": 0.0,
            "expectancy_r": 0.0,
            "max_dd_r": 0.0,
            "tp1_hit_rate_pct": 0.0,
            "aplus_count": len(aplus_done),
            "aplus_win_rate_pct": aplus_wr,
        }
    rs = np.array([float(s.get("realized_r", s.get("net_r", 0.0))) for s in done], dtype=np.float64)
    wins = int((rs > 0).sum())
    losses = len(done) - wins
    buys = sum(1 for s in done if s.get("direction") == "BUY")
    sells = len(done) - buys
    gw = float(rs[rs > 0].sum())
    gl = float(-rs[rs < 0].sum())
    pf = round(gw / gl, 2) if gl > 1e-9 else (9.99 if gw > 0 else 0.0)
    eq = np.cumsum(rs)
    peaks = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    max_dd = float(np.max(np.maximum(0.0, peaks - eq))) if len(eq) else 0.0
    tp1_hits = sum(1 for s in done if s.get("tp1_hit"))
    return {
        "count": len(done),
        "open_count": open_cnt,
        "buys": buys,
        "sells": sells,
        "wins": wins,
        "losses": losses,
        "win_rate_pct": round(100.0 * wins / len(done), 1),
        "profit_factor": pf,
        "net_r": round(float(rs.sum()), 2),
        "expectancy_r": round(float(rs.mean()), 3),
        "max_dd_r": round(max_dd, 2),
        "tp1_hit_rate_pct": round(100.0 * tp1_hits / len(done), 1),
        "aplus_count": len(aplus_done),
        "aplus_win_rate_pct": aplus_wr,
    }
