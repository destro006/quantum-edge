"""
Pessimistic SL-first asymmetric simulator & regime-adaptive exit router for NOVA V2.

Guarantees:
1. Signal on closed bar `i` enters at bar `i + 1` open (zero intrabar lookahead).
2. Stop-Loss is checked FIRST on every bar `k >= i + 1` (pessimistic intrabar tie-breaker).
3. Breakeven/fee-lock after `TP1` activates strictly at the END of bar `k`
   (protecting bars `k + 1 .. end`, never assuming optimistic same-bar bounce survival).
4. Hard Fee-Erosion Veto: skips setups where round-trip transaction cost exceeds `max_fee_to_tp1_ratio` of `TP1`.
5. Regime-Adaptive Exit Profiles (V2):
   - `MEAN_REV` (`ZSCORE`, `CCI`, `RSI2`, `VUMANCHU_CIPHER`, `WAVETREND`, `BB_RANGE`, `ROUTER`, `ELLIOT`):
     banks 60% quickly at `+1.15R`, locks `+0.18R` fee-covered stop, full target `+2.20R` + `1.8x ATR` trail.
   - `TREND` (Grade `A` directional/breakout engines):
     banks 50% at `+1.30R`, locks `+0.18R`, full target `+2.85R` + `2.15x ATR` trail.
   - `TREND_APLUS` (Grade `A+` multi-specialist / full HTF + Orderflow confluence trend):
     banks 45% at `+1.35R`, locks `+0.20R`, lets 55% runner ride to `+3.20R` + `2.30x ATR` trail.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class NovaExitPlan:
    tp1_r: float = 1.35
    tp1_part: float = 0.50
    lock_r_after_tp1: float = 0.15
    tp2_r: float = 2.80
    trail_atr_mult: float = 2.20
    max_fee_to_tp1_ratio: float = 0.14
    profile_code: str = "TREND"
    profile_label_tr: str = "Standart Trend Çıkışı"

    def describe_tr(self) -> str:
        p_pct = int(round(self.tp1_part * 100))
        r_pct = 100 - p_pct
        return (
            f"{self.profile_label_tr}: +{self.tp1_r:.2f}R'de %{p_pct} kısmi kâr al, sonraki mumda stop "
            f"+{self.lock_r_after_tp1:.2f}R korumasına çekilir; kalan %{r_pct} için +{self.tp2_r:.2f}R hedef + "
            f"{self.trail_atr_mult:.1f}x ATR iz süren stop"
        )


DEFAULT_NOVA_EXIT = NovaExitPlan(
    tp1_r=1.30,
    tp1_part=0.50,
    lock_r_after_tp1=0.18,
    tp2_r=2.85,
    trail_atr_mult=2.15,
    max_fee_to_tp1_ratio=0.14,
    profile_code="TREND",
    profile_label_tr="Trend Çıkışı (A)",
)

APLUS_TREND_NOVA_EXIT = NovaExitPlan(
    tp1_r=1.35,
    tp1_part=0.45,
    lock_r_after_tp1=0.20,
    tp2_r=3.20,
    trail_atr_mult=2.30,
    max_fee_to_tp1_ratio=0.14,
    profile_code="TREND_APLUS",
    profile_label_tr="A+ Konfluans Trend Çıkışı",
)

MEAN_REV_NOVA_EXIT = NovaExitPlan(
    tp1_r=1.15,
    tp1_part=0.60,
    lock_r_after_tp1=0.18,
    tp2_r=2.20,
    trail_atr_mult=1.80,
    max_fee_to_tp1_ratio=0.15,
    profile_code="MEAN_REV",
    profile_label_tr="Ortalamaya Dönüş Hızlı Kilit Çıkışı",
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
    }
)


def select_nova_exit_plan(
    family: str,
    *,
    quality_grade: str = "A",
    dynamic_enabled: bool = True,
    fallback_plan: NovaExitPlan = DEFAULT_NOVA_EXIT,
) -> NovaExitPlan:
    if not dynamic_enabled:
        return fallback_plan
    fam_u = str(family or "").strip().upper()
    if fam_u in MEAN_REV_FAMILIES:
        return MEAN_REV_NOVA_EXIT
    if quality_grade == "A+":
        return APLUS_TREND_NOVA_EXIT
    return DEFAULT_NOVA_EXIT


def describe_v2_exit_matrix_tr() -> str:
    return (
        "Rejime Özel Dinamik Çıkış: Ortalamaya dönüşte +1.15R (%60 kilit) / +2.20R; "
        "Trend (A) +1.30R / +2.85R; A+ Konfluans Trend +1.35R / +3.20R + ATR iz süren stop"
    )


TIMEFRAME_MAX_HOLD: dict[str, int] = {
    "15m": 32,
    "30m": 32,
    "1h": 30,
    "2h": 26,
    "4h": 24,
}


def cost_rate_for_asset(symbol: str, asset_class: str) -> float:
    sym_u = str(symbol or "").upper()
    ac_u = str(asset_class or "").upper()
    if sym_u == "XAUUSD":
        return 0.00045
    if sym_u == "XAGUSD" or ac_u == "COMMODITIES":
        return 0.00060
    if ac_u == "FOREX":
        return 0.00025
    if ac_u in ("INDICES", "STOCKS", "EQUITIES"):
        return 0.00035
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
) -> dict[str, Any] | None:
    """
    Simulate one trade signaled at closed bar `idx` (`0` .. `n - 1`).
    If `idx == n - 1` (the latest just-closed bar with no `idx + 1` bar yet), emits an `OPEN` live signal
    anchored to `close[idx]` with causal `ATR[idx]` geometry!
    """
    t_arr, o, h, lo, c, atr = x["t"], x["o"], x["h"], x["lo"], x["c"], x["atr"]
    n = len(c)
    if idx < warmup_bars or idx >= n or direction_int not in (-1, 1):
        return None
    atr_val = float(atr[idx])
    if not (math.isfinite(atr_val) and atr_val > 0):
        return None

    d = int(direction_int)
    entry_raw = float(o[idx + 1]) if (idx + 1 < n) else float(c[idx])
    if not (math.isfinite(entry_raw) and entry_raw > 0):
        return None

    risk = max(float(sl_atr_mult) * atr_val, entry_raw * cost_rate * 4.5)
    fee_ratio = (cost_rate * entry_raw) / max(exit_plan.tp1_r * risk, 1e-12)
    if fee_ratio > exit_plan.max_fee_to_tp1_ratio:
        return None

    sl_initial = entry_raw - d * risk
    tp1_price = entry_raw + d * exit_plan.tp1_r * risk
    tp2_price = entry_raw + d * exit_plan.tp2_r * risk
    cost_r = (cost_rate * entry_raw) / risk
    max_hold = TIMEFRAME_MAX_HOLD.get(timeframe, 30)

    if idx + 1 >= n:
        return {
            "bar_idx": idx,
            "bar_ts": int(t_arr[idx]),
            "entry_bar_idx": idx,
            "exit_bar_idx": None,
            "exit_ts": None,
            "dir_int": d,
            "direction": "BUY" if d == 1 else "SELL",
            "entry_price": round(entry_raw, decimals),
            "sl_price": round(sl_initial, decimals),
            "tp1_price": round(tp1_price, decimals),
            "tp2_price": round(tp2_price, decimals),
            "sl_dist": risk,
            "cost_r": round(cost_r, 4),
            "fee_tp1_pct": round(fee_ratio * 100.0, 2),
            "tp1_hit": False,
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
    k_limit = idx + 1 + max_hold
    k_end = min(n - 1, k_limit)
    k_exit = k_end

    for k in range(idx + 1, k_end + 1):
        ok, hk, lk = float(o[k]), float(h[k]), float(lo[k])
        # 1. Pessimistic SL check FIRST
        if (d == 1 and lk <= sl) or (d == -1 and hk >= sl):
            fill = (min(ok, sl) if d == 1 else max(ok, sl)) if k > idx + 1 else sl
            exit_r = (fill - entry_raw) * d / risk
            exit_reason = "TRAIL_LOCK_HIT" if part_done else "SL_HIT"
            k_exit = k
            break

        fav = hk if d == 1 else lk
        mfe = (fav - entry_raw) * d / risk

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
            tr_sl = best - d * exit_plan.trail_atr_mult * atr_k
            sl = max(sl, tr_sl) if d == 1 else min(sl, tr_sl)

    resolved = True
    if exit_r is None:
        resolved = k_limit <= (n - 1)
        exit_r = (float(c[k_end]) - entry_raw) * d / risk
        k_exit = k_end
        exit_reason = "TIME_EXIT" if resolved else "OPEN"

    gross_r = banked + rem * float(exit_r)
    net_r = gross_r - cost_r
    if not resolved:
        outcome = "OPEN"
    else:
        outcome = "TP_HIT" if net_r > 0 else "SL_HIT"

    return {
        "bar_idx": idx,
        "bar_ts": int(t_arr[idx]),
        "entry_bar_idx": idx + 1,
        "exit_bar_idx": k_exit if resolved else None,
        "exit_ts": int(t_arr[k_exit]) if resolved else None,
        "dir_int": d,
        "direction": "BUY" if d == 1 else "SELL",
        "entry_price": round(entry_raw, decimals),
        "sl_price": round(sl_initial, decimals),
        "tp1_price": round(tp1_price, decimals),
        "tp2_price": round(tp2_price, decimals),
        "sl_dist": risk,
        "cost_r": round(cost_r, 4),
        "fee_tp1_pct": round(fee_ratio * 100.0, 2),
        "tp1_hit": part_done,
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
