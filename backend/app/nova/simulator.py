"""
Pessimistic SL-first regime-adaptive simulator for NOVA (`NOVA_ADAPTIVE_V2`).

Guarantees:
1. Signal on closed bar `i` enters at bar `i + 1` open (zero intrabar lookahead).
2. Stop-Loss is checked FIRST on every bar `k >= i + 1` (pessimistic intrabar tie-breaker).
3. Breakeven/fee-lock (`+0.16R`) after `TP1` activates strictly at the END of bar `k`
   (protecting bars `k + 1 .. end`, never assuming optimistic same-bar bounce survival).
4. Hard Fee-Erosion Veto: skips setups where round-trip transaction cost exceeds `max_fee_to_tp1_ratio` of `TP1`.
5. One active position at a time per `(symbol, timeframe)` — zero consecutive overlapping arrow spam.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class NovaExitPlan:
    tp1_r: float = 1.05
    tp1_part: float = 0.58
    lock_r_after_tp1: float = 0.16
    tp2_r: float = 2.50
    trail_atr_mult: float = 1.95
    max_fee_to_tp1_ratio: float = 0.15

    def describe_tr(self) -> str:
        p_pct = int(round(self.tp1_part * 100))
        r_pct = 100 - p_pct
        return (
            f"Rejime uyumlu dinamik çıkış: +{self.tp1_r:.2f}R'de %{p_pct} kısmi kâr al, sonraki mumda stop "
            f"+{self.lock_r_after_tp1:.2f}R kâr kilidine çekilir; kalan %{r_pct} için +{self.tp2_r:.2f}R hedef + "
            f"{self.trail_atr_mult:.1f}x ATR iz süren stop (yatay rejimde +0.85R hızlı kâr kilidi)"
        )


TREND_NOVA_EXIT = NovaExitPlan(
    tp1_r=1.05,
    tp1_part=0.58,
    lock_r_after_tp1=0.16,
    tp2_r=2.50,
    trail_atr_mult=1.95,
    max_fee_to_tp1_ratio=0.15,
)

RANGE_NOVA_EXIT = NovaExitPlan(
    tp1_r=0.85,
    tp1_part=0.65,
    lock_r_after_tp1=0.15,
    tp2_r=2.05,
    trail_atr_mult=1.65,
    max_fee_to_tp1_ratio=0.16,
)

GOLD_FX_NOVA_EXIT = NovaExitPlan(
    tp1_r=1.18,
    tp1_part=0.52,
    lock_r_after_tp1=0.18,
    tp2_r=2.65,
    trail_atr_mult=2.05,
    max_fee_to_tp1_ratio=0.14,
)

DEFAULT_NOVA_EXIT = TREND_NOVA_EXIT

TIMEFRAME_MAX_HOLD: dict[str, int] = {
    "15m": 28,
    "30m": 28,
    "1h": 28,
    "2h": 24,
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
    max_hold = TIMEFRAME_MAX_HOLD.get(timeframe, 28)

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
            "tp1_r": exit_plan.tp1_r,
            "tp2_r": exit_plan.tp2_r,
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
        if (d == 1 and lk <= sl) or (d == -1 and hk >= sl):
            fill = (min(ok, sl) if d == 1 else max(ok, sl)) if k > idx + 1 else sl
            exit_r = (fill - entry_raw) * d / risk
            exit_reason = "TRAIL_LOCK_HIT" if part_done else "SL_HIT"
            k_exit = k
            break

        fav = hk if d == 1 else lk
        mfe = (fav - entry_raw) * d / risk

        if mfe >= exit_plan.tp2_r:
            if not part_done:
                banked = exit_plan.tp1_part * exit_plan.tp1_r
                rem = 1.0 - exit_plan.tp1_part
                part_done = True
            exit_r = exit_plan.tp2_r
            exit_reason = "TP2_HIT"
            k_exit = k
            break

        if not part_done and mfe >= exit_plan.tp1_r:
            part_done = True
            banked = exit_plan.tp1_part * exit_plan.tp1_r
            rem = 1.0 - exit_plan.tp1_part
            lock_sl = entry_raw + d * exit_plan.lock_r_after_tp1 * risk
            sl = max(sl, lock_sl) if d == 1 else min(sl, lock_sl)
            best = fav
            continue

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
        "tp1_r": exit_plan.tp1_r,
        "tp2_r": exit_plan.tp2_r,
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
    }
