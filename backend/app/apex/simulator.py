"""
Pessimistic, Fee-Honest Execution Simulator & Asymmetric R:R Geometry for APEX (`APEX_TRUTH_V1_2`).

Core Mathematical Guarantees:
  1. Sub-1R (`TP0.5`, `HALF_BE`) win-rate inflation tricks are strictly banned (`ValueError`).
  2. Structural swing stop-loss padded by `0.35 * ATR` and bounded in `[1.30 * ATR, 2.40 * ATR]`.
  3. Hard Fee-Erosion Gate: full round-trip fees + spread + slippage (`CRYPTO_COST = 0.0010`,
     `GOLD_COST = 0.0005`, `1.5x` stressed in research). Vetoes any setup where round-trip cost
     exceeds `12%` of `TP1` distance.
  4. Asymmetric Exit Plan:
     - `TP1 = +1.5R` (50% partial exit; stop moves to `+0.15R` fee-covered lock STRICTLY starting on
       bar `k + 1`, NEVER on entry bar `t` or on the `TP1` hit bar `k` itself!)
     - `TP2 = +3.0R` (remaining 50% target, with optional causal Chandelier/ATR runner trail starting `k + 1`)
     - Pessimistic intrabar SL-first tie-breaking: whenever a single bar touches both `active_sl` and
       `TP1`/`TP2`, `active_sl` ALWAYS executes first.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional, Sequence

import numpy as np

CRYPTO_COST: float = 0.0010
GOLD_COST: float = 0.0005
FX_COST: float = 0.0003
STRESS_COST_MULTIPLIER: float = 1.5
MAX_FEE_TO_TP1_RATIO: float = 0.12

DEFAULT_MAX_HOLD_BARS: dict[str, int] = {
    "1h": 48,
    "2h": 42,
    "4h": 32,
    "1d": 20,
}


@dataclass(frozen=True)
class ApexExitConfig:
    name: str = "APEX_ASYM_1R5_3R0"
    tp1_r: float = 1.5
    tp1_part: float = 0.50
    lock_r_after_tp1: float = 0.15
    tp2_r: float = 3.0
    chandelier_atr_mult: Optional[float] = 2.6
    max_hold_bars: int = 32

    def __post_init__(self) -> None:
        if self.tp1_r < 1.0:
            raise ValueError(f"APEX forbids sub-1R TP1 targets (got tp1_r={self.tp1_r}; TP0.5 tricks are banned)")
        if self.tp2_r < 2.0 or self.tp2_r <= self.tp1_r:
            raise ValueError(f"APEX requires asymmetric TP2 > TP1 and TP2 >= 2.0R (got tp2_r={self.tp2_r})")
        if not (0.0 < self.tp1_part < 1.0):
            raise ValueError(f"tp1_part must be in (0, 1), got {self.tp1_part}")
        if self.lock_r_after_tp1 < 0.0 or self.lock_r_after_tp1 >= self.tp1_r:
            raise ValueError(f"Invalid lock_r_after_tp1={self.lock_r_after_tp1}")

    def describe_tr(self) -> str:
        trail_txt = (
            f" + {self.chandelier_atr_mult:.1f}x ATR Chandelier iz süren stop"
            if self.chandelier_atr_mult
            else ""
        )
        return (
            f"+{self.tp1_r:.1f}R'de %{self.tp1_part * 100:.0f} kısmi kâr al, sonraki mumda stop +{self.lock_r_after_tp1:.2f}R "
            f"komisyon korumasına çekilir; kalan +%{100.0 * (1.0 - self.tp1_part):.0f} için +{self.tp2_r:.1f}R hedef{trail_txt}"
        )


DEFAULT_APEX_EXIT = ApexExitConfig()


def base_cost_for_asset(symbol: str, asset_class: str = "CRYPTO", stressed: bool = False) -> float:
    sym_u = str(symbol or "").strip().upper()
    ac_u = str(asset_class or "").strip().upper()
    if sym_u in ("XAUUSD", "PAXGUSDT", "PAXG/USDT") or ac_u in ("COMMODITIES", "GOLD", "METAL", "METALS"):
        base = GOLD_COST
    elif ac_u == "CRYPTO" or "/" in sym_u or sym_u.endswith("USDT"):
        base = CRYPTO_COST
    else:
        base = FX_COST
    return base * STRESS_COST_MULTIPLIER if stressed else base


def compute_structural_geometry(
    idx: int,
    direction_int: int,
    arrays: dict[str, np.ndarray],
    *,
    cost_rate: float,
    decimals: int = 6,
    swing_lookback: int = 10,
    sl_pad_atr: float = 0.35,
    min_sl_atr: float = 1.30,
    max_sl_atr: float = 2.40,
    exit_cfg: ApexExitConfig = DEFAULT_APEX_EXIT,
) -> dict[str, Any]:
    """
    Compute causal entry/SL/TP1/TP2 geometry anchored strictly to closed bar `idx` (`0..idx` only)
    and enforce the Hard Fee-Erosion Gate (`rt_cost_px <= 12% of TP1 distance`).
    """
    if direction_int not in (1, -1):
        raise ValueError(f"direction_int must be +1 or -1, got {direction_int}")

    c = float(arrays["c"][idx])
    atr = float(arrays["atr14"][idx])
    if not (math.isfinite(c) and c > 0.0 and math.isfinite(atr) and atr > 0.0):
        return {"approved": False, "veto_code": "INVALID_ATR", "veto_tr": "Veto: Geçersiz ATR veya kapanış fiyatı"}

    lo_start = max(0, idx - max(2, int(swing_lookback)) + 1)
    if direction_int == 1:
        swing_ref = float(np.min(arrays["lo"][lo_start : idx + 1]))
        raw_sl_dist = max(0.0, c - swing_ref) + sl_pad_atr * atr
    else:
        swing_ref = float(np.max(arrays["h"][lo_start : idx + 1]))
        raw_sl_dist = max(0.0, swing_ref - c) + sl_pad_atr * atr

    min_dist = min_sl_atr * atr
    max_dist = max_sl_atr * atr
    sl_dist = min(max_dist, max(min_dist, raw_sl_dist))
    tp1_dist = exit_cfg.tp1_r * sl_dist
    tp2_dist = exit_cfg.tp2_r * sl_dist

    rt_cost_px = float(cost_rate) * c
    fee_to_tp1 = rt_cost_px / max(tp1_dist, 1e-12)
    cost_r = rt_cost_px / max(sl_dist, 1e-12)

    if fee_to_tp1 > MAX_FEE_TO_TP1_RATIO:
        return {
            "approved": False,
            "veto_code": "FEE_EROSION",
            "veto_tr": (
                f"Veto: Komisyon ve makas maliyeti TP1 mesafesinin %{fee_to_tp1 * 100:.1f}'ini eritiyor "
                f"(üst sınır %{MAX_FEE_TO_TP1_RATIO * 100:.0f})"
            ),
            "fee_to_tp1_pct": round(fee_to_tp1 * 100.0, 2),
            "cost_r": round(cost_r, 4),
        }

    sl_px = c - direction_int * sl_dist
    tp1_px = c + direction_int * tp1_dist
    tp2_px = c + direction_int * tp2_dist

    return {
        "approved": True,
        "veto_code": None,
        "veto_tr": None,
        "entry_price": round(c, decimals),
        "sl_price": round(sl_px, decimals),
        "tp1_price": round(tp1_px, decimals),
        "tp2_price": round(tp2_px, decimals),
        "sl_dist": sl_dist,
        "tp1_dist": tp1_dist,
        "tp2_dist": tp2_dist,
        "sl_atr_mult": round(sl_dist / atr, 3),
        "atr": atr,
        "tp1_r": exit_cfg.tp1_r,
        "tp2_r": exit_cfg.tp2_r,
        "cost_rate": cost_rate,
        "cost_r": round(cost_r, 4),
        "fee_to_tp1_pct": round(fee_to_tp1 * 100.0, 2),
    }


def simulate_single_apex_trade(
    entry_bar_idx: int,
    direction_int: int,
    geometry: dict[str, Any],
    arrays: dict[str, np.ndarray],
    exit_cfg: ApexExitConfig = DEFAULT_APEX_EXIT,
) -> dict[str, Any]:
    """
    Simulate forward bars `k = entry_bar_idx + 1 .. end` pessimistically:
      - Entry bar `t = entry_bar_idx` NEVER triggers exits or breakeven locks.
      - On every bar `k >= t + 1`:
        1. `active_sl` is checked FIRST against `(low[k], high[k])` with adverse open-gap slippage.
           If a single bar `k` touches both `active_sl` and `TP1`/`TP2`, `active_sl` ALWAYS wins!
        2. When `TP1` (`+1.5R`) hits on bar `k`, 50% partial is banked at `+1.5R`, and the `+0.15R`
           fee-covered lock becomes `active_sl` STRICTLY starting on bar `k + 1` (never on bar `k`!).
        3. After `TP1` has hit, causal Chandelier/ATR runner trail updates at the close of bar `k`
           to protect bar `k + 1` onward.
    """
    o = arrays["o"]
    h = arrays["h"]
    lo = arrays["lo"]
    c = arrays["c"]
    atr_arr = arrays["atr14"]
    t_arr = arrays["t"]
    n = len(c)

    entry = float(geometry["entry_price"])
    initial_sl = float(geometry["sl_price"])
    tp1_px = float(geometry["tp1_price"])
    tp2_px = float(geometry["tp2_price"])
    risk = max(float(geometry["sl_dist"]), 1e-12)
    cost_rate = float(geometry["cost_rate"])
    cost_r = (cost_rate * entry) / risk

    if entry_bar_idx + 1 >= n:
        return {
            "resolved": False,
            "outcome": "OPEN",
            "exit_reason": None,
            "exit_bar_idx": None,
            "exit_ts": None,
            "tp1_hit": False,
            "tp1_bar_idx": None,
            "gross_r": 0.0,
            "cost_r": round(cost_r, 4),
            "net_r": 0.0,
            "active_sl": round(initial_sl, 8),
        }

    active_sl = initial_sl
    tp1_hit = False
    tp1_bar_idx: Optional[int] = None
    banked_r = 0.0
    rem_weight = 1.0
    best_extreme = entry
    exit_r_rem: Optional[float] = None
    exit_reason: Optional[str] = None
    k_limit = entry_bar_idx + int(exit_cfg.max_hold_bars)
    k_end = min(n - 1, k_limit)
    last_k = entry_bar_idx + 1

    for k in range(entry_bar_idx + 1, k_end + 1):
        last_k = k
        ok = float(o[k])
        hk = float(h[k])
        lk = float(lo[k])

        # STEP 1: Pessimistic SL-First Check (uses `active_sl` fixed BEFORE bar `k` opened!)
        sl_touched = (lk <= active_sl) if direction_int == 1 else (hk >= active_sl)
        if sl_touched:
            fill_px = min(ok, active_sl) if direction_int == 1 else max(ok, active_sl)
            exit_r_rem = ((fill_px - entry) * direction_int) / risk
            exit_reason = "LOCKED_PROFIT_STOP" if tp1_hit else "STOP_LOSS"
            break

        # STEP 2: Full TP2 Check (only reachable when `active_sl` was NOT touched on bar `k`)
        tp2_touched = (hk >= tp2_px) if direction_int == 1 else (lk <= tp2_px)
        if tp2_touched:
            if not tp1_hit:
                banked_r += exit_cfg.tp1_part * exit_cfg.tp1_r
                rem_weight = 1.0 - exit_cfg.tp1_part
                tp1_hit = True
                tp1_bar_idx = k
            exit_r_rem = exit_cfg.tp2_r
            exit_reason = "TP2_HIT"
            break

        # STEP 3: TP1 (+1.5R) Partial Check — schedules `+0.15R` lock STRICTLY for bar `k + 1`!
        next_sl = active_sl
        tp1_touched = (hk >= tp1_px) if direction_int == 1 else (lk <= tp1_px)
        if (not tp1_hit) and tp1_touched:
            tp1_hit = True
            tp1_bar_idx = k
            banked_r += exit_cfg.tp1_part * exit_cfg.tp1_r
            rem_weight = 1.0 - exit_cfg.tp1_part
            lock_px = entry + direction_int * exit_cfg.lock_r_after_tp1 * risk
            next_sl = max(next_sl, lock_px) if direction_int == 1 else min(next_sl, lock_px)

        # STEP 4: End-of-bar `k` causal runner trail update for bar `k + 1`
        best_extreme = max(best_extreme, hk) if direction_int == 1 else min(best_extreme, lk)
        if tp1_hit and exit_cfg.chandelier_atr_mult is not None:
            atr_k = float(atr_arr[k]) if math.isfinite(atr_arr[k]) and atr_arr[k] > 0 else float(geometry["atr"])
            trail_px = best_extreme - direction_int * float(exit_cfg.chandelier_atr_mult) * atr_k
            next_sl = max(next_sl, trail_px) if direction_int == 1 else min(next_sl, trail_px)

        active_sl = next_sl

    if exit_r_rem is not None:
        gross_r = banked_r + rem_weight * exit_r_rem
        net_r = gross_r - cost_r
        outcome = "TP_HIT" if net_r > 0.0 else "SL_HIT"
        return {
            "resolved": True,
            "outcome": outcome,
            "exit_reason": exit_reason,
            "exit_bar_idx": int(last_k),
            "exit_ts": int(t_arr[last_k]),
            "tp1_hit": tp1_hit,
            "tp1_bar_idx": tp1_bar_idx,
            "gross_r": round(gross_r, 4),
            "cost_r": round(cost_r, 4),
            "net_r": round(net_r, 4),
            "active_sl": round(active_sl, 8),
        }

    # Not hit by `k_end`: check whether `max_hold_bars` expired or trade is still live OPEN
    if k_limit <= n - 1:
        ck = float(c[k_end])
        rem_r = ((ck - entry) * direction_int) / risk
        gross_r = banked_r + rem_weight * rem_r
        net_r = gross_r - cost_r
        outcome = "TP_HIT" if net_r > 0.0 else "SL_HIT"
        return {
            "resolved": True,
            "outcome": outcome,
            "exit_reason": "TIME_STOP",
            "exit_bar_idx": int(k_end),
            "exit_ts": int(t_arr[k_end]),
            "tp1_hit": tp1_hit,
            "tp1_bar_idx": tp1_bar_idx,
            "gross_r": round(gross_r, 4),
            "cost_r": round(cost_r, 4),
            "net_r": round(net_r, 4),
            "active_sl": round(active_sl, 8),
        }

    # Trade is still OPEN at the right edge of closed bars (`n - 1`)
    mtm_r = ((float(c[n - 1]) - entry) * direction_int) / risk
    floating_net_r = banked_r + rem_weight * mtm_r - cost_r
    return {
        "resolved": False,
        "outcome": "OPEN",
        "exit_reason": None,
        "exit_bar_idx": None,
        "exit_ts": None,
        "tp1_hit": tp1_hit,
        "tp1_bar_idx": tp1_bar_idx,
        "gross_r": round(banked_r + rem_weight * mtm_r, 4),
        "cost_r": round(cost_r, 4),
        "net_r": round(floating_net_r, 4),
        "active_sl": round(active_sl, 8),
    }


def summarize_apex_trades(trades: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute institutional scorecard metrics (count, win rate, avg R, PF, max DD in R, expectancy)."""
    resolved = [t for t in trades if t.get("resolved") and t.get("outcome") != "OPEN"]
    open_cnt = sum(1 for t in trades if not t.get("resolved") or t.get("outcome") == "OPEN")
    if not resolved:
        return {
            "count": 0,
            "open_count": open_cnt,
            "wins": 0,
            "losses": 0,
            "win_rate_pct": 0.0,
            "avg_r": 0.0,
            "expectancy_r": 0.0,
            "net_r": 0.0,
            "profit_factor": 0.0,
            "max_dd_r": 0.0,
            "tp1_hit_rate_pct": 0.0,
        }

    r_vals = np.array([float(t["net_r"]) for t in resolved], dtype=np.float64)
    wins = int(np.sum(r_vals > 0.0))
    losses = int(len(r_vals) - wins)
    gp = float(np.sum(r_vals[r_vals > 0.0]))
    gl = float(-np.sum(r_vals[r_vals <= 0.0]))
    pf = (gp / gl) if gl > 1e-9 else (99.0 if gp > 0.0 else 0.0)
    eq = np.cumsum(r_vals)
    peaks = np.maximum.accumulate(np.concatenate(([0.0], eq)))[1:]
    max_dd = float(np.max(peaks - eq)) if len(eq) else 0.0
    avg_r = float(np.mean(r_vals))
    tp1_hits = sum(1 for t in resolved if t.get("tp1_hit"))

    return {
        "count": int(len(r_vals)),
        "open_count": int(open_cnt),
        "wins": wins,
        "losses": losses,
        "win_rate_pct": round(100.0 * wins / len(r_vals), 1),
        "avg_r": round(avg_r, 4),
        "expectancy_r": round(avg_r, 4),
        "net_r": round(float(np.sum(r_vals)), 2),
        "profit_factor": round(min(99.0, pf), 3),
        "max_dd_r": round(max_dd, 2),
        "tp1_hit_rate_pct": round(100.0 * tp1_hits / len(r_vals), 1),
    }
