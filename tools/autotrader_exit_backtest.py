"""
Fee-aware backtest of the /test autonomous AI trader's trade management on the v12 NFI signal stream.

Why: the live test positions were managed with the retired v9 exit physics (30% partial only at +1.40R,
runner trailed 2.8 x ATR) while the v12 signal core plans TP1 = +1.0R (40% bank, SL -> entry + 0.20R),
TP2 = +2.4R, runner trailed 2.2 x ATR. Trades that reached +0.7..+1.38R gave everything back.

Compares, on real candles from the live app (`/api/market/history`, non-synthetic only):
  exit models   LIVE_V9 (what /test ran) vs NFI_V12 (what the signal core plans) vs NFI_V12 + early break-even
  entry guards  extra exhaustion veto (RSI4 extreme + price stretched from EMA21 in ATR)
  portfolio     post-stop cooldown per pair/direction, cap on simultaneous same-direction crypto positions

Fill model: entry at next bar open; intrabar ambiguity resolved stop-first (conservative); gap-through
stops fill at the open; round-trip cost charged once per trade in R; one open position per pair.

Usage:  python tools/autotrader_exit_backtest.py [--cache DIR]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))
sys.path.insert(0, str(REPO / "tools"))

from app.quant.nfi_freqcore_v12 import NFI_TAG_NAMES, compute_nfi_from_candles  # noqa: E402
from nfi_band_guard_backtest import PAIRS, fetch, stats  # noqa: E402

DATASETS: list[tuple[str, str, int]] = [("15m", "1A", 96), ("1h", "6A", 48)]  # tf, range, max hold bars


@dataclass(frozen=True)
class Exit:
    name: str
    tp1_r: float  # partial-profit trigger in R
    part: float  # fraction banked at TP1
    lock_r: float  # SL moves to entry + lock_r once TP1 is hit
    trail_atr: float  # runner chandelier distance
    trail_from_r: float  # runner trailing starts once TP1 hit or price reached this R
    tp2_r: float
    be_at_r: float | None = None  # before TP1: move SL to entry once this R was reached


LIVE_V9 = Exit("LIVE_V9", tp1_r=1.40, part=0.30, lock_r=0.20, trail_atr=2.8, trail_from_r=1.45, tp2_r=2.4)
NFI_V12 = Exit("NFI_V12", tp1_r=1.0, part=0.40, lock_r=0.20, trail_atr=2.2, trail_from_r=1.0, tp2_r=2.4)
NFI_BE06 = Exit("NFI_V12+BE0.6", tp1_r=1.0, part=0.40, lock_r=0.20, trail_atr=2.2, trail_from_r=1.0, tp2_r=2.4, be_at_r=0.6)
EXITS = [LIVE_V9, NFI_V12, NFI_BE06]


def exhausted(a: dict[str, np.ndarray], t: int, d: int, rsi_lim: float = 10.0, stretch_atr: float = 2.0) -> bool:
    """SELL into a washed-out low (RSI4 < 10, close > 2 ATR under EMA21) or BUY into a blow-off top."""
    rsi4 = float(a["nfi_rsi4"][t])
    atr = float(a["nfi_atr14"][t])
    if not (atr > 0 and np.isfinite(rsi4)):
        return False
    stretch = (float(a["closes"][t]) - float(a["nfi_ema21"][t])) / atr
    if d == -1:
        return rsi4 < rsi_lim and stretch < -stretch_atr
    return rsi4 > 100.0 - rsi_lim and stretch > stretch_atr


def simulate(
    a: dict[str, np.ndarray],
    cost_frac: float,
    max_hold: int,
    ex: Exit,
    *,
    exh_veto: bool = False,
    stop_cooldown_bars: int = 0,
) -> list[dict[str, Any]]:
    o, h, lo, c, atr, t_arr = a["opens"], a["highs"], a["lows"], a["closes"], a["nfi_atr14"], a["times"]
    sig = a["nfi_signal_dir"]
    n = len(c)
    trades: list[dict[str, Any]] = []
    busy_until = -1
    blocked_until: dict[int, int] = {}
    for t in np.nonzero(sig)[0]:
        t = int(t)
        d = int(sig[t])
        if t <= busy_until or t + 1 >= n or t <= blocked_until.get(d, -1):
            continue
        if exh_veto and exhausted(a, t, d):
            continue
        risk = float(a["nfi_sl_dist"][t])
        if risk <= 0:
            continue
        entry = float(o[t + 1])
        sl = entry - d * risk
        tp1, tp2 = entry + d * ex.tp1_r * risk, entry + d * ex.tp2_r * risk
        tp1_hit = False
        banked = 0.0
        best = entry
        mfe = 0.0
        exit_r = None
        stopped = False
        k_end = min(n - 1, t + 1 + max_hold)
        k = t + 1
        for k in range(t + 1, k_end + 1):
            hk, lk, ok = float(h[k]), float(lo[k]), float(o[k])
            if (d == 1 and lk <= sl) or (d == -1 and hk >= sl):
                fill = (min(ok, sl) if d == 1 else max(ok, sl)) if k > t + 1 else sl
                exit_r = (fill - entry) * d / risk
                stopped = exit_r < 0
                break
            fav = hk if d == 1 else lk
            mfe = max(mfe, (fav - entry) * d / risk)
            if not tp1_hit and ((d == 1 and hk >= tp1) or (d == -1 and lk <= tp1)):
                tp1_hit = True
                banked = ex.part * ex.tp1_r
                lock = entry + d * ex.lock_r * risk
                sl = max(sl, lock) if d == 1 else min(sl, lock)
            if tp1_hit and ((d == 1 and hk >= tp2) or (d == -1 and lk <= tp2)):
                exit_r = ex.tp2_r
                break
            if not tp1_hit and ex.be_at_r is not None and mfe >= ex.be_at_r:
                sl = max(sl, entry) if d == 1 else min(sl, entry)
            if tp1_hit or mfe >= ex.trail_from_r:
                best = max(best, fav) if d == 1 else min(best, fav)
                trail = best - d * ex.trail_atr * float(atr[k])
                sl = max(sl, trail) if d == 1 else min(sl, trail)
        if exit_r is None:
            exit_r = (float(c[k_end]) - entry) * d / risk
            k = k_end
        gross = banked + ((1.0 - ex.part) if tp1_hit else 1.0) * exit_r
        cost_r = cost_frac * entry / risk
        trades.append(
            {
                "t": int(t_arr[t]),
                "t_exit": int(t_arr[k]),
                "dir": d,
                "tag": int(a["nfi_signal_tag"][t]),
                "gross_r": gross,
                "cost_r": cost_r,
                "net_r": gross - cost_r,
                "mfe": mfe,
                "tp1": tp1_hit,
            }
        )
        busy_until = k
        if stopped and stop_cooldown_bars:
            blocked_until[d] = k + stop_cooldown_bars
    return trades


def cap_same_direction(trades: list[dict[str, Any]], cap: int) -> list[dict[str, Any]]:
    """Portfolio filter: at most `cap` simultaneously open crypto positions in the same direction."""
    out: list[dict[str, Any]] = []
    for x in sorted(trades, key=lambda z: z["t"]):
        if x["sym"] != "XAUUSD":
            live = [y for y in out if y["sym"] != "XAUUSD" and y["dir"] == x["dir"] and y["t"] <= x["t"] < y["t_exit"]]
            if len(live) >= cap:
                continue
        out.append(x)
    return out


def gave_back(trades: list[dict[str, Any]]) -> float:
    """Share of trades that were at least +0.7R in profit and still closed at a net loss."""
    big = [x for x in trades if x["mfe"] >= 0.7]
    return 100.0 * sum(1 for x in big if x["net_r"] < 0) / len(big) if big else 0.0


SCENARIOS: list[tuple[str, Exit, bool, int, int | None]] = [
    # name, exit model, exhaustion veto, post-stop cooldown bars, same-direction crypto cap
    ("A LIVE_V9 (bugünkü /test)", LIVE_V9, False, 0, None),
    ("B NFI_V12 çıkışı", NFI_V12, False, 0, None),
    ("C B + BE@0.6R", NFI_BE06, False, 0, None),
    ("D B + yorgunluk vetosu", NFI_V12, True, 0, None),
    ("E B + stop sonrası 4 mum bekle", NFI_V12, False, 4, None),
    ("F B + aynı yön kripto ≤2", NFI_V12, False, 0, 2),
    ("G B + D + E + F", NFI_V12, True, 4, 2),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(REPO / "tools" / ".bt_cache"))
    args = ap.parse_args()
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)

    for tf, rng, hold in DATASETS:
        per_scn: dict[str, list[dict[str, Any]]] = {s[0]: [] for s in SCENARIOS}
        days = 1.0
        n_pairs = 0
        for sym, cost in PAIRS:
            try:
                htf = {"1h": fetch(sym, "1h", "6A", cache), "4h": fetch(sym, "4h", "6A", cache)}
                bars = fetch(sym, tf, rng, cache)
            except Exception as exc:  # noqa: BLE001
                print(f"skip {sym} {tf}: {exc}")
                continue
            if len(bars) < 300:
                print(f"skip {sym} {tf}: only {len(bars)} bars")
                continue
            n_pairs += 1
            days = max(days, (bars[-1]["time"] - bars[0]["time"]) / 86400.0)
            med = float(np.median([b["close"] for b in bars[-200:]]))
            a = compute_nfi_from_candles(bars, timeframe=tf, roundtrip_cost_px=med * cost, htf_bars=htf)
            for name, ex, veto, cd, _cap in SCENARIOS:
                for x in simulate(a, cost, hold, ex, exh_veto=veto, stop_cooldown_bars=cd):
                    x["sym"] = sym
                    per_scn[name].append(x)

        print(f"\n=== {tf} · {rng} · {n_pairs} parite · {days:.0f} gün (maliyet sonrası) ===")
        for name, _ex, _veto, _cd, cap in SCENARIOS:
            tr = sorted(per_scn[name], key=lambda z: z["t"])
            if cap is not None:
                tr = cap_same_direction(tr, cap)
            st = stats(tr, days)
            print(
                f"{name:34s} n={st['n']:4d} ({st['per_day']:.2f}/gün) win%={st['win']:5.1f} PF={st['pf']:5.2f} "
                f"net={st['net']:+8.2f}R avg={st['avg']:+.3f}R maxDD={st['dd']:6.2f}R "
                f"geri-verilen(≥0.7R→zarar)={gave_back(tr):5.1f}%"
            )
            months: dict[str, float] = {}
            for x in tr:
                mk = datetime.fromtimestamp(x["t"], tz=timezone.utc).strftime("%Y-%m")
                months[mk] = months.get(mk, 0.0) + x["net_r"]
            if len(months) > 1:
                print("      aylar: " + " · ".join(f"{m} {v:+.1f}R" for m, v in sorted(months.items())))

        # Edge per NFI signal tag, first two thirds (in-sample) vs last third (out-of-sample), live exits
        base = sorted(per_scn[SCENARIOS[0][0]], key=lambda z: z["t"])
        if base:
            split = base[int(len(base) * 0.66)]["t"]
            print("  Sinyal tipi kırılımı (A, ilk 2/3 = IS · son 1/3 = OOS):")
            for tag in sorted({x["tag"] for x in base}):
                for lbl, part in (("IS ", [x for x in base if x["tag"] == tag and x["t"] < split]),
                                  ("OOS", [x for x in base if x["tag"] == tag and x["t"] >= split])):
                    st = stats(part, days)
                    print(f"    {NFI_TAG_NAMES.get(tag, str(tag)):26s} {lbl} n={st['n']:4d} PF={st['pf']:5.2f} net={st['net']:+7.1f}R")


if __name__ == "__main__":
    main()
