"""
Every NFI candidate (each entry condition turning on), not only the signals that pass the guards.

Used by
  * the chart's "eliminated signals" layer (what each guard blocked, and what happened afterwards),
  * the meta-label shadow recorder (a second engine scores every candidate; it never trades),
  * tools/meta_label_research.py (same features and labels, so research and app agree).

Labels replay an exit plan on the bars after the candidate, stop-first, gap fills at the open, after costs:
  NFI plan: 40% at +1R, stop -> +0.2R, 2.2 ATR trail, +2.4R target, 96-bar time stop.
A candidate whose trade has not finished on the available bars is OPEN (no label yet).
All features use bar t and earlier only; the Supertrend 4h trend comes from the last 4h bar closed by then.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np

from app.quant.nfi_freqcore_v12 import (
    NFI_SL_MAX_ATR,
    NFI_SL_MIN_ATR,
    NFI_SL_SWING_PAD_ATR,
    TAG_L1,
    TAG_L2,
    TAG_S1,
    TAG_S2,
    VETO_CHOP,
    VETO_COOLDOWN,
    VETO_DUMP,
    VETO_FEE,
    VETO_PUMP,
)

MAX_HOLD = 96
TAG_NAMES = {TAG_L1: "L1", TAG_L2: "L2", TAG_S1: "S1", TAG_S2: "S2"}
GUARDS: tuple[tuple[str, int, str], ...] = (
    ("DUMP", VETO_DUMP, "Dip satış kalkanı"),
    ("PUMP", VETO_PUMP, "Pump kalkanı"),
    ("CHOP", VETO_CHOP, "Ölü bant / düşük hacim"),
    ("FEE", VETO_FEE, "Komisyon kalkanı"),
    ("COOLDOWN", VETO_COOLDOWN, "Bekleme süresi"),
)
FEATURE_NAMES: tuple[str, ...] = (
    "adx", "atr_pct", "bbw", "di_dir", "dir", "ema50_200", "ewo_dir", "h1_roc_dir", "h1_rsi", "h1_ssl_dir",
    "h4_above200", "h4_ewo_dir", "h4_ssl_dir", "hour_cos", "hour_sin", "ret24_dir", "risk_atr", "rsi14",
    "rsi14_dir", "rsi4", "rvol", "st4h_aligned", "stretch200", "stretch21", "tag_L1", "tag_L2", "tag_S1",
    "tag_S2", "veto_chop", "veto_dump", "veto_fee", "veto_pump", "willr",
)


def label_trade(
    a: dict[str, np.ndarray], t: int, d: int, risk: float, cost_frac: float, plan: str = "NFI"
) -> Optional[tuple[float, int, bool]]:
    """(net R after costs, exit bar index, resolved). resolved=False: the data ends before the trade does."""
    tp1_r, part, lock_r, trail, tp2_r = (1.0, 0.4, 0.2, 2.2, 2.4) if plan == "NFI" else (0.7, 0.5, 0.0, 3.0, 8.0)
    o, h, lo, c, atr = a["opens"], a["highs"], a["lows"], a["closes"], a["nfi_atr14"]
    n = len(c)
    if t + 1 >= n or risk <= 0:
        return None
    entry = float(o[t + 1])
    sl = entry - d * risk
    tp1, tp2 = entry + d * tp1_r * risk, entry + d * tp2_r * risk
    hit1 = False
    banked = 0.0
    best = entry
    k_limit = t + 1 + MAX_HOLD
    k_end = min(n - 1, k_limit)
    exit_r: Optional[float] = None
    k = t + 1
    for k in range(t + 1, k_end + 1):
        hk, lk, ok = float(h[k]), float(lo[k]), float(o[k])
        if (d == 1 and lk <= sl) or (d == -1 and hk >= sl):
            fill = (min(ok, sl) if d == 1 else max(ok, sl)) if k > t + 1 else sl
            exit_r = (fill - entry) * d / risk
            break
        fav = hk if d == 1 else lk
        if not hit1 and ((d == 1 and hk >= tp1) or (d == -1 and lk <= tp1)):
            hit1 = True
            banked = part * tp1_r
            lock = entry + d * lock_r * risk
            sl = max(sl, lock) if d == 1 else min(sl, lock)
        if hit1 and ((d == 1 and hk >= tp2) or (d == -1 and lk <= tp2)):
            exit_r = tp2_r
            break
        if hit1:
            best = max(best, fav) if d == 1 else min(best, fav)
            tr = best - d * trail * float(atr[k])
            sl = max(sl, tr) if d == 1 else min(sl, tr)
    resolved = True
    if exit_r is None:
        resolved = k_limit <= n - 1
        exit_r = (float(c[k_end]) - entry) * d / risk
        k = k_end
    gross = banked + ((1.0 - part) if hit1 else 1.0) * exit_r
    return gross - cost_frac * entry / risk, k, resolved


def guard_reasons(mask: int) -> list[str]:
    return [code for code, bit, _ in GUARDS if mask & bit]


def extract_candidates(
    a: dict[str, np.ndarray],
    tf_sec: int,
    cost_frac: float,
    st_dir_4h: Optional[np.ndarray] = None,
    st_close_ts_4h: Optional[np.ndarray] = None,
    from_index: int = 260,
) -> list[dict[str, Any]]:
    """Candidates from NFI arrays (compute_nfi_from_candles output). Priority as in the core: L1 > L2 > S1 > S2.
    `st_dir_4h` / `st_close_ts_4h`: Supertrend 4h direction per 4h bar and that bar's close time (optional)."""
    t_arr, c, hi, lo = a["times"], a["closes"], a["highs"], a["lows"]
    atr = a["nfi_atr14"]
    mask_arr = a["nfi_veto_mask"]
    conds = [(TAG_L1, a["nfi_cond_l1"]), (TAG_L2, a["nfi_cond_l2"]), (TAG_S1, a["nfi_cond_s1"]), (TAG_S2, a["nfi_cond_s2"])]
    out: list[dict[str, Any]] = []
    for t in range(max(1, from_index), len(c) - 1):
        fired = [tag for tag, arr in conds if arr[t] and not arr[t - 1]]
        if not fired:
            continue
        tag = fired[0]
        d = 1 if tag > 0 else -1
        av = float(atr[t])
        if not av > 0:
            continue
        if d == 1:
            raw = (c[t] - float(np.min(lo[max(0, t - 5) : t + 1]))) + NFI_SL_SWING_PAD_ATR * av
        else:
            raw = (float(np.max(hi[max(0, t - 5) : t + 1])) - c[t]) + NFI_SL_SWING_PAD_ATR * av
        risk = float(min(max(raw, NFI_SL_MIN_ATR * av), NFI_SL_MAX_ATR * av))
        lab = label_trade(a, t, d, risk, cost_frac)
        if lab is None:
            continue
        net_r, k_exit, resolved = lab
        st_al = 0.0
        if st_dir_4h is not None and st_close_ts_4h is not None and len(st_close_ts_4h):
            j = int(np.searchsorted(st_close_ts_4h, int(t_arr[t]) + int(tf_sec), side="right")) - 1
            if j >= 210:
                st_al = float(st_dir_4h[j]) * d
        m = int(mask_arr[t])
        hour = (int(t_arr[t]) // 3600) % 24

        def g(key: str) -> float:
            v = float(a[key][t]) if key in a else float("nan")
            return v if np.isfinite(v) else 0.0

        feats = {
            "tag_L1": float(tag == TAG_L1), "tag_L2": float(tag == TAG_L2),
            "tag_S1": float(tag == TAG_S1), "tag_S2": float(tag == TAG_S2), "dir": float(d),
            "veto_pump": float(bool(m & VETO_PUMP)), "veto_dump": float(bool(m & VETO_DUMP)),
            "veto_chop": float(bool(m & VETO_CHOP)), "veto_fee": float(bool(m & VETO_FEE)),
            "rsi4": g("nfi_rsi4"), "rsi14": g("nfi_rsi14"), "rsi14_dir": (g("nfi_rsi14") - 50) * d,
            "adx": g("nfi_adx14"), "di_dir": (g("nfi_plus_di") - g("nfi_minus_di")) * d,
            "ewo_dir": g("nfi_ewo") * d, "willr": g("nfi_williams_r"), "bbw": g("nfi_bb_width"),
            "rvol": g("nfi_rvol"),
            "stretch21": (c[t] - g("nfi_ema21")) / av * d, "stretch200": (c[t] - g("nfi_ema200")) / av * d,
            "ema50_200": (g("nfi_ema50") - g("nfi_ema200")) / av * d,
            "h1_ssl_dir": g("nfi_h1_ssl") * d, "h1_rsi": g("nfi_h1_rsi14"), "h1_roc_dir": g("nfi_h1_roc4") * d,
            "h4_ssl_dir": g("nfi_h4_ssl") * d, "h4_ewo_dir": g("nfi_h4_ewo") * d,
            "h4_above200": float(np.sign(g("nfi_h4_close") - g("nfi_h4_ema200"))) * d,
            "st4h_aligned": st_al, "atr_pct": av / c[t] * 100.0, "risk_atr": risk / av,
            "ret24_dir": (c[t] / c[max(0, t - 24)] - 1.0) * 100.0 * d,
            "hour_sin": float(np.sin(2 * np.pi * hour / 24)), "hour_cos": float(np.cos(2 * np.pi * hour / 24)),
        }
        out.append({
            "t": t,
            "bar_ts": int(t_arr[t]),
            "exit_ts": int(t_arr[k_exit]),
            "tag": TAG_NAMES[tag],
            "direction": "BUY" if d == 1 else "SELL",
            "dir": d,
            "mask": m,
            "guards": guard_reasons(m),
            "risk": risk,
            "entry": float(a["opens"][t + 1]),
            "outcome": ("WIN" if net_r > 0 else "LOSS") if resolved else "OPEN",
            "net_r": round(float(net_r), 3) if resolved else None,
            "feats": feats,
        })
    return out
