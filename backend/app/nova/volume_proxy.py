"""
V11.2 zero-volume physics.

Spot FX, metals CFDs and some index feeds carry no volume (all zeros, or a constant filler such as 1.0). A tick-volume
gate like `rvol >= 1.2` is then permanently false and every volume-gated formation (order-block mitigation, squeeze
impulse, sweep absorption, ...) never fires on those symbols. On such series the gates read a causal candle-range
expansion proxy instead: `range_rvol[i] = (h[i] - lo[i]) / mean(h - lo over the 30 bars before i)`.
Series with a real volume feed (crypto, futures-backed indices) keep their exact volume ratios, bit for bit.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RANGE_RVOL_WINDOW = 30


def has_real_volume(v: np.ndarray) -> bool:
    """True when the series carries a usable volume feed (>= 80 % positive bars that actually vary)."""
    a = np.nan_to_num(np.asarray(v, dtype=float), nan=0.0)
    if a.size == 0:
        return False
    pos = a > 0
    if float(pos.mean()) < 0.80:
        return False
    vp = a[pos]
    return bool(np.unique(vp[: min(vp.size, 4000)]).size > 3 and float(np.std(vp)) > 1e-12)


def range_rvol(h: np.ndarray, lo: np.ndarray, window: int = RANGE_RVOL_WINDOW) -> np.ndarray:
    """Causal candle-range expansion: the bar's range over the mean range of the `window` bars before it."""
    rng = np.maximum(np.asarray(h, dtype=float) - np.asarray(lo, dtype=float), 0.0)
    prev_mean = pd.Series(rng).shift(1).rolling(window, min_periods=10).mean().to_numpy()
    out = np.where(prev_mean > 0, rng / np.maximum(prev_mean, 1e-12), 1.0)
    return np.nan_to_num(out, nan=1.0, posinf=1.0, neginf=1.0)


def volume_or_range_rvol(x: dict[str, np.ndarray], vol_rvol: np.ndarray, window: int = RANGE_RVOL_WINDOW) -> np.ndarray:
    """`vol_rvol` unchanged on a real volume feed; the range-expansion proxy on zero / constant-volume series."""
    if has_real_volume(x.get("v", np.zeros(0))):
        return vol_rvol
    key = f"_range_rvol_{int(window)}"
    cached = x.get(key)
    if isinstance(cached, np.ndarray) and cached.shape[0] == len(x["c"]):
        return cached
    rr = range_rvol(x["h"], x["lo"], window)
    try:
        x[key] = rr  # per-series memo (the bar dict is rebuilt for every new series)
    except TypeError:
        pass
    return rr
