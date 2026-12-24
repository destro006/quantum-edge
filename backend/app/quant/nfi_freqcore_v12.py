"""
`NFI_FREQCORE v12.0` — single authoritative BUY/SELL signal core for every Quantum Edge engine.

Design follows the public ideas behind Freqtrade's NostalgiaForInfinity (multi-guard pullback entries
with informative higher-timeframe trend guards), the `MultiMa`/SSL trend-alignment family, and
Freqtrade's built-in protections (`CooldownPeriod`, `StoplossGuard`, `LowProfitPairs`,
`MaxDrawdown`). It is an independent implementation of the rules specified for this project —
not a copy of the NFI source — and every rule below is evaluated ONLY on fully closed candles.

Guarantees:
  * Causal / zero-lookahead: value at bar `t` only reads bars `0..t` (and HTF bars that had fully
    closed by the close of bar `t`).
  * Transition-only entries: a tag fires only on `cond[t] and not cond[t-1]` (no arrow spam).
  * Global safety guards run before any tag can emit: Anti-Pump (no BUY at tops), Anti-Dump
    (no SELL at bottoms), Dead-Chop / Fee guard, and the BTC 1h crash guard for altcoin BUYs.

Entry tags:
  * `NFI_L1_DIP_RECLAIM`      LONG  — uptrend pullback (RSI4 / %R / EMA21..50 dip) + bullish reclaim.
  * `MULTIMA_L2_TREND_ALIGN`  LONG  — first close above KAMA21 & SSL in an aligned, rising-ADX trend.
  * `NFI_S1_RALLY_REJECT`     SHORT — downtrend relief rally + bearish rejection.
  * `MULTIMA_S2_TREND_ALIGN`  SHORT — first close below KAMA21 & SSL in an aligned bearish trend.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Optional, Sequence

import numpy as np

NFI_CORE_VERSION: str = "v12.0"
NFI_ENGINE_ID: str = "NFI_FREQCORE_V12"

TAG_NONE = 0
TAG_L1 = 1
TAG_L2 = 2
TAG_S1 = -1
TAG_S2 = -2

NFI_TAG_NAMES: dict[int, str] = {
    TAG_L1: "NFI_L1_DIP_RECLAIM",
    TAG_L2: "MULTIMA_L2_TREND_ALIGN",
    TAG_S1: "NFI_S1_RALLY_REJECT",
    TAG_S2: "MULTIMA_S2_TREND_ALIGN",
}
NFI_TAG_CODES: dict[str, int] = {v: k for k, v in NFI_TAG_NAMES.items()}

def retired_tags() -> frozenset[int]:
    """Signal types that are no longer emitted (`settings.nfi_retired_tags`, default: NFI_L1_DIP_RECLAIM).
    The dip-reclaim BUY lost money in every window measured: 9 crypto pairs on Binance spot, 15m / 30m / 1h,
    2025 and 2026 separately, after costs — PF 0.50-0.85, profitable on 0-4 of 9 pairs."""
    from app.config import settings

    names = [x.strip() for x in str(getattr(settings, "nfi_retired_tags", "") or "").split(",") if x.strip()]
    return frozenset(NFI_TAG_CODES[n] for n in names if n in NFI_TAG_CODES)

NFI_TAG_LABELS_TR: dict[str, str] = {
    "NFI_L1_DIP_RECLAIM": "🟢 NFI-X8 DİP DÖNÜŞÜ AL",
    "MULTIMA_L2_TREND_ALIGN": "🟢 MULTIMA TREND KIRILIMI AL",
    "NFI_S1_RALLY_REJECT": "🔴 NFI-X8 TEPKİ REDDİ SAT",
    "MULTIMA_S2_TREND_ALIGN": "🔴 MULTIMA TREND KIRILIMI SAT",
}

# Guard veto codes (bitmask) for telemetry / UI explanations
VETO_PUMP = 1
VETO_DUMP = 2
VETO_CHOP = 4
VETO_FEE = 8
VETO_COOLDOWN = 16

VETO_LABELS_TR: dict[int, str] = {
    VETO_PUMP: "Pump Kalkanı (tepede AL yasak)",
    VETO_DUMP: "Dip Satış Kalkanı (dipte SAT yasak)",
    VETO_CHOP: "Ölü Bant / Düşük Hacim Kalkanı",
    VETO_FEE: "Komisyon Kalkanı (ATR maliyete göre dar)",
    VETO_COOLDOWN: "Bekleme Süresi (6 mum)",
}

# Exit geometry (Freqtrade-style custom stoploss + tiered de-risk)
NFI_SL_SWING_PAD_ATR = 0.35
NFI_SL_MIN_ATR = 1.4
NFI_SL_MAX_ATR = 2.2
NFI_TP1_R = 1.0
NFI_TP1_PARTIAL_PCT = 40.0
NFI_TP1_LOCK_R = 0.20
NFI_TP2_R = 2.4
NFI_TRAIL_ATR = 2.2
NFI_COOLDOWN_BARS = 6

# Signals are anchored to these timeframes; faster charts get projected 15m signals.
NFI_SIGNAL_TIMEFRAMES: tuple[str, ...] = ("15m", "1h")
NFI_MICRO_TIMEFRAMES: tuple[str, ...] = ("1m", "3m", "5m", "10m")


# ---------------------------------------------------------------------------
# Causal indicator primitives (each output[t] depends only on inputs[0..t])
# ---------------------------------------------------------------------------


def _ema(arr: np.ndarray, length: int) -> np.ndarray:
    n = len(arr)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    alpha = 2.0 / (max(1, int(length)) + 1.0)
    prev = float(arr[0])
    out[0] = prev
    for i in range(1, n):
        prev = alpha * float(arr[i]) + (1.0 - alpha) * prev
        out[i] = prev
    return out


def _rma(arr: np.ndarray, length: int) -> np.ndarray:
    n = len(arr)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    alpha = 1.0 / max(1, int(length))
    prev = float(arr[0])
    out[0] = prev
    for i in range(1, n):
        prev = alpha * float(arr[i]) + (1.0 - alpha) * prev
        out[i] = prev
    return out


def _rolling_mean(arr: np.ndarray, length: int) -> np.ndarray:
    n = len(arr)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    csum = np.cumsum(np.asarray(arr, dtype=np.float64))
    L = max(1, int(length))
    idx = np.arange(n)
    s = np.maximum(0, idx - L + 1)
    prev = np.where(s > 0, csum[np.maximum(s - 1, 0)], 0.0)
    out[:] = (csum - prev) / (idx - s + 1).astype(np.float64)  # same per-element ops as the former loop
    return out


def _windows(arr: np.ndarray, length: int) -> tuple[np.ndarray, int]:
    """Full trailing windows [i-length+1 .. i] for i >= length-1 (a zero-copy view), plus the expanding-prefix size."""
    a = np.ascontiguousarray(arr, dtype=np.float64)
    L = max(1, int(length))
    if len(a) < L:
        return np.empty((0, L)), len(a)
    return np.lib.stride_tricks.sliding_window_view(a, L), L - 1


def _rolling_std(arr: np.ndarray, length: int) -> np.ndarray:
    """Population std of the trailing window (expanding at the start, 0 for one element). Vectorized; bit-identical
    to the per-bar `np.std` loop it replaces (same reduction order per window)."""
    n = len(arr)
    out = np.zeros(n, dtype=np.float64)
    w, pre = _windows(arr, length)
    a = np.ascontiguousarray(arr, dtype=np.float64)
    for i in range(min(pre, n)):
        out[i] = float(np.std(a[: i + 1])) if i >= 1 else 0.0
    if len(w):
        out[pre:] = np.std(w, axis=-1) if w.shape[1] >= 2 else 0.0
    return out


def _rolling_max(arr: np.ndarray, length: int) -> np.ndarray:
    n = len(arr)
    out = np.empty(n, dtype=np.float64)
    w, pre = _windows(arr, length)
    a = np.ascontiguousarray(arr, dtype=np.float64)
    for i in range(min(pre, n)):
        out[i] = float(np.max(a[: i + 1]))
    if len(w):
        out[pre:] = np.max(w, axis=-1)
    return out


def _rolling_min(arr: np.ndarray, length: int) -> np.ndarray:
    n = len(arr)
    out = np.empty(n, dtype=np.float64)
    w, pre = _windows(arr, length)
    a = np.ascontiguousarray(arr, dtype=np.float64)
    for i in range(min(pre, n)):
        out[i] = float(np.min(a[: i + 1]))
    if len(w):
        out[pre:] = np.min(w, axis=-1)
    return out


def _rsi(closes: np.ndarray, length: int) -> np.ndarray:
    n = len(closes)
    out = np.full(n, 50.0, dtype=np.float64)
    if n < 2:
        return out
    diff = np.diff(closes, prepend=closes[0])
    gains = np.where(diff > 0.0, diff, 0.0)
    losses = np.where(diff < 0.0, -diff, 0.0)
    ag = _rma(gains, length)
    al = _rma(losses, length)
    for i in range(1, n):
        if al[i] <= 1e-12:
            out[i] = 100.0 if ag[i] > 1e-12 else 50.0
        else:
            out[i] = 100.0 - 100.0 / (1.0 + ag[i] / al[i])
    return out


def _atr_adx_di(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, length: int = 14) -> tuple[np.ndarray, ...]:
    n = len(closes)
    tr = np.empty(n, dtype=np.float64)
    pdm = np.zeros(n, dtype=np.float64)
    mdm = np.zeros(n, dtype=np.float64)
    if n == 0:
        e = np.empty(0, dtype=np.float64)
        return e, e, e, e
    tr[0] = max(float(highs[0] - lows[0]), abs(float(closes[0])) * 1e-5, 1e-12)
    for i in range(1, n):
        tr[i] = max(
            float(highs[i] - lows[i]),
            abs(float(highs[i] - closes[i - 1])),
            abs(float(lows[i] - closes[i - 1])),
            1e-12,
        )
        up = float(highs[i] - highs[i - 1])
        dn = float(lows[i - 1] - lows[i])
        if up > dn and up > 0.0:
            pdm[i] = up
        if dn > up and dn > 0.0:
            mdm[i] = dn
    atr = np.maximum(_rma(tr, length), np.maximum(np.abs(closes) * 1e-6, 1e-12))
    pdi = 100.0 * _rma(pdm, length) / atr
    mdi = 100.0 * _rma(mdm, length) / atr
    den = pdi + mdi
    dx = np.where(den > 1e-9, 100.0 * np.abs(pdi - mdi) / np.maximum(den, 1e-9), 0.0)
    adx = _rma(dx, length)
    return atr, adx, pdi, mdi


def _kama(closes: np.ndarray, length: int = 21, fast: int = 2, slow: int = 30) -> np.ndarray:
    n = len(closes)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    fast_sc = 2.0 / (fast + 1.0)
    slow_sc = 2.0 / (slow + 1.0)
    out[0] = float(closes[0])
    for i in range(1, n):
        s = max(0, i - length)
        change = abs(float(closes[i] - closes[s]))
        vol = float(np.sum(np.abs(np.diff(closes[s : i + 1])))) if i - s >= 1 else 0.0
        er = change / vol if vol > 1e-12 else 0.0
        sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2
        out[i] = out[i - 1] + sc * (float(closes[i]) - out[i - 1])
    return out


def _ssl(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, length: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stateful SSL channel: `dir=+1` when close > SMA(high), `-1` when close < SMA(low), else hold."""
    sma_h = _rolling_mean(highs, length)
    sma_l = _rolling_mean(lows, length)
    n = len(closes)
    d = np.zeros(n, dtype=np.int8)
    state = 0
    for i in range(n):
        c = float(closes[i])
        if c > float(sma_h[i]):
            state = 1
        elif c < float(sma_l[i]):
            state = -1
        d[i] = state
    return d, sma_h, sma_l


def _williams_r(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, length: int = 14) -> np.ndarray:
    hh = _rolling_max(highs, length)
    ll = _rolling_min(lows, length)
    rng = np.maximum(hh - ll, 1e-12)
    return -100.0 * (hh - closes) / rng


def _prior_day_high_low(times: np.ndarray, highs: np.ndarray, lows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Causal previous-UTC-day high/low (`NaN` until one full prior day exists)."""
    n = len(times)
    pdh = np.full(n, np.nan, dtype=np.float64)
    pdl = np.full(n, np.nan, dtype=np.float64)
    cur_day = None
    day_hi = -math.inf
    day_lo = math.inf
    prev_hi = math.nan
    prev_lo = math.nan
    for i in range(n):
        d = int(times[i]) // 86400
        if cur_day is None:
            cur_day = d
        elif d != cur_day:
            prev_hi, prev_lo = day_hi, day_lo
            day_hi, day_lo = -math.inf, math.inf
            cur_day = d
        day_hi = max(day_hi, float(highs[i]))
        day_lo = min(day_lo, float(lows[i]))
        pdh[i] = prev_hi
        pdl[i] = prev_lo
    return pdh, pdl


def timeframe_seconds(tf: str) -> int:
    t = str(tf or "15m").strip().lower()
    table = {"1m": 60, "3m": 180, "5m": 300, "10m": 600, "15m": 900, "30m": 1800, "1h": 3600, "2h": 7200, "4h": 14400, "1d": 86400}
    return table.get(t, 900)


# ---------------------------------------------------------------------------
# Informative higher timeframes (1h / 4h) — strictly closed HTF bars only
# ---------------------------------------------------------------------------


def _resample_closed_htf(
    times: np.ndarray,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    tf_sec: int,
    htf_sec: int,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """
    Aggregates entry bars into HTF buckets and returns `(htf_ohlc, map_idx)` where `map_idx[i]` is the
    index of the most recent HTF bar that had FULLY closed by the close of entry bar `i` (`-1` if none).
    """
    n = len(times)
    if htf_sec <= tf_sec:
        idx = np.arange(n, dtype=np.int64)
        return {"close": closes.copy(), "high": highs.copy(), "low": lows.copy(), "open": opens.copy()}, idx

    buckets = (times // htf_sec).astype(np.int64)
    h_open: list[float] = []
    h_high: list[float] = []
    h_low: list[float] = []
    h_close: list[float] = []
    map_idx = np.full(n, -1, dtype=np.int64)
    cur_b = None
    last_closed = -1
    for i in range(n):
        b = int(buckets[i])
        if cur_b is None or b != cur_b:
            h_open.append(float(opens[i]))
            h_high.append(float(highs[i]))
            h_low.append(float(lows[i]))
            h_close.append(float(closes[i]))
            cur_b = b
        else:
            h_high[-1] = max(h_high[-1], float(highs[i]))
            h_low[-1] = min(h_low[-1], float(lows[i]))
            h_close[-1] = float(closes[i])
        if (int(times[i]) + tf_sec) >= (b + 1) * htf_sec:
            last_closed = len(h_close) - 1
        map_idx[i] = last_closed
    return (
        {
            "open": np.asarray(h_open, dtype=np.float64),
            "high": np.asarray(h_high, dtype=np.float64),
            "low": np.asarray(h_low, dtype=np.float64),
            "close": np.asarray(h_close, dtype=np.float64),
        },
        map_idx,
    )


def _map_provided_htf(
    times: np.ndarray, tf_sec: int, htf_bars: Sequence[dict[str, Any]], htf_sec: int
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    rows = sorted(
        (b for b in htf_bars if not b.get("synthetic")),
        key=lambda b: int(b.get("time", 0)),
    )
    h_t = np.array([int(b.get("time", 0)) for b in rows], dtype=np.int64)
    htf = {
        "open": np.array([float(b.get("open", b.get("close", 0.0))) for b in rows], dtype=np.float64),
        "high": np.array([float(b.get("high", b.get("close", 0.0))) for b in rows], dtype=np.float64),
        "low": np.array([float(b.get("low", b.get("close", 0.0))) for b in rows], dtype=np.float64),
        "close": np.array([float(b.get("close", 0.0)) for b in rows], dtype=np.float64),
    }
    close_ts = h_t + htf_sec
    entry_close = times + tf_sec
    # count of HTF bars with close_ts <= entry_close  -> index = count - 1
    map_idx = np.searchsorted(close_ts, entry_close, side="right").astype(np.int64) - 1
    return htf, map_idx


def _htf_pack(htf: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    c = htf["close"]
    if len(c) == 0:
        z = np.empty(0, dtype=np.float64)
        return {"close": z, "ema50": z, "ema200": z, "ssl": np.empty(0, dtype=np.int8), "rsi14": z, "ewo": z, "roc4": z, "swing_high": z, "swing_low": z}
    atr, _, _, _ = _atr_adx_di(htf["high"], htf["low"], c, 14)
    ssl_d, _, _ = _ssl(htf["high"], htf["low"], c, 10)
    roc4 = np.zeros(len(c), dtype=np.float64)
    for i in range(4, len(c)):
        roc4[i] = (c[i] / max(c[i - 4], 1e-12) - 1.0) * 100.0
    return {
        "close": c,
        "ema50": _ema(c, 50),
        "ema200": _ema(c, 200),
        "ssl": ssl_d,
        "rsi14": _rsi(c, 14),
        "ewo": (_ema(c, 5) - _ema(c, 35)) / np.maximum(atr, 1e-12),
        "roc4": roc4,
        "swing_high": _rolling_max(htf["high"], 12),
        "swing_low": _rolling_min(htf["low"], 12),
    }


def _project(pack: dict[str, np.ndarray], map_idx: np.ndarray, key: str, fill: float = np.nan) -> np.ndarray:
    src = pack[key]
    out = np.full(len(map_idx), fill, dtype=np.float64)
    ok = map_idx >= 0
    if len(src):
        out[ok] = src[np.clip(map_idx[ok], 0, len(src) - 1)]
    return out


# ---------------------------------------------------------------------------
# Main vectorized computation
# ---------------------------------------------------------------------------


def compute_nfi_freqcore_arrays(
    times: np.ndarray,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    volumes: np.ndarray,
    *,
    tf_sec: int = 900,
    roundtrip_cost_px_arr: Optional[np.ndarray] = None,
    htf_bars: Optional[dict[str, Sequence[dict[str, Any]]]] = None,
    cooldown_bars: int = NFI_COOLDOWN_BARS,
    band_buffer_atr: Optional[float] = None,
    retired_override: Optional[frozenset[int]] = None,
    confluence: Optional[bool] = None,
) -> dict[str, np.ndarray]:
    """
    `confluence`: weighted-confluence rule (app/quant/nfi_confluence.py) — PUMP / DUMP / retired tags still block,
    CHOP / FEE / COOLDOWN only lower a 100-point score and a candidate scoring >= 55 is emitted. `None` follows the
    runtime switch (ON only while the forward shadow verdict is PROMOTE).
    Computes all `nfi_*` indicator, guard, condition and signal arrays on closed candles.
    `retired_override`: signal types to drop for this call only (default: `settings.nfi_retired_tags`); an empty
    set lets every candidate get its guard mask (used to study what the guards block).
    `htf_bars` may carry real `{"1h": [...], "4h": [...]}` candles; otherwise HTF bars are resampled
    from the entry series (closed buckets only).
    `band_buffer_atr`: Bollinger-band proximity for the Pump/Dump guards. `None` = spec rule
    (`close > BB_upper * 0.996` / `close < BB_lower * 1.004`, a fixed 0.4% buffer); a float uses an
    ATR-scaled buffer (`close > BB_upper - k*ATR` / `close < BB_lower + k*ATR`).
    """
    times = np.asarray(times, dtype=np.int64)
    opens = np.asarray(opens, dtype=np.float64)
    highs = np.asarray(highs, dtype=np.float64)
    lows = np.asarray(lows, dtype=np.float64)
    closes = np.asarray(closes, dtype=np.float64)
    volumes = np.maximum(np.asarray(volumes, dtype=np.float64), 1e-9)
    n = len(closes)

    atr, adx, pdi, mdi = _atr_adx_di(highs, lows, closes, 14)
    ema12 = _ema(closes, 12)
    ema21 = _ema(closes, 21)
    ema50 = _ema(closes, 50)
    ema100 = _ema(closes, 100)
    ema200 = _ema(closes, 200)
    kama21 = _kama(closes, 21)
    ssl10_d, ssl10_h, ssl10_l = _ssl(highs, lows, closes, 10)
    ssl20_d, _, _ = _ssl(highs, lows, closes, 20)
    rsi4 = _rsi(closes, 4)
    rsi14 = _rsi(closes, 14)
    rsi20 = _rsi(closes, 20)
    ewo = (_ema(closes, 5) - _ema(closes, 35)) / np.maximum(atr, 1e-12)
    wr14 = _williams_r(highs, lows, closes, 14)
    bb_mid = _rolling_mean(closes, 20)
    bb_sd = _rolling_std(closes, 20)
    bb_up = bb_mid + 2.0 * bb_sd
    bb_lo = bb_mid - 2.0 * bb_sd
    bb_width = (bb_up - bb_lo) / np.maximum(np.abs(bb_mid), 1e-12)
    rvol = np.ones(n, dtype=np.float64)
    for i in range(1, n):
        base = float(np.mean(volumes[max(0, i - 20) : i]))
        rvol[i] = min(10.0, float(volumes[i]) / max(base, 1e-12))
    hh12 = _rolling_max(highs, 12)
    ll12 = _rolling_min(lows, 12)
    pdh, pdl = _prior_day_high_low(times, highs, lows)
    cost = (
        np.asarray(roundtrip_cost_px_arr, dtype=np.float64)
        if roundtrip_cost_px_arr is not None and len(roundtrip_cost_px_arr) == n
        else np.zeros(n, dtype=np.float64)
    )

    # ---- Informative HTF (1h / 4h) ----
    htf_cols: dict[str, np.ndarray] = {}
    htf_counts: dict[str, np.ndarray] = {}
    for label, h_sec in (("h1", 3600), ("h4", 14400)):
        provided = (htf_bars or {}).get("1h" if label == "h1" else "4h")
        if provided and len(provided) >= 30 and h_sec > tf_sec:
            h_ohlc, m_idx = _map_provided_htf(times, tf_sec, provided, h_sec)
        else:
            h_ohlc, m_idx = _resample_closed_htf(times, opens, highs, lows, closes, tf_sec, h_sec)
        pack = _htf_pack(h_ohlc)
        for key in ("close", "ema50", "ema200", "rsi14", "ewo", "roc4", "swing_high", "swing_low"):
            htf_cols[f"{label}_{key}"] = _project(pack, m_idx, key)
        htf_cols[f"{label}_ssl"] = _project({"ssl": pack["ssl"].astype(np.float64)}, m_idx, "ssl", fill=0.0)
        htf_counts[label] = (m_idx + 1).astype(np.float64)

    # Fallback to entry-TF proxies wherever HTF history is too short to be meaningful (< 30 closed HTF bars)
    warm_h1 = htf_counts["h1"] >= 30
    warm_h4 = htf_counts["h4"] >= 30
    h1_close = np.where(warm_h1, htf_cols["h1_close"], closes)
    h1_ema200 = np.where(warm_h1, htf_cols["h1_ema200"], ema200)
    h1_ssl = np.where(warm_h1, htf_cols["h1_ssl"], ssl20_d.astype(np.float64))
    h1_rsi = np.where(warm_h1, htf_cols["h1_rsi14"], rsi20)
    h4_close = np.where(warm_h4, htf_cols["h4_close"], h1_close)
    h4_ema200 = np.where(warm_h4, htf_cols["h4_ema200"], h1_ema200)
    h4_ssl = np.where(warm_h4, htf_cols["h4_ssl"], h1_ssl)
    h4_ewo = np.where(warm_h4, htf_cols["h4_ewo"], ewo)
    htf_res = np.where(np.isfinite(htf_cols["h1_swing_high"]), htf_cols["h1_swing_high"], np.nan)
    htf_sup = np.where(np.isfinite(htf_cols["h1_swing_low"]), htf_cols["h1_swing_low"], np.nan)

    # ---- Global safety guards ----
    pump_veto = np.zeros(n, dtype=bool)
    dump_veto = np.zeros(n, dtype=bool)
    chop_veto = np.zeros(n, dtype=bool)
    fee_veto = np.zeros(n, dtype=bool)
    for i in range(n):
        a = float(atr[i])
        c = float(closes[i])
        rng = float(hh12[i] - ll12[i])
        pos = (c - float(ll12[i])) / rng if rng > 1e-12 else 0.5
        c6 = float(closes[max(0, i - 6)])
        near_res = False
        for lvl in (pdh[i], htf_res[i]):
            if math.isfinite(lvl) and 0.0 <= float(lvl) - c <= 0.35 * a:
                near_res = True
        near_sup = False
        for lvl in (pdl[i], htf_sup[i]):
            if math.isfinite(lvl) and 0.0 <= c - float(lvl) <= 0.35 * a:
                near_sup = True
        pump_veto[i] = (
            (rng > 3.2 * a and pos > 0.78)
            or float(rsi14[i]) > 65.0
            or (c > float(bb_up[i]) * 0.996 if band_buffer_atr is None else c > float(bb_up[i]) - band_buffer_atr * a)
            or near_res
            or (c - c6) > 2.6 * a
        )
        dump_veto[i] = (
            (rng > 3.2 * a and pos < 0.22)
            or float(rsi14[i]) < 35.0
            or (c < float(bb_lo[i]) * 1.004 if band_buffer_atr is None else c < float(bb_lo[i]) + band_buffer_atr * a)
            or near_sup
            or (c6 - c) > 2.6 * a
        )
        bbw_contracting = i >= 5 and float(bb_width[i]) < float(bb_width[i - 5])
        chop_veto[i] = float(adx[i]) < 18.0 and bbw_contracting and float(rvol[i]) < 0.85
        fee_veto[i] = float(cost[i]) > 0.0 and 2.0 * a < 4.0 * float(cost[i])

    # ---- Raw tag conditions ----
    cond_l1 = np.zeros(n, dtype=bool)
    cond_l2 = np.zeros(n, dtype=bool)
    cond_s1 = np.zeros(n, dtype=bool)
    cond_s2 = np.zeros(n, dtype=bool)
    l2_level = np.maximum(kama21, ssl10_h)
    s2_level = np.minimum(kama21, ssl10_l)
    for t in range(4, n):
        a = float(atr[t])
        c = float(closes[t])
        o = float(opens[t])
        body = c - o

        macro_long = (
            float(h1_close[t]) > float(h1_ema200[t])
            and float(h1_ssl[t]) > 0
            and (float(h4_close[t]) > float(h4_ema200[t]) or float(h4_ewo[t]) > 0.25)
            and float(h1_rsi[t]) > 48.0
        )
        macro_short = (
            float(h1_close[t]) < float(h1_ema200[t])
            and float(h1_ssl[t]) < 0
            and (float(h4_close[t]) < float(h4_ema200[t]) or float(h4_ewo[t]) < -0.25)
            and float(h1_rsi[t]) < 52.0
        )

        if macro_long:
            dip = False
            for k in (1, 2, 3):
                j = t - k
                zone_touch = float(lows[j]) <= float(ema21[j]) and float(lows[j]) >= float(ema50[j]) - 0.25 * float(atr[j])
                if float(rsi4[j]) < 30.0 or float(wr14[j]) < -78.0 or (zone_touch and float(rsi20[j]) >= 46.0):
                    dip = True
                    break
            trig = (
                body >= 0.30 * a
                and float(rsi4[t]) >= 30.0
                and float(rsi4[t]) - float(rsi4[t - 1]) >= 6.0
                and c > float(ema12[t])
                and float(ewo[t]) > -0.4
            )
            cond_l1[t] = dip and trig

        if macro_short:
            rally = False
            for k in (1, 2, 3):
                j = t - k
                zone_touch = float(highs[j]) >= float(ema21[j]) and float(highs[j]) <= float(ema50[j]) + 0.25 * float(atr[j])
                if float(rsi4[j]) > 70.0 or float(wr14[j]) > -22.0 or (zone_touch and float(rsi20[j]) <= 54.0):
                    rally = True
                    break
            trig = (
                -body >= 0.30 * a
                and float(rsi4[t]) <= 70.0
                and float(rsi4[t - 1]) - float(rsi4[t]) >= 6.0
                and c < float(ema12[t])
                and float(ewo[t]) < 0.4
            )
            cond_s1[t] = rally and trig

        long_align = (
            float(h1_ssl[t]) > 0
            and float(h4_ssl[t]) > 0
            and float(ema21[t]) > float(ema50[t]) > float(ema200[t])
            and float(adx[t]) >= 22.0
            and float(adx[t]) > float(adx[t - 1])
            and float(pdi[t]) > float(mdi[t])
        )
        if long_align:
            cross = c > float(l2_level[t]) and float(closes[t - 1]) <= float(l2_level[t - 1])
            cond_l2[t] = (
                cross
                and (c - float(ema21[t])) <= 1.15 * a
                and 50.0 <= float(rsi14[t]) <= 64.0
                and float(rvol[t]) >= 1.20
            )

        short_align = (
            float(h1_ssl[t]) < 0
            and float(h4_ssl[t]) < 0
            and float(ema21[t]) < float(ema50[t]) < float(ema200[t])
            and float(adx[t]) >= 22.0
            and float(adx[t]) > float(adx[t - 1])
            and float(mdi[t]) > float(pdi[t])
        )
        if short_align:
            cross = c < float(s2_level[t]) and float(closes[t - 1]) >= float(s2_level[t - 1])
            cond_s2[t] = (
                cross
                and (float(ema21[t]) - c) <= 1.15 * a
                and 36.0 <= float(rsi14[t]) <= 50.0
                and float(rvol[t]) >= 1.20
            )

    # ---- Transition-only emission + guards + per-series CooldownPeriod ----
    sig_tag = np.zeros(n, dtype=np.int8)
    sig_dir = np.zeros(n, dtype=np.int8)
    veto_mask = np.zeros(n, dtype=np.int16)
    score = np.zeros(n, dtype=np.float64)
    sl_dist = np.zeros(n, dtype=np.float64)
    conf_score = np.zeros(n, dtype=np.float64)
    last_sig = -10_000
    retired = retired_tags() if retired_override is None else retired_override
    from app.quant import nfi_confluence as _nc

    use_conf = _nc.is_active() if confluence is None else bool(confluence)
    for t in range(1, n):
        fired: list[int] = []
        if cond_l1[t] and not cond_l1[t - 1]:
            fired.append(TAG_L1)
        if cond_l2[t] and not cond_l2[t - 1]:
            fired.append(TAG_L2)
        if cond_s1[t] and not cond_s1[t - 1]:
            fired.append(TAG_S1)
        if cond_s2[t] and not cond_s2[t - 1]:
            fired.append(TAG_S2)
        if retired:
            fired = [f for f in fired if f not in retired]
        if not fired:
            continue
        tag = fired[0]  # priority: L1 > L2 > S1 > S2 (macro guards make long/short mutually exclusive)
        d = 1 if tag > 0 else -1
        mask = 0
        if d == 1 and pump_veto[t]:
            mask |= VETO_PUMP
        if d == -1 and dump_veto[t]:
            mask |= VETO_DUMP
        if chop_veto[t]:
            mask |= VETO_CHOP
        if fee_veto[t]:
            mask |= VETO_FEE
        if (t - last_sig) < int(cooldown_bars):
            mask |= VETO_COOLDOWN
        veto_mask[t] = mask
        if mask:
            cs = _nc.score(_nc.guards_from_mask(mask)) if use_conf else None
            if cs is None or cs < _nc.TAKE_AT:
                continue
            conf_score[t] = float(cs)  # emitted by the confluence rule despite soft guards

        a = float(atr[t])
        c = float(closes[t])
        if d == 1:
            swing = float(np.min(lows[max(0, t - 5) : t + 1]))
            raw = (c - swing) + NFI_SL_SWING_PAD_ATR * a
        else:
            swing = float(np.max(highs[max(0, t - 5) : t + 1]))
            raw = (swing - c) + NFI_SL_SWING_PAD_ATR * a
        sl_dist[t] = min(max(raw, NFI_SL_MIN_ATR * a), NFI_SL_MAX_ATR * a)

        if abs(tag) == 1:
            hook = abs(float(rsi4[t]) - float(rsi4[t - 1]))
            bonus = min(14.0, max(0.0, hook - 6.0) * 0.35 + max(0.0, d * float(ewo[t])) * 2.0 + max(0.0, float(rvol[t]) - 1.0) * 4.0)
            base = 74.0
        else:
            bonus = min(16.0, max(0.0, float(adx[t]) - 22.0) * 0.45 + max(0.0, float(rvol[t]) - 1.2) * 6.0)
            base = 70.0
        if bool(warm_h1[t]) and bool(warm_h4[t]):
            bonus += 3.0
        score[t] = round(min(93.0, max(60.0, base + bonus)), 2)
        sig_tag[t] = tag
        sig_dir[t] = d
        last_sig = t

    return {
        "nfi_atr14": atr,
        "nfi_adx14": adx,
        "nfi_plus_di": pdi,
        "nfi_minus_di": mdi,
        "nfi_ema12": ema12,
        "nfi_ema21": ema21,
        "nfi_ema50": ema50,
        "nfi_ema100": ema100,
        "nfi_ema200": ema200,
        "nfi_kama21": kama21,
        "nfi_ssl10_dir": ssl10_d.astype(np.float64),
        "nfi_ssl20_dir": ssl20_d.astype(np.float64),
        "nfi_ssl10_up": ssl10_h,
        "nfi_ssl10_dn": ssl10_l,
        "nfi_rsi4": rsi4,
        "nfi_rsi14": rsi14,
        "nfi_rsi20": rsi20,
        "nfi_ewo": ewo,
        "nfi_williams_r": wr14,
        "nfi_bb_upper": bb_up,
        "nfi_bb_lower": bb_lo,
        "nfi_bb_width": bb_width,
        "nfi_rvol": rvol,
        "nfi_h1_close": h1_close,
        "nfi_h1_ema200": h1_ema200,
        "nfi_h1_ssl": h1_ssl,
        "nfi_h1_rsi14": h1_rsi,
        "nfi_h1_ema50": np.where(warm_h1, htf_cols["h1_ema50"], ema50),
        "nfi_h1_roc4": np.where(warm_h1, htf_cols["h1_roc4"], 0.0),
        "nfi_h4_close": h4_close,
        "nfi_h4_ema200": h4_ema200,
        "nfi_h4_ssl": h4_ssl,
        "nfi_h4_ewo": h4_ewo,
        "nfi_htf_warm": (warm_h1 & warm_h4).astype(np.float64),
        "nfi_pump_veto": pump_veto,
        "nfi_dump_veto": dump_veto,
        "nfi_chop_veto": chop_veto,
        "nfi_cond_l1": cond_l1,
        "nfi_cond_l2": cond_l2,
        "nfi_cond_s1": cond_s1,
        "nfi_cond_s2": cond_s2,
        "nfi_veto_mask": veto_mask,
        "nfi_signal_tag": sig_tag,
        "nfi_signal_dir": sig_dir,
        "nfi_score": score,
        "nfi_sl_dist": sl_dist,
        "nfi_conf_score": conf_score,
    }


def resample_closed_candles(
    candles: Sequence[dict[str, Any]], src_sec: int, dst_sec: int
) -> list[dict[str, Any]]:
    """Aggregates closed `src_sec` candles into COMPLETE `dst_sec` buckets only (partial buckets dropped)."""
    if dst_sec <= src_sec:
        return list(candles)
    per_bucket = max(1, dst_sec // max(1, src_sec))
    out: list[dict[str, Any]] = []
    cur: Optional[dict[str, Any]] = None
    cur_b: Optional[int] = None
    count = 0
    for c in candles:
        if c.get("synthetic"):
            continue
        t = int(c.get("time", 0))
        b = t // dst_sec
        if cur_b is None or b != cur_b:
            if cur is not None and count >= per_bucket:
                out.append(cur)
            cur_b = b
            count = 0
            cur = {
                "time": b * dst_sec,
                "open": float(c.get("open", c.get("close", 0.0))),
                "high": float(c.get("high", c.get("close", 0.0))),
                "low": float(c.get("low", c.get("close", 0.0))),
                "close": float(c.get("close", 0.0)),
                "volume": float(c.get("volume", 0.0) or 0.0),
                "taker_buy_vol": float(c.get("taker_buy_vol", c.get("taker_buy_base_vol", 0.0)) or 0.0),
                "synthetic": False,
            }
        else:
            assert cur is not None
            cur["high"] = max(cur["high"], float(c.get("high", c.get("close", 0.0))))
            cur["low"] = min(cur["low"], float(c.get("low", c.get("close", 0.0))))
            cur["close"] = float(c.get("close", 0.0))
            cur["volume"] += float(c.get("volume", 0.0) or 0.0)
            cur["taker_buy_vol"] += float(c.get("taker_buy_vol", c.get("taker_buy_base_vol", 0.0)) or 0.0)
        count += 1
    if cur is not None and count >= per_bucket:
        out.append(cur)
    return out


def compute_nfi_from_candles(
    candles: Sequence[dict[str, Any]],
    *,
    timeframe: str = "15m",
    roundtrip_cost_px: Optional[float] = None,
    htf_bars: Optional[dict[str, Sequence[dict[str, Any]]]] = None,
    band_buffer_atr: Optional[float] = None,
    retired_override: Optional[frozenset[int]] = None,
    confluence: Optional[bool] = None,
) -> dict[str, np.ndarray]:
    rows = [c for c in candles if not c.get("synthetic")]
    t = np.array([int(c.get("time", 0)) for c in rows], dtype=np.int64)
    o = np.array([float(c.get("open", c.get("close", 0.0))) for c in rows], dtype=np.float64)
    h = np.array([float(c.get("high", c.get("close", 0.0))) for c in rows], dtype=np.float64)
    lo = np.array([float(c.get("low", c.get("close", 0.0))) for c in rows], dtype=np.float64)
    cl = np.array([float(c.get("close", 0.0)) for c in rows], dtype=np.float64)
    v = np.array([float(c.get("volume", 1.0) or 1.0) for c in rows], dtype=np.float64)
    cost = None if roundtrip_cost_px is None else np.full(len(rows), float(roundtrip_cost_px), dtype=np.float64)
    out = compute_nfi_freqcore_arrays(
        t, o, h, lo, cl, v, tf_sec=timeframe_seconds(timeframe), roundtrip_cost_px_arr=cost, htf_bars=htf_bars,
        band_buffer_atr=band_buffer_atr, retired_override=retired_override, confluence=confluence,
    )
    out["times"] = t
    out["opens"] = o
    out["highs"] = h
    out["lows"] = lo
    out["closes"] = cl
    return out


# ---------------------------------------------------------------------------
# Per-bar evaluation (drop-in for the legacy primary alpha)
# ---------------------------------------------------------------------------


def is_btc_1h_crashing(btc_state: Optional[dict[str, Any]]) -> bool:
    """`BTC/USDT 1h ROC_4 < -1.8%` and `BTC 1h close < EMA_50` (`False` when state is unknown)."""
    if not btc_state:
        return False
    try:
        roc4 = float(btc_state.get("h1_roc4_pct", btc_state.get("roc4_1h_pct", 0.0)) or 0.0)
        close = float(btc_state.get("h1_close", btc_state.get("close", 0.0)) or 0.0)
        ema50 = float(btc_state.get("h1_ema50", btc_state.get("ema50_1h", 0.0)) or 0.0)
    except (TypeError, ValueError):
        return False
    return roc4 < -1.8 and close > 0.0 and ema50 > 0.0 and close < ema50


def build_nfi_explanation_tr(tag_name: str, arrs: dict[str, np.ndarray], idx: int) -> str:
    rsi4 = arrs["nfi_rsi4"]
    j0 = max(0, idx - 3)
    if tag_name == "NFI_L1_DIP_RECLAIM":
        lo = float(np.min(rsi4[j0:idx])) if idx > j0 else float(rsi4[idx])
        return f"1S/4S Yükseliş Trendi + RSI(4) {lo:.0f}➔{float(rsi4[idx]):.0f} Dönüşü + EWO & SSL Onaylı · Pump Kalkanı Temiz"
    if tag_name == "NFI_S1_RALLY_REJECT":
        hi = float(np.max(rsi4[j0:idx])) if idx > j0 else float(rsi4[idx])
        return f"1S/4S Düşüş Trendi + RSI(4) {hi:.0f}➔{float(rsi4[idx]):.0f} Reddi + SSL Negatif · Dip Satış Kalkanı Temiz"
    adx = float(arrs["nfi_adx14"][idx])
    if tag_name == "MULTIMA_L2_TREND_ALIGN":
        return f"1S/4S SSL Pozitif + EMA21>50>200 + ADX {adx:.0f}↑ + KAMA/SSL Üstü İlk Kapanış · Pump Kalkanı Temiz"
    return f"1S/4S SSL Negatif + EMA21<50<200 + ADX {adx:.0f}↑ + KAMA/SSL Altı İlk Kapanış · Dip Satış Kalkanı Temiz"


def evaluate_nfi_freqcore_at(
    idx: int,
    closes: np.ndarray,
    arrs: dict[str, np.ndarray],
    roundtrip_cost_px: float = 0.0,
    *,
    symbol: str = "",
    asset_class: str = "CRYPTO",
    btc_state: Optional[dict[str, Any]] = None,
) -> Optional[dict[str, Any]]:
    """
    Returns the NFI candidate that fired on the just-closed bar `idx` (same shape as the legacy primary
    alpha dict: `direction`, `dir_int`, `engine`, `sl_dist`, `tp1_dist`, `tp2_dist`, `base_score`, ...),
    or `None` when no tag transitioned on that bar or a guard vetoed it.
    """
    if "nfi_signal_tag" not in arrs or idx < 1 or idx >= len(arrs["nfi_signal_tag"]):
        return None
    tag = int(arrs["nfi_signal_tag"][idx])
    if tag == TAG_NONE:
        return None
    d = 1 if tag > 0 else -1
    tag_name = NFI_TAG_NAMES[tag]

    sym = str(symbol or "").upper()
    if d == 1 and asset_class == "CRYPTO" and sym and not sym.startswith("BTC/") and is_btc_1h_crashing(btc_state):
        return None

    a = max(float(arrs["nfi_atr14"][idx]), 1e-12)
    sl = float(arrs["nfi_sl_dist"][idx]) or NFI_SL_MIN_ATR * a
    rt = max(0.0, float(roundtrip_cost_px or 0.0))
    conf = float(arrs["nfi_conf_score"][idx]) if "nfi_conf_score" in arrs else 0.0
    if rt > 0.0 and 2.0 * a < 4.0 * rt and conf <= 0.0:
        return None  # (a confluence-admitted candidate already paid the FEE penalty in its score)
    tp1 = max(NFI_TP1_R * sl, 3.2 * rt)
    tp2 = max(NFI_TP2_R * sl, tp1 * 1.6)
    return {
        "direction": "BUY" if d == 1 else "SELL",
        "dir_int": d,
        "engine": tag_name,
        "nfi_tag": tag_name,
        "nfi_tag_label_tr": NFI_TAG_LABELS_TR[tag_name],
        "nfi_explain_tr": build_nfi_explanation_tr(tag_name, arrs, idx),
        "quant_regime": "TREND_EXPANSION",
        "quant_regime_tr": "NFI-X8 Trend Rejimi",
        "sl_dist": sl,
        "tp1_dist": tp1,
        "tp2_dist": tp2,
        "tp1_partial_pct": NFI_TP1_PARTIAL_PCT,
        "tp1_lock_r": NFI_TP1_LOCK_R,
        "trailing_atr_mult": NFI_TRAIL_ATR,
        "base_score": float(arrs["nfi_score"][idx]),
        "signal_engine_version": NFI_CORE_VERSION,
        "confluence_score": conf if conf > 0.0 else None,
        "confluence_note_tr": _confluence_note_tr(int(arrs["nfi_veto_mask"][idx]), conf) if conf > 0.0 else None,
    }


def _confluence_note_tr(mask: int, conf: float) -> str:
    from app.quant import nfi_confluence as _nc

    names = {"CHOP": "ölü bant", "FEE": "komisyon", "COOLDOWN": "bekleme"}
    pen = ", ".join(f"{names.get(g, g)} −{_nc.PENALTY.get(g, 0)}" for g in _nc.guards_from_mask(mask))
    return f"Puanlı onay {conf:.0f}/100 ({pen}) — eski sert kural bunu elerdi"



def nfi_minimal_roi_should_exit(profit_r: float, bars_held: int, rsi4_now: float, direction: int) -> bool:
    """
    Freqtrade-style time-based `minimal_roi` de-risk: once in profit, exit on an extreme RSI(4)
    reversal against the position, with the required profit shrinking as the trade ages.
    """
    if profit_r <= 0.0:
        return False
    req = 1.2 if bars_held < 8 else (0.6 if bars_held < 24 else 0.25)
    extreme = (rsi4_now >= 88.0) if direction == 1 else (rsi4_now <= 12.0)
    return extreme and profit_r >= req


# ---------------------------------------------------------------------------
# Freqtrade's 4 built-in protections (stateful, per bot)
# ---------------------------------------------------------------------------


@dataclass
class _PairProtState:
    last_entry_ts: float = -1e18
    stoploss_ts: list[float] = field(default_factory=list)
    lock_until_ts: float = -1e18
    recent_r: list[float] = field(default_factory=list)


class NfiProtectionBook:
    """
    `CooldownPeriod` (6 bars), `StoplossGuard` (2 SL in 48 bars -> lock 48 bars), `LowProfitPairs`
    (rolling 6-trade PF < 0.90 -> pause pair), `MaxDrawdownProtection` (daily DD > 3.5% -> only
    high-score `NFI_L1/S1` entries). Time is measured in bars of the caller's timeframe.
    """

    def __init__(
        self,
        *,
        cooldown_bars: int = NFI_COOLDOWN_BARS,
        sl_guard_trades: int = 2,
        sl_guard_lookback_bars: int = 48,
        sl_guard_lock_bars: int = 48,
        lpp_trades: int = 6,
        lpp_min_pf: float = 0.90,
        max_daily_dd_pct: float = 3.5,
        sniper_score: float = 78.0,
    ) -> None:
        self.cooldown_bars = int(cooldown_bars)
        self.sl_guard_trades = int(sl_guard_trades)
        self.sl_guard_lookback_bars = int(sl_guard_lookback_bars)
        self.sl_guard_lock_bars = int(sl_guard_lock_bars)
        self.lpp_trades = int(lpp_trades)
        self.lpp_min_pf = float(lpp_min_pf)
        self.max_daily_dd_pct = float(max_daily_dd_pct)
        self.sniper_score = float(sniper_score)
        self.pairs: dict[str, _PairProtState] = {}
        self.daily_dd_pct: float = 0.0
        self.stoploss_guard_activations: int = 0
        self.low_profit_pauses: int = 0
        self.blocked_counts: dict[str, int] = {}

    def _p(self, symbol: str) -> _PairProtState:
        key = str(symbol).upper()
        if key not in self.pairs:
            self.pairs[key] = _PairProtState()
        return self.pairs[key]

    @staticmethod
    def _rolling_pf(rs: list[float]) -> float:
        gp = sum(r for r in rs if r > 0.0)
        gl = -sum(r for r in rs if r < 0.0)
        if gl <= 1e-12:
            return 99.0 if gp > 0.0 else 1.0
        return gp / gl

    def update_daily_drawdown(self, dd_pct: float) -> None:
        self.daily_dd_pct = max(0.0, float(dd_pct))

    def check_entry(
        self, symbol: str, ts: float, tf_sec: int, *, tag: str = "", score: float = 0.0
    ) -> tuple[bool, str]:
        st = self._p(symbol)
        bar = max(1, int(tf_sec))
        reason = ""
        if ts < st.lock_until_ts:
            reason = "STOPLOSS_GUARD"
        elif (ts - st.last_entry_ts) < self.cooldown_bars * bar:
            reason = "COOLDOWN_PERIOD"
        elif len(st.recent_r) >= self.lpp_trades and self._rolling_pf(st.recent_r[-self.lpp_trades :]) < self.lpp_min_pf:
            reason = "LOW_PROFIT_PAIR"
        elif self.daily_dd_pct > self.max_daily_dd_pct and not (
            tag in ("NFI_L1_DIP_RECLAIM", "NFI_S1_RALLY_REJECT") and float(score) >= self.sniper_score
        ):
            reason = "MAX_DRAWDOWN_SNIPER_ONLY"
        if reason:
            self.blocked_counts[reason] = self.blocked_counts.get(reason, 0) + 1
            return False, reason
        return True, "OK"

    def record_entry(self, symbol: str, ts: float) -> None:
        self._p(symbol).last_entry_ts = float(ts)

    def record_exit(self, symbol: str, ts: float, tf_sec: int, *, realized_r: float, is_stoploss: bool) -> None:
        st = self._p(symbol)
        bar = max(1, int(tf_sec))
        st.recent_r.append(float(realized_r))
        if len(st.recent_r) > 50:
            st.recent_r = st.recent_r[-50:]
        if len(st.recent_r) >= self.lpp_trades and self._rolling_pf(st.recent_r[-self.lpp_trades :]) < self.lpp_min_pf:
            self.low_profit_pauses += 1
        if is_stoploss:
            st.stoploss_ts.append(float(ts))
            horizon = float(ts) - self.sl_guard_lookback_bars * bar
            st.stoploss_ts = [x for x in st.stoploss_ts if x >= horizon]
            if len(st.stoploss_ts) >= self.sl_guard_trades:
                st.lock_until_ts = float(ts) + self.sl_guard_lock_bars * bar
                st.stoploss_ts = []
                self.stoploss_guard_activations += 1

    def snapshot(self) -> dict[str, Any]:
        return {
            "engine": NFI_ENGINE_ID,
            "cooldown_bars": self.cooldown_bars,
            "stoploss_guard": {
                "trades": self.sl_guard_trades,
                "lookback_bars": self.sl_guard_lookback_bars,
                "lock_bars": self.sl_guard_lock_bars,
                "activations": self.stoploss_guard_activations,
            },
            "low_profit_pairs": {"trades": self.lpp_trades, "min_pf": self.lpp_min_pf, "pauses": self.low_profit_pauses},
            "max_drawdown": {"limit_pct": self.max_daily_dd_pct, "current_daily_dd_pct": round(self.daily_dd_pct, 3)},
            "blocked_counts": dict(self.blocked_counts),
        }


def is_stoploss_close_reason(reason: str) -> bool:
    r = str(reason or "").upper()
    return r in ("STOP_LOSS", "HALF_RISK_SL") or (r.endswith("STOP_LOSS") and "TRAIL" not in r)


__all__ = [
    "NFI_CORE_VERSION",
    "NFI_ENGINE_ID",
    "NFI_MICRO_TIMEFRAMES",
    "NFI_SIGNAL_TIMEFRAMES",
    "NFI_TAG_CODES",
    "NFI_TAG_LABELS_TR",
    "NFI_TAG_NAMES",
    "NfiProtectionBook",
    "VETO_LABELS_TR",
    "build_nfi_explanation_tr",
    "compute_nfi_freqcore_arrays",
    "compute_nfi_from_candles",
    "evaluate_nfi_freqcore_at",
    "is_btc_1h_crashing",
    "is_stoploss_close_reason",
    "nfi_minimal_roi_should_exit",
    "timeframe_seconds",
]
