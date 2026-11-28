"""Quant v5 shared entry-quality filters (single source of truth for walk-forward replay AND live engines).

Every helper here is pure NumPy (scalar- or array-friendly) so the vectorized validator
(`app.veteran.validator.run_vectorized_replay`) and the live engines (`crypto_engine`,
`forex_engine`, `gold_smc_engine`, `style_analyzers`) evaluate *identical* definitions.

Filter definitions (all distances are expressed in ATR(14) units of the entry timeframe):

1. Choppiness regime gate
   Block trend-following entries when ``CHOP(14) > 53.5`` UNLESS a confirmed volatility-squeeze
   release is active: ``squeeze_release`` (BB(20,2) was inside KC(20,1.5) in any of the prior
   5 bars and is no longer inside on the entry bar) AND ``volume_ratio >= 1.35``
   (volume / SMA20(volume); range-ratio proxy when the feed has no real volume).

2. Strict directional HTF alignment
   ``raw = tanh(0.45 * (price - EMA100) / ATR + 0.55 * (EMA_fast - EMA_slow) / ATR)`` — the exact
   definition used by ``QuantumMetaLearner.extract_live_features`` (EMA_fast/slow = 9/21 for SCALP,
   20/50 otherwise; ATR floored at max(ATR, 0.04% price, 4 pips)).
   Directional value = ``raw`` for BUY, ``-raw`` for SELL; entries need ``>= 0.20``.
   Additionally BUY needs price > EMA100 with a rising EMA100 (EMA100[t] > EMA100[t-5]);
   SELL needs price < EMA100 with a falling EMA100.

3. Anti-climax / value-zone entry
   Veto spike candles: ``(high - low) > 2.2 * ATR`` AND ``|close - EMA9| > 1.15 * ATR``.
   Require pullback proximity to at least ONE value area:
     * EMA9-EMA21 band: close within 0.85 ATR of the [min(EMA9,EMA21), max(EMA9,EMA21)] band;
     * session VWAP: ``|close - VWAP| <= 1.00 ATR``;
     * an unmitigated same-direction OB/FVG: close inside the zone or within 0.50 ATR of its edge.

Asset-class specializations (walk-forward parity with live engines):
   * CRYPTO: BB-in-KC squeeze compression/release in the last 6 bars, OR directional signed
     volume-delta (3-bar sum) > 0 together with relative volume >= 1.05.
   * COMMODITIES / INDICES: London/NY killzone 07:00-17:00 UTC boosts setups (trend-only entries
     allowed inside the killzone with ADX >= 25); outside it a recent liquidity sweep (prior
     20-bar swing high/low swept and reclaimed within the last 12 bars) or a same-direction
     displacement candle (body > 1.25 ATR within the last 6 bars) is mandatory.
   * FOREX: active liquidity hours 06:00-18:00 UTC; Asian rollover bars 21:00-04:00 UTC are blocked
     unless ADX >= 30 AND a 20-bar Donchian breakout is present; shoulder hours (04-06, 18-21 UTC)
     need ADX >= 25.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Iterable

import numpy as np
import pandas as pd

from app.indicators.pine import pine_atr, pine_ema, pine_session_vwap

# ── 1. Choppiness gate ────────────────────────────────────────────────────────
CHOP_MAX = 53.5
SQUEEZE_RELEASE_VOL_MIN = 1.35
# ── 2. HTF alignment ──────────────────────────────────────────────────────────
HTF_ALIGN_MIN = 0.20
MACRO_EMA_PERIOD = 100
MACRO_SLOPE_BARS = 5
# ── 3. Anti-climax / value zone ───────────────────────────────────────────────
CLIMAX_RANGE_ATR = 2.2
CLIMAX_EMA9_ATR = 1.15
VALUE_EMA_BAND_ATR = 0.85
VALUE_VWAP_ATR = 1.00
VALUE_OBFVG_ATR = 0.50
# ── Asset-class specializations ───────────────────────────────────────────────
CRYPTO_REL_VOL_MIN = 1.05
SQUEEZE_RECENT_BARS = 6
KILLZONE_START_UTC = 7
KILLZONE_END_UTC = 17
KILLZONE_TREND_ADX_MIN = 25.0
SWEEP_SWING_LOOKBACK = 20
SWEEP_RECENT_BARS = 12
DISPLACEMENT_BODY_ATR = 1.25
DISPLACEMENT_RECENT_BARS = 6
FX_ACTIVE_START_UTC = 6
FX_ACTIVE_END_UTC = 18
FX_ROLLOVER_START_UTC = 21
FX_ROLLOVER_END_UTC = 4
FX_ROLLOVER_ADX_MIN = 30.0
FX_SHOULDER_ADX_MIN = 25.0
DONCHIAN_BARS = 20

VETO_TEXT_TR = {
    "CHOP": "Yatay Piyasa Filtresi: CHOP {chop:.1f} > 53.5 (onaylı sıkışma kırılımı yok)",
    "HTF": "Üst Zaman Dilimi Uyumsuz: HTF uyumu {htf:+.2f} < +0.20 veya EMA100 eğimi ters",
    "CLIMAX": "Klimaks Mum Reddi: Bar aralığı {rng:.2f} ATR, EMA9 uzaklığı {dist:.2f} ATR (geç giriş)",
    "VALUE_ZONE": "Değer Bölgesi Dışı: EMA9-21 bandı / VWAP / OB-FVG yakınında geri çekilme yok",
    "CRYPTO_FLOW": "Kripto Akış Onayı Yok: BB/KC sıkışması veya pozitif hacim deltası (RV ≥ 1.05) eksik",
    "SMC_CONFIRM": "SMC Onayı Yok: Killzone dışı, likidite süpürmesi / displacement teyidi eksik",
    "FX_SESSION": "Düşük Likidite Seansı: {hour:02d}:00 UTC (Asya rollover/omuz saati, ADX kırılımı yok)",
}


# ═════════════════════════════════════════════════════════════════════════════
# Scalar / element-wise primitives (work for floats and NumPy arrays alike)
# ═════════════════════════════════════════════════════════════════════════════
def htf_alignment_raw(price: Any, e_macro: Any, e_fast: Any, e_slow: Any, atr_val: Any) -> Any:
    """Signed continuous HTF alignment (mirrors QuantumMetaLearner.extract_live_features)."""
    a = np.maximum(atr_val, 1e-9)
    return np.tanh(0.45 * (np.asarray(price) - e_macro) / a + 0.55 * (np.asarray(e_fast) - e_slow) / a)


def directional_htf_alignment(raw: Any, direction: str) -> Any:
    return raw if direction == "BUY" else -np.asarray(raw)


def htf_gate_ok(direction: str, price: float, e_macro: float, e_macro_prev: float, htf_dir: float) -> bool:
    """BUY only above a rising EMA100, SELL only below a falling one, directional alignment >= 0.20."""
    if direction == "BUY":
        return bool(htf_dir >= HTF_ALIGN_MIN and price > e_macro and e_macro > e_macro_prev)
    if direction == "SELL":
        return bool(htf_dir >= HTF_ALIGN_MIN and price < e_macro and e_macro < e_macro_prev)
    return False


def chop_gate_ok(chop: Any, squeeze_release: Any, volume_ratio: Any) -> Any:
    """True when the entry is allowed by the choppiness regime gate."""
    return (np.asarray(chop) <= CHOP_MAX) | (np.asarray(squeeze_release, dtype=bool) & (np.asarray(volume_ratio) >= SQUEEZE_RELEASE_VOL_MIN))


def is_climax_bar(high: Any, low: Any, close: Any, ema9: Any, atr_val: Any) -> Any:
    a = np.maximum(atr_val, 1e-9)
    return ((np.asarray(high) - low) > CLIMAX_RANGE_ATR * a) & (np.abs(np.asarray(close) - ema9) > CLIMAX_EMA9_ATR * a)


def value_zone_ok(close: Any, ema9: Any, ema21: Any, vwap: Any, atr_val: Any, zone_dist_atr: Any = np.inf) -> Any:
    """Pullback proximity to the EMA9-21 band, VWAP, or an unmitigated OB/FVG (ATR units)."""
    a = np.maximum(atr_val, 1e-9)
    c = np.asarray(close, dtype=float)
    band_lo = np.minimum(ema9, ema21)
    band_hi = np.maximum(ema9, ema21)
    band_gap = np.maximum(np.maximum(band_lo - c, c - band_hi), 0.0) / a
    near_band = band_gap <= VALUE_EMA_BAND_ATR
    near_vwap = np.abs(c - vwap) / a <= VALUE_VWAP_ATR
    near_zone = np.asarray(zone_dist_atr, dtype=float) <= VALUE_OBFVG_ATR
    return near_band | near_vwap | near_zone


def in_killzone(utc_hour: Any) -> Any:
    h = np.asarray(utc_hour)
    return (h >= KILLZONE_START_UTC) & (h < KILLZONE_END_UTC)


def forex_session_ok(utc_hour: Any, adx_val: Any, donchian_breakout: Any) -> Any:
    h = np.asarray(utc_hour)
    adx_a = np.asarray(adx_val, dtype=float)
    active = (h >= FX_ACTIVE_START_UTC) & (h < FX_ACTIVE_END_UTC)
    rollover = (h >= FX_ROLLOVER_START_UTC) | (h < FX_ROLLOVER_END_UTC)
    rollover_ok = rollover & (adx_a >= FX_ROLLOVER_ADX_MIN) & np.asarray(donchian_breakout, dtype=bool)
    shoulder_ok = (~active) & (~rollover) & (adx_a >= FX_SHOULDER_ADX_MIN)
    return active | rollover_ok | shoulder_ok


def crypto_flow_ok(squeeze_ctx: Any, dir_signed_delta: Any, rel_vol: Any) -> Any:
    return np.asarray(squeeze_ctx, dtype=bool) | ((np.asarray(dir_signed_delta) > 0.0) & (np.asarray(rel_vol) >= CRYPTO_REL_VOL_MIN))


def smc_confirm_ok(killzone: Any, sweep_or_disp: Any, adx_val: Any) -> Any:
    kz = np.asarray(killzone, dtype=bool)
    conf = np.asarray(sweep_or_disp, dtype=bool)
    return conf | (kz & (np.asarray(adx_val, dtype=float) >= KILLZONE_TREND_ADX_MIN))


# ═════════════════════════════════════════════════════════════════════════════
# Vectorized series builders (one pass per replay / live call)
# ═════════════════════════════════════════════════════════════════════════════
def _rolling_any(mask: np.ndarray, window: int) -> np.ndarray:
    if len(mask) == 0:
        return mask.astype(bool)
    return pd.Series(mask.astype(float)).rolling(window, min_periods=1).max().to_numpy() > 0.5


def squeeze_arrays(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(squeeze_on, squeeze_release, squeeze_ctx) per bar; matches indicators.detect_volatility_squeeze."""
    close = df["close"].astype(float)
    mid = close.rolling(20, min_periods=1).mean()
    std = close.rolling(20, min_periods=1).std().fillna(0.0)
    bb_u, bb_l = mid + 2.0 * std, mid - 2.0 * std
    kc_mid = pine_ema(close, 20)
    band = pine_atr(df, 20) * 1.5
    kc_u, kc_l = kc_mid + band, kc_mid - band
    on = ((bb_u < kc_u) & (bb_l > kc_l)).to_numpy(dtype=bool)
    prior5 = np.zeros_like(on)
    if len(on) > 1:
        prior5[1:] = _rolling_any(on, 5)[:-1]
    release = prior5 & ~on
    ctx = _rolling_any(on, SQUEEZE_RECENT_BARS) | release
    return on, release, ctx


def signed_volume_delta(df: pd.DataFrame, window: int = 3) -> np.ndarray:
    rng = (df["high"] - df["low"]).astype(float).replace(0.0, np.nan)
    buy_ratio = ((df["close"] - df["low"]) / rng).fillna(0.5)
    sv = (df["volume"].astype(float) * (2.0 * buy_ratio - 1.0)).to_numpy(dtype=float)
    return pd.Series(sv).rolling(window, min_periods=1).sum().to_numpy(dtype=float)


def liquidity_sweep_arrays(
    highs: np.ndarray, lows: np.ndarray, closes: np.ndarray,
    lookback: int = SWEEP_SWING_LOOKBACK, recent: int = SWEEP_RECENT_BARS,
) -> tuple[np.ndarray, np.ndarray]:
    """Recent bullish (SSL swept & reclaimed) / bearish (BSL swept & rejected) sweep flags, no lookahead."""
    ref_low = pd.Series(lows).rolling(lookback, min_periods=lookback).min().shift(1).to_numpy()
    ref_high = pd.Series(highs).rolling(lookback, min_periods=lookback).max().shift(1).to_numpy()
    with np.errstate(invalid="ignore"):
        bull = (lows < ref_low) & (closes > ref_low)
        bear = (highs > ref_high) & (closes < ref_high)
    return _rolling_any(np.nan_to_num(bull).astype(bool), recent), _rolling_any(np.nan_to_num(bear).astype(bool), recent)


def displacement_arrays(
    opens: np.ndarray, closes: np.ndarray, atr_arr: np.ndarray,
    mult: float = DISPLACEMENT_BODY_ATR, recent: int = DISPLACEMENT_RECENT_BARS,
) -> tuple[np.ndarray, np.ndarray]:
    a = np.maximum(atr_arr, 1e-9)
    body = closes - opens
    return _rolling_any(body > mult * a, recent), _rolling_any(-body > mult * a, recent)


def donchian_breakout_arrays(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, n: int = DONCHIAN_BARS) -> tuple[np.ndarray, np.ndarray]:
    hh = pd.Series(highs).rolling(n, min_periods=n).max().shift(1).to_numpy()
    ll = pd.Series(lows).rolling(n, min_periods=n).min().shift(1).to_numpy()
    with np.errstate(invalid="ignore"):
        return np.nan_to_num(closes > hh).astype(bool), np.nan_to_num(closes < ll).astype(bool)


def unmitigated_zone_distance_arrays(
    opens: np.ndarray, highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, atr_arr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Per-bar ATR distance from close to the latest *known* unmitigated bullish / bearish OB-or-FVG.

    Causal O(n): FVG (gap > 0.18 ATR between bar k-2 and bar k) becomes known at bar k; an OB
    (opposite candle k-2 followed by a > 1.25 ATR displacement body at k-1 and a close beyond the
    OB extreme at k) becomes known at bar k. A bullish zone is mitigated once a low trades below
    its bottom; bearish once a high trades above its top. Distance is 0 inside the zone, inf if none.
    """
    n = len(closes)
    bull_d = np.full(n, np.inf)
    bear_d = np.full(n, np.inf)
    b_top = b_bot = s_top = s_bot = np.nan
    for k in range(n):
        a = max(float(atr_arr[k]), 1e-9)
        if k >= 2:
            if lows[k] - highs[k - 2] > 0.18 * a:
                b_top, b_bot = lows[k], highs[k - 2]
            elif lows[k - 2] - highs[k] > 0.18 * a:
                s_top, s_bot = lows[k - 2], highs[k]
            body1 = closes[k - 1] - opens[k - 1]
            if closes[k - 2] < opens[k - 2] and body1 > 1.25 * a and closes[k] > highs[k - 2]:
                b_top, b_bot = max(opens[k - 2], closes[k - 2]), lows[k - 2]
            elif closes[k - 2] > opens[k - 2] and -body1 > 1.25 * a and closes[k] < lows[k - 2]:
                s_top, s_bot = highs[k - 2], min(opens[k - 2], closes[k - 2])
        if b_bot == b_bot and lows[k] < b_bot:  # NaN-safe mitigation
            b_top = b_bot = np.nan
        if s_top == s_top and highs[k] > s_top:
            s_top = s_bot = np.nan
        c = closes[k]
        if b_top == b_top:
            bull_d[k] = 0.0 if b_bot <= c <= b_top else max(0.0, (c - b_top) / a)
        if s_top == s_top:
            bear_d[k] = 0.0 if s_bot <= c <= s_top else max(0.0, (s_bot - c) / a)
    return bull_d, bear_d


def zones_distance_atr(close: float, atr_val: float, zones: Iterable[Any], direction: str) -> float:
    """Live helper: ATR distance from close to the nearest same-direction ChartZoneOverlay (OB/FVG)."""
    want = ("OB_BULL", "FVG_BULL") if direction == "BUY" else ("OB_BEAR", "FVG_BEAR")
    a = max(float(atr_val), 1e-9)
    best = np.inf
    for z in zones or []:
        if getattr(z, "kind", None) not in want or getattr(z, "mitigated", False):
            continue
        lo, hi = float(min(z.low, z.high)), float(max(z.low, z.high))
        d = 0.0 if lo <= close <= hi else min(abs(close - lo), abs(close - hi)) / a
        best = min(best, d)
    return float(best)


# ═════════════════════════════════════════════════════════════════════════════
# Live-engine evaluator (same thresholds as the replay)
# ═════════════════════════════════════════════════════════════════════════════
def _utc_hour_now() -> int:
    return datetime.now(timezone.utc).hour


V5_VETO_TYPE = "REGIME_FILTER"


def v5_engine_metrics(gate: dict[str, Any], raw_direction: str) -> dict[str, Any]:
    """engine_metrics payload a live engine attaches after evaluate_live_entry_filters()."""
    out: dict[str, Any] = {f"v5_{k}": v for k, v in (gate.get("metrics") or {}).items()}
    out["v5_filter_code"] = gate.get("veto_code")
    if not gate.get("ok", True):
        out["veto_type"] = V5_VETO_TYPE
        out["veto_reason_tr"] = gate.get("veto_reason_tr")
        out["raw_direction"] = raw_direction
    return out


def evaluate_live_entry_filters(
    df: pd.DataFrame,
    direction: str,
    style: str = "INTRADAY",
    zones: Iterable[Any] | None = None,
    asset_class: str | None = None,
    utc_hour: int | None = None,
    pip_size: float = 0.0,
    price: float | None = None,
) -> dict[str, Any]:
    """
    Evaluate the v5 quality gates on the latest bar of `df` for a proposed BUY/SELL.

    Returns {"ok", "veto_code", "veto_reason_tr", "metrics"}. `asset_class` enables the
    asset-class specialization (CRYPTO / COMMODITIES / INDICES / FOREX) used by the replay.
    """
    from app.market.indicators import adx as _adx, choppiness_index

    out: dict[str, Any] = {"ok": True, "veto_code": None, "veto_reason_tr": None, "metrics": {}}
    if direction not in ("BUY", "SELL") or len(df) < 30:
        return out

    closes = df.__dict__.get("_qe_close_s")
    if closes is None:
        closes = df["close"]
    qcols = df.__dict__.get("_qe_cols")
    if qcols is not None:
        _, _, h_arr, l_arr, c_arr, vols = qcols
    else:
        c_arr = closes.to_numpy(dtype=np.float64, copy=False)
        h_arr = df["high"].to_numpy(dtype=np.float64, copy=False)
        l_arr = df["low"].to_numpy(dtype=np.float64, copy=False)
        vols = df["volume"].to_numpy(dtype=np.float64, copy=False)
    n = len(c_arr)

    c = float(price) if price is not None else float(c_arr[-1])
    hi = float(h_arr[-1])
    lo = float(l_arr[-1])
    atr_s = pine_atr(df, 14)
    atr_arr = atr_s.to_numpy(dtype=np.float64, copy=False)
    atr_v = max(float(atr_arr[-1] or 0.0), c * 0.0004, pip_size * 4.0, 1e-9)
    style_u = style.upper()
    e9 = pine_ema(closes, 9)
    e21 = pine_ema(closes, 21)
    e_fast = e9 if style_u == "SCALP" else pine_ema(closes, 20)
    e_slow = e21 if style_u == "SCALP" else pine_ema(closes, 50)
    e_macro_s = pine_ema(closes, MACRO_EMA_PERIOD) if n >= 50 else e_slow
    e_macro_arr = e_macro_s.to_numpy(dtype=np.float64, copy=False)
    e_macro = float(e_macro_arr[-1])
    e_macro_prev = float(e_macro_arr[-1 - MACRO_SLOPE_BARS]) if len(e_macro_arr) > MACRO_SLOPE_BARS else e_macro
    vwap = float(pine_session_vwap(df).iat[-1])
    chop = float(choppiness_index(df, 14).iat[-1])
    adx_v = float(_adx(df, 14).iat[-1])

    has_vol = bool(np.count_nonzero(vols > 0.0) >= max(10, n // 5))
    if has_vol:
        vsma = float(vols[-min(n, 20) :].mean())
        vr = float(vols[-1] / vsma) if vsma > 0 else 1.0
    else:
        rng = np.maximum(h_arr - l_arr, 1e-9)
        vr = float(rng[-1] / max(float(rng[-min(n, 20) :].mean()), 1e-9))

    # Tail-exact BB(20,2) inside KC(20,1.5) squeeze over the last 6 bars (`on[-6:]`)
    kc_mid_tail = pine_ema(closes, 20).to_numpy(dtype=np.float64, copy=False)[-6:]
    kc_band_tail = pine_atr(df, 20).to_numpy(dtype=np.float64, copy=False)[-6:] * 1.5
    tail_len = len(kc_mid_tail)
    on_tail = np.zeros(tail_len, dtype=bool)
    for idx_t in range(tail_len):
        end_pos = n - tail_len + idx_t + 1
        win = c_arr[max(0, end_pos - 20) : end_pos]
        m_w = float(win.mean())
        s_w = float(np.std(win, ddof=1)) if len(win) > 1 else 0.0
        bb_u_t, bb_l_t = m_w + 2.0 * s_w, m_w - 2.0 * s_w
        kc_u_t, kc_l_t = kc_mid_tail[idx_t] + kc_band_tail[idx_t], kc_mid_tail[idx_t] - kc_band_tail[idx_t]
        on_tail[idx_t] = (bb_u_t < kc_u_t) and (bb_l_t > kc_l_t)
    prior5_any = bool(on_tail[:-1].any()) if tail_len > 1 else False
    release = bool(prior5_any and not on_tail[-1])
    sq_ctx_last = bool(on_tail.any() or release)

    e9_now = float(e9.iat[-1])
    e21_now = float(e21.iat[-1])
    raw = float(htf_alignment_raw(c, e_macro, float(e_fast.iat[-1]), float(e_slow.iat[-1]), atr_v))
    htf_dir = float(directional_htf_alignment(raw, direction))
    zone_d = zones_distance_atr(c, atr_v, zones or [], direction)
    rng_atr = (hi - lo) / atr_v
    e9_dist = abs(c - e9_now) / atr_v

    out["metrics"] = {
        "chop": round(chop, 1),
        "htf_alignment": round(htf_dir, 4),
        "squeeze_release": release,
        "filter_volume_ratio": round(vr, 2),
        "bar_range_atr": round(rng_atr, 2),
        "ema9_dist_atr": round(e9_dist, 2),
        "zone_dist_atr": None if not np.isfinite(zone_d) else round(zone_d, 2),
    }

    def _veto(code: str, **fmt: Any) -> dict[str, Any]:
        out["ok"] = False
        out["veto_code"] = code
        out["veto_reason_tr"] = VETO_TEXT_TR[code].format(**fmt)
        return out

    if style_u == "SCALP":
        htf_ok = (
            (htf_dir >= HTF_ALIGN_MIN and c > e_macro and e_macro >= e_macro_prev - 0.03 * atr_v)
            if direction == "BUY"
            else (htf_dir >= HTF_ALIGN_MIN and c < e_macro and e_macro <= e_macro_prev + 0.03 * atr_v)
        )
        chop_pass = bool(chop_gate_ok(chop, release, vr)) or (adx_v >= 18.0)
        band_lo = min(e9_now, e21_now)
        band_hi = max(e9_now, e21_now)
        band_gap = max(band_lo - c, c - band_hi, 0.0) / max(atr_v, 1e-9)
        vz_pass = bool(value_zone_ok(c, e9_now, e21_now, vwap, atr_v, zone_d)) or (band_gap <= 1.15)
    else:
        htf_ok = htf_gate_ok(direction, c, e_macro, e_macro_prev, htf_dir)
        chop_pass = bool(chop_gate_ok(chop, release, vr))
        vz_pass = bool(value_zone_ok(c, e9_now, e21_now, vwap, atr_v, zone_d))

    if not chop_pass:
        return _veto("CHOP", chop=chop)
    if not htf_ok:
        return _veto("HTF", htf=htf_dir)
    if bool(is_climax_bar(hi, lo, c, e9_now, atr_v)):
        return _veto("CLIMAX", rng=rng_atr, dist=e9_dist)
    if not vz_pass:
        return _veto("VALUE_ZONE")

    ac = (asset_class or "").upper()
    if ac == "CRYPTO":
        w3 = min(n, 3)
        r3 = h_arr[-w3:] - l_arr[-w3:]
        br3 = np.where(r3 != 0.0, (c_arr[-w3:] - l_arr[-w3:]) / np.where(r3 != 0.0, r3, 1.0), 0.5)
        sd = float(np.sum(vols[-w3:] * (2.0 * br3 - 1.0)))
        dir_sd = sd if direction == "BUY" else -sd
        if not bool(crypto_flow_ok(sq_ctx_last, dir_sd, vr)):
            return _veto("CRYPTO_FLOW")
    elif ac in ("COMMODITIES", "INDICES"):
        o_arr = df["open"].to_numpy(dtype=np.float64, copy=False)
        rec_d = min(n, DISPLACEMENT_RECENT_BARS)
        body_tail = c_arr[-rec_d:] - o_arr[-rec_d:]
        atr_tail = np.maximum(atr_arr[-rec_d:], 1e-9)
        disp_hit = bool((body_tail > DISPLACEMENT_BODY_ATR * atr_tail).any()) if direction == "BUY" else bool((-body_tail > DISPLACEMENT_BODY_ATR * atr_tail).any())
        sw_hit = False
        rec_s = min(n, SWEEP_RECENT_BARS)
        for k_sw in range(n - rec_s, n):
            if k_sw >= SWEEP_SWING_LOOKBACK:
                if direction == "BUY":
                    rl = float(l_arr[k_sw - SWEEP_SWING_LOOKBACK : k_sw].min())
                    if l_arr[k_sw] < rl and c_arr[k_sw] > rl:
                        sw_hit = True
                        break
                else:
                    rh = float(h_arr[k_sw - SWEEP_SWING_LOOKBACK : k_sw].max())
                    if h_arr[k_sw] > rh and c_arr[k_sw] < rh:
                        sw_hit = True
                        break
        conf = bool(sw_hit or disp_hit)
        hour = int(utc_hour) if utc_hour is not None else _utc_hour_now()
        kz_now = bool(in_killzone(hour))
        smc_ok = bool(smc_confirm_ok(kz_now, conf, adx_v)) or (style_u == "SCALP" and kz_now and adx_v >= 16.0)
        if not smc_ok:
            return _veto("SMC_CONFIRM")
    elif ac == "FOREX":
        bo = False
        if n > DONCHIAN_BARS:
            if direction == "BUY":
                bo = bool(c_arr[-1] > float(h_arr[-1 - DONCHIAN_BARS : -1].max()))
            else:
                bo = bool(c_arr[-1] < float(l_arr[-1 - DONCHIAN_BARS : -1].min()))
        hour = int(utc_hour) if utc_hour is not None else _utc_hour_now()
        if not bool(forex_session_ok(hour, adx_v, bo)):
            return _veto("FX_SESSION", hour=hour)
    return out
