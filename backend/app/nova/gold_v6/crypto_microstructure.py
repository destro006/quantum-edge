# Frozen verbatim from commit 1d31f59 (Anti-Gravity V6) for the XAUUSD fallback engine; only import paths
# were rewritten to this package. DO NOT EDIT: the V12 Gold tournament proves this code reproduces V6.
"""
NOVA Crypto Apex Microstructure (`backend/app/nova/crypto_microstructure.py`).

Strictly causal (`0..i` closed candles only, `lookahead = 0`) crypto-only microstructure layer, symmetric to
`gold_microstructure.py`. Nothing in this module is ever used for `XAUUSD`, metals, FX or indices.

Layers:
  1. Dealing range location (`PDH / PDL` + 4H range via `crypto_orderflow.compute_dealing_range_and_pdh_pdl_arrays`):
     - Mid-range chop lock (`CRYPTO_MID_RANGE_CHOP_VETO`): `0.42 <= range_pct <= 0.58` and `ADX < 21`.
     - Premium breakout trap (`CRYPTO_PREMIUM_TRAP_VETO`): `range_pct >= 0.86` with `RVOL24 < 1.35` or `CVD z < +0.40`.
     - Discount breakdown trap (`CRYPTO_DISCOUNT_TRAP_VETO`): `range_pct <= 0.14` with `RVOL24 < 1.35` or `CVD z > -0.40`.
     - Extreme-zone SFP / stop-hunt absorption scores (`sweep_bull_score`, `sweep_bear_score`).
  2. Causal `BTC/USDT` leader timeline + altcoin SMT relative strength (`build_causal_btc_leader_timeline`,
     `align_btc_leader_to_altcoin`), aligned with `btc_close_ts <= alt_bar_close_ts`.
  3. Funding settlement window (`00:00 / 08:00 / 16:00 UTC ± 5 min`) and dead-liquidity vacuum masks.
  4. Wick-resilient stop buffer (`CRYPTO_MAJOR` vs `CRYPTO_ALT` tiers + recent wick-noise expansion).
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np

from app.nova.gold_v6.crypto_orderflow import (
    compute_dealing_range_and_pdh_pdl_arrays,
    compute_kline_taker_cvd_arrays,
    extract_taker_buy_array,
)
from app.nova.gold_v6.nfi_freqcore_v12 import _ema, _rolling_max, _rolling_mean, _rolling_min

CRYPTO_MAJOR_SYMBOLS: frozenset[str] = frozenset({"BTC/USDT", "ETH/USDT", "BTCUSDT", "ETHUSDT"})
FAST_CRYPTO_TFS: frozenset[str] = frozenset({"1m", "3m", "5m", "10m", "15m"})
FUNDING_PERIOD_SEC = 8 * 3600
FUNDING_HALF_WINDOW_SEC = 300


def crypto_tier(symbol: str) -> str:
    return "CRYPTO_MAJOR" if str(symbol or "").strip().upper() in CRYPTO_MAJOR_SYMBOLS else "CRYPTO_ALT"


def crypto_base_sl_scale(symbol: str, nova_tf: str) -> float:
    """Wick-resilient base stop scale per tier (replaces the inverted `1.04x` crypto stop)."""
    fast = nova_tf in FAST_CRYPTO_TFS
    if crypto_tier(symbol) == "CRYPTO_MAJOR":
        return 1.18 if fast else 1.10
    return 1.26 if fast else 1.15


def _wilder_atr(h: np.ndarray, lo: np.ndarray, c: np.ndarray, n: int = 14) -> np.ndarray:
    m = len(c)
    out = np.zeros(m, dtype=np.float64)
    if m == 0:
        return out
    prev_c = np.empty(m, dtype=np.float64)
    prev_c[0] = c[0]
    if m > 1:
        prev_c[1:] = c[:-1]
    tr = np.maximum(h - lo, np.maximum(np.abs(h - prev_c), np.abs(lo - prev_c)))
    out[0] = tr[0]
    alpha = 1.0 / n
    for i in range(1, m):
        out[i] = out[i - 1] + alpha * (tr[i] - out[i - 1])
    return np.maximum(out, np.abs(c) * 1e-6 + 1e-12)


def compute_crypto_microstructure_arrays(
    *,
    times: np.ndarray,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    volumes: np.ndarray,
    atr14: np.ndarray,
    adx: np.ndarray,
    cvd_z: np.ndarray,
    tf_sec: int,
    nova_tf: str,
    symbol: str,
) -> dict[str, np.ndarray]:
    """Vectorized causal crypto microstructure arrays (every element `i` uses only bars `0..i`)."""
    n = len(closes)
    atr_s = np.maximum(np.nan_to_num(np.asarray(atr14, dtype=np.float64), nan=1e-9), 1e-12)
    adx_s = np.nan_to_num(np.asarray(adx, dtype=np.float64), nan=20.0)
    cz = np.nan_to_num(np.asarray(cvd_z, dtype=np.float64), nan=0.0)

    dr = compute_dealing_range_and_pdh_pdl_arrays(times, opens, highs, lows, closes, atr_s, tf_sec=int(tf_sec))
    rng_pct = dr["range_pct"]
    sfp_bull = dr["sfp_bull"]
    sfp_bear = dr["sfp_bear"]

    vol_s = np.maximum(np.nan_to_num(np.asarray(volumes, dtype=np.float64), nan=0.0), 0.0)
    rvol24 = np.clip(vol_s / np.maximum(_rolling_mean(vol_s, 24), 1e-9), 0.0, 8.0)
    rvol24[: min(n, 24)] = 1.0

    bar_rng = np.maximum(highs - lows, 1e-12)
    clv = (closes - lows) / bar_rng
    lower_wick = (np.minimum(opens, closes) - lows) / bar_rng
    upper_wick = (highs - np.maximum(opens, closes)) / bar_rng

    mid_range_chop = (rng_pct >= 0.42) & (rng_pct <= 0.58) & (adx_s < 21.0)
    premium_trap_buy = (rng_pct >= 0.86) & ((rvol24 < 1.35) | (cz < 0.40))
    discount_trap_sell = (rng_pct <= 0.14) & ((rvol24 < 1.35) | (cz > -0.40))

    sweep_bull = np.where(sfp_bull >= 0.75, sfp_bull, 0.0)
    alt_bull = (rng_pct <= 0.24) & (lower_wick >= 0.38) & (clv >= 0.58) & (cz >= -0.25)
    sweep_bull = np.where((sweep_bull <= 0.0) & alt_bull, 0.75 + lower_wick * 0.5, sweep_bull)
    sweep_bear = np.where(sfp_bear >= 0.75, sfp_bear, 0.0)
    alt_bear = (rng_pct >= 0.76) & (upper_wick >= 0.38) & (clv <= 0.42) & (cz <= 0.25)
    sweep_bear = np.where((sweep_bear <= 0.0) & alt_bear, 0.75 + upper_wick * 0.5, sweep_bear)

    bar_close_ts = np.asarray(times, dtype=np.int64) + int(tf_sec)
    phase = np.mod(bar_close_ts, FUNDING_PERIOD_SEC)
    in_funding = (phase <= FUNDING_HALF_WINDOW_SEC) | (phase >= FUNDING_PERIOD_SEC - FUNDING_HALF_WINDOW_SEC)
    funding_window = in_funding if nova_tf in ("1m", "5m") else np.zeros(n, dtype=bool)

    intraday = nova_tf in ("1m", "3m", "5m", "10m", "15m", "30m")
    dead_liquidity = ((rvol24 < 0.58) & (adx_s < 19.0)) if intraday else np.zeros(n, dtype=bool)

    atr_exp = atr_s / np.maximum(_rolling_mean(atr_s, 40), 1e-12)

    wick_frac = 1.0 - np.abs(closes - opens) / bar_rng
    wick_noise = _rolling_mean(wick_frac, 5)
    wick_noise = np.nan_to_num(wick_noise, nan=0.5)
    wick_ext = 1.0 + 0.12 * np.clip((wick_noise - 0.55) / 0.30, 0.0, 1.0)
    wick_sl_mult = crypto_base_sl_scale(symbol, nova_tf) * wick_ext

    return {
        "range_pct": rng_pct,
        "pdh": dr["pdh"],
        "pdl": dr["pdl"],
        "sfp_bull": sfp_bull,
        "sfp_bear": sfp_bear,
        "rvol24": rvol24,
        "mid_range_chop": mid_range_chop,
        "premium_trap_buy": premium_trap_buy,
        "discount_trap_sell": discount_trap_sell,
        "sweep_bull_score": sweep_bull,
        "sweep_bear_score": sweep_bear,
        "funding_window": funding_window,
        "dead_liquidity": dead_liquidity,
        "atr_exp": atr_exp,
        "wick_sl_mult": wick_sl_mult,
    }


def build_causal_btc_leader_timeline(btc_closed_bars: Sequence[dict[str, Any]], tf_sec: int) -> dict[str, np.ndarray]:
    """
    O(N) vectorized causal `BTC/USDT` leader state for every closed BTC bar (`close_ts = open_ts + tf_sec`).
    Every row `k` depends only on BTC bars `0..k`.
    """
    m = len(btc_closed_bars)
    if m == 0:
        z = np.zeros(0, dtype=np.float64)
        zb = np.zeros(0, dtype=bool)
        return {
            "close_ts": np.zeros(0, dtype=np.int64),
            "btc_ret_3_atr": z,
            "btc_cvd_z": z,
            "btc_wave": z,
            "btc_is_dumping": zb,
            "btc_is_pumping": zb,
            "btc_swept_low_reclaimed": zb,
            "btc_swept_high_rejected": zb,
            "btc_new_low_2": zb,
            "btc_new_high_2": zb,
        }
    t = np.array([int(b["time"]) for b in btc_closed_bars], dtype=np.int64)
    o = np.array([float(b["open"]) for b in btc_closed_bars], dtype=np.float64)
    h = np.array([float(b["high"]) for b in btc_closed_bars], dtype=np.float64)
    lo = np.array([float(b["low"]) for b in btc_closed_bars], dtype=np.float64)
    c = np.array([float(b["close"]) for b in btc_closed_bars], dtype=np.float64)
    v = np.array([float(b.get("volume", 0.0) or 0.0) for b in btc_closed_bars], dtype=np.float64)
    tb = extract_taker_buy_array(list(btc_closed_bars))

    atr = _wilder_atr(h, lo, c, 14)
    ret3 = np.zeros(m, dtype=np.float64)
    if m > 3:
        ret3[3:] = (c[3:] - c[:-3]) / atr[3:]
    cvd_z = compute_kline_taker_cvd_arrays(o, h, lo, c, v, tb)["taker_cvd_zscore"]

    e20 = _ema(c, 20)
    e50 = _ema(c, 50)
    wave = np.where((c > e20) & (e20 >= e50), 1.0, np.where((c < e20) & (e20 <= e50), -1.0, 0.0))

    is_dumping = (ret3 <= -1.00) | ((ret3 <= -0.70) & (cvd_z <= -0.85))
    is_pumping = (ret3 >= 1.00) | ((ret3 >= 0.70) & (cvd_z >= 0.85))

    rec_lo2 = _rolling_min(lo, 2)
    rec_hi2 = _rolling_max(h, 2)
    prior_lo = np.full(m, np.nan)
    prior_hi = np.full(m, np.nan)
    pl = _rolling_min(lo, 12)
    ph = _rolling_max(h, 12)
    if m > 2:
        prior_lo[2:] = pl[:-2]
        prior_hi[2:] = ph[:-2]
    with np.errstate(invalid="ignore"):
        new_low2 = np.nan_to_num(rec_lo2 < prior_lo, nan=0.0).astype(bool)
        new_high2 = np.nan_to_num(rec_hi2 > prior_hi, nan=0.0).astype(bool)
        swept_lo_rec = new_low2 & np.nan_to_num(c > prior_lo, nan=0.0).astype(bool)
        swept_hi_rej = new_high2 & np.nan_to_num(c < prior_hi, nan=0.0).astype(bool)
    warm = min(m, 14)
    for arr in (is_dumping, is_pumping, swept_lo_rec, swept_hi_rej, new_low2, new_high2):
        arr[:warm] = False

    return {
        "close_ts": t + int(tf_sec),
        "btc_ret_3_atr": ret3,
        "btc_cvd_z": cvd_z,
        "btc_wave": wave,
        "btc_is_dumping": is_dumping,
        "btc_is_pumping": is_pumping,
        "btc_swept_low_reclaimed": swept_lo_rec,
        "btc_swept_high_rejected": swept_hi_rej,
        "btc_new_low_2": new_low2,
        "btc_new_high_2": new_high2,
    }


def align_btc_leader_to_altcoin(
    *,
    symbol: str,
    alt_times: np.ndarray,
    alt_highs: np.ndarray,
    alt_lows: np.ndarray,
    alt_cvd_z: np.ndarray,
    tf_sec: int,
    btc_timeline: Optional[dict[str, np.ndarray]],
) -> dict[str, np.ndarray]:
    """
    Maps the causal BTC leader timeline onto altcoin bars with
    `idx = searchsorted(btc_close_ts, alt_close_ts, side="right") - 1` (`btc_close_ts <= alt_close_ts`).
    """
    n = len(alt_times)
    veto_buy = np.zeros(n, dtype=bool)
    veto_sell = np.zeros(n, dtype=bool)
    smt_bull = np.zeros(n, dtype=bool)
    smt_bear = np.zeros(n, dtype=bool)
    btc_ret = np.full(n, np.nan, dtype=np.float64)
    out = {
        "alt_btc_veto_buy": veto_buy,
        "alt_btc_veto_sell": veto_sell,
        "smt_bull_boost": smt_bull,
        "smt_bear_boost": smt_bear,
        "btc_ret_3_atr": btc_ret,
    }
    if (
        n == 0
        or btc_timeline is None
        or len(btc_timeline.get("close_ts", ())) == 0
        or crypto_tier(symbol) == "CRYPTO_MAJOR" and str(symbol).upper().startswith("BTC")
    ):
        return out

    alt_close_ts = np.asarray(alt_times, dtype=np.int64) + int(tf_sec)
    idx = np.searchsorted(btc_timeline["close_ts"], alt_close_ts, side="right") - 1
    ok = idx >= 0
    j = np.clip(idx, 0, None)
    # Stale BTC state (older than 3 alt bars) is ignored instead of carried forward indefinitely.
    fresh = ok & ((alt_close_ts - btc_timeline["close_ts"][j]) <= 3 * int(tf_sec))

    cz = np.nan_to_num(np.asarray(alt_cvd_z, dtype=np.float64), nan=0.0)
    dumping = fresh & btc_timeline["btc_is_dumping"][j]
    pumping = fresh & btc_timeline["btc_is_pumping"][j]
    veto_buy[:] = dumping
    veto_sell[:] = pumping & (cz > -0.25)
    btc_ret[fresh] = btc_timeline["btc_ret_3_atr"][j][fresh]

    rec_lo2 = _rolling_min(alt_lows, 2)
    rec_hi2 = _rolling_max(alt_highs, 2)
    pl = _rolling_min(alt_lows, 12)
    ph = _rolling_max(alt_highs, 12)
    prior_lo = np.full(n, np.nan)
    prior_hi = np.full(n, np.nan)
    if n > 2:
        prior_lo[2:] = pl[:-2]
        prior_hi[2:] = ph[:-2]
    with np.errstate(invalid="ignore"):
        alt_hl = np.nan_to_num(rec_lo2 > prior_lo, nan=0.0).astype(bool)
        alt_lh = np.nan_to_num(rec_hi2 < prior_hi, nan=0.0).astype(bool)
    btc_low_event = fresh & (btc_timeline["btc_new_low_2"][j] | btc_timeline["btc_swept_low_reclaimed"][j])
    btc_high_event = fresh & (btc_timeline["btc_new_high_2"][j] | btc_timeline["btc_swept_high_rejected"][j])
    smt_bull[:] = btc_low_event & alt_hl & (cz >= 0.05) & ~dumping
    smt_bear[:] = btc_high_event & alt_lh & (cz <= -0.05) & ~pumping
    warm = min(n, 14)
    for arr in (smt_bull, smt_bear):
        arr[:warm] = False
    return out


def crypto_veto_label_tr(code: str, symbol: str, extra: str = "") -> str:
    labels = {
        "CRYPTO_MID_RANGE_CHOP_VETO": f"{symbol} 4S menzilin orta bandında (testere bölgesi, ADX < 21) — tekil kırılım engellendi",
        "CRYPTO_PREMIUM_TRAP_VETO": f"{symbol} menzil tepesinde (%86+) zayıf hacim/CVD ile tepe AL kovalaması engellendi",
        "CRYPTO_DISCOUNT_TRAP_VETO": f"{symbol} menzil dibinde (%14-) zayıf hacim/CVD ile dip SAT kovalaması engellendi",
        "CRYPTO_FUNDING_WINDOW_VETO": f"{symbol} fonlama kesim penceresi (00/08/16 UTC ±5 dk) iğne karmaşası — tekil sinyal engellendi",
        "CRYPTO_DEAD_LIQUIDITY_VETO": f"{symbol} ölü likidite vakumu (RVOL < 0.58, ADX < 19) — tekil sinyal engellendi",
        "BTC_LEADER_DUMP_VETO": f"BTC/USDT lider akışı sert satışta — {symbol} AL (long tuzağı) engellendi",
        "BTC_LEADER_PUMP_VETO": f"BTC/USDT lider akışı sert alımda — {symbol} SAT (short tuzağı) engellendi",
    }
    base = labels.get(code, code)
    return f"{base} {extra}".strip() if extra else base


def finite_or(val: float, default: float) -> float:
    return float(val) if math.isfinite(float(val)) else default
