# Frozen verbatim from commit 1d31f59 (Anti-Gravity V6) for the XAUUSD fallback engine; only import paths
# were rewritten to this package. DO NOT EDIT: the V12 Gold tournament proves this code reproduces V6.
"""
Institutional Quant & Orderflow v10.1 Engine (`crypto_orderflow.py`):
  1. Mandatory Closed-Candle Confirmation (`Zero Intra-Bar Flicker` / `FORMING_WAIT_CLOSE` Preview),
  2. `PDH / PDL` & `4H` Dealing-Range Location Filter (`Premium > 0.85`, `Discount < 0.15`, `Mid-Range Chop 0.42..0.58`),
  3. Crypto Specialized Confluence:
     - Exact Exchange Kline Column-9 Taker `CVD` (`2 * taker_buy_vol - total_vol`),
     - Global `BTC/USDT` Leader Filter & Altcoin `SMT` Relative Strength (`+10` boost / dump veto),
     - Live `OI + Funding` Crowd-Trap Veto (`NaN`-safe historical/live derivatives),
  4. TradFi (`XAUUSD`, Metals, FX, Indices) Specialized Confluence:
     - Exact Asian Session Range (`00:00–07:00 UTC` / `03:00–10:00 TSİ` High & Low),
     - London (`07:00–11:00 UTC`) & NY (`12:00–16:00 UTC`) Killzone Judas Swing / Stop-Raid + FVG Engine,
  5. Timeframe-Adaptive `1m / 5m / 10m` `HTF POI` & `5.0x` Roundtrip Cost Shield,
  6. `180d` Funding + `30d` OI Backfill & Live `OI/Funding` SQLite Persistence (`NaN`-strict, ZERO `0.0` skew!).
"""

from __future__ import annotations

import asyncio
import logging
import math
from pathlib import Path
import sqlite3
import time
from typing import Any, Optional

import httpx
import numpy as np

from app.config import settings

logger = logging.getLogger("quantum_edge.quant.orderflow_v10")

TF_SECONDS_V10: dict[str, int] = {
    "1m": 60,
    "5m": 300,
    "10m": 600,
    "15m": 900,
    "30m": 1800,
    "1h": 3600,
    "4h": 14400,
    "1d": 86400,
}

FUTURES_REST_BASES = (
    "https://fapi.binance.com",
)


def _clamp(val: float, lo: float, hi: float) -> float:
    if not math.isfinite(val):
        return 0.5 * (lo + hi)
    return max(lo, min(hi, val))


def timeframe_to_seconds(timeframe: str) -> int:
    tf = str(timeframe or "15m").strip().lower()
    return TF_SECONDS_V10.get(tf, 900)


# ============================================================================
# 1. MANDATORY CLOSED-BAR ANTI-REPAINT SPLITTER (`ZERO INTRA-BAR FLICKER`)
# ============================================================================


def split_closed_vs_forming_candles(
    candles: list[dict[str, Any]],
    timeframe: str = "15m",
    now_utc: Optional[float] = None,
) -> tuple[list[dict[str, Any]], Optional[dict[str, Any]], int]:
    """
    Separates `candles` into `(closed_candles, forming_candle, seconds_to_close)`.

    HARD ANTI-REPAINT GUARANTEE:
      - A candle at `bar_open_ts = c["time"]` is ONLY considered closed when:
        `c.get("is_closed") is not False` AND `(bar_open_ts + tf_sec) <= ref_now_utc`.
      - If `candles[-1]` is still open/forming (`bar_close_ts > ref_now_utc` or `is_closed == False`),
        it is stripped from `closed_candles` (`closed_candles = candles[:-1]`) and returned separately
        as `forming_candle` so intra-bar wicks NEVER fire confirmed `BUY/SELL` signals or pollute
        `signal_history_ledger`!
    """
    if not candles:
        return [], None, 0

    tf_sec = timeframe_to_seconds(timeframe)
    ref_now = float(now_utc) if now_utc is not None else time.time()

    last_bar = candles[-1]
    last_open_ts = int(last_bar.get("time", 0) or 0)
    bar_close_ts = last_open_ts + tf_sec
    explicit_open = last_bar.get("is_closed") is False

    if explicit_open or (last_open_ts > 0 and bar_close_ts > ref_now + 0.05):
        sec_rem = max(1, int(math.ceil(bar_close_ts - ref_now))) if bar_close_ts > ref_now else max(1, tf_sec // 3)
        return list(candles[:-1]), dict(last_bar), sec_rem

    return list(candles), None, 0


# ============================================================================
# 2. TRUE EXCHANGE KLINE COLUMN-9 TAKER `CVD` (`2 * taker_buy_vol - total_vol`)
# ============================================================================


def extract_taker_buy_array(candles: list[dict[str, Any]]) -> np.ndarray:
    """Extracts `taker_buy_vol` per candle (`np.nan` when absent so caller knows exact vs proxy)."""
    n = len(candles)
    out = np.full(n, np.nan, dtype=np.float64)
    for i, c in enumerate(candles):
        tb = c.get("taker_buy_vol")
        if tb is not None:
            try:
                fv = float(tb)
                if math.isfinite(fv) and fv >= 0.0:
                    out[i] = fv
            except (TypeError, ValueError):
                pass
    return out


def compute_kline_taker_cvd_arrays(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    volumes: np.ndarray,
    taker_buy_vols: Optional[np.ndarray] = None,
) -> dict[str, np.ndarray]:
    """
    Computes strictly causal per-bar Delta & Cumulative Volume Delta (`CVD`):
      - When exchange kline column 9 (`taker_buy_vol`) is present:
            `bar_delta = 2.0 * taker_buy_vol - total_vol`  (100% exact in 180d history & live WS!)
      - Fallback for TradFi / venues without taker column:
            `bar_delta = total_vol * ((close - low) - (high - close)) / max(high - low, eps)`
    """
    n = len(closes)
    bar_delta = np.zeros(n, dtype=np.float64)
    cvd_cum = np.zeros(n, dtype=np.float64)
    cvd_zscore = np.zeros(n, dtype=np.float64)
    cvd_divergence = np.zeros(n, dtype=np.float64)
    exact_mask = np.zeros(n, dtype=bool)

    running_cvd = 0.0
    for i in range(n):
        tot_v = max(float(volumes[i]), 0.0)
        tb_v = float(taker_buy_vols[i]) if (taker_buy_vols is not None and len(taker_buy_vols) > i) else float("nan")
        if math.isfinite(tb_v) and tb_v >= 0.0 and tot_v > 0.0:
            tb_clamped = min(tb_v, tot_v)
            d_i = 2.0 * tb_clamped - tot_v
            exact_mask[i] = True
        else:
            rng = float(highs[i] - lows[i])
            if rng > 1e-12:
                clv = ((float(closes[i] - lows[i]) - float(highs[i] - closes[i])) / rng)
                d_i = tot_v * _clamp(clv, -1.0, 1.0)
            else:
                d_i = tot_v * (0.25 if float(closes[i]) >= float(opens[i]) else -0.25)

        bar_delta[i] = d_i
        running_cvd += d_i
        cvd_cum[i] = running_cvd

        if i >= 4:
            s = max(0, i - 19)
            win_d = bar_delta[s : i + 1]
            mu_d = float(np.mean(win_d[:-1])) if len(win_d) >= 3 else 0.0
            sd_d = max(float(np.std(win_d)), float(np.mean(np.abs(volumes[s : i + 1]))) * 0.12, 1e-6)
            cvd_zscore[i] = _clamp((d_i - mu_d) / sd_d, -4.5, 4.5)

        # Causal 6-bar Price vs CVD Divergence (`+1` bullish absorption, `-1` bearish exhaustion)
        if i >= 6:
            px_chg = float(closes[i] - closes[i - 5])
            px_span = max(float(np.max(highs[i - 5 : i + 1]) - np.min(lows[i - 5 : i + 1])), 1e-9)
            px_norm = px_chg / px_span
            cvd_chg = float(cvd_cum[i] - cvd_cum[i - 5])
            vol_sum5 = max(float(np.sum(volumes[i - 5 : i + 1])), 1e-6)
            cvd_norm = _clamp((cvd_chg / vol_sum5) * 2.5, -1.5, 1.5)

            if px_norm <= -0.10 and (cvd_norm >= 0.12 or cvd_zscore[i] >= 0.65):
                # Price dipped / swept lows while aggressive taker buyers absorbed supply!
                cvd_divergence[i] = _clamp(0.65 + cvd_norm * 0.5, 0.35, 1.5)
            elif px_norm >= 0.10 and (cvd_norm <= -0.12 or cvd_zscore[i] <= -0.65):
                # Price pushed highs while aggressive taker sellers absorbed bids (exhaustion)!
                cvd_divergence[i] = _clamp(-0.65 + cvd_norm * 0.5, -1.5, -0.35)
            else:
                cvd_divergence[i] = _clamp(cvd_norm - px_norm * 0.45, -1.2, 1.2)

    return {
        "bar_delta": bar_delta,
        "cvd_cum": cvd_cum,
        "taker_cvd_zscore": cvd_zscore,
        "cvd_price_divergence": cvd_divergence,
        "exact_taker_mask": exact_mask,
    }


# ============================================================================
# 3. `PDH / PDL` + `4H / 24H` DEALING RANGE & `SFP` SWEEP ARRAYS
# ============================================================================


def compute_dealing_range_and_pdh_pdl_arrays(
    times: np.ndarray,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    atr14: np.ndarray,
    tf_sec: int = 900,
) -> dict[str, np.ndarray]:
    """
    Strictly causal `PDH`, `PDL`, `4H/24H` Dealing Range `[range_low, range_high]`, `range_pct`,
    and Swing Failure Pattern (`SFP`) sweep strengths.
    """
    n = len(closes)
    pdh_arr = np.copy(highs)
    pdl_arr = np.copy(lows)
    range_high = np.copy(highs)
    range_low = np.copy(lows)
    range_pct = np.full(n, 0.50, dtype=np.float64)
    pdh_dist_atr = np.zeros(n, dtype=np.float64)
    pdl_dist_atr = np.zeros(n, dtype=np.float64)
    sfp_bull = np.zeros(n, dtype=np.float64)
    sfp_bear = np.zeros(n, dtype=np.float64)
    signed_pdh_pdl_atr = np.zeros(n, dtype=np.float64)

    # 4H dealing range lookback in bars (e.g. 32-48 bars on 5m/15m, 24 bars on 1h/4h)
    bars_4h = max(16, min(96, int(round((14400 * 3) / max(tf_sec, 60)))))
    bars_24h = max(24, min(288, int(round(86400 / max(tf_sec, 60)))))

    cur_day = -1
    cur_day_hi = -1e18
    cur_day_lo = 1e18
    prev_day_hi = float("nan")
    prev_day_lo = float("nan")

    for i in range(n):
        ts_i = int(times[i]) if len(times) > i else i * tf_sec
        day_k = ts_i // 86400
        h_i = float(highs[i])
        l_i = float(lows[i])
        c_i = float(closes[i])
        o_i = float(opens[i])
        atr_i = max(float(atr14[i]), abs(c_i) * 1e-5, 1e-9)

        if cur_day == -1:
            cur_day = day_k
            cur_day_hi = h_i
            cur_day_lo = l_i
        elif day_k != cur_day:
            prev_day_hi = cur_day_hi
            prev_day_lo = cur_day_lo
            cur_day = day_k
            cur_day_hi = h_i
            cur_day_lo = l_i

        # Prior structural window `[i - bars_4h : i]` (strictly before bar `i` for SFP detection!)
        if i >= 4:
            s_dr = max(0, i - bars_4h)
            prior_r_hi = float(np.max(highs[s_dr:i]))
            prior_r_lo = float(np.min(lows[s_dr:i]))
            s_24 = max(0, i - bars_24h)
            fb_pdh = float(np.max(highs[s_24:i]))
            fb_pdl = float(np.min(lows[s_24:i]))
        else:
            prior_r_hi = max(h_i, c_i + atr_i)
            prior_r_lo = min(l_i, c_i - atr_i)
            fb_pdh = prior_r_hi
            fb_pdl = prior_r_lo

        eff_pdh = prev_day_hi if math.isfinite(prev_day_hi) else fb_pdh
        eff_pdl = prev_day_lo if math.isfinite(prev_day_lo) else fb_pdl
        pdh_arr[i] = eff_pdh
        pdl_arr[i] = eff_pdl

        # Active dealing range including current closed bar bounds for location `range_pct`
        r_hi = max(prior_r_hi, h_i)
        r_lo = min(prior_r_lo, l_i)
        range_high[i] = r_hi
        range_low[i] = r_lo
        span = max(r_hi - r_lo, atr_i * 0.5, 1e-9)
        range_pct[i] = _clamp((c_i - r_lo) / span, 0.0, 1.0)

        pdh_dist_atr[i] = _clamp((eff_pdh - c_i) / atr_i, -6.0, 6.0)
        pdl_dist_atr[i] = _clamp((c_i - eff_pdl) / atr_i, -6.0, 6.0)
        # Nearest boundary distance (negative near PDH resistance, positive near PDL support)
        if abs(eff_pdh - c_i) <= abs(c_i - eff_pdl):
            signed_pdh_pdl_atr[i] = -_clamp((eff_pdh - c_i) / atr_i, -4.0, 4.0)
        else:
            signed_pdh_pdl_atr[i] = _clamp((c_i - eff_pdl) / atr_i, -4.0, 4.0)

        # Swing Failure Pattern (`SFP`) on closed bar `i`:
        # Bullish SFP: sweeps below `PDL` or `prior_r_lo` and closes back above!
        bar_rng = max(h_i - l_i, 1e-9)
        lo_wick = (min(o_i, c_i) - l_i) / bar_rng
        up_wick = (h_i - max(o_i, c_i)) / bar_rng

        swept_pdl = i >= 4 and (l_i < eff_pdl and c_i > eff_pdl)
        swept_rlo = i >= 4 and (l_i < prior_r_lo and c_i > prior_r_lo)
        if (swept_pdl or swept_rlo) and (lo_wick >= 0.30 or c_i > o_i):
            ref_lvl = eff_pdl if swept_pdl else prior_r_lo
            depth_atr = max(0.05, (ref_lvl - l_i) / atr_i)
            sfp_bull[i] = _clamp(0.75 + depth_atr * 0.8 + lo_wick * 0.6, 0.5, 2.0)

        swept_pdh = i >= 4 and (h_i > eff_pdh and c_i < eff_pdh)
        swept_rhi = i >= 4 and (h_i > prior_r_hi and c_i < prior_r_hi)
        if (swept_pdh or swept_rhi) and (up_wick >= 0.30 or c_i < o_i):
            ref_lvl = eff_pdh if swept_pdh else prior_r_hi
            depth_atr = max(0.05, (h_i - ref_lvl) / atr_i)
            sfp_bear[i] = _clamp(0.75 + depth_atr * 0.8 + up_wick * 0.6, 0.5, 2.0)

        # Update current UTC day extremes AFTER evaluating against prior day
        if h_i > cur_day_hi:
            cur_day_hi = h_i
        if l_i < cur_day_lo:
            cur_day_lo = l_i

    return {
        "pdh": pdh_arr,
        "pdl": pdl_arr,
        "range_high": range_high,
        "range_low": range_low,
        "range_pct": range_pct,
        "pdh_dist_atr": pdh_dist_atr,
        "pdl_dist_atr": pdl_dist_atr,
        "signed_pdh_pdl_atr": signed_pdh_pdl_atr,
        "sfp_bull": sfp_bull,
        "sfp_bear": sfp_bear,
    }


# ============================================================================
# 4. `XAUUSD` / FX / INDICES ASIAN SESSION RANGE + LONDON/NY KILLZONE ENGINE
# ============================================================================


def compute_asia_and_killzone_arrays(
    times: np.ndarray,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    atr14: np.ndarray,
    rvol20: np.ndarray,
    pdh: Optional[np.ndarray] = None,
    pdl: Optional[np.ndarray] = None,
) -> dict[str, np.ndarray]:
    """
    Tracks exact Asian Session Range (`00:00–07:00 UTC` / `03:00–10:00 TSİ` High & Low)
    and detects London (`07:00–11:00 UTC`) & NY (`12:00–16:00 UTC`) Killzone Judas Swing /
    Stop-Raid + Fair Value Gap (`FVG`) setups.
    """
    n = len(closes)
    asia_high = np.full(n, np.nan, dtype=np.float64)
    asia_low = np.full(n, np.nan, dtype=np.float64)
    killzone_code = np.zeros(n, dtype=np.int8)  # 0=None, 1=London (07-11 UTC), 2=NY (12-16 UTC)
    judas_bull = np.zeros(n, dtype=np.float64)
    judas_bear = np.zeros(n, dtype=np.float64)
    fvg_bull = np.zeros(n, dtype=bool)
    fvg_bear = np.zeros(n, dtype=bool)

    cur_day = -1
    a_hi = float("nan")
    a_lo = float("nan")

    for i in range(n):
        ts_i = int(times[i]) if len(times) > i else 0
        day_k = ts_i // 86400
        utc_hr = (ts_i // 3600) % 24 if ts_i > 0 else 12
        h_i = float(highs[i])
        l_i = float(lows[i])
        c_i = float(closes[i])
        o_i = float(opens[i])
        atr_i = max(float(atr14[i]), 1e-9)
        rv_i = float(rvol20[i]) if len(rvol20) > i else 1.0

        if day_k != cur_day:
            cur_day = day_k
            a_hi = float("nan")
            a_lo = float("nan")

        if 0 <= utc_hr < 7:
            a_hi = h_i if not math.isfinite(a_hi) else max(a_hi, h_i)
            a_lo = l_i if not math.isfinite(a_lo) else min(a_lo, l_i)

        asia_high[i] = a_hi
        asia_low[i] = a_lo

        if 7 <= utc_hr < 11:
            killzone_code[i] = 1
        elif 12 <= utc_hr < 16:
            killzone_code[i] = 2

        if i >= 2:
            fvg_bull[i] = l_i > float(highs[i - 2])
            fvg_bear[i] = h_i < float(lows[i - 2])

        if killzone_code[i] in (1, 2) and i >= 3:
            rec_lo = float(np.min(lows[max(0, i - 2) : i + 1]))
            rec_hi = float(np.max(highs[max(0, i - 2) : i + 1]))
            body_atr = abs(c_i - o_i) / atr_i

            pdl_i = float(pdl[i]) if (pdl is not None and len(pdl) > i and math.isfinite(float(pdl[i]))) else float("nan")
            pdh_i = float(pdh[i]) if (pdh is not None and len(pdh) > i and math.isfinite(float(pdh[i]))) else float("nan")

            swept_asia_lo = math.isfinite(a_lo) and rec_lo < a_lo and c_i > a_lo
            swept_pdl_lo = math.isfinite(pdl_i) and rec_lo < pdl_i and c_i > pdl_i
            bull_disp = (c_i > o_i) and (body_atr >= 1.15 or bool(fvg_bull[i]) or ((min(o_i, c_i) - l_i) / max(h_i - l_i, 1e-9) >= 0.40))
            if (swept_asia_lo or swept_pdl_lo) and bull_disp and rv_i >= 1.10:
                judas_bull[i] = _clamp(1.0 + (0.45 if fvg_bull[i] else 0.0) + min(0.55, (body_atr - 0.8) * 0.4), 0.8, 2.0)

            swept_asia_hi = math.isfinite(a_hi) and rec_hi > a_hi and c_i < a_hi
            swept_pdh_hi = math.isfinite(pdh_i) and rec_hi > pdh_i and c_i < pdh_i
            bear_disp = (c_i < o_i) and (body_atr >= 1.15 or bool(fvg_bear[i]) or ((h_i - max(o_i, c_i)) / max(h_i - l_i, 1e-9) >= 0.40))
            if (swept_asia_hi or swept_pdh_hi) and bear_disp and rv_i >= 1.10:
                judas_bear[i] = _clamp(1.0 + (0.45 if fvg_bear[i] else 0.0) + min(0.55, (body_atr - 0.8) * 0.4), 0.8, 2.0)

    return {
        "asia_high": asia_high,
        "asia_low": asia_low,
        "killzone_code": killzone_code,
        "judas_bull": judas_bull,
        "judas_bear": judas_bear,
        "fvg_bull": fvg_bull,
        "fvg_bear": fvg_bear,
    }


# ============================================================================
# 5. GLOBAL `BTC/USDT` LEADER ANCHOR & ALTCOIN `SMT` RELATIVE STRENGTH
# ============================================================================


class BtcLeaderStateTracker:
    """
    Maintains real-time `BTC/USDT` (`15m` / `1h`) closed-bar structure & `CVD` state in RAM.
    Allows deterministic override in unit tests / historical backtests (`0` lookahead!).
    """

    def __init__(self) -> None:
        self._override_state: Optional[dict[str, Any]] = None
        self._cached_state: Optional[dict[str, Any]] = None
        self._cached_ts: float = 0.0

    def set_override(self, state: Optional[dict[str, Any]]) -> None:
        self._override_state = dict(state) if state is not None else None

    @staticmethod
    def compute_from_candles(btc_candles: list[dict[str, Any]], timeframe: str = "15m", now_utc: Optional[float] = None) -> dict[str, Any]:
        closed_b, _, _ = split_closed_vs_forming_candles(btc_candles, timeframe=timeframe, now_utc=now_utc)
        if len(closed_b) < 16:
            return {
                "available": False,
                "ret_3_atr": 0.0,
                "cvd_z": 0.0,
                "is_dumping": False,
                "is_pumping": False,
                "swept_low_reclaimed": False,
                "swept_high_rejected": False,
            }

        sub = closed_b[-48:]
        o = np.array([float(x["open"]) for x in sub], dtype=np.float64)
        h = np.array([float(x["high"]) for x in sub], dtype=np.float64)
        l = np.array([float(x["low"]) for x in sub], dtype=np.float64)
        c = np.array([float(x["close"]) for x in sub], dtype=np.float64)
        v = np.array([float(x.get("volume", 1.0)) for x in sub], dtype=np.float64)
        tb = extract_taker_buy_array(sub)

        tr = np.maximum(h[1:] - l[1:], np.maximum(np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])))
        atr_btc = max(float(np.mean(tr[-14:])), abs(float(c[-1])) * 0.001, 1e-9)
        ret_3_atr = float(c[-1] - c[-4]) / atr_btc if len(c) >= 4 else 0.0

        cvd_pack = compute_kline_taker_cvd_arrays(o, h, l, c, v, tb)
        cvd_z = float(cvd_pack["taker_cvd_zscore"][-1])
        recent_cvd_mean = float(np.mean(cvd_pack["taker_cvd_zscore"][-3:]))

        prior_lo = float(np.min(l[-14:-2])) if len(l) >= 14 else float(np.min(l[:-1]))
        prior_hi = float(np.max(h[-14:-2])) if len(h) >= 14 else float(np.max(h[:-1]))
        rec_min = float(np.min(l[-2:]))
        rec_max = float(np.max(h[-2:]))

        swept_low_reclaimed = bool(rec_min < prior_lo and float(c[-1]) > prior_lo)
        swept_high_rejected = bool(rec_max > prior_hi and float(c[-1]) < prior_hi)

        is_dumping = bool(ret_3_atr < -0.80 and (cvd_z <= -0.45 or recent_cvd_mean <= -0.35))
        is_pumping = bool(ret_3_atr > 0.80 and (cvd_z >= 0.45 or recent_cvd_mean >= 0.35))

        return {
            "available": True,
            "ret_3_atr": round(ret_3_atr, 3),
            "cvd_z": round(cvd_z, 3),
            "recent_cvd_z": round(recent_cvd_mean, 3),
            "is_dumping": is_dumping,
            "is_pumping": is_pumping,
            "swept_low_reclaimed": swept_low_reclaimed,
            "swept_high_rejected": swept_high_rejected,
            "last_close": float(c[-1]),
            "atr_btc": atr_btc,
        }

    def get_live_state(self, now_utc: Optional[float] = None) -> dict[str, Any]:
        if self._override_state is not None:
            return dict(self._override_state)
        now = float(now_utc) if now_utc is not None else time.time()
        if self._cached_state is not None and (now - self._cached_ts) < 2.5:
            return self._cached_state
        try:
            from app.database import ring_store

            bars = ring_store.get_candles("BTC/USDT", "15m") or ring_store.get_candles("BTC/USDT", "5m") or []
            tf_used = "15m" if ring_store.get_candles("BTC/USDT", "15m") else "5m"
            st = self.compute_from_candles(bars, timeframe=tf_used, now_utc=now)
            self._cached_state = st
            self._cached_ts = now
            return st
        except Exception:
            return {
                "available": False,
                "ret_3_atr": 0.0,
                "cvd_z": 0.0,
                "is_dumping": False,
                "is_pumping": False,
                "swept_low_reclaimed": False,
                "swept_high_rejected": False,
            }


btc_leader_tracker = BtcLeaderStateTracker()


def evaluate_altcoin_btc_smt(
    symbol: str,
    direction: str,
    alt_highs: np.ndarray,
    alt_lows: np.ndarray,
    alt_closes: np.ndarray,
    alt_atr: float,
    alt_cvd_z: float,
    btc_state: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    Evaluates Altcoin vs `BTC/USDT` Leader Filter & SMT Relative Strength:
      - Blocks Altcoin `BUY` when `BTC/USDT` is actively dumping (`ret_3_atr < -0.80` + negative `CVD`).
      - Boosts conviction `+10.0` on Altcoin Bullish SMT (holding Higher Low while `BTC` sweeps low & reclaims,
        or strong relative strength while `BTC` stabilizes).
    """
    st = btc_state if btc_state is not None else btc_leader_tracker.get_live_state()
    if not st.get("available") or symbol in ("BTC/USDT", "BTCUSDT"):
        return {"blocked": False, "score_delta": 0.0, "smt_score": 0.0, "reason_tr": ""}

    d = direction.upper()
    btc_ret = float(st.get("ret_3_atr", 0.0) or 0.0)
    btc_cvd = float(st.get("cvd_z", 0.0) or 0.0)
    alt_ret_3 = (float(alt_closes[-1] - alt_closes[-4]) / max(alt_atr, 1e-9)) if len(alt_closes) >= 4 else 0.0
    rel_strength = _clamp(alt_ret_3 - btc_ret, -3.0, 3.0)

    if d == "BUY" and bool(st.get("is_dumping")):
        return {
            "blocked": True,
            "score_delta": -25.0,
            "smt_score": rel_strength,
            "reason_tr": (
                f"BTC/USDT lider akışı sert satışta (3-mum {btc_ret:+.2f} ATR · CVD z={btc_cvd:+.2f}) "
                f"olduğu için {symbol} sahte kırılım (Long tuzağı) engellendi"
            ),
        }

    if d == "SELL" and bool(st.get("is_pumping")) and alt_cvd_z > -0.20:
        return {
            "blocked": True,
            "score_delta": -20.0,
            "smt_score": rel_strength,
            "reason_tr": (
                f"BTC/USDT lider akışı güçlü alımda (+{btc_ret:.2f} ATR · pozitif CVD) "
                f"olduğu için {symbol} erken Short tuzağı engellendi"
            ),
        }

    # Bullish SMT Relative Strength: Altcoin holds Higher Low while BTC swept low & reclaimed!
    if len(alt_lows) >= 14:
        alt_prior_lo = float(np.min(alt_lows[-14:-2]))
        alt_rec_lo = float(np.min(alt_lows[-2:]))
        alt_prior_hi = float(np.max(alt_highs[-14:-2]))
        alt_rec_hi = float(np.max(alt_highs[-2:]))

        if d == "BUY" and alt_rec_lo > alt_prior_lo and (bool(st.get("swept_low_reclaimed")) or rel_strength >= 0.85) and alt_cvd_z >= 0.0:
            return {
                "blocked": False,
                "score_delta": 10.0,
                "smt_score": max(1.0, rel_strength),
                "reason_tr": f"🔥 {symbol} Pozitif SMT Göreli Güç (+10p): BTC likidite süpürürken yüksek dip korundu + pozitif CVD",
            }
        if d == "SELL" and alt_rec_hi < alt_prior_hi and (bool(st.get("swept_high_rejected")) or rel_strength <= -0.85) and alt_cvd_z <= 0.0:
            return {
                "blocked": False,
                "score_delta": 10.0,
                "smt_score": min(-1.0, rel_strength),
                "reason_tr": f"🔥 {symbol} Negatif SMT Göreli Zayıflık (+10p): BTC tepe süpürürken düşük tepe + negatif CVD",
            }

    return {"blocked": False, "score_delta": 0.0, "smt_score": rel_strength, "reason_tr": ""}


# ============================================================================
# 6. `NaN`-SAFE DERIVATIVES (`OI` + `FUNDING`) CROWD-TRAP VETO & SQLITE STORE
# ============================================================================


def normalize_funding_rate_pct(raw_funding: Optional[float]) -> float:
    """
    Converts Binance decimal funding rate (e.g. `0.00035` -> `+0.035%`) OR already-percent
    test values (`abs > 0.005` when passed explicitly in `%` if flagged, else raw decimal * 100).
    Returns `float('nan')` whenever `raw_funding` is `None` or `NaN` — NEVER `0.0`!
    """
    if raw_funding is None:
        return float("nan")
    try:
        val = float(raw_funding)
    except (TypeError, ValueError):
        return float("nan")
    if not math.isfinite(val):
        return float("nan")
    # Binance raw decimal funding is bounded roughly in [-0.03, +0.03] (i.e. -3% .. +3%).
    # 0.00035 raw decimal == +0.035%. If caller passes raw decimal (abs <= 0.015), multiply by 100.
    if abs(val) <= 0.015:
        return val * 100.0
    return val


def evaluate_crypto_derivatives_veto(
    symbol: str,
    direction: str,
    cvd_z: float,
    range_pct: float,
    funding_rate_pct: float = float("nan"),
    oi_delta_pct: float = float("nan"),
    is_breakout: bool = True,
) -> dict[str, Any]:
    """
    Live `OI + Funding` Crowd-Trap Veto:
      - Veto breakout `BUY` when `funding_rate_pct > +0.035%` with stalling/negative `CVD` (`cvd_z <= 0.15`).
      - Veto breakdown `SELL` when `funding_rate_pct < -0.020%` at discount support (`range_pct <= 0.30`).
      - `NaN`-safe: when derivatives are unavailable (`math.isnan`), returns `blocked=False` cleanly.
    """
    d = direction.upper()
    if math.isfinite(funding_rate_pct):
        if d == "BUY" and is_breakout and funding_rate_pct > 0.035 and cvd_z <= 0.15:
            return {
                "blocked": True,
                "reason_tr": (
                    f"{symbol} kalabalık Long tuzağı engellendi: Fonlama +{funding_rate_pct:.3f}% (> +0.035%) "
                    f"iken Taker CVD zayıf (z={cvd_z:+.2f})"
                ),
            }
        if d == "SELL" and funding_rate_pct < -0.020 and range_pct <= 0.30:
            return {
                "blocked": True,
                "reason_tr": (
                    f"{symbol} dip Short sıkıştırma (Short Squeeze) tuzağı engellendi: "
                    f"İndirim bölgesinde (%{range_pct * 100:.0f}) negatif fonlama ({funding_rate_pct:+.3f}%)"
                ),
            }
    return {"blocked": False, "reason_tr": ""}


class DerivativesHistoryStore:
    """
    SQLite persistence & Bootcamp backfill for Crypto `funding_rate_pct` (180d+) and `oi_delta_pct` (30d+).
    GUARANTEE: Missing timestamps ALWAYS return `(float('nan'), float('nan'))` — NEVER `(0.0, 0.0)`!
    """

    DDL = """
    CREATE TABLE IF NOT EXISTS derivatives_history (
        symbol TEXT NOT NULL,
        ts_bucket INTEGER NOT NULL,
        funding_rate_pct REAL,
        oi_delta_pct REAL,
        source TEXT NOT NULL DEFAULT 'LIVE',
        PRIMARY KEY (symbol, ts_bucket)
    );
    CREATE INDEX IF NOT EXISTS idx_deriv_hist_sym_ts ON derivatives_history(symbol, ts_bucket);
    """

    def __init__(self) -> None:
        self._ready_path: Optional[str] = None

    def _connect(self) -> sqlite3.Connection:
        from app.core.volume_guard import apply_lean_wal_pragmas_sync

        p = Path(settings.ephemeral_candles_db_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(p), timeout=10.0)
        conn.row_factory = sqlite3.Row
        apply_lean_wal_pragmas_sync(conn, is_tmp=True)
        if self._ready_path != str(p) or not p.exists():
            conn.executescript(self.DDL)
            conn.commit()
            self._ready_path = str(p)
        return conn

    def record_snapshot_sync(
        self,
        symbol: str,
        ts_sec: int,
        funding_raw_or_pct: Optional[float],
        oi_delta_pct: Optional[float],
        source: str = "LIVE",
        raw_is_decimal: bool = True,
    ) -> None:
        bkt = (int(ts_sec) // 900) * 900
        f_pct: Optional[float] = None
        if funding_raw_or_pct is not None and math.isfinite(float(funding_raw_or_pct)):
            f_pct = float(funding_raw_or_pct) * 100.0 if raw_is_decimal else float(funding_raw_or_pct)
        oi_v: Optional[float] = None
        if oi_delta_pct is not None and math.isfinite(float(oi_delta_pct)):
            oi_v = float(oi_delta_pct)
        if f_pct is None and oi_v is None:
            return
        conn = self._connect()
        try:
            conn.execute(
                """
                INSERT INTO derivatives_history (symbol, ts_bucket, funding_rate_pct, oi_delta_pct, source)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(symbol, ts_bucket) DO UPDATE SET
                    funding_rate_pct = COALESCE(excluded.funding_rate_pct, derivatives_history.funding_rate_pct),
                    oi_delta_pct = COALESCE(excluded.oi_delta_pct, derivatives_history.oi_delta_pct)
                """,
                (symbol, bkt, f_pct, oi_v, source),
            )
            conn.commit()
        finally:
            conn.close()

    def load_series_for_timestamps_sync(
        self,
        symbol: str,
        times: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Maps historical `derivatives_history` onto bar `times`, returning `(oi_delta_arr, funding_crowding_z_arr)`.
        STRICT ZERO-SKEW CONTRACT: Every bar without real derivatives data receives `np.nan` — NEVER `0.0`!
        """
        n = len(times)
        oi_arr = np.full(n, np.nan, dtype=np.float64)
        fund_z_arr = np.full(n, np.nan, dtype=np.float64)
        if n == 0:
            return oi_arr, fund_z_arr

        min_t = int(times[0]) - 28800
        max_t = int(times[-1]) + 3600
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT ts_bucket, funding_rate_pct, oi_delta_pct
                FROM derivatives_history
                WHERE symbol = ? AND ts_bucket >= ? AND ts_bucket <= ?
                ORDER BY ts_bucket ASC
                """,
                (symbol, min_t, max_t),
            ).fetchall()
        except Exception:
            rows = []
        finally:
            conn.close()

        if not rows:
            return oi_arr, fund_z_arr

        f_points = [(int(r["ts_bucket"]), float(r["funding_rate_pct"])) for r in rows if r["funding_rate_pct"] is not None]
        o_points = [(int(r["ts_bucket"]), float(r["oi_delta_pct"])) for r in rows if r["oi_delta_pct"] is not None]

        # Causal carry-forward within valid horizon (8h for 8-hourly funding, 2h for hourly OI)
        f_idx = 0
        o_idx = 0
        for i in range(n):
            t_i = int(times[i])
            while f_idx + 1 < len(f_points) and f_points[f_idx + 1][0] <= t_i:
                f_idx += 1
            if f_points and f_points[f_idx][0] <= t_i and (t_i - f_points[f_idx][0]) <= 32400:
                # Normalize funding pct around typical +0.01% baseline -> z-score proxy (`+0.035%` -> `+2.5z`)
                fund_z_arr[i] = _clamp((f_points[f_idx][1] - 0.010) / 0.010, -5.0, 5.0)

            while o_idx + 1 < len(o_points) and o_points[o_idx + 1][0] <= t_i:
                o_idx += 1
            if o_points and o_points[o_idx][0] <= t_i and (t_i - o_points[o_idx][0]) <= 7200:
                oi_arr[i] = _clamp(o_points[o_idx][1], -25.0, 25.0)

        return oi_arr, fund_z_arr

    async def backfill_crypto_derivatives(self, symbols: list[str], days: int = 180) -> int:
        """
        Backfills 180d `/fapi/v1/fundingRate` and 30d `/futures/data/openInterestHist` from Binance USD-M
        when reachable. Bounded timeout, zero synthetic fill (`NaN` preserved where unreachable).
        """
        inserted = 0
        now_ms = int(time.time() * 1000)
        start_fund_ms = now_ms - int(days) * 86400 * 1000
        async with httpx.AsyncClient(timeout=2.8) as client:
            for sym in symbols:
                if "/" not in sym and not sym.endswith("USDT"):
                    continue
                pair = sym.replace("/", "").upper()
                batch_rows: list[tuple[str, int, Optional[float], Optional[float], str]] = []
                try:
                    rf = await client.get(
                        f"{FUTURES_REST_BASES[0]}/fapi/v1/fundingRate",
                        params={"symbol": pair, "startTime": start_fund_ms, "limit": 1000},
                    )
                    if rf.status_code in (403, 451):
                        break
                    if rf.status_code == 200:
                        for item in rf.json() or []:
                            ts_b = (int(item["fundingTime"]) // 1000 // 900) * 900
                            f_pct = float(item["fundingRate"]) * 100.0
                            batch_rows.append((sym, ts_b, f_pct, None, "BINANCE_FAPI_180D"))
                except Exception:
                    break

                try:
                    ro = await client.get(
                        f"{FUTURES_REST_BASES[0]}/futures/data/openInterestHist",
                        params={"symbol": pair, "period": "1h", "limit": 500},
                    )
                    if ro.status_code == 200:
                        arr_o = ro.json() or []
                        for k in range(1, len(arr_o)):
                            prev_oi = float(arr_o[k - 1].get("sumOpenInterest", 0.0) or 0.0)
                            cur_oi = float(arr_o[k].get("sumOpenInterest", 0.0) or 0.0)
                            if prev_oi > 0:
                                oi_d = round((cur_oi - prev_oi) / prev_oi * 100.0, 4)
                                ts_b = (int(arr_o[k]["timestamp"]) // 1000 // 900) * 900
                                batch_rows.append((sym, ts_b, None, oi_d, "BINANCE_OI_30D"))
                except Exception:
                    pass

                if batch_rows:
                    def _write_batch(rows_in: list[tuple[str, int, Optional[float], Optional[float], str]]) -> int:
                        conn = self._connect()
                        try:
                            conn.executemany(
                                """
                                INSERT INTO derivatives_history (symbol, ts_bucket, funding_rate_pct, oi_delta_pct, source)
                                VALUES (?, ?, ?, ?, ?)
                                ON CONFLICT(symbol, ts_bucket) DO UPDATE SET
                                    funding_rate_pct = COALESCE(excluded.funding_rate_pct, derivatives_history.funding_rate_pct),
                                    oi_delta_pct = COALESCE(excluded.oi_delta_pct, derivatives_history.oi_delta_pct)
                                """,
                                rows_in,
                            )
                            conn.commit()
                            return len(rows_in)
                        finally:
                            conn.close()

                    inserted += await asyncio.to_thread(_write_batch, batch_rows)
        return inserted


derivatives_store = DerivativesHistoryStore()


# ============================================================================
# 7. UNIFIED `v10.1` LOCATION, ORDERFLOW, KILLZONE, FAST-TF POI & EXPERT COMMENTARY
# ============================================================================


def evaluate_v10_1_bar_gate(
    *,
    symbol: str,
    asset_class: str,
    timeframe: str,
    direction: str,
    idx: int,
    times: np.ndarray,
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    atr_val: float,
    hurst_val: float,
    rvol_val: float,
    vwap_z: float,
    roundtrip_cost_px: float,
    tp1_dist: float,
    dr_pack: dict[str, np.ndarray],
    cvd_pack: dict[str, np.ndarray],
    kz_pack: dict[str, np.ndarray],
    btc_state: Optional[dict[str, Any]] = None,
    live_funding_pct: float = float("nan"),
    live_oi_delta_pct: float = float("nan"),
    is_breakout: bool = False,
) -> dict[str, Any]:
    """
    Evaluates all Institutional v10.1 structural & orderflow rules at closed bar `idx`:
      1. `PDH / PDL` + `4H` Dealing-Range Location Filter (`Premium > 0.85`, `Discount < 0.15`, `Mid-Range Chop 0.42..0.58`),
      2. Crypto `CVD` + `BTC/USDT` Leader SMT + `OI/Funding` Crowd-Trap Veto,
      3. TradFi (`XAUUSD`/FX/Indices) Asian Range Sweep + London/NY Killzone Boost,
      4. Fast-Chart (`1m / 5m / 10m`) `5.0x` Roundtrip Cost & `HTF POI` Interaction Shield,
      5. Plain-Turkish `expert_reason_tr` explaining the exact real-world market structure.
    """
    d = direction.upper()
    tf_norm = str(timeframe or "15m").lower()
    c_i = float(closes[idx])
    rng_pct = float(dr_pack["range_pct"][idx])
    pdh_v = float(dr_pack["pdh"][idx])
    pdl_v = float(dr_pack["pdl"][idx])
    pdh_d_atr = float(dr_pack["pdh_dist_atr"][idx])
    pdl_d_atr = float(dr_pack["pdl_dist_atr"][idx])
    sfp_bull = float(dr_pack["sfp_bull"][idx])
    sfp_bear = float(dr_pack["sfp_bear"][idx])

    cvd_z = float(cvd_pack["taker_cvd_zscore"][idx])
    cvd_div = float(cvd_pack["cvd_price_divergence"][idx])

    kz_code = int(kz_pack["killzone_code"][idx])
    judas_bull = float(kz_pack["judas_bull"][idx])
    judas_bear = float(kz_pack["judas_bear"][idx])
    fvg_bull = bool(kz_pack["fvg_bull"][idx])
    fvg_bear = bool(kz_pack["fvg_bear"][idx])
    asia_hi = float(kz_pack["asia_high"][idx])
    asia_lo = float(kz_pack["asia_low"][idx])

    score_delta = 0.0
    reasons_tr: list[str] = []

    # ---- A. Mid-Range Chop Lock (`0.42 <= range_pct <= 0.58` when `Hurst < 0.52`)
    if 0.42 <= rng_pct <= 0.58 and hurst_val < 0.52 and sfp_bull <= 0.0 and sfp_bear <= 0.0 and judas_bull <= 0.0 and judas_bear <= 0.0:
        return {
            "approved": False,
            "veto_code": "MID_RANGE_CHOP_LOCK",
            "score_delta": -30.0,
            "reason_tr": (
                f"{symbol} 4S menzilin tam ortasında (%{rng_pct * 100:.0f} denge bandı · Hurst {hurst_val:.2f}) — "
                f"testere riski nedeniyle PUSUDA BEKLENİYOR"
            ),
        }

    # ---- B. Premium Exhaustion Lock (`range_pct > 0.85` or within `0.35 * ATR` below unmitigated `PDH`)
    near_below_pdh = 0.0 <= pdh_d_atr <= 0.35
    if d == "BUY" and (rng_pct > 0.85 or near_below_pdh):
        clean_pdh_expansion = hurst_val > 0.58 and c_i > pdh_v and rvol_val >= 1.60
        if not clean_pdh_expansion:
            return {
                "approved": False,
                "veto_code": "PREMIUM_EXHAUSTION_LOCK",
                "score_delta": -28.0,
                "reason_tr": (
                    f"{symbol} 4S direnç tepesinde (%{rng_pct * 100:.0f} Premium menzil · PDH {pdh_v:.4g}) — "
                    f"tepeden FOMO Long tuzağı engellendi"
                ),
            }
        score_delta += 5.0
        reasons_tr.append(f"PDH ({pdh_v:.4g}) yüksek hacimli ({rvol_val:.1f}x) kurumsal kırılım")

    if d == "SELL" and sfp_bear > 0.0 and (rng_pct >= 0.72 or pdh_d_atr <= 0.50):
        score_delta += 12.0
        reasons_tr.append(f"PDH/4S tepe likidite süpürmesi (Bearish SFP) ve kapanış teyidi")

    # ---- C. Discount Exhaustion Lock (`range_pct < 0.15` or within `0.35 * ATR` above unmitigated `PDL`)
    near_above_pdl = 0.0 <= pdl_d_atr <= 0.35
    if d == "SELL" and (rng_pct < 0.15 or near_above_pdl):
        clean_pdl_breakdown = hurst_val > 0.58 and c_i < pdl_v and rvol_val >= 1.60
        if not clean_pdl_breakdown:
            return {
                "approved": False,
                "veto_code": "DISCOUNT_EXHAUSTION_LOCK",
                "score_delta": -28.0,
                "reason_tr": (
                    f"{symbol} 4S destek dibinde (%{rng_pct * 100:.0f} İndirim bölgesi · PDL {pdl_v:.4g}) — "
                    f"dipten geç Short tuzağı engellendi"
                ),
            }
        score_delta += 5.0
        reasons_tr.append(f"PDL ({pdl_v:.4g}) yüksek hacimli ({rvol_val:.1f}x) kırılım")

    if d == "BUY" and sfp_bull > 0.0 and (rng_pct <= 0.28 or pdl_d_atr <= 0.50):
        score_delta += 12.0
        reasons_tr.append(f"PDL/4S dip likidite süpürmesi (Bullish SFP) ve üstünde kapanış")

    # ---- D. Asset-Class Specialized Institutional Confluence
    if asset_class == "CRYPTO":
        # 1) Taker CVD absorption / rejection requirement
        if d == "BUY" and cvd_z < -0.55 and cvd_div < 0.15:
            return {
                "approved": False,
                "veto_code": "NEGATIVE_TAKER_CVD",
                "score_delta": -22.0,
                "reason_tr": f"{symbol} Taker CVD satış baskısında (z={cvd_z:+.2f}) olduğu için zayıf AL sinyali elendi",
            }
        if d == "SELL" and cvd_z > 0.55 and cvd_div > -0.15:
            return {
                "approved": False,
                "veto_code": "POSITIVE_TAKER_CVD",
                "score_delta": -22.0,
                "reason_tr": f"{symbol} Taker CVD güçlü alıcı emilimi (z={cvd_z:+.2f}) gösterdiği için SAT sinyali elendi",
            }
        if (d == "BUY" and (cvd_z >= 0.35 or cvd_div >= 0.35)) or (d == "SELL" and (cvd_z <= -0.35 or cvd_div <= -0.35)):
            score_delta += 6.0
            reasons_tr.append(f"Taker CVD teyitli (z={cvd_z:+.2f})")

        # 2) Global BTC/USDT Leader Filter & Altcoin SMT Relative Strength
        smt_res = evaluate_altcoin_btc_smt(
            symbol=symbol,
            direction=d,
            alt_highs=highs[: idx + 1],
            alt_lows=lows[: idx + 1],
            alt_closes=closes[: idx + 1],
            alt_atr=atr_val,
            alt_cvd_z=cvd_z,
            btc_state=btc_state,
        )
        if smt_res["blocked"]:
            return {
                "approved": False,
                "veto_code": "BTC_LEADER_DUMP_VETO",
                "score_delta": float(smt_res["score_delta"]),
                "reason_tr": str(smt_res["reason_tr"]),
            }
        if float(smt_res["score_delta"]) != 0.0:
            score_delta += float(smt_res["score_delta"])
            if smt_res["reason_tr"]:
                reasons_tr.append(str(smt_res["reason_tr"]))

        # 3) Live OI + Funding Crowd-Trap Veto (`NaN`-safe)
        deriv_veto = evaluate_crypto_derivatives_veto(
            symbol=symbol,
            direction=d,
            cvd_z=cvd_z,
            range_pct=rng_pct,
            funding_rate_pct=live_funding_pct,
            oi_delta_pct=live_oi_delta_pct,
            is_breakout=is_breakout,
        )
        if deriv_veto["blocked"]:
            return {
                "approved": False,
                "veto_code": "FUNDING_CROWD_TRAP",
                "score_delta": -24.0,
                "reason_tr": str(deriv_veto["reason_tr"]),
            }
    else:
        # XAUUSD, Metals, Forex & Indices: Asia Range Sweep + London/NY Killzone Engine
        kz_name = "Londra" if kz_code == 1 else ("New York" if kz_code == 2 else "")
        if d == "BUY" and judas_bull > 0.0:
            score_delta += 14.0
            lvl_txt = f"{asia_lo:.5g}" if math.isfinite(asia_lo) else f"{pdl_v:.5g}"
            fvg_txt = " + yükseliş FVG tepkisi" if fvg_bull else " + kurumsal hacim mum kapanışı"
            reasons_tr.append(f"{symbol} {kz_name or 'Seans'} açılışında Asya/PDL dibini ({lvl_txt}) süpürüp üstünde kapattı (SFP){fvg_txt}")
        elif d == "SELL" and judas_bear > 0.0:
            score_delta += 14.0
            lvl_txt = f"{asia_hi:.5g}" if math.isfinite(asia_hi) else f"{pdh_v:.5g}"
            fvg_txt = " + düşüş FVG tepkisi" if fvg_bear else " + kurumsal hacim mum kapanışı"
            reasons_tr.append(f"{symbol} {kz_name or 'Seans'} açılışında Asya/PDH tepesini ({lvl_txt}) süpürüp altında kapattı (SFP){fvg_txt}")
        elif kz_code in (1, 2):
            score_delta += 5.0
            reasons_tr.append(f"{kz_name} Killzone kurumsal likidite penceresi aktif")

    # ---- E. Timeframe-Adaptive `1m / 5m / 10m` `HTF POI` & Roundtrip Cost Shield
    # v11.5: `3.2x` roundtrip cost when `RVOL >= 1.25` (real participation), else the strict `5.0x` shield.
    if tf_norm in ("1m", "5m", "10m"):
        fee_shield_mult = 3.2 if float(rvol_val) >= 1.25 else 5.0
        if tp1_dist < fee_shield_mult * roundtrip_cost_px:
            return {
                "approved": False,
                "veto_code": "FAST_TF_FEE_SHIELD",
                "score_delta": -25.0,
                "reason_tr": (
                    f"{symbol} ({tf_norm}) beklenen TP1 mesafesi komisyon/spread maliyetinin {fee_shield_mult:.1f}x altında — "
                    f"hızlı grafik komisyon erimesi engellendi"
                ),
            }
        at_pdh_pdl = abs(pdh_d_atr) <= 0.75 or abs(pdl_d_atr) <= 0.75 or sfp_bull > 0.0 or sfp_bear > 0.0
        at_asia = (math.isfinite(asia_lo) and abs(c_i - asia_lo) <= 0.75 * atr_val) or (
            math.isfinite(asia_hi) and abs(c_i - asia_hi) <= 0.75 * atr_val
        )
        at_vwap_band = abs(vwap_z) >= 1.45
        at_fvg_ob = fvg_bull or fvg_bear or rng_pct <= 0.28 or rng_pct >= 0.72
        if not (at_pdh_pdl or at_asia or at_vwap_band or at_fvg_ob):
            return {
                "approved": False,
                "veto_code": "FAST_TF_NO_HTF_POI",
                "score_delta": -20.0,
                "reason_tr": (
                    f"{symbol} ({tf_norm}) henüz 1S/4S kurumsal ilgi bölgesine (OB, FVG, PDH/PDL, Asya H/L veya VWAP ±1.5σ) "
                    f"temas etmedi — ara bölgede gürültü işlemi açılmaz"
                ),
            }
        reasons_tr.append(f"HTF kurumsal ilgi bölgesi (POI) teması doğrulandı")

    if not reasons_tr:
        reasons_tr.append(
            f"Kapalı mum yapısal onayı · Menzil %{rng_pct * 100:.0f} · Hurst {hurst_val:.2f}"
        )

    return {
        "approved": True,
        "veto_code": None,
        "score_delta": round(score_delta, 2),
        "range_pct": round(rng_pct, 3),
        "cvd_z": round(cvd_z, 3),
        "reason_tr": " · ".join(reasons_tr[:2]),
    }


def build_forming_bar_candidate_preview(
    forming_bar: Optional[dict[str, Any]],
    closed_candles: list[dict[str, Any]],
    spec: Any,
    timeframe: str,
    seconds_to_close: int,
) -> Optional[dict[str, Any]]:
    """
    Inspects ONLY the unclosed `forming_bar` against closed structural levels (`PDH/PDL`, `12-bar High/Low`)
    to surface a strictly non-executing `FORMING_WAIT_CLOSE` UI preview badge:
      `"⏳ Aday Kurulum — Mum Kapanışı Bekleniyor"`
    NEVER persisted to `signal_history_ledger` and NEVER executed!
    """
    if forming_bar is None or len(closed_candles) < 16:
        return None

    sub = closed_candles[-36:]
    highs = np.array([float(b["high"]) for b in sub], dtype=np.float64)
    lows = np.array([float(b["low"]) for b in sub], dtype=np.float64)
    closes = np.array([float(b["close"]) for b in sub], dtype=np.float64)
    tr = np.maximum(highs[1:] - lows[1:], np.maximum(np.abs(highs[1:] - closes[:-1]), np.abs(lows[1:] - closes[:-1])))
    atr_v = max(float(np.mean(tr[-14:])), getattr(spec, "pip_size", 0.0001) * 5.0)
    dec = int(getattr(spec, "decimals", 4))

    prior_hi = float(np.max(highs[-12:]))
    prior_lo = float(np.min(lows[-12:]))
    f_h = float(forming_bar.get("high", forming_bar.get("close", 0.0)))
    f_l = float(forming_bar.get("low", forming_bar.get("close", 0.0)))
    f_c = float(forming_bar.get("close", 0.0))
    f_ts = int(forming_bar.get("time", 0))

    bias = closed_trend_bias(closed_candles)
    cand_dir: Optional[str] = None
    note_tr = ""
    if f_h > prior_hi and f_c < prior_hi:
        cand_dir = "SELL"
        note_tr = f"Tepe likidite ({prior_hi:.{dec}f}) test ediliyor — SFP SAT onayı için mum kapanışı bekleniyor"
    elif f_l < prior_lo and f_c > prior_lo:
        cand_dir = "BUY"
        note_tr = f"Dip likidite ({prior_lo:.{dec}f}) süpürülüyor — SFP AL onayı için mum kapanışı bekleniyor"
    elif f_c > prior_hi + 0.15 * atr_v:
        cand_dir = "BUY"
        note_tr = f"Direnç ({prior_hi:.{dec}f}) üzerinde açık mum — sahte iğne olmaması için kapanış bekleniyor"
    elif f_c < prior_lo - 0.15 * atr_v:
        cand_dir = "SELL"
        note_tr = f"Destek ({prior_lo:.{dec}f}) altında açık mum — sahte iğne olmaması için kapanış bekleniyor"

    if cand_dir is None:
        return None
    # Never show a counter-trend candidate: on a clear closed-candle uptrend a "SELL" preview only confuses
    # (and the reverse). Without a clear trend both directions may show.
    if (bias == "BUY" and cand_dir == "SELL") or (bias == "SELL" and cand_dir == "BUY"):
        return None

    d_sign = 1.0 if cand_dir == "BUY" else -1.0
    sl_d = atr_v * 1.35
    return {
        "status": "FORMING_WAIT_CLOSE",
        "label_tr": "⏳ Aday Kurulum — Mum Kapanışı Bekleniyor",
        "direction": cand_dir,
        "bar_ts": f_ts,
        "timeframe": timeframe,
        "seconds_to_close": max(1, int(seconds_to_close)),
        "entry_price": round(f_c, dec),
        "sl_price": round(f_c - d_sign * sl_d, dec),
        "tp1_price": round(f_c + d_sign * (sl_d * 1.55), dec),
        "tp2_price": round(f_c + d_sign * (sl_d * 3.10), dec),
        "reason_tr": note_tr,
        "bias": bias,
        "stage_tr": "Mum kapanışı teyidi bekleniyor (kapanış onaylarsa AL/SAT olur)",
    }


def closed_trend_bias(closed_candles: list[dict[str, Any]]) -> str:
    """'BUY' / 'SELL' / 'NEUTRAL' from closed candles only: close and EMA20 on the same side of EMA50."""
    closes = np.array([float(b["close"]) for b in closed_candles[-150:]], dtype=np.float64)
    if len(closes) < 60:
        return "NEUTRAL"

    def ema(x: np.ndarray, n: int) -> float:
        k = 2.0 / (n + 1.0)
        v = float(x[0])
        for c in x[1:]:
            v = float(c) * k + v * (1.0 - k)
        return v

    e20, e50, c = ema(closes, 20), ema(closes, 50), float(closes[-1])
    if c > e50 and e20 > e50:
        return "BUY"
    if c < e50 and e20 < e50:
        return "SELL"
    return "NEUTRAL"
