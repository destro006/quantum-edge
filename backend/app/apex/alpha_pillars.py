"""
Asymmetric Dual-Book (`LONG Book` + `SHORT Book`) & 3 Orthogonal Deterministic Alpha Archetypes
for APEX (`APEX_TRUTH_V2`).

Eliminates V1.2 single-side paralysis (`BUY`-only / `SELL`-only), 1D EMA200 lag traps, and Spot Gold
unreliable volume vetoes on strictly closed bars (`0..idx` only):

  - Asymmetric Dual Book (`ApexDualBookParams`):
      Separate `long_params` and `short_params` calibrated per pair inside the Discovery window so
      both `BUY` and `SELL` remain active (`BUY+SELL`) as causal regimes shift, with stricter
      conviction thresholds (`min_conviction_score`) on a weaker side rather than hard-disabling it.

  - 3 Orthogonal Entry Archetypes (100% Causal):
      1. `COMPRESSION_BREAKOUT` (Sıkışma Kırılımı):
           Triggered from `COMPRESSION_COIL` without backward `ER_20` floor; requires `BOS` body
           displacement, anti-chase origin, `CLV`, participation, and `4H` non-opposition (`1h`/`2h`).
      2. `TREND_VALUE_SWEEP` (Trend İçi Likidite Süpürmesi / Denge Geri Çekilmesi):
           Triggered during `TREND_EXPANSION` anchored to `4H` structure (`1h`/`2h`) without
           requiring prior coil; fires on equilibrium pullback sweep or `EMA20/KAMA` reclaim + `CLV`.
      3. `STRUCTURAL_REVERSAL_CHOCH` (Likidite Süpürmesi + Market Yapısı Dönüşü):
           When price is extended `>= 2.0 ATR` from `4H EMA50`, sweeps a major `N`-bar swing high/low,
           and prints a confirmed `CHoCH` close beyond the last lower-high / higher-low with body
           `>= 0.75 * ATR` and strong `CLV`, allows counter-1D/4H reversal entries with tight
           structural stop-loss behind the sweep wick.

  - Spot Gold / Commodities / FX Participation Gate:
      Replaces unreliable `vol_z` with True Range Expansion (`tr / atr14`) + `CLV` + Body-to-Range
      ratio (`|close - open| / (high - low) >= 0.55`).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import logging
import math
import time
from typing import Any, Optional, Sequence

import httpx
import numpy as np

from app.apex.regime import (
    APEX_WARMUP_BARS,
    GOLD_SYMBOLS,
    causal_atr_adx_di,
    causal_ema,
    evaluate_regime_at,
    timeframe_to_seconds,
)
from app.apex.simulator import (
    ApexExitConfig,
    DEFAULT_APEX_EXIT,
    compute_structural_geometry,
)

logger = logging.getLogger("quantum_edge.apex.pillars")

BYBIT_REST_URL = "https://api.bybit.com"
OKX_REST_URL = "https://www.okx.com"

ARCHETYPE_COMPRESSION_BREAKOUT = "COMPRESSION_BREAKOUT"
ARCHETYPE_TREND_VALUE_SWEEP = "TREND_VALUE_SWEEP"
ARCHETYPE_STRUCTURAL_REVERSAL_CHOCH = "STRUCTURAL_REVERSAL_CHOCH"

ARCHETYPE_LABELS_TR: dict[str, str] = {
    ARCHETYPE_COMPRESSION_BREAKOUT: "Sıkışma Kırılımı",
    ARCHETYPE_TREND_VALUE_SWEEP: "Trend İçi Likidite Süpürmesi",
    ARCHETYPE_STRUCTURAL_REVERSAL_CHOCH: "Yapısal Dönüş (CHoCH)",
}

_DERIVATIVES_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_DERIVATIVES_TTL_SEC = 300.0

# Explicit Veto Priority Order (lower rank = higher priority constraint reported first!)
_VETO_PRIORITY: dict[str, int] = {
    "SIDE_DISABLED": 1,
    "HTF_MISALIGNED": 2,
    "ANTI_CHASE_OVEREXTENDED": 3,
    "RSI_EXHAUSTED": 4,
    "WEAK_EXPANSION_RANGE": 5,
    "WEAK_BODY_TO_RANGE": 6,
    "WEAK_CLV_WICK": 7,
    "LOW_VOLUME_ZSCORE": 8,
    "LOW_CONVICTION_SCORE": 9,
}


def is_non_orderbook_volume_asset(symbol: str, asset_class: str = "CRYPTO") -> bool:
    """
    Spot Gold (XAUUSD), Silver (XAGUSD), Forex, and CFD Indices lack reliable centralized
    orderbook volume in `vol_z`; they use `TR / ATR14 + CLV + Body-to-Range >= 0.55` instead.
    """
    sym_u = str(symbol or "").strip().upper()
    ac_u = str(asset_class or "").strip().upper()
    if sym_u in GOLD_SYMBOLS or sym_u in ("XAGUSD", "PAXGUSDT", "PAXG/USDT"):
        return True
    return ac_u in ("COMMODITIES", "FOREX", "INDICES", "GOLD", "FX", "METALS")


@dataclass(frozen=True)
class ApexPillarParams:
    """Deterministic, textbook-bounded parameter set for one directional book of APEX_TRUTH_V2."""

    er_min: float = 0.24
    chop_max: float = 61.8
    shock_vol_pct: float = 0.92
    bos_lookback: int = 10
    sweep_lookback: int = 5
    disp_body_atr: float = 0.85
    sweep_body_atr: float = 0.38
    choch_4h_ext_atr: float = 2.00
    choch_sweep_lookback: int = 16
    choch_body_atr: float = 0.75
    max_ema20_ext_atr: float = 2.05
    pullback_max_ext_atr: float = 1.30
    rsi_buy_max: float = 73.0
    rsi_sell_min: float = 27.0
    htf_min_bias: float = 0.14
    htf_non_oppose_min: float = -0.05
    require_coil: bool = False
    coil_bb_kc_max: float = 1.12
    coil_vol_pct_max: float = 0.38
    vol_z_min: float = 0.00
    sweep_vol_z_min: float = -0.25
    tr_exp_min: float = 0.85
    min_body_to_range: float = 0.55
    clv_buy_min: float = 0.65
    clv_sell_max: float = 0.35
    btc_oppose_bias: float = 0.24
    btc_shock_atr: float = 2.20
    swing_sl_lookback: int = 8
    sl_pad_atr: float = 0.35
    min_sl_atr: float = 1.30
    max_sl_atr: float = 2.40
    min_conviction_score: float = 0.0
    allow_sides: str = "BUY+SELL"


@dataclass(frozen=True)
class ApexDualBookParams:
    """Asymmetric regime-conditional dual book (`LONG Book` + `SHORT Book`) for a single pair."""

    long_params: ApexPillarParams
    short_params: ApexPillarParams
    allow_sides: str = "BUY+SELL"


INSTITUTIONAL_DEFAULT_PARAMS = ApexPillarParams()
BALANCED_DEFAULT_PARAMS = ApexPillarParams(
    er_min=0.21,
    chop_max=63.5,
    bos_lookback=8,
    sweep_lookback=5,
    disp_body_atr=0.78,
    sweep_body_atr=0.34,
    choch_4h_ext_atr=1.85,
    pullback_max_ext_atr=1.35,
    htf_min_bias=0.10,
    htf_non_oppose_min=-0.08,
    coil_bb_kc_max=1.16,
    vol_z_min=-0.05,
    sweep_vol_z_min=-0.35,
    min_body_to_range=0.52,
)


def params_from_dict(raw: Optional[dict[str, Any]], strictness_mode: str = "INSTITUTIONAL") -> ApexPillarParams:
    base = BALANCED_DEFAULT_PARAMS if str(strictness_mode).upper() == "BALANCED" else INSTITUTIONAL_DEFAULT_PARAMS
    if not isinstance(raw, dict) or not raw:
        return base
    kw: dict[str, Any] = {}
    for field_name in base.__dataclass_fields__:
        if field_name in raw and raw[field_name] is not None:
            kw[field_name] = raw[field_name]
        else:
            kw[field_name] = getattr(base, field_name)
    if str(strictness_mode).upper() == "BALANCED":
        kw["er_min"] = min(float(kw["er_min"]), 0.22)
        kw["vol_z_min"] = min(float(kw["vol_z_min"]), 0.0)
        kw["sweep_vol_z_min"] = min(float(kw["sweep_vol_z_min"]), -0.30)
        kw["min_conviction_score"] = max(0.0, float(kw["min_conviction_score"]) - 4.0)
    return ApexPillarParams(**kw)


def dual_book_from_entry(
    pair_entry: Optional[dict[str, Any]],
    strictness_mode: str = "INSTITUTIONAL",
) -> ApexDualBookParams:
    """Hydrate asymmetric `LONG Book` + `SHORT Book` from a registry entry (backwards-compatible)."""
    if not isinstance(pair_entry, dict):
        base = params_from_dict(None, strictness_mode=strictness_mode)
        return ApexDualBookParams(long_params=base, short_params=base, allow_sides="BUY+SELL")
    raw_long = pair_entry.get("long_params") or pair_entry.get("params")
    raw_short = pair_entry.get("short_params") or pair_entry.get("params")
    long_p = params_from_dict(raw_long, strictness_mode=strictness_mode)
    short_p = params_from_dict(raw_short, strictness_mode=strictness_mode)
    return ApexDualBookParams(long_params=long_p, short_params=short_p, allow_sides="BUY+SELL")


# ---------------------------------------------------------------------------
# Cross-Asset BTC Leader Alignment (Causal in both Backtest & Live)
# ---------------------------------------------------------------------------
def build_causal_btc_leader_arrays(
    base_times: np.ndarray,
    base_tf_sec: int,
    btc_4h_bars: Optional[Sequence[dict[str, Any]]] = None,
    btc_fast_bars: Optional[Sequence[dict[str, Any]]] = None,
    btc_fast_tf: str = "2h",
) -> dict[str, np.ndarray]:
    """
    Precompute causal BTC/USDT 4H structural bias and fast crash/spike impulse (in ATR units)
    aligned strictly to `btc_bar_close <= base_bar_close` so zero future BTC data ever leaks.
    """
    n = len(base_times)
    btc_bias = np.zeros(n, dtype=np.float64)
    btc_impulse_atr = np.zeros(n, dtype=np.float64)
    btc_available = np.zeros(n, dtype=bool)
    if n == 0:
        return {"bias": btc_bias, "impulse_atr": btc_impulse_atr, "available": btc_available}

    base_closes = base_times + int(base_tf_sec)

    if btc_4h_bars and len(btc_4h_bars) >= 60:
        bt4 = np.array([int(b["time"]) for b in btc_4h_bars], dtype=np.int64)
        bh4 = np.array([float(b["high"]) for b in btc_4h_bars], dtype=np.float64)
        bl4 = np.array([float(b["low"]) for b in btc_4h_bars], dtype=np.float64)
        bc4 = np.array([float(b["close"]) for b in btc_4h_bars], dtype=np.float64)
        _, batr4, _, _, _ = causal_atr_adx_di(bh4, bl4, bc4, 14)
        be50 = causal_ema(bc4, 50)
        be200 = causal_ema(bc4, 200)

        m4 = len(bc4)
        b_score4 = np.zeros(m4, dtype=np.float64)
        b_imp4 = np.zeros(m4, dtype=np.float64)
        for j in range(25, m4):
            at = float(batr4[j]) if math.isfinite(batr4[j]) and batr4[j] > 0 else max(bc4[j] * 0.005, 1e-9)
            sl50 = (float(be50[j]) - float(be50[j - 4])) / at
            if bc4[j] > be200[j] and be50[j] > be200[j]:
                b_score4[j] = min(1.0, 0.70 + 0.30 * math.tanh(sl50))
            elif bc4[j] < be200[j] and be50[j] < be200[j]:
                b_score4[j] = max(-1.0, -0.70 + 0.30 * math.tanh(sl50))
            else:
                b_score4[j] = 0.45 * math.tanh(sl50)
            b_imp4[j] = (float(bc4[j]) - float(bc4[j - 1])) / at

        closes4 = bt4 + 14400
        idx4 = np.searchsorted(closes4, base_closes, side="right") - 1
        ok4 = idx4 >= 25
        btc_bias[ok4] = b_score4[idx4[ok4]]
        btc_impulse_atr[ok4] = b_imp4[idx4[ok4]]
        btc_available[ok4] = True

    if btc_fast_bars and len(btc_fast_bars) >= 30:
        fast_sec = timeframe_to_seconds(btc_fast_tf)
        btf = np.array([int(b["time"]) for b in btc_fast_bars], dtype=np.int64)
        bhf = np.array([float(b["high"]) for b in btc_fast_bars], dtype=np.float64)
        blf = np.array([float(b["low"]) for b in btc_fast_bars], dtype=np.float64)
        bcf = np.array([float(b["close"]) for b in btc_fast_bars], dtype=np.float64)
        _, batrf, _, _, _ = causal_atr_adx_di(bhf, blf, bcf, 14)
        mf = len(bcf)
        imp_f = np.zeros(mf, dtype=np.float64)
        for j in range(15, mf):
            at = float(batrf[j]) if math.isfinite(batrf[j]) and batrf[j] > 0 else max(bcf[j] * 0.004, 1e-9)
            imp_f[j] = (float(bcf[j]) - float(bcf[j - 1])) / at
        closes_f = btf + fast_sec
        idxf = np.searchsorted(closes_f, base_closes, side="right") - 1
        okf = idxf >= 15
        fast_vals = imp_f[idxf[okf]]
        cur_vals = btc_impulse_atr[okf]
        btc_impulse_atr[okf] = np.where(np.abs(fast_vals) > np.abs(cur_vals), fast_vals, cur_vals)

    return {"bias": btc_bias, "impulse_atr": btc_impulse_atr, "available": btc_available}


# ---------------------------------------------------------------------------
# Crypto Derivatives Public Fallback (Binance -> Bybit -> OKX)
# ---------------------------------------------------------------------------
def _finite_float(val: Any) -> Optional[float]:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


async def fetch_live_derivatives_snapshot(symbol: str, allow_network: bool = True) -> dict[str, Any]:
    """
    Retrieve live crypto futures funding rate and 1h open-interest delta (%) using the clean
    Binance (`market_feed.derivatives`) -> Bybit -> OKX public fallback chain.
    Never raises; returns `available=False` gracefully when offline or non-crypto.
    """
    sym_u = str(symbol or "").strip().upper()
    if "/" not in sym_u and not sym_u.endswith("USDT"):
        return {"available": False, "source": "NON_CRYPTO", "funding_pct": None, "oi_delta_pct": None}

    coin = sym_u.split("/")[0].replace("USDT", "").strip()
    pair = f"{coin}USDT"
    now = time.time()

    cached = _DERIVATIVES_CACHE.get(pair)
    if cached is not None and (now - cached[0]) < _DERIVATIVES_TTL_SEC:
        return dict(cached[1])

    try:
        from app.market.feed import market_feed

        canon = f"{coin}/USDT"
        f_raw, oi_chg, ts_at = market_feed.derivatives.get(canon, (None, None, 0.0))
        f_val = _finite_float(f_raw)
        if f_val is not None and (now - float(ts_at or 0.0)) <= 3 * 3600:
            snap = {
                "available": True,
                "source": "BINANCE",
                "funding_pct": round(f_val * 100.0, 4),
                "oi_delta_pct": _finite_float(oi_chg),
            }
            _DERIVATIVES_CACHE[pair] = (now, snap)
            return dict(snap)
    except Exception:
        pass

    if not allow_network:
        return {"available": False, "source": "OFFLINE", "funding_pct": None, "oi_delta_pct": None}

    try:
        async with httpx.AsyncClient(timeout=4.5) as client:
            r_tk, r_oi = await asyncio.gather(
                client.get(f"{BYBIT_REST_URL}/v5/market/tickers", params={"category": "linear", "symbol": pair}),
                client.get(
                    f"{BYBIT_REST_URL}/v5/market/open-interest",
                    params={"category": "linear", "symbol": pair, "intervalTime": "1h", "limit": 2},
                ),
            )
            if r_tk.status_code == 200:
                lst = ((r_tk.json() or {}).get("result") or {}).get("list") or []
                f_bybit = _finite_float(lst[0].get("fundingRate")) if lst else None
                oi_bybit: Optional[float] = None
                if r_oi.status_code == 200:
                    rows = ((r_oi.json() or {}).get("result") or {}).get("list") or []
                    if len(rows) >= 2:
                        last_oi = _finite_float(rows[0].get("openInterest"))
                        prev_oi = _finite_float(rows[1].get("openInterest"))
                        if last_oi is not None and prev_oi and prev_oi > 0:
                            oi_bybit = round(((last_oi - prev_oi) / prev_oi) * 100.0, 3)
                if f_bybit is not None:
                    snap = {
                        "available": True,
                        "source": "BYBIT",
                        "funding_pct": round(f_bybit * 100.0, 4),
                        "oi_delta_pct": oi_bybit,
                    }
                    _DERIVATIVES_CACHE[pair] = (now, snap)
                    return dict(snap)
    except Exception:
        pass

    try:
        inst_id = f"{coin}-USDT-SWAP"
        async with httpx.AsyncClient(timeout=4.5) as client:
            r_f, r_oi = await asyncio.gather(
                client.get(f"{OKX_REST_URL}/api/v5/public/funding-rate", params={"instId": inst_id}),
                client.get(
                    f"{OKX_REST_URL}/api/v5/rubik/stat/contracts/open-interest-volume",
                    params={"ccy": coin, "period": "1H"},
                ),
            )
            if r_f.status_code == 200:
                data_f = (r_f.json() or {}).get("data") or []
                f_okx = _finite_float(data_f[0].get("fundingRate")) if data_f else None
                oi_okx: Optional[float] = None
                if r_oi.status_code == 200:
                    rows_oi = (r_oi.json() or {}).get("data") or []
                    if len(rows_oi) >= 2 and len(rows_oi[0]) >= 2 and len(rows_oi[1]) >= 2:
                        last_oi = _finite_float(rows_oi[0][1])
                        prev_oi = _finite_float(rows_oi[1][1])
                        if last_oi is not None and prev_oi and prev_oi > 0:
                            oi_okx = round(((last_oi - prev_oi) / prev_oi) * 100.0, 3)
                if f_okx is not None:
                    snap = {
                        "available": True,
                        "source": "OKX",
                        "funding_pct": round(f_okx * 100.0, 4),
                        "oi_delta_pct": oi_okx,
                    }
                    _DERIVATIVES_CACHE[pair] = (now, snap)
                    return dict(snap)
    except Exception:
        pass

    snap_unavail = {"available": False, "source": "UNAVAILABLE", "funding_pct": None, "oi_delta_pct": None}
    _DERIVATIVES_CACHE[pair] = (now, snap_unavail)
    return dict(snap_unavail)


# ---------------------------------------------------------------------------
# Gold / FX Macro Event & Spot-vs-PAXG Sanity Guard
# ---------------------------------------------------------------------------
HIGH_IMPACT_KEYWORDS: tuple[str, ...] = (
    "fomc",
    "fed ",
    "interest rate",
    "powell",
    "cpi",
    "inflation",
    "non-farm",
    "nonfarm",
    "nfp",
    "payroll",
    "pce",
    "ecb",
)


def check_macro_event_veto(
    symbol: str,
    asset_class: str,
    bar_close_ts: int,
    macro_events: Optional[Sequence[dict[str, Any]]] = None,
    window_minutes: int = 60,
) -> Optional[str]:
    """
    Enforce +-60m high-impact macro event veto (FOMC/CPI/NFP/Rate Decisions) for Gold (XAUUSD), FX & Indices.
    """
    ac_u = str(asset_class or "").upper()
    sym_u = str(symbol or "").upper()
    is_gold_or_fx = sym_u in GOLD_SYMBOLS or ac_u in ("COMMODITIES", "FOREX", "INDICES", "GOLD", "FX")
    if not is_gold_or_fx or not macro_events:
        return None

    relevant_ccys = {"USD", "XAU"}
    clean_sym = sym_u.replace("/", "")
    if len(clean_sym) >= 6:
        relevant_ccys.update({clean_sym[:3], clean_sym[3:6]})

    for ev in macro_events:
        if not isinstance(ev, dict):
            continue
        impact = str(ev.get("impact") or "").upper()
        title = str(ev.get("title") or "").strip()
        ccy = str(ev.get("currency") or "USD").upper()
        is_high = impact == "HIGH" or any(k in title.lower() for k in HIGH_IMPACT_KEYWORDS)
        if not is_high or (ccy and ccy not in relevant_ccys):
            continue

        ev_ts = _finite_float(ev.get("event_ts") or ev.get("timestamp"))
        if ev_ts is not None:
            diff_min = (ev_ts - float(bar_close_ts)) / 60.0
        else:
            diff_min = _finite_float(ev.get("minutes_until"))

        if diff_min is not None and abs(diff_min) <= float(window_minutes):
            when_tr = f"{int(round(diff_min))} dk sonra" if diff_min >= 0 else f"{int(round(-diff_min))} dk önce"
            label = f"{ccy} {title}".strip() or "FOMC/CPI/NFP"
            return f"Veto: Yüksek etkili makro veri penceresi (±{window_minutes} dk — {label}, {when_tr})"
    return None


def check_spot_vs_paxg_sanity(
    bar_ts: int,
    spot_bar: Optional[dict[str, Any]],
    paxg_bar: Optional[dict[str, Any]],
    atr_val: float,
) -> Optional[str]:
    """
    Guard XAUUSD against weekend/crypto-exchange PAXG wick divergence.
    Vetoes if Spot XAUUSD vs PAXG/USDT basis exceeds 3.0% or single-bar return diverges by > 0.65 ATR.
    """
    if not spot_bar or not paxg_bar:
        return None
    try:
        s_o, s_h, s_l, s_c = (
            float(spot_bar["open"]),
            float(spot_bar["high"]),
            float(spot_bar["low"]),
            float(spot_bar["close"]),
        )
        p_o, p_h, p_l, p_c = (
            float(paxg_bar["open"]),
            float(paxg_bar["high"]),
            float(paxg_bar["low"]),
            float(paxg_bar["close"]),
        )
    except (KeyError, TypeError, ValueError):
        return None

    if s_c <= 0 or p_c <= 0 or s_o <= 0 or p_o <= 0:
        return "Veto: Spot XAUUSD / PAXG doğrulama verisi eksik"

    basis_pct = abs((s_c / p_c) - 1.0) * 100.0
    if basis_pct > 3.0:
        return f"Veto: Spot XAUUSD ile PAXG vekili arasında aşırı fiyat farkı (%{basis_pct:.2f} > %3.0)"

    spot_ret = (s_c - s_o) / s_o
    paxg_ret = (p_c - p_o) / p_o
    spot_rng = (s_h - s_l) / s_o
    paxg_rng = (p_h - p_l) / p_o
    atr_rel = max(atr_val / s_c, 0.0020)

    if abs(spot_ret - paxg_ret) > 0.65 * atr_rel or abs(spot_rng - paxg_rng) > 0.95 * atr_rel:
        return "Veto: Spot XAUUSD ile PAXG vekili arasında fitil/getiri uyumsuzluğu — sahte vekil sinyali engellendi"
    return None


def compute_dual_book_readiness(
    reg: dict[str, Any],
    *,
    timeframe: str,
    long_prm: ApexPillarParams,
    short_prm: ApexPillarParams,
    allow_sides: str = "BUY+SELL",
) -> dict[str, Any]:
    """
    Compute live Turkish AL / SAT readiness badges for the chart status strip & X-Ray table,
    respecting the 4H-anchored hierarchy on `1h`/`2h` and `STRUCTURAL_REVERSAL_CHOCH` readiness.
    """
    tf_sec = timeframe_to_seconds(timeframe)
    h4 = float(reg.get("htf_4h_bias") or reg.get("htf_bias") or 0.0)
    hb = float(reg.get("htf_bias") or 0.0)
    ext4 = float(reg.get("htf_4h_ext_atr") or 0.0)
    primary = h4 if tf_sec <= 7200 else hb

    if not reg.get("allowed"):
        return {
            "long_ready": False,
            "short_ready": False,
            "long_status_tr": "AL: Rejim Bekliyor",
            "short_status_tr": "SAT: Rejim Bekliyor",
        }

    long_enabled = allow_sides in ("BUY+SELL", "BUY")
    short_enabled = allow_sides in ("BUY+SELL", "SELL")

    long_trend_ok = long_enabled and (primary >= long_prm.htf_non_oppose_min)
    short_trend_ok = short_enabled and (primary <= -short_prm.htf_non_oppose_min)
    long_choch_ok = long_enabled and (ext4 <= -long_prm.choch_4h_ext_atr)
    short_choch_ok = short_enabled and (ext4 >= short_prm.choch_4h_ext_atr)

    long_ready = bool(long_trend_ok or long_choch_ok)
    short_ready = bool(short_trend_ok or short_choch_ok)

    if not long_enabled:
        long_tr = "AL: Kapalı"
    elif long_choch_ok and not long_trend_ok:
        long_tr = "AL: Dönüş (CHoCH)"
    elif primary >= long_prm.htf_min_bias:
        long_tr = "AL: Hazır"
    elif long_trend_ok:
        long_tr = "AL: Kırılım Hazır"
    else:
        long_tr = "AL: 4S Ayı Vetosu" if tf_sec <= 7200 else "AL: 4S/1G Ayı Vetosu"

    if not short_enabled:
        short_tr = "SAT: Kapalı"
    elif short_choch_ok and not short_trend_ok:
        short_tr = "SAT: Dönüş (CHoCH)"
    elif primary <= -short_prm.htf_min_bias:
        short_tr = "SAT: Hazır"
    elif short_trend_ok:
        short_tr = "SAT: Kırılım Hazır"
    else:
        short_tr = "SAT: 4S Boğa Vetosu" if tf_sec <= 7200 else "SAT: 4S/1G Boğa Vetosu"

    return {
        "long_ready": long_ready,
        "short_ready": short_ready,
        "long_status_tr": long_tr,
        "short_status_tr": short_tr,
    }


# ---------------------------------------------------------------------------
# Core Single-Bar Causal Dual-Book 3-Archetype Evaluator
# ---------------------------------------------------------------------------
def evaluate_apex_bar_at(
    idx: int,
    arrays: dict[str, np.ndarray],
    *,
    symbol: str,
    asset_class: str = "CRYPTO",
    timeframe: str = "4h",
    decimals: int = 6,
    cost_rate: float = 0.0010,
    strictness_mode: str = "INSTITUTIONAL",
    params: Optional[ApexPillarParams] = None,
    dual_book: Optional[ApexDualBookParams] = None,
    exit_cfg: ApexExitConfig = DEFAULT_APEX_EXIT,
    btc_leader: Optional[dict[str, np.ndarray]] = None,
    derivatives_snapshot: Optional[dict[str, Any]] = None,
    macro_events: Optional[Sequence[dict[str, Any]]] = None,
    spot_gold_by_ts: Optional[dict[int, dict[str, Any]]] = None,
    paxg_gold_by_ts: Optional[dict[int, dict[str, Any]]] = None,
    feed_status: str = "LIVE",
    is_fallback: bool = False,
) -> dict[str, Any]:
    """
    Evaluate closed bar `idx` across:
      - 4-State Regime Gate
      - Asymmetric Dual Book (`long_params` for BUY, `short_params` for SELL)
      - 3 Orthogonal Archetypes (`COMPRESSION_BREAKOUT`, `TREND_VALUE_SWEEP`, `STRUCTURAL_REVERSAL_CHOCH`)
      - Spot Gold/FX Price-Action Participation (`TR/ATR + CLV + Body/Range >= 0.55`) vs Crypto `Volume Z-Score`
      - Pillar C Cross-Asset/Derivatives/Macro Shield & Fee-Erosion Gate
      - Priority-ordered Turkish Veto Diagnostics
    Strictly causal: depends ONLY on indices `0..idx`.
    """
    if dual_book is None and isinstance(params, ApexDualBookParams):
        dual_book = params
    if dual_book is not None:
        long_prm = dual_book.long_params
        short_prm = dual_book.short_params
        allow_sides = dual_book.allow_sides
    else:
        single_p = params or params_from_dict(None, strictness_mode=strictness_mode)
        long_prm = single_p
        short_prm = single_p
        allow_sides = single_p.allow_sides

    tf_sec = timeframe_to_seconds(timeframe)
    is_intraday_4h_anchored = tf_sec <= 7200  # `1h` & `2h` anchor primarily to 4H structure + EMA50 slope!
    sym_u = str(symbol or "").strip().upper()
    ac_u = str(asset_class or "CRYPTO").strip().upper()
    no_orderbook_vol = is_non_orderbook_volume_asset(sym_u, ac_u)

    reg = evaluate_regime_at(
        idx,
        arrays,
        symbol=sym_u,
        timeframe=timeframe,
        strictness_mode=strictness_mode,
        feed_status=feed_status,
        is_fallback=is_fallback,
        er_min_override=min(long_prm.er_min, short_prm.er_min),
        chop_max_override=max(long_prm.chop_max, short_prm.chop_max),
        shock_vol_pct=min(long_prm.shock_vol_pct, short_prm.shock_vol_pct),
        coil_bb_kc_max=max(long_prm.coil_bb_kc_max, short_prm.coil_bb_kc_max),
        coil_vol_pct_max=max(long_prm.coil_vol_pct_max, short_prm.coil_vol_pct_max),
        choch_4h_ext_atr=min(long_prm.choch_4h_ext_atr, short_prm.choch_4h_ext_atr),
    )
    readiness = compute_dual_book_readiness(
        reg,
        timeframe=timeframe,
        long_prm=long_prm,
        short_prm=short_prm,
        allow_sides=allow_sides,
    )
    reg = {**reg, **readiness}

    if not reg["allowed"]:
        return {
            "signal": False,
            "bar_idx": idx,
            "bar_ts": int(arrays["t"][idx]) if 0 <= idx < len(arrays["t"]) else 0,
            "regime": reg,
            "veto_stage": "REGIME",
            "veto_code": reg["veto_code"],
            "veto_tr": reg["veto_tr"],
        }

    o = float(arrays["o"][idx])
    h = float(arrays["h"][idx])
    lo = float(arrays["lo"][idx])
    c = float(arrays["c"][idx])
    atr = float(arrays["atr14"][idx])
    ema20 = float(arrays["ema20"][idx])
    kama20 = (
        float(arrays["kama20"][idx])
        if ("kama20" in arrays and math.isfinite(arrays["kama20"][idx]))
        else ema20
    )
    ema50 = float(arrays["ema50"][idx]) if math.isfinite(arrays["ema50"][idx]) else ema20
    rsi14 = float(arrays["rsi14"][idx]) if math.isfinite(arrays["rsi14"][idx]) else 50.0
    htf_bias = float(arrays["htf_bias"][idx])
    htf_4h_b = float(arrays["htf_4h_bias"][idx]) if "htf_4h_bias" in arrays else htf_bias
    htf_1d_b = float(arrays["htf_1d_bias"][idx]) if "htf_1d_bias" in arrays else htf_bias
    ext4_arr = arrays.get("htf_4h_ext_atr")
    clv = float(arrays["clv"][idx])
    vol_z = float(arrays["vol_z"][idx])
    tr_now = float(arrays["tr"][idx])
    tr_ratio_now = float(arrays["tr_ratio"][idx]) if "tr_ratio" in arrays else (tr_now / max(atr, 1e-12))
    body_ratio_now = (
        float(arrays["body_ratio"][idx])
        if "body_ratio" in arrays
        else (abs(c - o) / max(h - lo, 1e-12))
    )
    prior_bb_kc = (
        float(arrays["prior_min_bb_kc"][idx])
        if "prior_min_bb_kc" in arrays
        else (float(arrays["bb_kc_ratio"][idx - 1]) if idx >= 1 else float(arrays["bb_kc_ratio"][idx]))
    )
    er_now = float(arrays["er20"][idx]) if math.isfinite(arrays["er20"][idx]) else 0.0
    chop_now = float(arrays["chop14"][idx]) if math.isfinite(arrays["chop14"][idx]) else 100.0
    has_prior_coil = bool(reg.get("has_prior_coil"))
    is_trend_expansion = bool(reg.get("is_trend_expansion"))
    is_reversal_extended = bool(reg.get("is_reversal_extended"))
    bar_ts = int(arrays["t"][idx])
    bar_close_ts = bar_ts + tf_sec

    if not (math.isfinite(atr) and atr > 0 and math.isfinite(ema20) and ema20 > 0):
        return {
            "signal": False,
            "bar_idx": idx,
            "bar_ts": bar_ts,
            "regime": reg,
            "veto_stage": "PILLAR_A",
            "veto_code": "INVALID_INDICATORS",
            "veto_tr": "Veto: ATR veya EMA20 hesaplaması henüz dengelenmedi",
        }

    body_signed = c - o
    body_atr = abs(body_signed) / atr
    ext_atr = abs(c - ema20) / atr
    open_ext_atr = abs(o - ema20) / atr

    def _side_params(d: int) -> ApexPillarParams:
        return long_prm if d == 1 else short_prm

    def _compute_quality_score(arch: str, d: int, prm: ApexPillarParams) -> float:
        if arch == ARCHETYPE_COMPRESSION_BREAKOUT:
            arch_strength = min(1.0, max(0.0, (body_atr - prm.disp_body_atr + 0.35) / 1.15))
        elif arch == ARCHETYPE_STRUCTURAL_REVERSAL_CHOCH:
            ext4_mag = abs(float(reg.get("htf_4h_ext_atr") or 0.0))
            arch_strength = min(1.0, max(0.0, (ext4_mag - prm.choch_4h_ext_atr + 0.60) / 1.80))
        else:
            arch_strength = min(1.0, max(0.0, (er_now - prm.er_min + 0.12) / 0.44))
        htf_ref = abs(htf_4h_b) if is_intraday_4h_anchored else abs(htf_bias)
        htf_score = min(1.0, htf_ref)
        clv_strength = clv if d == 1 else (1.0 - clv)
        part_score = (
            min(1.0, max(0.0, (body_ratio_now - 0.35) / 0.55))
            if no_orderbook_vol
            else min(1.0, max(0.0, (vol_z + 0.35) / 2.35))
        )
        max_ext_ref = prm.max_ema20_ext_atr if arch != ARCHETYPE_TREND_VALUE_SWEEP else prm.pullback_max_ext_atr
        eq_score = min(1.0, max(0.0, 1.0 - (ext_atr / max(max_ext_ref, 0.5))))
        return round(
            68.0
            + 30.0
            * (0.28 * arch_strength + 0.22 * htf_score + 0.22 * clv_strength + 0.14 * part_score + 0.14 * eq_score),
            1,
        )

    def _validate_candidate(arch: str, d: int, detail_tr: str) -> tuple[bool, str, str, str, float]:
        prm = _side_params(d)

        # Priority 1: Explicit Side Gate
        if allow_sides == "BUY" and d != 1:
            return False, "PILLAR_A", "SIDE_DISABLED", "Veto: Yalnızca AL yönü aktif", 0.0
        if allow_sides == "SELL" and d != -1:
            return False, "PILLAR_A", "SIDE_DISABLED", "Veto: Yalnızca SAT yönü aktif", 0.0

        # Priority 2: HTF Hierarchy Gate (1h/2h anchored to 4H structure; requires strong 4H >= 0.28 when counter-1D; CHoCH allowed counter-1D/4H!)
        if arch == ARCHETYPE_COMPRESSION_BREAKOUT:
            if is_intraday_4h_anchored:
                req_4h_b = max(0.28, prm.htf_min_bias) if htf_1d_b < -0.05 else prm.htf_non_oppose_min
                req_4h_s = max(0.28, prm.htf_min_bias) if htf_1d_b > 0.05 else prm.htf_non_oppose_min
                if d == 1 and htf_4h_b < req_4h_b:
                    return (
                        False,
                        "PILLAR_A",
                        "HTF_MISALIGNED",
                        f"Veto: 4S piyasa yapısı AL sıkışma kırılımı için yetersiz (4S {htf_4h_b:+.2f} < {req_4h_b:+.2f})",
                        0.0,
                    )
                if d == -1 and htf_4h_b > -req_4h_s:
                    return (
                        False,
                        "PILLAR_A",
                        "HTF_MISALIGNED",
                        f"Veto: 4S piyasa yapısı SAT sıkışma kırılımı için yetersiz (4S {htf_4h_b:+.2f} > {-req_4h_s:+.2f})",
                        0.0,
                    )
            else:
                if d == 1 and (htf_1d_b < prm.htf_non_oppose_min or htf_4h_b < prm.htf_non_oppose_min or htf_bias < -0.02):
                    return (
                        False,
                        "PILLAR_A",
                        "HTF_MISALIGNED",
                        f"Veto: 4S/1G üst zaman dilimi sıkışma AL kırılımına karşı yönde (4S {htf_4h_b:+.2f}, 1G {htf_1d_b:+.2f})",
                        0.0,
                    )
                if d == -1 and (htf_1d_b > -prm.htf_non_oppose_min or htf_4h_b > -prm.htf_non_oppose_min or htf_bias > 0.02):
                    return (
                        False,
                        "PILLAR_A",
                        "HTF_MISALIGNED",
                        f"Veto: 4S/1G üst zaman dilimi sıkışma SAT kırılımına karşı yönde (4S {htf_4h_b:+.2f}, 1G {htf_1d_b:+.2f})",
                        0.0,
                    )
        elif arch == ARCHETYPE_TREND_VALUE_SWEEP:
            if er_now < prm.er_min or chop_now > prm.chop_max:
                return (
                    False,
                    "REGIME",
                    "HTF_MISALIGNED",
                    f"Veto: Trend geri çekilmesi için yönlü verimlilik yetersiz (ER {er_now:.2f} < {prm.er_min:.2f})",
                    0.0,
                )
            if is_intraday_4h_anchored:
                req_4h_tvs_b = max(0.32, prm.htf_min_bias) if htf_1d_b < -0.05 else prm.htf_min_bias
                req_4h_tvs_s = max(0.32, prm.htf_min_bias) if htf_1d_b > 0.05 else prm.htf_min_bias
                if d == 1 and (htf_4h_b < req_4h_tvs_b or c < ema50 * 0.990):
                    return (
                        False,
                        "PILLAR_A",
                        "HTF_MISALIGNED",
                        f"Veto: 4S piyasa yapısı AL geri çekilmesini desteklemiyor (4S {htf_4h_b:+.2f} < {req_4h_tvs_b:+.2f})",
                        0.0,
                    )
                if d == -1 and (htf_4h_b > -req_4h_tvs_s or c > ema50 * 1.010):
                    return (
                        False,
                        "PILLAR_A",
                        "HTF_MISALIGNED",
                        f"Veto: 4S piyasa yapısı SAT geri çekilmesini desteklemiyor (4S {htf_4h_b:+.2f} > {-req_4h_tvs_s:+.2f})",
                        0.0,
                    )
            else:
                if d == 1 and (htf_bias < prm.htf_min_bias or htf_4h_b < 0.04 or htf_1d_b < 0.04 or c < ema50 * 0.990):
                    return (
                        False,
                        "PILLAR_A",
                        "HTF_MISALIGNED",
                        f"Veto: 4S+1G trend hizalanması AL geri çekilmesi için yetersiz (4S {htf_4h_b:+.2f}, 1G {htf_1d_b:+.2f})",
                        0.0,
                    )
                if d == -1 and (htf_bias > -prm.htf_min_bias or htf_4h_b > -0.04 or htf_1d_b > -0.04 or c > ema50 * 1.010):
                    return (
                        False,
                        "PILLAR_A",
                        "HTF_MISALIGNED",
                        f"Veto: 4S+1G trend hizalanması SAT geri çekilmesi için yetersiz (4S {htf_4h_b:+.2f}, 1G {htf_1d_b:+.2f})",
                        0.0,
                    )

        # Priority 3: Anti-Chase & RSI Exhaustion
        if arch == ARCHETYPE_COMPRESSION_BREAKOUT:
            if open_ext_atr > 1.30 or ext_atr > prm.max_ema20_ext_atr:
                return (
                    False,
                    "PILLAR_A",
                    "ANTI_CHASE_OVEREXTENDED",
                    f"Veto: Kırılım mumu EMA20 dengesinden fazla uzamış ({ext_atr:.2f} ATR > {prm.max_ema20_ext_atr:.2f} ATR)",
                    0.0,
                )
            if (d == 1 and rsi14 > prm.rsi_buy_max) or (d == -1 and rsi14 < prm.rsi_sell_min):
                return (
                    False,
                    "PILLAR_A",
                    "RSI_EXHAUSTED",
                    f"Veto: Momentum tükenmişliği (RSI {rsi14:.1f} aşırı bölgede)",
                    0.0,
                )
        elif arch == ARCHETYPE_TREND_VALUE_SWEEP:
            if ext_atr > prm.pullback_max_ext_atr:
                return (
                    False,
                    "PILLAR_A",
                    "ANTI_CHASE_OVEREXTENDED",
                    f"Veto: Fiyat EMA20 denge bölgesinden {ext_atr:.2f} ATR uzakta (> {prm.pullback_max_ext_atr:.2f} ATR)",
                    0.0,
                )
            if (d == 1 and rsi14 > prm.rsi_buy_max) or (d == -1 and rsi14 < prm.rsi_sell_min):
                return (
                    False,
                    "PILLAR_A",
                    "RSI_EXHAUSTED",
                    f"Veto: Momentum tükenmişliği (RSI {rsi14:.1f} aşırı bölgede)",
                    0.0,
                )
        else:
            # ARCHETYPE_STRUCTURAL_REVERSAL_CHOCH: counter-trend reversal cannot already be exhausted in the NEW direction
            if (d == 1 and rsi14 > 68.0) or (d == -1 and rsi14 < 32.0):
                return (
                    False,
                    "PILLAR_A",
                    "RSI_EXHAUSTED",
                    f"Veto: Dönüş mumu yeni yönde aşırı uzamış (RSI {rsi14:.1f})",
                    0.0,
                )

        # Priority 4: Participation Gate
        # - Spot Gold / Commodities / FX: True Range Expansion + CLV + Body-to-Range >= 0.55 (NO unreliable vol_z veto!)
        # - Crypto: True Range Expansion + CLV + Volume Z-Score
        min_tr = prm.tr_exp_min if arch != ARCHETYPE_TREND_VALUE_SWEEP else max(0.65, prm.tr_exp_min - 0.15)
        if tr_ratio_now < min_tr:
            return (
                False,
                "PILLAR_B",
                "WEAK_EXPANSION_RANGE",
                f"Veto: Mum genliği yetersiz (TR {tr_ratio_now:.2f}x ATR < {min_tr:.2f}x)",
                0.0,
            )
        if d == 1 and clv < prm.clv_buy_min:
            return (
                False,
                "PILLAR_B",
                "WEAK_CLV_WICK",
                f"Veto: Mum kapanış konumu zayıf (CLV {clv:.2f} < {prm.clv_buy_min:.2f} — üst fitil reddi)",
                0.0,
            )
        if d == -1 and clv > prm.clv_sell_max:
            return (
                False,
                "PILLAR_B",
                "WEAK_CLV_WICK",
                f"Veto: Mum kapanış konumu zayıf (CLV {clv:.2f} > {prm.clv_sell_max:.2f} — alt fitil tepkisi)",
                0.0,
            )

        if no_orderbook_vol:
            if body_ratio_now < prm.min_body_to_range:
                return (
                    False,
                    "PILLAR_B",
                    "WEAK_BODY_TO_RANGE",
                    f"Veto: Gövde/Aralık oranı zayıf (%{body_ratio_now * 100:.0f} < %{prm.min_body_to_range * 100:.0f} — fitil ağırlıklı mum)",
                    0.0,
                )
        else:
            req_vz = prm.vol_z_min if arch != ARCHETYPE_TREND_VALUE_SWEEP else prm.sweep_vol_z_min
            if vol_z < req_vz:
                return (
                    False,
                    "PILLAR_B",
                    "LOW_VOLUME_ZSCORE",
                    f"Veto: Hacim katılımı yetersiz (Hacim Z {vol_z:+.2f} < {req_vz:+.2f})",
                    0.0,
                )

        # Priority 5: Asymmetric Conviction Threshold (allows keeping weaker side active with stricter quality gate)
        q_score = _compute_quality_score(arch, d, prm)
        if prm.min_conviction_score > 0.0 and q_score < prm.min_conviction_score:
            return (
                False,
                "PILLAR_B",
                "LOW_CONVICTION_SCORE",
                f"Veto: {'AL' if d == 1 else 'SAT'} yönü kalite eşiği sağlanamadı (Skor %{q_score:.0f} < %{prm.min_conviction_score:.0f})",
                q_score,
            )

        return True, "", "", detail_tr, q_score

    # -----------------------------------------------------------------------
    # Collect Candidate Triggers Across All 3 Orthogonal Archetypes
    # -----------------------------------------------------------------------
    candidates: list[tuple[str, int, str]] = []

    # 1. ARCHETYPE 1 — `COMPRESSION_BREAKOUT` (Sıkışma Kırılımı)
    if has_prior_coil:
        # Check BUY with long_prm and SELL with short_prm independently!
        bos_lb_l = max(4, int(long_prm.bos_lookback))
        prior_high_l = float(np.max(arrays["h"][max(0, idx - bos_lb_l) : idx]))
        if (c > prior_high_l) and (body_signed >= long_prm.disp_body_atr * atr):
            candidates.append(
                (
                    ARCHETYPE_COMPRESSION_BREAKOUT,
                    1,
                    f"Sıkışma kırılımı (BOS) + güçlü gövde deplasmanı ({body_atr:.2f}x ATR, BB/KC {prior_bb_kc:.2f})",
                )
            )
        bos_lb_s = max(4, int(short_prm.bos_lookback))
        prior_low_s = float(np.min(arrays["lo"][max(0, idx - bos_lb_s) : idx]))
        if (c < prior_low_s) and (-body_signed >= short_prm.disp_body_atr * atr):
            candidates.append(
                (
                    ARCHETYPE_COMPRESSION_BREAKOUT,
                    -1,
                    f"Aşağı sıkışma kırılımı (BOS) + güçlü gövde deplasmanı ({body_atr:.2f}x ATR, BB/KC {prior_bb_kc:.2f})",
                )
            )

    # 2. ARCHETYPE 2 — `TREND_VALUE_SWEEP` (Trend İçi Likidite Süpürmesi / EMA20-KAMA Geri Kazanımı)
    if is_trend_expansion and idx >= max(int(long_prm.sweep_lookback), int(short_prm.sweep_lookback)) + 2:
        prev_o = float(arrays["o"][idx - 1])
        prev_c = float(arrays["c"][idx - 1])
        prev_high = float(arrays["h"][idx - 1])
        prev_low = float(arrays["lo"][idx - 1])
        prev_body_top = max(prev_o, prev_c)
        prev_body_bot = min(prev_o, prev_c)
        eq_bull = max(ema20, kama20)
        eq_bear = min(ema20, kama20)

        if not long_prm.require_coil:
            sw_l = max(3, int(long_prm.sweep_lookback))
            ref_low_curr = float(np.min(arrays["lo"][idx - sw_l : idx]))
            ref_low_prev = float(np.min(arrays["lo"][idx - sw_l - 1 : idx - 1]))
            one_sw_b = (lo < ref_low_curr) and (c > ref_low_curr) and (c > o) and ((c - lo) >= 0.55 * atr) and (body_signed >= 0.30 * atr)
            two_sw_b = (prev_low < ref_low_prev) and (c > ref_low_prev) and (c > prev_body_top) and (body_signed >= long_prm.sweep_body_atr * atr)
            tested_b = ((lo <= eq_bull + 0.22 * atr) or (prev_low <= eq_bull + 0.14 * atr)) and (
                (o <= eq_bull + 0.30 * atr) or (prev_c <= eq_bull + 0.30 * atr) or (prev_c < prev_o)
            )
            reclaim_b = tested_b and (c > eq_bull) and (c > prev_body_top) and (c > prev_high or body_signed >= 0.55 * atr) and (body_signed >= long_prm.sweep_body_atr * atr)
            if one_sw_b or two_sw_b:
                candidates.append((ARCHETYPE_TREND_VALUE_SWEEP, 1, f"Trend içi {sw_l}-mum dip likidite süpürmesi + yapı üstü kapanış"))
            elif reclaim_b:
                candidates.append((ARCHETYPE_TREND_VALUE_SWEEP, 1, "Trend içi EMA20/KAMA denge geri çekilmesi + güçlü tepki kapanışı"))

        if not short_prm.require_coil:
            sw_s = max(3, int(short_prm.sweep_lookback))
            ref_high_curr = float(np.max(arrays["h"][idx - sw_s : idx]))
            ref_high_prev = float(np.max(arrays["h"][idx - sw_s - 1 : idx - 1]))
            one_sw_s = (h > ref_high_curr) and (c < ref_high_curr) and (c < o) and ((h - c) >= 0.55 * atr) and (-body_signed >= 0.30 * atr)
            two_sw_s = (prev_high > ref_high_prev) and (c < ref_high_prev) and (c < prev_body_bot) and (-body_signed >= short_prm.sweep_body_atr * atr)
            tested_s = ((h >= eq_bear - 0.22 * atr) or (prev_high >= eq_bear - 0.14 * atr)) and (
                (o >= eq_bear - 0.30 * atr) or (prev_c >= eq_bear - 0.30 * atr) or (prev_c > prev_o)
            )
            reclaim_s = tested_s and (c < eq_bear) and (c < prev_body_bot) and (c < prev_low or (-body_signed) >= 0.55 * atr) and (-body_signed >= short_prm.sweep_body_atr * atr)
            if one_sw_s or two_sw_s:
                candidates.append((ARCHETYPE_TREND_VALUE_SWEEP, -1, f"Trend içi {sw_s}-mum tepe likidite süpürmesi + yapı altı kapanış"))
            elif reclaim_s:
                candidates.append((ARCHETYPE_TREND_VALUE_SWEEP, -1, "Trend içi EMA20/KAMA denge testi + güçlü ret kapanışı"))

    # 3. ARCHETYPE 3 — `STRUCTURAL_REVERSAL_CHOCH` (4H >= 2.0 ATR Uzama + Majör Likidite Süpürmesi + CHoCH)
    if is_reversal_extended and ext4_arr is not None:
        win4 = ext4_arr[max(0, idx - 4) : idx + 1]
        min_ext4 = float(np.min(win4)) if len(win4) > 0 else 0.0
        max_ext4 = float(np.max(win4)) if len(win4) > 0 else 0.0

        # Bullish CHoCH reversal (deeply oversold <= -choch_4h_ext_atr from 4H EMA50 + RSI exhaustion)
        sw_maj_l = max(10, int(long_prm.choch_sweep_lookback))
        if idx >= sw_maj_l + 6 and long_prm.choch_4h_ext_atr < 8.0 and min_ext4 <= -long_prm.choch_4h_ext_atr and rsi14 <= 48.0:
            recent_min_low = float(np.min(arrays["lo"][idx - 3 : idx + 1]))
            major_prior_low = float(np.min(arrays["lo"][idx - sw_maj_l - 3 : idx - 3]))
            last_lower_high = float(np.max(arrays["h"][idx - 6 : idx]))
            if (recent_min_low < major_prior_low) and (c > last_lower_high) and (body_signed >= long_prm.choch_body_atr * atr):
                candidates.append(
                    (
                        ARCHETYPE_STRUCTURAL_REVERSAL_CHOCH,
                        1,
                        f"4S EMA50'den {min_ext4:.1f} ATR uzamada {sw_maj_l}-mum dip likidite süpürmesi + CHoCH dönüşü ({body_atr:.2f}x ATR)",
                    )
                )

        # Bearish CHoCH reversal (deeply overbought >= +choch_4h_ext_atr from 4H EMA50 + RSI exhaustion)
        sw_maj_s = max(10, int(short_prm.choch_sweep_lookback))
        if idx >= sw_maj_s + 6 and short_prm.choch_4h_ext_atr < 8.0 and max_ext4 >= short_prm.choch_4h_ext_atr and rsi14 >= 52.0:
            recent_max_high = float(np.max(arrays["h"][idx - 3 : idx + 1]))
            major_prior_high = float(np.max(arrays["h"][idx - sw_maj_s - 3 : idx - 3]))
            last_higher_low = float(np.min(arrays["lo"][idx - 6 : idx]))
            if (recent_max_high > major_prior_high) and (c < last_higher_low) and (-body_signed >= short_prm.choch_body_atr * atr):
                candidates.append(
                    (
                        ARCHETYPE_STRUCTURAL_REVERSAL_CHOCH,
                        -1,
                        f"4S EMA50'den +{max_ext4:.1f} ATR uzamada {sw_maj_s}-mum tepe likidite süpürmesi + CHoCH dönüşü ({body_atr:.2f}x ATR)",
                    )
                )

    dir_int = 0
    trigger_type = ""
    trigger_tr = ""
    quality_score = 0.0
    chosen_prm = long_prm
    highest_priority_failure: Optional[tuple[int, str, str, str]] = None

    for arch_c, dir_c, det_c in candidates:
        ok_c, stg_c, code_c, msg_c, q_c = _validate_candidate(arch_c, dir_c, det_c)
        if ok_c:
            dir_int = dir_c
            trigger_type = arch_c
            trigger_tr = msg_c
            quality_score = q_c
            chosen_prm = _side_params(dir_c)
            break
        prio = _VETO_PRIORITY.get(code_c, 99)
        if highest_priority_failure is None or prio < highest_priority_failure[0]:
            highest_priority_failure = (prio, stg_c, code_c, msg_c)

    if dir_int == 0:
        # Strict Veto Priority Ordering: report the highest-level blocking constraint first!
        if highest_priority_failure is not None:
            return {
                "signal": False,
                "bar_idx": idx,
                "bar_ts": bar_ts,
                "regime": reg,
                "veto_stage": highest_priority_failure[1],
                "veto_code": highest_priority_failure[2],
                "veto_tr": highest_priority_failure[3],
            }
        # No raw trigger fired — report truthful readiness (never a misleading pullback hint if HTF blocks!)
        if not readiness["long_ready"] and not readiness["short_ready"]:
            veto_msg = f"Veto: Üst zaman dilimi yön filtresi beklemede ({readiness['long_status_tr']} · {readiness['short_status_tr']})"
            veto_code = "HTF_MISALIGNED"
        elif is_reversal_extended and not is_trend_expansion and not has_prior_coil:
            veto_msg = (
                f"Veto: 4S EMA50'den {reg['htf_4h_ext_atr']:+.1f} ATR uzama bölgesinde majör likidite süpürmesi "
                f"ve CHoCH dönüş mumu bekleniyor"
            )
            veto_code = "WAITING_CHOCH_REVERSAL"
        elif has_prior_coil and not is_trend_expansion:
            veto_msg = (
                f"Veto: Sıkışma yay kurulumunda (BB/KC {prior_bb_kc:.2f}) kırılım bekleniyor "
                f"({readiness['long_status_tr']} · {readiness['short_status_tr']})"
            )
            veto_code = "NO_STRUCTURAL_TRIGGER"
        else:
            veto_msg = (
                f"Veto: Yapısal kırılım veya likidite süpürme teyidi bekleniyor "
                f"({readiness['long_status_tr']} · {readiness['short_status_tr']})"
            )
            veto_code = "NO_STRUCTURAL_TRIGGER"
        return {
            "signal": False,
            "bar_idx": idx,
            "bar_ts": bar_ts,
            "regime": reg,
            "veto_stage": "PILLAR_A",
            "veto_code": veto_code,
            "veto_tr": veto_msg,
        }

    # -----------------------------------------------------------------------
    # PILLAR C: Cross-Asset, Derivatives & Macro Veto Gate
    # -----------------------------------------------------------------------
    is_btc = sym_u in ("BTC/USDT", "BTCUSDT")
    is_crypto = ac_u == "CRYPTO" or ("/USDT" in sym_u or (sym_u.endswith("USDT") and sym_u != "PAXGUSDT"))
    pillar_c_notes: list[str] = []

    if is_crypto and not is_btc and btc_leader is not None and idx < len(btc_leader["available"]):
        if bool(btc_leader["available"][idx]):
            b_bias = float(btc_leader["bias"][idx])
            b_imp = float(btc_leader["impulse_atr"][idx])
            # Allow counter-BTC only on extreme CHoCH reversal when BTC is not actively crashing/spiking
            if trigger_type != ARCHETYPE_STRUCTURAL_REVERSAL_CHOCH:
                if dir_int == 1 and b_bias < -chosen_prm.btc_oppose_bias:
                    return {
                        "signal": False,
                        "bar_idx": idx,
                        "bar_ts": bar_ts,
                        "regime": reg,
                        "veto_stage": "PILLAR_C",
                        "veto_code": "BTC_BEAR_REGIME_VETO",
                        "veto_tr": f"Veto: Lider BTC/USDT 4S düşüş rejiminde (BTC skoru {b_bias:+.2f}) — altcoin AL engellendi",
                    }
                if dir_int == -1 and b_bias > chosen_prm.btc_oppose_bias:
                    return {
                        "signal": False,
                        "bar_idx": idx,
                        "bar_ts": bar_ts,
                        "regime": reg,
                        "veto_stage": "PILLAR_C",
                        "veto_code": "BTC_BULL_REGIME_VETO",
                        "veto_tr": f"Veto: Lider BTC/USDT 4S yükseliş rejiminde (BTC skoru {b_bias:+.2f}) — altcoin SAT engellendi",
                    }
            if dir_int == 1 and b_imp <= -chosen_prm.btc_shock_atr:
                return {
                    "signal": False,
                    "bar_idx": idx,
                    "bar_ts": bar_ts,
                    "regime": reg,
                    "veto_stage": "PILLAR_C",
                    "veto_code": "BTC_CRASH_IMPULSE_VETO",
                    "veto_tr": f"Veto: BTC/USDT sert satış şokunda ({b_imp:+.1f} ATR) — altcoin AL engellendi",
                }
            if dir_int == -1 and b_imp >= chosen_prm.btc_shock_atr:
                return {
                    "signal": False,
                    "bar_idx": idx,
                    "bar_ts": bar_ts,
                    "regime": reg,
                    "veto_stage": "PILLAR_C",
                    "veto_code": "BTC_SPIKE_IMPULSE_VETO",
                    "veto_tr": f"Veto: BTC/USDT sert sıkışma sıçramasında ({b_imp:+.1f} ATR) — altcoin SAT engellendi",
                }
            pillar_c_notes.append(f"BTC 4S rejim uyumlu ({b_bias:+.2f})")
    elif is_btc:
        pillar_c_notes.append("BTC ana piyasa lideri")

    if is_crypto and derivatives_snapshot and derivatives_snapshot.get("available"):
        fp = _finite_float(derivatives_snapshot.get("funding_pct"))
        oi = _finite_float(derivatives_snapshot.get("oi_delta_pct"))
        src = str(derivatives_snapshot.get("source") or "VADELİ")
        if fp is not None:
            if dir_int == 1 and ((fp >= 0.045 and (oi is None or oi >= 1.2)) or fp >= 0.070):
                oi_txt = f", OI %{oi:+.1f}" if oi is not None else ""
                return {
                    "signal": False,
                    "bar_idx": idx,
                    "bar_ts": bar_ts,
                    "regime": reg,
                    "veto_stage": "PILLAR_C",
                    "veto_code": "CROWDED_LONG_DERIVATIVES",
                    "veto_tr": f"Veto: Vadeli işlemlerde aşırı kalabalık LONG ({src} fonlama +%{fp:.3f}{oi_txt})",
                }
            if dir_int == -1 and ((fp <= -0.035 and (oi is None or oi >= 1.2)) or fp <= -0.055):
                oi_txt = f", OI %{oi:+.1f}" if oi is not None else ""
                return {
                    "signal": False,
                    "bar_idx": idx,
                    "bar_ts": bar_ts,
                    "regime": reg,
                    "veto_stage": "PILLAR_C",
                    "veto_code": "CROWDED_SHORT_DERIVATIVES",
                    "veto_tr": f"Veto: Vadeli işlemlerde aşırı kalabalık SHORT ({src} fonlama %{fp:.3f}{oi_txt})",
                }
            pillar_c_notes.append(f"{src} fonlama dengeli (%{fp:+.3f})")

    macro_veto = check_macro_event_veto(sym_u, ac_u, bar_close_ts, macro_events=macro_events, window_minutes=60)
    if macro_veto:
        return {
            "signal": False,
            "bar_idx": idx,
            "bar_ts": bar_ts,
            "regime": reg,
            "veto_stage": "PILLAR_C",
            "veto_code": "HIGH_IMPACT_MACRO_VETO",
            "veto_tr": macro_veto,
        }

    if sym_u in GOLD_SYMBOLS:
        spot_bar = spot_gold_by_ts.get(bar_ts) if spot_gold_by_ts else None
        paxg_bar = paxg_gold_by_ts.get(bar_ts) if paxg_gold_by_ts else None
        sanity_veto = check_spot_vs_paxg_sanity(bar_ts, spot_bar, paxg_bar, atr)
        if sanity_veto:
            return {
                "signal": False,
                "bar_idx": idx,
                "bar_ts": bar_ts,
                "regime": reg,
                "veto_stage": "PILLAR_C",
                "veto_code": "SPOT_PAXG_DIVERGENCE",
                "veto_tr": sanity_veto,
            }
        pillar_c_notes.append("Londra/NY likidite seansı + makro takvim temiz")

    if not pillar_c_notes:
        pillar_c_notes.append("Çapraz varlık ve makro risk kalkanı temiz")

    # -----------------------------------------------------------------------
    # Structural Stop-Loss, Asymmetric R:R Geometry & Hard Fee-Erosion Gate
    # Tight stop behind sweep wick for `STRUCTURAL_REVERSAL_CHOCH`!
    # -----------------------------------------------------------------------
    is_choch = trigger_type == ARCHETYPE_STRUCTURAL_REVERSAL_CHOCH
    geom = compute_structural_geometry(
        idx,
        dir_int,
        arrays,
        cost_rate=cost_rate,
        decimals=decimals,
        swing_lookback=5 if is_choch else chosen_prm.swing_sl_lookback,
        sl_pad_atr=0.25 if is_choch else chosen_prm.sl_pad_atr,
        min_sl_atr=1.15 if is_choch else chosen_prm.min_sl_atr,
        max_sl_atr=2.00 if is_choch else chosen_prm.max_sl_atr,
        exit_cfg=exit_cfg,
    )
    if not geom["approved"]:
        return {
            "signal": False,
            "bar_idx": idx,
            "bar_ts": bar_ts,
            "regime": reg,
            "veto_stage": "EXECUTION_COST",
            "veto_code": geom["veto_code"],
            "veto_tr": geom["veto_tr"],
        }

    direction_str = "BUY" if dir_int == 1 else "SELL"
    dir_tr = "AL" if dir_int == 1 else "SAT"
    arch_label_tr = ARCHETYPE_LABELS_TR.get(trigger_type, trigger_type)
    htf_tag_tr = f"4S {htf_4h_b:+.2f}" if is_intraday_4h_anchored else f"4S/1G {htf_bias:+.2f}"
    pillar_a_tr = f"Yapı ({arch_label_tr}): {trigger_tr} · EMA20 mesafe {ext_atr:.2f} ATR · {htf_tag_tr}"
    if no_orderbook_vol:
        pillar_b_tr = (
            f"Katılım (Spot/FX): TR {tr_ratio_now:.2f}x ATR · Gövde %{body_ratio_now * 100:.0f} · CLV {clv:.2f}"
        )
    elif trigger_type == ARCHETYPE_COMPRESSION_BREAKOUT:
        pillar_b_tr = f"Hacim & Sıkışma: Yay kırılımı (BB/KC {prior_bb_kc:.2f}) · CLV {clv:.2f} · Hacim Z {vol_z:+.2f}"
    else:
        pillar_b_tr = f"Hacim & Tepki: {arch_label_tr} · CLV {clv:.2f} · Hacim Z {vol_z:+.2f}"
    pillar_c_tr = f"Türev & Makro: {' · '.join(pillar_c_notes)} · Maliyet/TP1 %{geom['fee_to_tp1_pct']:.1f}"
    regime_summary_tr = f"Rejim: {reg['regime_label_tr']} (ER {reg['er20']:.2f}, CHOP {reg['chop14']:.1f})"
    reason_tr = f"◈ APEX {dir_tr} [{arch_label_tr}] · {regime_summary_tr} · {pillar_a_tr} · {pillar_b_tr} · {pillar_c_tr}"

    return {
        "signal": True,
        "bar_idx": idx,
        "bar_ts": bar_ts,
        "entry_ts": bar_close_ts,
        "direction": direction_str,
        "dir_int": dir_int,
        "trigger_type": trigger_type,
        "archetype": trigger_type,
        "archetype_label_tr": arch_label_tr,
        "score": quality_score,
        "regime": reg,
        "geometry": geom,
        "pillars": {
            "regime_tr": regime_summary_tr,
            "pillar_a_tr": pillar_a_tr,
            "pillar_b_tr": pillar_b_tr,
            "pillar_c_tr": pillar_c_tr,
            "ext_atr": round(ext_atr, 3),
            "clv": round(clv, 3),
            "vol_z": round(vol_z, 3),
            "body_ratio": round(body_ratio_now, 3),
            "htf_bias": round(htf_bias, 3),
            "htf_4h_bias": round(htf_4h_b, 3),
        },
        "reason_tr": reason_tr,
        "veto_code": None,
        "veto_tr": None,
    }
