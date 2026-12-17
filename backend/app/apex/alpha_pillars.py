"""
3 Orthogonal (Non-Collinear) Deterministic Alpha Pillars for APEX (`APEX_TRUTH_V1_2`).

Resolves the V1 Coil-vs-ER_20 mathematical bottleneck by splitting entry regimes into two
causal, non-contradictory institutional archetypes on strictly closed bars (`0..idx` only):

  - Archetype 1 — `COMPRESSION_BREAKOUT` (Sıkışma Kırılımı):
      Triggered from `COMPRESSION_COIL` (`prior_min_bb_kc <= coil_bb_kc_max` or low prior ATR
      percentile squeeze) WITHOUT requiring high backward `ER_20`; requires confirmed `BOS`
      breakout with strong single-bar body displacement (`>= disp_body_atr * ATR`), `CLV`
      confirmation (`>= 0.65` BUY / `<= 0.35` SELL), `Volume Z-Score` expansion, equilibrium
      origin (anti-chase), and HTF (`4H`/`1D`) non-opposition.

  - Archetype 2 — `TREND_VALUE_SWEEP` (Trend İçi Likidite Süpürmesi / Denge Geri Çekilmesi):
      Triggered during established `TREND_EXPANSION` (`ER_20 >= er_min`, `CHOP_14 <= chop_max`,
      aligned `4H + 1D` trend) WITHOUT requiring `require_coil=True`; fires when price pulls back
      into equilibrium (`|close - EMA20| <= pullback_max_ext_atr * ATR`) and either sweeps a
      short-term `N`-bar high/low or reclaims `EMA20 / KAMA` with a strong `CLV` rejection body.

  - Pillar C — Cross-Asset, Derivatives & Macro Veto Gate:
      BTC 4H regime + fast crash/spike impulse veto for altcoins, Binance -> Bybit -> OKX
      derivatives crowding veto, Gold/FX +-60m FOMC/CPI/NFP macro veto, and Spot XAUUSD vs
      PAXG/USDT wick/basis sanity guard.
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

ARCHETYPE_LABELS_TR: dict[str, str] = {
    ARCHETYPE_COMPRESSION_BREAKOUT: "Sıkışma Kırılımı",
    ARCHETYPE_TREND_VALUE_SWEEP: "Trend İçi Likidite Süpürmesi",
}

_DERIVATIVES_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_DERIVATIVES_TTL_SEC = 300.0


@dataclass(frozen=True)
class ApexPillarParams:
    """Deterministic, textbook-bounded parameter set for APEX_TRUTH_V1_2 dual-archetype evaluation."""

    er_min: float = 0.25
    chop_max: float = 61.8
    shock_vol_pct: float = 0.92
    bos_lookback: int = 10
    sweep_lookback: int = 5
    disp_body_atr: float = 0.88
    sweep_body_atr: float = 0.38
    max_ema20_ext_atr: float = 2.05
    pullback_max_ext_atr: float = 1.30
    rsi_buy_max: float = 73.0
    rsi_sell_min: float = 27.0
    htf_min_bias: float = 0.14
    htf_non_oppose_min: float = -0.05
    require_coil: bool = False
    coil_bb_kc_max: float = 1.10
    coil_vol_pct_max: float = 0.36
    vol_z_min: float = 0.00
    sweep_vol_z_min: float = -0.25
    clv_buy_min: float = 0.65
    clv_sell_max: float = 0.35
    btc_oppose_bias: float = 0.22
    btc_shock_atr: float = 2.20
    swing_sl_lookback: int = 8
    sl_pad_atr: float = 0.35
    min_sl_atr: float = 1.30
    max_sl_atr: float = 2.40
    allow_sides: str = "BUY+SELL"  # "BUY+SELL" | "BUY" | "SELL"


INSTITUTIONAL_DEFAULT_PARAMS = ApexPillarParams()
BALANCED_DEFAULT_PARAMS = ApexPillarParams(
    er_min=0.23,
    chop_max=63.5,
    bos_lookback=8,
    sweep_lookback=5,
    disp_body_atr=0.82,
    sweep_body_atr=0.35,
    pullback_max_ext_atr=1.35,
    htf_min_bias=0.10,
    htf_non_oppose_min=-0.08,
    coil_bb_kc_max=1.14,
    vol_z_min=-0.05,
    sweep_vol_z_min=-0.35,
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
        kw["er_min"] = min(float(kw["er_min"]), 0.24)
        kw["vol_z_min"] = min(float(kw["vol_z_min"]), 0.0)
        kw["sweep_vol_z_min"] = min(float(kw["sweep_vol_z_min"]), -0.30)
    return ApexPillarParams(**kw)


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

    # 1. Binance live in-memory derivatives cache from `market_feed`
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

    # 2. Bybit V5 Linear Public REST Fallback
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

    # 3. OKX V5 Swap Public REST Fallback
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
    Works both with `minutes_until` (live calendar) and `timestamp` / `event_ts` (explicit timestamp).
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


# ---------------------------------------------------------------------------
# Core Single-Bar Causal Dual-Archetype 3-Pillar Evaluator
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
    Evaluate closed bar `idx` across the 4-State Regime Gate + Dual Orthogonal Entry Archetypes
    (`COMPRESSION_BREAKOUT` vs `TREND_VALUE_SWEEP`) + Pillar C Cross-Asset/Macro Shield + Fee Gate.
    Strictly causal: depends ONLY on indices `0..idx`.
    """
    prm = params or params_from_dict(None, strictness_mode=strictness_mode)
    tf_sec = timeframe_to_seconds(timeframe)
    sym_u = str(symbol or "").strip().upper()
    ac_u = str(asset_class or "CRYPTO").strip().upper()

    reg = evaluate_regime_at(
        idx,
        arrays,
        symbol=sym_u,
        timeframe=timeframe,
        strictness_mode=strictness_mode,
        feed_status=feed_status,
        is_fallback=is_fallback,
        er_min_override=prm.er_min,
        chop_max_override=prm.chop_max,
        shock_vol_pct=prm.shock_vol_pct,
        coil_bb_kc_max=prm.coil_bb_kc_max,
        coil_vol_pct_max=prm.coil_vol_pct_max,
    )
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
    ema50_slope = float(arrays["ema50_slope"][idx]) if "ema50_slope" in arrays else 0.0
    adx14 = float(arrays["adx14"][idx]) if math.isfinite(arrays["adx14"][idx]) else 0.0
    rsi14 = float(arrays["rsi14"][idx]) if math.isfinite(arrays["rsi14"][idx]) else 50.0
    er_now = float(arrays["er20"][idx]) if math.isfinite(arrays["er20"][idx]) else 0.0
    er_prev = float(arrays["er20"][idx - 1]) if (idx >= 1 and math.isfinite(arrays["er20"][idx - 1])) else 0.0
    htf_bias = float(arrays["htf_bias"][idx])
    htf_4h_b = float(arrays["htf_4h_bias"][idx]) if "htf_4h_bias" in arrays else htf_bias
    htf_1d_b = float(arrays["htf_1d_bias"][idx]) if "htf_1d_bias" in arrays else htf_bias
    clv = float(arrays["clv"][idx])
    vol_z = float(arrays["vol_z"][idx])
    prior_bb_kc = (
        float(arrays["prior_min_bb_kc"][idx])
        if "prior_min_bb_kc" in arrays
        else (float(arrays["bb_kc_ratio"][idx - 1]) if idx >= 1 else float(arrays["bb_kc_ratio"][idx]))
    )
    has_prior_coil = bool(reg.get("has_prior_coil"))
    is_trend_expansion = bool(reg.get("is_trend_expansion"))
    tr_now = float(arrays["tr"][idx])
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

    bos_lb = max(4, int(prm.bos_lookback))
    sw_lb = max(3, int(prm.sweep_lookback))
    prior_high_bos = float(np.max(arrays["h"][max(0, idx - bos_lb) : idx]))
    prior_low_bos = float(np.min(arrays["lo"][max(0, idx - bos_lb) : idx]))

    body_signed = c - o
    body_atr = abs(body_signed) / atr
    ext_atr = abs(c - ema20) / atr
    open_ext_atr = abs(o - ema20) / atr

    # -----------------------------------------------------------------------
    # ARCHETYPE 1: `COMPRESSION_BREAKOUT` (Sıkışma Kırılımı — No ER_20 Floor)
    # -----------------------------------------------------------------------
    cb_raw_dir = 0
    if has_prior_coil:
        if (c > prior_high_bos) and (body_signed >= prm.disp_body_atr * atr):
            cb_raw_dir = 1
        elif (c < prior_low_bos) and (-body_signed >= prm.disp_body_atr * atr):
            cb_raw_dir = -1

    # -----------------------------------------------------------------------
    # ARCHETYPE 2: `TREND_VALUE_SWEEP` (Trend İçi Likidite Süpürmesi / EMA20-KAMA)
    # -----------------------------------------------------------------------
    tvs_raw_dir = 0
    tvs_detail_tr = ""
    if is_trend_expansion and not prm.require_coil and idx >= sw_lb + 2:
        prev_o = float(arrays["o"][idx - 1])
        prev_c = float(arrays["c"][idx - 1])
        prev_high = float(arrays["h"][idx - 1])
        prev_low = float(arrays["lo"][idx - 1])
        prev_body_top = max(prev_o, prev_c)
        prev_body_bot = min(prev_o, prev_c)

        ref_low_curr = float(np.min(arrays["lo"][idx - sw_lb : idx]))
        ref_high_curr = float(np.max(arrays["h"][idx - sw_lb : idx]))
        ref_low_prev = float(np.min(arrays["lo"][idx - sw_lb - 1 : idx - 1]))
        ref_high_prev = float(np.max(arrays["h"][idx - sw_lb - 1 : idx - 1]))

        eq_bull = max(ema20, kama20)
        eq_bear = min(ema20, kama20)

        one_bar_sweep_buy = (
            (lo < ref_low_curr)
            and (c > ref_low_curr)
            and (c > o)
            and ((c - lo) >= 0.55 * atr)
            and (body_signed >= 0.30 * atr)
        )
        two_bar_sweep_buy = (
            (prev_low < ref_low_prev)
            and (c > ref_low_prev)
            and (c > prev_body_top)
            and (body_signed >= prm.sweep_body_atr * atr)
        )
        tested_eq_bull = (
            ((lo <= eq_bull + 0.20 * atr) or (prev_low <= eq_bull + 0.12 * atr))
            and ((o <= eq_bull + 0.30 * atr) or (prev_c <= eq_bull + 0.30 * atr) or (prev_c < prev_o))
        )
        reclaim_eq_buy = (
            tested_eq_bull
            and (c > eq_bull)
            and (c > prev_body_top)
            and (c > prev_high or body_signed >= 0.55 * atr)
            and (body_signed >= prm.sweep_body_atr * atr)
        )

        one_bar_sweep_sell = (
            (h > ref_high_curr)
            and (c < ref_high_curr)
            and (c < o)
            and ((h - c) >= 0.55 * atr)
            and (-body_signed >= 0.30 * atr)
        )
        two_bar_sweep_sell = (
            (prev_high > ref_high_prev)
            and (c < ref_high_prev)
            and (c < prev_body_bot)
            and (-body_signed >= prm.sweep_body_atr * atr)
        )
        tested_eq_bear = (
            ((h >= eq_bear - 0.20 * atr) or (prev_high >= eq_bear - 0.12 * atr))
            and ((o >= eq_bear - 0.30 * atr) or (prev_c >= eq_bear - 0.30 * atr) or (prev_c > prev_o))
        )
        reclaim_eq_sell = (
            tested_eq_bear
            and (c < eq_bear)
            and (c < prev_body_bot)
            and (c < prev_low or (-body_signed) >= 0.55 * atr)
            and (-body_signed >= prm.sweep_body_atr * atr)
        )

        if one_bar_sweep_buy or two_bar_sweep_buy:
            tvs_raw_dir = 1
            tvs_detail_tr = f"Trend içi {sw_lb}-mum dip likidite süpürmesi + yapı üstü kapanış"
        elif reclaim_eq_buy:
            tvs_raw_dir = 1
            tvs_detail_tr = "Trend içi EMA20/KAMA denge geri çekilmesi + güçlü tepki kapanışı"
        elif one_bar_sweep_sell or two_bar_sweep_sell:
            tvs_raw_dir = -1
            tvs_detail_tr = f"Trend içi {sw_lb}-mum tepe likidite süpürmesi + yapı altı kapanış"
        elif reclaim_eq_sell:
            tvs_raw_dir = -1
            tvs_detail_tr = "Trend içi EMA20/KAMA denge testi + güçlü ret kapanışı"

    def _validate_archetype(arch: str, d: int, detail_tr: str) -> tuple[bool, str, str, str]:
        if prm.allow_sides == "BUY" and d != 1:
            return (
                False,
                "PILLAR_A",
                "SIDE_DISABLED",
                "Veto: Yalnızca AL yönü keşif penceresi kapısını geçti (SAT yönü kilitli)",
            )
        if prm.allow_sides == "SELL" and d != -1:
            return (
                False,
                "PILLAR_A",
                "SIDE_DISABLED",
                "Veto: Yalnızca SAT yönü keşif penceresi kapısını geçti (AL yönü kilitli)",
            )

        if arch == ARCHETYPE_COMPRESSION_BREAKOUT:
            # HTF (`4H`/`1D`) non-opposition
            if d == 1 and (
                htf_1d_b < prm.htf_non_oppose_min
                or htf_4h_b < prm.htf_non_oppose_min
                or htf_bias < -0.02
            ):
                return (
                    False,
                    "PILLAR_A",
                    "HTF_MISALIGNED",
                    f"Veto: 4S/1G üst zaman dilimi sıkışma AL kırılımına karşı yönde (4S {htf_4h_b:+.2f}, 1G {htf_1d_b:+.2f})",
                )
            if d == -1 and (
                htf_1d_b > -prm.htf_non_oppose_min
                or htf_4h_b > -prm.htf_non_oppose_min
                or htf_bias > 0.02
            ):
                return (
                    False,
                    "PILLAR_A",
                    "HTF_MISALIGNED",
                    f"Veto: 4S/1G üst zaman dilimi sıkışma SAT kırılımına karşı yönde (4S {htf_4h_b:+.2f}, 1G {htf_1d_b:+.2f})",
                )
            if open_ext_atr > 1.25 or ext_atr > prm.max_ema20_ext_atr:
                return (
                    False,
                    "PILLAR_A",
                    "ANTI_CHASE_OVEREXTENDED",
                    f"Veto: Kırılım mumu EMA20 dengesinden fazla uzamış ({ext_atr:.2f} ATR > {prm.max_ema20_ext_atr:.2f} ATR — geç giriş engellendi)",
                )
            if (d == 1 and rsi14 > prm.rsi_buy_max) or (d == -1 and rsi14 < prm.rsi_sell_min):
                return (
                    False,
                    "PILLAR_A",
                    "RSI_EXHAUSTED",
                    f"Veto: Momentum tükenmişliği (RSI {rsi14:.1f} aşırı bölgede — tepe/dip kovalanmaz)",
                )
            if tr_now < 0.85 * atr:
                return (
                    False,
                    "PILLAR_B",
                    "WEAK_EXPANSION_RANGE",
                    f"Veto: Sıkışma çıkış mumu yeterince genişlemedi (TR {tr_now / atr:.2f}x ATR < 0.85x)",
                )
            if d == 1 and clv < prm.clv_buy_min:
                return (
                    False,
                    "PILLAR_B",
                    "WEAK_CLV_WICK",
                    f"Veto: Kırılım mum kapanış konumu zayıf (CLV {clv:.2f} < {prm.clv_buy_min:.2f} — üst fitil reddi)",
                )
            if d == -1 and clv > prm.clv_sell_max:
                return (
                    False,
                    "PILLAR_B",
                    "WEAK_CLV_WICK",
                    f"Veto: Kırılım mum kapanış konumu zayıf (CLV {clv:.2f} > {prm.clv_sell_max:.2f} — alt fitil tepkisi)",
                )
            if vol_z < prm.vol_z_min:
                return (
                    False,
                    "PILLAR_B",
                    "LOW_VOLUME_ZSCORE",
                    f"Veto: Sıkışma kırılımında hacim genişlemesi yetersiz (Hacim Z {vol_z:+.2f} < {prm.vol_z_min:+.2f})",
                )
            return True, "", "", detail_tr

        # ARCHETYPE_TREND_VALUE_SWEEP
        if d == 1 and (htf_bias < prm.htf_min_bias or htf_4h_b < 0.04 or htf_1d_b < 0.04 or c < ema50 * 0.990):
            return (
                False,
                "PILLAR_A",
                "HTF_MISALIGNED",
                f"Veto: Trend geri çekilmesi için 4S+1G yükseliş hizalanması yetersiz (4S {htf_4h_b:+.2f}, 1G {htf_1d_b:+.2f})",
            )
        if d == -1 and (htf_bias > -prm.htf_min_bias or htf_4h_b > -0.04 or htf_1d_b > -0.04 or c > ema50 * 1.010):
            return (
                False,
                "PILLAR_A",
                "HTF_MISALIGNED",
                f"Veto: Trend geri çekilmesi için 4S+1G düşüş hizalanması yetersiz (4S {htf_4h_b:+.2f}, 1G {htf_1d_b:+.2f})",
            )
        if ext_atr > prm.pullback_max_ext_atr:
            return (
                False,
                "PILLAR_A",
                "ANTI_CHASE_OVEREXTENDED",
                f"Veto: Fiyat EMA20 denge bölgesinden {ext_atr:.2f} ATR uzakta (> {prm.pullback_max_ext_atr:.2f} ATR — geri çekilme bekleniyor)",
            )
        if (d == 1 and rsi14 > prm.rsi_buy_max) or (d == -1 and rsi14 < prm.rsi_sell_min):
            return (
                False,
                "PILLAR_A",
                "RSI_EXHAUSTED",
                f"Veto: Momentum tükenmişliği (RSI {rsi14:.1f} aşırı bölgede)",
            )
        if tr_now < 0.65 * atr:
            return (
                False,
                "PILLAR_B",
                "WEAK_EXPANSION_RANGE",
                f"Veto: Denge tepki mumu çok dar (TR {tr_now / atr:.2f}x ATR < 0.65x)",
            )
        if d == 1 and clv < prm.clv_buy_min:
            return (
                False,
                "PILLAR_B",
                "WEAK_CLV_WICK",
                f"Veto: Geri çekilme kapanış konumu zayıf (CLV {clv:.2f} < {prm.clv_buy_min:.2f})",
            )
        if d == -1 and clv > prm.clv_sell_max:
            return (
                False,
                "PILLAR_B",
                "WEAK_CLV_WICK",
                f"Veto: Geri çekilme kapanış konumu zayıf (CLV {clv:.2f} > {prm.clv_sell_max:.2f})",
            )
        if vol_z < prm.sweep_vol_z_min:
            return (
                False,
                "PILLAR_B",
                "LOW_VOLUME_ZSCORE",
                f"Veto: Tepki mumunda hacim katılımı çok düşük (Hacim Z {vol_z:+.2f} < {prm.sweep_vol_z_min:+.2f})",
            )
        return True, "", "", detail_tr

    dir_int = 0
    trigger_type = ""
    trigger_tr = ""
    last_failure: Optional[tuple[str, str, str]] = None

    if cb_raw_dir != 0:
        cb_lbl = (
            f"Sıkışma kırılımı (BOS) + güçlü gövde deplasmanı ({body_atr:.2f}x ATR, BB/KC {prior_bb_kc:.2f})"
        )
        ok_cb, stg_cb, code_cb, msg_cb = _validate_archetype(
            ARCHETYPE_COMPRESSION_BREAKOUT,
            cb_raw_dir,
            cb_lbl,
        )
        if ok_cb:
            dir_int = cb_raw_dir
            trigger_type = ARCHETYPE_COMPRESSION_BREAKOUT
            trigger_tr = msg_cb
        else:
            last_failure = (stg_cb, code_cb, msg_cb)

    if dir_int == 0 and tvs_raw_dir != 0:
        ok_tvs, stg_tvs, code_tvs, msg_tvs = _validate_archetype(
            ARCHETYPE_TREND_VALUE_SWEEP,
            tvs_raw_dir,
            tvs_detail_tr,
        )
        if ok_tvs:
            dir_int = tvs_raw_dir
            trigger_type = ARCHETYPE_TREND_VALUE_SWEEP
            trigger_tr = msg_tvs
        elif last_failure is None:
            last_failure = (stg_tvs, code_tvs, msg_tvs)

    if dir_int == 0:
        if last_failure is not None:
            return {
                "signal": False,
                "bar_idx": idx,
                "bar_ts": bar_ts,
                "regime": reg,
                "veto_stage": last_failure[0],
                "veto_code": last_failure[1],
                "veto_tr": last_failure[2],
            }
        if has_prior_coil and not is_trend_expansion:
            veto_msg = (
                f"Veto: Sıkışma yay kurulumunda (BB/KC {prior_bb_kc:.2f}) kırılım bekleniyor "
                f"(BOS ≥ {prm.disp_body_atr:.2f} ATR oluşmadı, gövde {body_atr:.2f} ATR)"
            )
        else:
            veto_msg = (
                f"Veto: Trend genişlemesinde (ER {reg['er20']:.2f}) EMA20/KAMA denge geri çekilmesi "
                f"veya {sw_lb}-mum likidite süpürme teyidi bekleniyor"
            )
        return {
            "signal": False,
            "bar_idx": idx,
            "bar_ts": bar_ts,
            "regime": reg,
            "veto_stage": "PILLAR_A",
            "veto_code": "NO_STRUCTURAL_TRIGGER",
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
            if dir_int == 1 and b_bias < -prm.btc_oppose_bias:
                return {
                    "signal": False,
                    "bar_idx": idx,
                    "bar_ts": bar_ts,
                    "regime": reg,
                    "veto_stage": "PILLAR_C",
                    "veto_code": "BTC_BEAR_REGIME_VETO",
                    "veto_tr": f"Veto: Lider BTC/USDT 4S düşüş rejiminde (BTC skoru {b_bias:+.2f}) — altcoin AL engellendi",
                }
            if dir_int == -1 and b_bias > prm.btc_oppose_bias:
                return {
                    "signal": False,
                    "bar_idx": idx,
                    "bar_ts": bar_ts,
                    "regime": reg,
                    "veto_stage": "PILLAR_C",
                    "veto_code": "BTC_BULL_REGIME_VETO",
                    "veto_tr": f"Veto: Lider BTC/USDT 4S yükseliş rejiminde (BTC skoru {b_bias:+.2f}) — altcoin SAT engellendi",
                }
            if dir_int == 1 and b_imp <= -prm.btc_shock_atr:
                return {
                    "signal": False,
                    "bar_idx": idx,
                    "bar_ts": bar_ts,
                    "regime": reg,
                    "veto_stage": "PILLAR_C",
                    "veto_code": "BTC_CRASH_IMPULSE_VETO",
                    "veto_tr": f"Veto: BTC/USDT sert satış şokunda ({b_imp:+.1f} ATR) — altcoin AL engellendi",
                }
            if dir_int == -1 and b_imp >= prm.btc_shock_atr:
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

    # Crypto derivatives crowding check (gracefully skipped in historical backtests when snapshot is None)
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

    # Macro event +-60m veto & Spot-vs-PAXG sanity check for Gold / FX / Indices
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
    # -----------------------------------------------------------------------
    geom = compute_structural_geometry(
        idx,
        dir_int,
        arrays,
        cost_rate=cost_rate,
        decimals=decimals,
        swing_lookback=prm.swing_sl_lookback,
        sl_pad_atr=prm.sl_pad_atr,
        min_sl_atr=prm.min_sl_atr,
        max_sl_atr=prm.max_sl_atr,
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

    # Deterministic institutional quality score in [68, 98]
    if trigger_type == ARCHETYPE_COMPRESSION_BREAKOUT:
        arch_strength = min(1.0, max(0.0, (body_atr - prm.disp_body_atr + 0.35) / 1.15))
    else:
        arch_strength = min(1.0, max(0.0, (reg["er20"] - prm.er_min + 0.12) / 0.44))
    htf_score = min(1.0, abs(htf_bias))
    clv_strength = clv if dir_int == 1 else (1.0 - clv)
    vol_score = min(1.0, max(0.0, (vol_z + 0.35) / 2.35))
    max_ext_ref = prm.max_ema20_ext_atr if trigger_type == ARCHETYPE_COMPRESSION_BREAKOUT else prm.pullback_max_ext_atr
    eq_score = min(1.0, max(0.0, 1.0 - (ext_atr / max(max_ext_ref, 0.5))))
    quality_score = round(
        68.0
        + 30.0
        * (0.28 * arch_strength + 0.24 * htf_score + 0.20 * clv_strength + 0.14 * vol_score + 0.14 * eq_score),
        1,
    )

    direction_str = "BUY" if dir_int == 1 else "SELL"
    dir_tr = "AL" if dir_int == 1 else "SAT"
    arch_label_tr = ARCHETYPE_LABELS_TR.get(trigger_type, trigger_type)
    pillar_a_tr = f"Yapı ({arch_label_tr}): {trigger_tr} · EMA20 mesafe {ext_atr:.2f} ATR · 4S/1G {htf_bias:+.2f}"
    if trigger_type == ARCHETYPE_COMPRESSION_BREAKOUT:
        pillar_b_tr = f"Hacim & Sıkışma: Yay kırılımı (BB/KC {prior_bb_kc:.2f}) · CLV {clv:.2f} · Hacim Z {vol_z:+.2f}"
    else:
        pillar_b_tr = f"Hacim & Tepki: Denge geri kazanımı · CLV {clv:.2f} · Hacim Z {vol_z:+.2f}"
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
            "htf_bias": round(htf_bias, 3),
        },
        "reason_tr": reason_tr,
        "veto_code": None,
        "veto_tr": None,
    }
