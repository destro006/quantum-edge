"""
3 Orthogonal (Non-Collinear) Deterministic Alpha Pillars for APEX (`APEX_TRUTH_V1`).

Zero LLM guessing, zero unclosed-bar evaluation:
  - Pillar A: Structural Displacement & Value Location (`BOS` with body >= 1.1*ATR OR Causal Liquidity
              Sweep + Immediate Structural Close Reclaim, PLUS Anti-Chase Equilibrium Filter `|close - EMA20|/ATR <= 1.85`)
  - Pillar B: Volatility Compression-to-Expansion & Real Participation (Prior BB/KC or ATR coil resolving
              with Volume Z-Score confirmation and Close Location Value `CLV >= 0.65` BUY / `<= 0.35` SELL)
  - Pillar C: Cross-Asset, Derivatives & Macro Veto Gate (BTC 4H regime + fast impulse veto for altcoins,
              Binance -> Bybit -> OKX funding/OI crowding veto, Gold/FX +-60m FOMC/CPI/NFP macro veto,
              and Spot XAUUSD vs PAXG/USDT wick/basis sanity guard)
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

_DERIVATIVES_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_DERIVATIVES_TTL_SEC = 300.0


@dataclass(frozen=True)
class ApexPillarParams:
    """Deterministic, textbook-bounded parameter set for APEX 3-pillar evaluation."""

    er_min: float = 0.28
    chop_max: float = 61.8
    shock_vol_pct: float = 0.92
    bos_lookback: int = 10
    sweep_lookback: int = 6
    disp_body_atr: float = 1.10
    max_ema20_ext_atr: float = 1.85
    rsi_buy_max: float = 73.0
    rsi_sell_min: float = 27.0
    htf_min_bias: float = 0.15
    require_coil: bool = True
    coil_bb_kc_max: float = 1.14
    vol_z_min: float = 0.05
    clv_buy_min: float = 0.65
    clv_sell_max: float = 0.35
    btc_oppose_bias: float = 0.20
    btc_shock_atr: float = 2.20
    swing_sl_lookback: int = 8
    sl_pad_atr: float = 0.35
    min_sl_atr: float = 1.30
    max_sl_atr: float = 2.40
    allow_sides: str = "BUY+SELL"  # "BUY+SELL" | "BUY" | "SELL"


INSTITUTIONAL_DEFAULT_PARAMS = ApexPillarParams()
BALANCED_DEFAULT_PARAMS = ApexPillarParams(
    er_min=0.24,
    chop_max=63.5,
    bos_lookback=8,
    sweep_lookback=5,
    disp_body_atr=1.05,
    htf_min_bias=0.05,
    coil_bb_kc_max=1.20,
    vol_z_min=-0.05,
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
        kw["er_min"] = min(float(kw["er_min"]), 0.25)
        kw["vol_z_min"] = min(float(kw["vol_z_min"]), 0.0)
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
        # Keep whichever impulse magnitude is sharper (4H vs fast 1H/2H crash/spike)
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
    Enforce +-60m high-impact macro event veto (FOMC/CPI/NFP/Rate Decisions) for Gold (XAUUSD) & FX.
    Works both with `minutes_until` (live calendar) and `timestamp` / `event_ts` (explicit timestamp).
    """
    ac_u = str(asset_class or "").upper()
    sym_u = str(symbol or "").upper()
    is_gold_or_fx = sym_u in GOLD_SYMBOLS or ac_u in ("COMMODITIES", "FOREX", "GOLD", "FX")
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
# Core Single-Bar Causal 3-Pillar Evaluator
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
    Evaluate closed bar `idx` across the Regime Gate + 3 Orthogonal Alpha Pillars + Fee-Erosion Gate.
    Strictly causal: depends ONLY on indices `0..idx`.
    Returns either an approved signal setup (`signal=True`) or a detailed Turkish veto diagnostic (`signal=False`).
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
    rsi14 = float(arrays["rsi14"][idx]) if math.isfinite(arrays["rsi14"][idx]) else 50.0
    htf_bias = float(arrays["htf_bias"][idx])
    clv = float(arrays["clv"][idx])
    vol_z = float(arrays["vol_z"][idx])
    bb_kc_prev = float(arrays["bb_kc_ratio"][idx - 1]) if idx >= 1 else float(arrays["bb_kc_ratio"][idx])
    coil_rec = bool(arrays["coil_recent"][idx] > 0.5) or (bb_kc_prev <= prm.coil_bb_kc_max)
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

    # -----------------------------------------------------------------------
    # PILLAR A: Structural Displacement (BOS or Liquidity Sweep Reclaim)
    # -----------------------------------------------------------------------
    bos_lb = max(4, int(prm.bos_lookback))
    sw_lb = max(3, int(prm.sweep_lookback))
    prior_high_bos = float(np.max(arrays["h"][max(0, idx - bos_lb) : idx]))
    prior_low_bos = float(np.min(arrays["lo"][max(0, idx - bos_lb) : idx]))

    body_signed = c - o
    body_atr = abs(body_signed) / atr

    bos_buy = (c > prior_high_bos) and (body_signed >= prm.disp_body_atr * atr)
    bos_sell = (c < prior_low_bos) and (-body_signed >= prm.disp_body_atr * atr)

    # Causal Liquidity Sweep & Immediate Structural Close Reclaim (value pullback sweep in trend)
    sweep_buy = False
    sweep_sell = False
    if idx >= sw_lb + 2:
        ref_low = float(np.min(arrays["lo"][idx - sw_lb - 1 : idx - 1]))
        ref_high = float(np.max(arrays["h"][idx - sw_lb - 1 : idx - 1]))
        prev_high = float(arrays["h"][idx - 1])
        prev_low = float(arrays["lo"][idx - 1])
        prev_body_top = max(float(arrays["o"][idx - 1]), float(arrays["c"][idx - 1]))
        prev_body_bot = min(float(arrays["o"][idx - 1]), float(arrays["c"][idx - 1]))

        swept_low = (lo < ref_low) or (prev_low < ref_low)
        reclaimed_bull = (
            (c > ref_low)
            and (c > o)
            and (c > prev_body_top or c > prev_high)
            and ((c - lo) >= 0.60 * atr)
            and (body_signed >= 0.40 * atr)
        )
        sweep_buy = bool(swept_low and reclaimed_bull)

        swept_high = (h > ref_high) or (prev_high > ref_high)
        reclaimed_bear = (
            (c < ref_high)
            and (c < o)
            and (c < prev_body_bot or c < prev_low)
            and ((h - c) >= 0.60 * atr)
            and (-body_signed >= 0.40 * atr)
        )
        sweep_sell = bool(swept_high and reclaimed_bear)

    # Evaluate Liquidity Sweep Reclaim first when near equilibrium, or BOS Displacement out of a coil
    dir_int = 0
    trigger_type = ""
    trigger_tr = ""
    if sweep_buy and abs(c - ema20) <= prm.max_ema20_ext_atr * atr:
        dir_int = 1
        trigger_type = "LIQUIDITY_SWEEP_RECLAIM"
        trigger_tr = "Önceki dip likidite süpürmesi + anında yapı üstü güçlü kapanış"
    elif sweep_sell and abs(c - ema20) <= prm.max_ema20_ext_atr * atr:
        dir_int = -1
        trigger_type = "LIQUIDITY_SWEEP_RECLAIM"
        trigger_tr = "Önceki tepe likidite süpürmesi + anında yapı altı güçlü kapanış"
    elif bos_buy:
        dir_int = 1
        trigger_type = "BOS_DISPLACEMENT"
        trigger_tr = f"Yapı kırılımı (BOS) + güçlü gövde deplasmanı ({body_atr:.2f}x ATR)"
    elif bos_sell:
        dir_int = -1
        trigger_type = "BOS_DISPLACEMENT"
        trigger_tr = f"Aşağı yapı kırılımı (BOS) + güçlü gövde deplasmanı ({body_atr:.2f}x ATR)"

    if dir_int == 0:
        return {
            "signal": False,
            "bar_idx": idx,
            "bar_ts": bar_ts,
            "regime": reg,
            "veto_stage": "PILLAR_A",
            "veto_code": "NO_STRUCTURAL_TRIGGER",
            "veto_tr": (
                f"Veto: Yapısal kırılım (BOS ≥ {prm.disp_body_atr:.1f} ATR) veya likidite süpürme teyidi oluşmadı "
                f"(Gövde {body_atr:.2f} ATR)"
            ),
        }

    if prm.allow_sides == "BUY" and dir_int != 1:
        return {
            "signal": False,
            "bar_idx": idx,
            "bar_ts": bar_ts,
            "regime": reg,
            "veto_stage": "PILLAR_A",
            "veto_code": "SIDE_DISABLED",
            "veto_tr": "Veto: Yalnızca AL yönü araştırma kapısını geçti (SAT yönü kapalı)",
        }
    if prm.allow_sides == "SELL" and dir_int != -1:
        return {
            "signal": False,
            "bar_idx": idx,
            "bar_ts": bar_ts,
            "regime": reg,
            "veto_stage": "PILLAR_A",
            "veto_code": "SIDE_DISABLED",
            "veto_tr": "Veto: Yalnızca SAT yönü araştırma kapısını geçti (AL yönü kapalı)",
        }

    # HTF structural alignment gate: BOTH 4H and 1D must support (never short a Daily bull trend or buy a Daily bear trend!)
    htf_4h_b = float(arrays["htf_4h_bias"][idx]) if "htf_4h_bias" in arrays else htf_bias
    htf_1d_b = float(arrays["htf_1d_bias"][idx]) if "htf_1d_bias" in arrays else htf_bias
    if dir_int == 1 and (htf_bias < prm.htf_min_bias or htf_1d_b < 0.05 or htf_4h_b < 0.0):
        return {
            "signal": False,
            "bar_idx": idx,
            "bar_ts": bar_ts,
            "regime": reg,
            "veto_stage": "PILLAR_A",
            "veto_code": "HTF_MISALIGNED",
            "veto_tr": (
                f"Veto: 4S/1G üst zaman dilimi yapısı AL yönünü desteklemiyor "
                f"(4S {htf_4h_b:+.2f}, 1G {htf_1d_b:+.2f})"
            ),
        }
    if dir_int == -1 and (htf_bias > -prm.htf_min_bias or htf_1d_b > -0.15 or htf_4h_b > 0.0):
        return {
            "signal": False,
            "bar_idx": idx,
            "bar_ts": bar_ts,
            "regime": reg,
            "veto_stage": "PILLAR_A",
            "veto_code": "HTF_MISALIGNED",
            "veto_tr": (
                f"Veto: 4S/1G üst zaman dilimi yapısı SAT yönünü desteklemiyor "
                f"(4S {htf_4h_b:+.2f}, 1G {htf_1d_b:+.2f} — günlük yükseliş trendine karşı satış açılmaz)"
            ),
        }

    # Anti-Chase Equilibrium Filter (`|close - EMA20| / ATR <= 1.85` & unexhausted RSI)
    ext_atr = abs(c - ema20) / atr
    if ext_atr > prm.max_ema20_ext_atr:
        return {
            "signal": False,
            "bar_idx": idx,
            "bar_ts": bar_ts,
            "regime": reg,
            "veto_stage": "PILLAR_A",
            "veto_code": "ANTI_CHASE_OVEREXTENDED",
            "veto_tr": (
                f"Veto: Fiyat EMA20'den {ext_atr:.2f} ATR uzamış "
                f"(> {prm.max_ema20_ext_atr:.2f} ATR — geç giriş engellendi)"
            ),
        }

    if (dir_int == 1 and rsi14 > prm.rsi_buy_max) or (dir_int == -1 and rsi14 < prm.rsi_sell_min):
        return {
            "signal": False,
            "bar_idx": idx,
            "bar_ts": bar_ts,
            "regime": reg,
            "veto_stage": "PILLAR_A",
            "veto_code": "RSI_EXHAUSTED",
            "veto_tr": f"Veto: Momentum tükenmişliği (RSI {rsi14:.1f} aşırı bölgede — tepe/dip kovalanmaz)",
        }

    # -----------------------------------------------------------------------
    # PILLAR B: Volatility Compression-to-Expansion & Real Participation
    # -----------------------------------------------------------------------
    if prm.require_coil and not coil_rec:
        return {
            "signal": False,
            "bar_idx": idx,
            "bar_ts": bar_ts,
            "regime": reg,
            "veto_stage": "PILLAR_B",
            "veto_code": "NO_PRIOR_COMPRESSION",
            "veto_tr": f"Veto: Öncesinde oynaklık sıkışması (yay kurulumu) yok (BB/KC {bb_kc_prev:.2f})",
        }

    if tr_now < 0.85 * atr:
        return {
            "signal": False,
            "bar_idx": idx,
            "bar_ts": bar_ts,
            "regime": reg,
            "veto_stage": "PILLAR_B",
            "veto_code": "WEAK_EXPANSION_RANGE",
            "veto_tr": f"Veto: Sıkışma çıkış mumu yeterince genişlemedi (TR {tr_now / atr:.2f}x ATR < 0.85x)",
        }

    if dir_int == 1 and clv < prm.clv_buy_min:
        return {
            "signal": False,
            "bar_idx": idx,
            "bar_ts": bar_ts,
            "regime": reg,
            "veto_stage": "PILLAR_B",
            "veto_code": "WEAK_CLV_WICK",
            "veto_tr": f"Veto: Mum kapanış konumu zayıf (CLV {clv:.2f} < {prm.clv_buy_min:.2f} — üst fitil reddi riski)",
        }
    if dir_int == -1 and clv > prm.clv_sell_max:
        return {
            "signal": False,
            "bar_idx": idx,
            "bar_ts": bar_ts,
            "regime": reg,
            "veto_stage": "PILLAR_B",
            "veto_code": "WEAK_CLV_WICK",
            "veto_tr": f"Veto: Mum kapanış konumu zayıf (CLV {clv:.2f} > {prm.clv_sell_max:.2f} — alt fitil tepkisi riski)",
        }

    if vol_z < prm.vol_z_min:
        return {
            "signal": False,
            "bar_idx": idx,
            "bar_ts": bar_ts,
            "regime": reg,
            "veto_stage": "PILLAR_B",
            "veto_code": "LOW_VOLUME_ZSCORE",
            "veto_tr": f"Veto: Hacim katılımı yetersiz (Hacim Z-Skoru {vol_z:+.2f} < {prm.vol_z_min:+.2f} — sığ hacimli sahte hareket)",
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

    # Macro event +-60m veto & Spot-vs-PAXG sanity check for Gold / FX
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

    # Deterministic institutional quality score in [65, 98]
    er_score = min(1.0, max(0.0, (reg["er20"] - prm.er_min) / 0.42))
    htf_score = min(1.0, abs(htf_bias))
    clv_strength = clv if dir_int == 1 else (1.0 - clv)
    vol_score = min(1.0, max(0.0, (vol_z + 0.25) / 2.25))
    eq_score = min(1.0, max(0.0, 1.0 - (ext_atr / max(prm.max_ema20_ext_atr, 0.5))))
    quality_score = round(
        68.0 + 30.0 * (0.28 * er_score + 0.24 * htf_score + 0.20 * clv_strength + 0.14 * vol_score + 0.14 * eq_score),
        1,
    )

    direction_str = "BUY" if dir_int == 1 else "SELL"
    dir_tr = "AL" if dir_int == 1 else "SAT"
    pillar_a_tr = f"Yapı: {trigger_tr} · EMA20 mesafe {ext_atr:.2f} ATR · 4S/1G uyum {htf_bias:+.2f}"
    pillar_b_tr = f"Hacim & Sıkışma: Yay çözülümü · CLV {clv:.2f} · Hacim Z {vol_z:+.2f}"
    pillar_c_tr = f"Türev & Makro: {' · '.join(pillar_c_notes)} · Maliyet/TP1 %{geom['fee_to_tp1_pct']:.1f}"
    regime_summary_tr = f"Rejim: {reg['regime_label_tr']} (ER {reg['er20']:.2f}, CHOP {reg['chop14']:.1f})"
    reason_tr = f"◈ APEX {dir_tr} · {regime_summary_tr} · {pillar_a_tr} · {pillar_b_tr} · {pillar_c_tr}"

    return {
        "signal": True,
        "bar_idx": idx,
        "bar_ts": bar_ts,
        "entry_ts": bar_close_ts,
        "direction": direction_str,
        "dir_int": dir_int,
        "trigger_type": trigger_type,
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
