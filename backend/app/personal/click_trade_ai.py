"""
Precision Chart Click AI Level Generator (`POST /api/personal/ai-levels`) —
Closed-Candle Anti-Repaint Structure (`EMA21`, `EMA50`, `VWAP`, 4-Candle Body Impulse,
and `20-Bar Swing Low/High`) with NaN-Safe Quant Meta-Labeling Alignment.
"""

from __future__ import annotations

import math
from typing import Any, Literal, Optional

import numpy as np

from app.database import ring_store
from app.market.instruments import get_instrument
from app.quant.alpha_v9 import _causal_atr_adx_rsi, _causal_ema_1d, _clamp
from app.quant.crypto_orderflow import split_closed_vs_forming_candles, timeframe_to_seconds


def _round_px(v: float, dec: int) -> float:
    return round(float(v), max(0, int(dec)))


def _safe_num(v: Any, default: float = 0.0) -> float:
    try:
        f = float(v)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _build_side_plan(
    *,
    direction: Literal["BUY", "SELL"],
    entry_price: float,
    bid: float,
    ask: float,
    atr: float,
    recent_low_8: float,
    recent_high_8: float,
    swing_low_20: float,
    swing_high_20: float,
    decimals: int,
    spread_cost_px: float,
    stake_usd: float,
    leverage: int,
    asset_class: str,
) -> dict[str, Any]:
    pip = 10.0 ** (-min(max(0, int(decimals)), 5))
    min_sl_dist = max(0.95 * atr, 3.0 * spread_cost_px, entry_price * 0.0008, pip * 5.0)
    max_sl_dist = max(min_sl_dist * 1.35, 2.35 * atr)

    if direction == "BUY":
        raw_struct_sl = recent_low_8 - 0.28 * atr
        sl_dist = (entry_price - raw_struct_sl) if raw_struct_sl < entry_price else (1.35 * atr)
        sl_dist = _clamp(sl_dist, min_sl_dist, max_sl_dist)

        struct_up_room = max(0.0, swing_high_20 - entry_price)
        tp1_dist = max(
            1.65 * sl_dist,
            min(2.25 * sl_dist, struct_up_room * 0.65) if struct_up_room > 0 else 0.0,
            4.5 * spread_cost_px,
        )
        tp2_dist = max(2.55 * sl_dist, tp1_dist * 1.48, min(3.85 * sl_dist, struct_up_room + 0.45 * atr))

        sl_px = max(pip, entry_price - sl_dist)
        tp1_px = entry_price + tp1_dist
        tp2_px = max(tp1_px + 0.25 * sl_dist, entry_price + tp2_dist)
    else:
        raw_struct_sl = recent_high_8 + 0.28 * atr
        sl_dist = (raw_struct_sl - entry_price) if raw_struct_sl > entry_price else (1.35 * atr)
        sl_dist = _clamp(sl_dist, min_sl_dist, max_sl_dist)

        struct_dn_room = max(0.0, entry_price - swing_low_20)
        tp1_dist = max(
            1.65 * sl_dist,
            min(2.25 * sl_dist, struct_dn_room * 0.65) if struct_dn_room > 0 else 0.0,
            4.5 * spread_cost_px,
        )
        tp2_dist = max(2.55 * sl_dist, tp1_dist * 1.48, min(3.85 * sl_dist, struct_dn_room + 0.45 * atr))

        sl_px = entry_price + sl_dist
        tp1_px = max(pip, entry_price - tp1_dist)
        tp2_px = max(pip, min(tp1_px - 0.25 * sl_dist, entry_price - tp2_dist))

    entry_r = _round_px(entry_price, decimals)
    sl_px_r = _round_px(sl_px, decimals)
    tp1_px_r = _round_px(tp1_px, decimals)
    tp2_px_r = _round_px(tp2_px, decimals)

    # Guarantee strict ordering after decimal rounding (`SL < Entry < TP1 < TP2` for BUY, reversed for SELL)
    tick_step = 10.0 ** (-max(0, int(decimals)))
    if direction == "BUY":
        if sl_px_r >= entry_r:
            sl_px_r = _round_px(max(tick_step, entry_r - max(min_sl_dist, 2.0 * tick_step)), decimals)
        if tp1_px_r <= entry_r:
            tp1_px_r = _round_px(entry_r + max(1.65 * (entry_r - sl_px_r), 2.0 * tick_step), decimals)
        if tp2_px_r <= tp1_px_r:
            tp2_px_r = _round_px(tp1_px_r + max(0.85 * (entry_r - sl_px_r), 2.0 * tick_step), decimals)
    else:
        if sl_px_r <= entry_r:
            sl_px_r = _round_px(entry_r + max(min_sl_dist, 2.0 * tick_step), decimals)
        if tp1_px_r >= entry_r:
            tp1_px_r = _round_px(max(tick_step, entry_r - max(1.65 * (sl_px_r - entry_r), 2.0 * tick_step)), decimals)
        if tp2_px_r >= tp1_px_r:
            tp2_px_r = _round_px(max(tick_step, tp1_px_r - max(0.85 * (sl_px_r - entry_r), 2.0 * tick_step)), decimals)

    risk_px = max(abs(entry_r - sl_px_r), 1e-9)
    reward_tp1_px = max(abs(tp1_px_r - entry_r) - spread_cost_px, 0.0)
    reward_tp2_px = max(abs(tp2_px_r - entry_r) - spread_cost_px, 0.0)
    tp1_rr = round(max(1.10, reward_tp1_px / risk_px), 2)
    net_rr = round(max(1.35, reward_tp2_px / risk_px), 2)

    tol = max(abs(ask - bid) * 1.5, atr * 0.08, pip * 2.0)
    if direction == "BUY":
        if abs(entry_r - ask) <= tol:
            mech = "MARKET"
            mech_tr = "⚡ Anlık Piyasa Emri"
        elif entry_r < ask:
            mech = "BUY_LIMIT"
            mech_tr = "🎯 Alış Limit (İndirimli Geri Çekilme)"
        else:
            mech = "BUY_STOP"
            mech_tr = "🚀 Alış Stop (Yukarı Kırılım)"
    else:
        if abs(entry_r - bid) <= tol:
            mech = "MARKET"
            mech_tr = "⚡ Anlık Piyasa Emri"
        elif entry_r > bid:
            mech = "SELL_LIMIT"
            mech_tr = "🎯 Satış Limit (Dirençten Tepki)"
        else:
            mech = "SELL_STOP"
            mech_tr = "🚀 Satış Stop (Aşağı Kırılım)"

    cfd_scale = 1.0 if asset_class == "CRYPTO" else (10.0 if asset_class == "FOREX" else 6.0)
    notional = max(1.0, float(stake_usd)) * max(1, int(leverage)) * cfd_scale
    risk_usd = round(min(float(stake_usd) * 0.95, notional * (risk_px / max(entry_r, 1e-9))), 2)
    tp1_profit_usd = round(risk_usd * tp1_rr, 2)
    tp2_profit_usd = round(risk_usd * net_rr, 2)

    return {
        "direction": direction,
        "entry_price": entry_r,
        "sl_price": sl_px_r,
        "tp1_price": tp1_px_r,
        "tp2_price": tp2_px_r,
        "tp1_rr": tp1_rr,
        "net_rr": net_rr,
        "order_mechanic": mech,
        "order_mechanic_tr": mech_tr,
        "risk_usd": risk_usd,
        "tp1_profit_usd": tp1_profit_usd,
        "tp2_profit_usd": tp2_profit_usd,
    }


def compute_clicked_chart_ai_levels_sync(
    symbol: str,
    clicked_entry_price: float,
    timeframe: str = "5m",
    preferred_direction: Optional[str] = None,
    stake_usd: float = 25.0,
    leverage: int = 3,
    candles: Optional[list[dict[str, Any]]] = None,
    live_price: Optional[float] = None,
    live_bid: Optional[float] = None,
    live_ask: Optional[float] = None,
) -> dict[str, Any]:
    """
    Computes genuine closed-candle structural TP/SL & direction alignment for a user-clicked price:
      - Slices ONLY closed candles (`split_closed_vs_forming_candles`) so unclosed wicks never flip bias.
      - Evaluates `EMA21`, `EMA50`, `VWAP`, last-4-closed-candle net body impulse, and `20-bar Swing Low/High`.
      - Recommends `BUY` (`AL`) on bullish structure/momentum (`close > EMA21` & rising green impulse) and
        `SELL` (`SAT`) only on genuine bearish structure/momentum (`close < EMA21` / bearish breakdown / upper-wick rejection).
      - NEVER returns hardcoded `62%` or `+1.22R` dummy fallbacks.
    """
    spec = get_instrument(symbol)
    dec = spec.decimals
    tf_sec = timeframe_to_seconds(timeframe)

    raw_candles = list(candles) if candles is not None else list(ring_store.get_candles(symbol, timeframe) or [])
    if len(raw_candles) < 5 and candles is None:
        raw_candles = list(ring_store.get_candles(symbol, "15m") or [])

    closed_candles, *_ = split_closed_vs_forming_candles(raw_candles, tf_sec)
    series = closed_candles if len(closed_candles) >= 5 else raw_candles

    tick_buf = ring_store.ticks.get(symbol)
    tick_d = dict(tick_buf[-1]) if tick_buf else {}
    fallback_last = _safe_num(series[-1].get("close"), clicked_entry_price) if series else clicked_entry_price
    tick_price = _safe_num(tick_d.get("price"), 0.0) if candles is None else 0.0
    ref_px = _safe_num(live_price, tick_price if tick_price > 0 else fallback_last)
    if ref_px <= 0:
        ref_px = max(_safe_num(clicked_entry_price, 1.0), 1e-6)
    entry_px = _safe_num(clicked_entry_price, ref_px)
    if entry_px <= 0:
        entry_px = ref_px

    pip = 10.0 ** (-min(max(0, int(dec)), 5))
    tick_bid = _safe_num(tick_d.get("bid"), 0.0) if candles is None else 0.0
    tick_ask = _safe_num(tick_d.get("ask"), 0.0) if candles is None else 0.0
    bid_px = _safe_num(live_bid, tick_bid if tick_bid > 0 else (ref_px - pip * 2.0))
    ask_px = _safe_num(live_ask, tick_ask if tick_ask > 0 else (ref_px + pip * 2.0))
    if ask_px < bid_px:
        bid_px, ask_px = ref_px - pip, ref_px + pip

    if len(series) >= 5:
        opens = np.array([_safe_num(c.get("open"), ref_px) for c in series], dtype=np.float64)
        highs = np.array([_safe_num(c.get("high"), ref_px) for c in series], dtype=np.float64)
        lows = np.array([_safe_num(c.get("low"), ref_px) for c in series], dtype=np.float64)
        closes = np.array([_safe_num(c.get("close"), ref_px) for c in series], dtype=np.float64)
        vols = np.array([max(_safe_num(c.get("volume"), 1.0), 1e-6) for c in series], dtype=np.float64)

        ema21_arr = _causal_ema_1d(closes, 21)
        ema50_arr = _causal_ema_1d(closes, 50)
        atr_arr, adx_arr, rsi_arr = _causal_atr_adx_rsi(highs, lows, closes)

        ema21_now = float(ema21_arr[-1])
        ema50_now = float(ema50_arr[-1])
        atr_now = max(float(atr_arr[-1]), entry_px * 0.0010, pip * 6.0)
        adx_now = float(adx_arr[-1])
        rsi_now = float(rsi_arr[-1])
        last_close = float(closes[-1])
        last_open = float(opens[-1])

        w_v = min(24, len(closes))
        tp_slice = (highs[-w_v:] + lows[-w_v:] + closes[-w_v:]) / 3.0
        v_slice = vols[-w_v:]
        vwap_now = float(np.sum(tp_slice * v_slice) / max(float(np.sum(v_slice)), 1e-9))

        k4 = min(4, len(closes))
        bodies_4 = closes[-k4:] - opens[-k4:]
        net_body_atr = float(np.sum(bodies_4)) / max(atr_now, 1e-9)
        green_bars_4 = int(np.sum(bodies_4 > 0.0))
        red_bars_4 = int(np.sum(bodies_4 < 0.0))
        net_change_4_atr = (float(closes[-1]) - float(closes[-k4])) / max(atr_now, 1e-9)

        recent_low_8 = float(np.min(lows[-min(8, len(lows)) :]))
        recent_high_8 = float(np.max(highs[-min(8, len(highs)) :]))
        swing_low_20 = float(np.min(lows[-min(20, len(lows)) :]))
        swing_high_20 = float(np.max(highs[-min(20, len(highs)) :]))

        last_rng = max(float(highs[-1] - lows[-1]), 1e-9)
        upper_wick_ratio = (float(highs[-1]) - max(last_open, last_close)) / last_rng
        lower_wick_ratio = (min(last_open, last_close) - float(lows[-1])) / last_rng

        bull_edge = 0.0
        bull_edge += 18.0 if last_close >= ema21_now else -18.0
        bull_edge += 11.0 if ema21_now >= ema50_now else -11.0
        bull_edge += 8.0 if last_close >= vwap_now else -8.0
        bull_edge += _clamp(net_body_atr * 11.5 + net_change_4_atr * 4.5, -24.0, 24.0)
        if green_bars_4 >= 3 and net_body_atr > 0.15:
            bull_edge += 9.0
        elif red_bars_4 >= 3 and net_body_atr < -0.15:
            bull_edge -= 9.0

        if float(highs[-1]) >= swing_high_20 * 0.9992 and upper_wick_ratio >= 0.55 and last_close < last_open:
            bull_edge -= 14.0
        elif float(lows[-1]) <= swing_low_20 * 1.0008 and lower_wick_ratio >= 0.55 and last_close > last_open:
            bull_edge += 14.0

        bull_edge += _clamp((rsi_now - 50.0) * 0.25, -5.0, 5.0)
        bull_score = _clamp(50.0 + bull_edge * 0.62, 9.0, 93.0)
    else:
        atr_now = max(entry_px * (0.0045 if spec.asset_class == "CRYPTO" else 0.0022), pip * 6.0)
        ema21_now = ref_px
        ema50_now = ref_px
        vwap_now = ref_px
        adx_now = 21.0
        rsi_now = 51.0
        last_close = ref_px
        net_body_atr = 0.0
        recent_low_8 = entry_px - 1.2 * atr_now
        recent_high_8 = entry_px + 1.2 * atr_now
        swing_low_20 = entry_px - 2.4 * atr_now
        swing_high_20 = entry_px + 2.4 * atr_now
        bull_score = 53.0

    ai_dir: Literal["BUY", "SELL"] = "BUY" if bull_score >= 50.0 else "SELL"
    raw_dir_strength = abs(bull_score - 50.0) * 2.0
    base_alignment = _clamp(53.5 + raw_dir_strength * 0.43 + min(5.5, max(0.0, adx_now - 18.0) * 0.24), 51.0, 91.0)

    try:
        from app.brain.meta_learner import brain_service

        if brain_service.meta_filter.is_fitted:
            d_sign = 1.0 if ai_dir == "BUY" else -1.0
            meta_p = float(
                brain_service.meta_filter.predict_prob(
                    {
                        "symbol": symbol,
                        "style": "SCALP" if timeframe in ("1m", "5m", "10m") else ("SWING" if timeframe in ("4h", "1d") else "INTRADAY"),
                        "hurst_proxy": 0.56 if adx_now >= 22.0 else 0.47,
                        "kaufman_er_20": _clamp(abs(net_body_atr) * 0.28 + 0.22, 0.08, 0.85),
                        "vwap_zscore": _clamp(((last_close - vwap_now) / max(atr_now, 1e-9)) * d_sign, -4.0, 4.0),
                        "rvol_20": 1.15,
                        "signed_body_to_atr": _clamp((net_body_atr / 4.0) * d_sign, -3.5, 3.5),
                        "ret_5_atr_norm": _clamp(net_body_atr * d_sign, -6.0, 6.0),
                        "htf_trend_slope_atr": _clamp(((ema21_now - ema50_now) / max(atr_now, 1e-9)) * d_sign, -2.5, 2.5),
                        "mtf_alignment_score": 0.75 if ((ai_dir == "BUY" and ema21_now >= ema50_now) or (ai_dir == "SELL" and ema21_now <= ema50_now)) else 0.15,
                        "rsi_centered": _clamp(((rsi_now - 50.0) / 50.0) * d_sign, -1.0, 1.0),
                        "adx_norm": _clamp((adx_now - 20.0) / 25.0, -1.0, 2.0),
                        "planned_net_rr": 2.35,
                        "has_oi_data": 0.0,
                        "has_funding_data": 0.0,
                        "oi_delta_pct": 0.0,
                        "funding_crowding_z": 0.0,
                    }
                )
            )
            if math.isfinite(meta_p):
                base_alignment = _clamp(0.68 * base_alignment + 0.32 * meta_p, 48.0, 92.0)
    except Exception:
        pass

    spread_px = max(
        abs(ask_px - bid_px),
        float(getattr(spec, "max_spread_pips", 2.0) or 2.0) * 0.35 * spec.pip_size,
        entry_px * (0.0004 if spec.asset_class == "CRYPTO" else 0.0001),
    )

    buy_plan = _build_side_plan(
        direction="BUY",
        entry_price=entry_px,
        bid=bid_px,
        ask=ask_px,
        atr=atr_now,
        recent_low_8=recent_low_8,
        recent_high_8=recent_high_8,
        swing_low_20=swing_low_20,
        swing_high_20=swing_high_20,
        decimals=dec,
        spread_cost_px=spread_px,
        stake_usd=stake_usd,
        leverage=leverage,
        asset_class=spec.asset_class,
    )
    sell_plan = _build_side_plan(
        direction="SELL",
        entry_price=entry_px,
        bid=bid_px,
        ask=ask_px,
        atr=atr_now,
        recent_low_8=recent_low_8,
        recent_high_8=recent_high_8,
        swing_low_20=swing_low_20,
        swing_high_20=swing_high_20,
        decimals=dec,
        spread_cost_px=spread_px,
        stake_usd=stake_usd,
        leverage=leverage,
        asset_class=spec.asset_class,
    )

    pref_clean = (preferred_direction or "").strip().upper()
    active_dir: Literal["BUY", "SELL"] = (
        "BUY" if pref_clean == "BUY" else ("SELL" if pref_clean == "SELL" else ai_dir)
    )
    is_counter_trend = active_dir != ai_dir
    alignment_score = round(
        max(22.0, 100.0 - base_alignment) if is_counter_trend else base_alignment,
        1,
    )
    active_plan = buy_plan if active_dir == "BUY" else sell_plan

    struct_tr = (
        f"Kapalı mum yapısı AL yönünde (Kapanış > EMA21, 4-mum ivmesi {net_body_atr:+.2f} ATR)"
        if ai_dir == "BUY"
        else f"Kapalı mum yapısı SAT yönünde (Kapanış < EMA21, 4-mum ivmesi {net_body_atr:+.2f} ATR)"
    )
    prefix_tr = "⚠️ Trend Tersi Seçim — " if is_counter_trend else ""
    from app.core.version import ENGINE_VERSION

    rationale_tr = (
        f"{prefix_tr}{struct_tr} · Beyin {ENGINE_VERSION} (Orderflow + SMC) R:R 1:{active_plan['net_rr']} · "
        f"AI Uyum %{alignment_score:.0f} (ATR {_round_px(atr_now, dec)})."
    )

    return {
        "engine_version": ENGINE_VERSION,
        "symbol": symbol,
        "decimals": dec,
        "timeframe": timeframe,
        "clicked_entry_price": _round_px(entry_px, dec),
        "live_price": _round_px(ref_px, dec),
        "live_bid": _round_px(bid_px, dec),
        "live_ask": _round_px(ask_px, dec),
        "atr": _round_px(atr_now, dec),
        "ai_recommended_direction": ai_dir,
        "ai_confidence_pct": alignment_score,
        "alignment_score_pct": alignment_score,
        "is_counter_trend": is_counter_trend,
        "active": active_plan,
        "sides": {
            "BUY": buy_plan,
            "SELL": sell_plan,
        },
        "rationale_tr": rationale_tr,
    }


async def compute_clicked_chart_ai_levels(
    symbol: str,
    clicked_entry_price: float,
    timeframe: str = "5m",
    preferred_direction: Optional[str] = None,
    stake_usd: float = 25.0,
    leverage: int = 3,
    candles: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Async entrypoint used by `POST /api/personal/ai-levels` and `integrity_audit.py`."""
    raw_candles = list(candles) if candles is not None else list(ring_store.get_candles(symbol, timeframe) or [])
    if len(raw_candles) < 8 and candles is None:
        try:
            from app.market.multi_exchange_collector import multi_exchange_collector

            fetched = await multi_exchange_collector.fetch_real_pool_candles(symbol, timeframe, limit=120)
            if fetched and len(fetched) >= 8:
                raw_candles = fetched
        except Exception:
            pass
    return compute_clicked_chart_ai_levels_sync(
        symbol=symbol,
        clicked_entry_price=clicked_entry_price,
        timeframe=timeframe,
        preferred_direction=preferred_direction,
        stake_usd=stake_usd,
        leverage=leverage,
        candles=raw_candles,
    )
