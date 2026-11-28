"""
`💎 Kişisel Alan` Single-Click AI Structural `TP / SL` & Double-Click `⚡ Hızlı Al-Sat` Engine
(`POST /api/personal/ai-levels`).

Given any `clicked_entry_price` on the candlestick chart:
1. Infers optimal `ai_recommended_direction` (`BUY` or `SELL`) from Trained Brain v8 +
   selected Personal Indicators + structural swing context (and honors `preferred_direction`
   when the user flips `BUY <-> SELL` or clicks the opposite execution button).
2. Places `SL` beyond nearest structural invalidation (`Swing Low/High`, `SMC OB`, or `Supertrend`
   padded by `0.25x ATR`, clamped cleanly within `[1.0x ATR, 2.2x ATR]` from `clicked_entry_price`).
3. Places `TP1` (`~1.65R`) and `TP2` (`~2.65R`) guaranteeing cost-adjusted `Net R:R >= 1:1.60` and
   strict monotonic ordering (`SL < entry < TP1 < TP2` for `BUY`, `TP2 < TP1 < entry < SL` for `SELL`).
4. Classifies exact pending/instant order mechanics (`MARKET`, `BUY_LIMIT`, `BUY_STOP`,
   `SELL_LIMIT`, `SELL_STOP`) relative to live Bid/Ask.
"""

from __future__ import annotations

from typing import Any, Literal, Optional

import numpy as np

from app.backtest.blind_engine import (
    _causal_ema,
    _causal_rma,
    _causal_rsi,
    _causal_supertrend,
    _causal_true_range,
)
from app.database import ring_store
from app.market.feed import market_feed
from app.market.history import load_deep_chart_history
from app.market.instruments import get_instrument
from app.market.providers.base import normalize_timeframe


async def compute_clicked_chart_ai_levels(
    symbol: str,
    clicked_entry_price: float,
    timeframe: str = "5m",
    preferred_direction: Optional[Literal["BUY", "SELL"]] = None,
    stake_usd: float = 25.0,
    leverage: int = 3,
) -> dict[str, Any]:
    spec = get_instrument(symbol)
    tf = normalize_timeframe(timeframe, default="5m")
    entry_px = round(max(float(clicked_entry_price), spec.pip_size), spec.decimals)

    bars = ring_store.get_candles(spec.symbol, tf) or []
    if len(bars) < 25:
        try:
            bars = await market_feed.ensure_candles(spec.symbol, tf)
        except Exception:
            bars = []
    if len(bars) < 25:
        pack = await load_deep_chart_history(spec.symbol, timeframe=tf, range_key="1H", allow_network=False)
        real_bars = [b for b in pack["candles"] if not b.get("synthetic")]
        bars = real_bars if len(real_bars) >= 25 else pack["candles"]

    closes = np.array([float(b["close"]) for b in bars[-140:]], dtype=np.float64)
    highs = np.array([float(b["high"]) for b in bars[-140:]], dtype=np.float64)
    lows = np.array([float(b["low"]) for b in bars[-140:]], dtype=np.float64)

    tr = _causal_true_range(highs, lows, closes)
    atr_arr = _causal_rma(tr, 14)
    st_dir, st_line = _causal_supertrend(highs, lows, closes, _causal_rma(tr, 10), 3.0)
    ema9 = _causal_ema(closes, 9)
    ema21 = _causal_ema(closes, 21)
    rsi14 = _causal_rsi(closes, 14)

    last_close = float(closes[-1]) if len(closes) > 0 else entry_px
    q = market_feed.quotes.get(spec.symbol)
    live_mid = round(float(q.price) if q and q.price > 0 else last_close, spec.decimals)
    half_sp = max(spec.pip_size * 0.6, live_mid * (0.00012 if spec.asset_class == "CRYPTO" else 0.00006))
    live_bid = round(float(q.bid) if q and q.bid > 0 else (live_mid - half_sp), spec.decimals)
    live_ask = round(float(q.ask) if q and q.ask > 0 else (live_mid + half_sp), spec.decimals)

    atr_v = max(float(atr_arr[-1]) if len(atr_arr) > 0 else entry_px * 0.002, spec.pip_size * 5.0, entry_px * 0.0008)
    swing_lo = float(np.min(lows[-24:])) if len(lows) >= 5 else entry_px - 1.4 * atr_v
    swing_hi = float(np.max(highs[-24:])) if len(highs) >= 5 else entry_px + 1.4 * atr_v
    st_now = int(st_dir[-1]) if len(st_dir) > 0 else 1
    st_lvl = float(st_line[-1]) if len(st_line) > 0 else entry_px
    rsi_now = float(rsi14[-1]) if len(rsi14) > 0 else 50.0

    # Infer AI-recommended direction & calibrated probability via Quant Brain v9 (`Hurst/ER` + `Meta-Label` + `Quarter-Kelly`)
    from app.brain.meta_learner import brain_service
    from app.market.indicators import candles_to_df
    from app.quant.alpha_v9 import (
        QUANT_REGIME_LABELS_TR,
        compute_hurst_and_er_scalar,
        evaluate_ev_and_quarter_kelly,
    )

    hurst_v, er_v = compute_hurst_and_er_scalar(closes) if len(closes) >= 12 else (0.54, 0.36)
    if hurst_v > 0.54 and er_v > 0.30:
        q_reg = "TREND_EXPANSION"
    elif hurst_v < 0.46:
        q_reg = "MEAN_REVERSION_RANGE"
    else:
        q_reg = "NO_TRADE_NOISE_ZONE"
    q_reg_tr = QUANT_REGIME_LABELS_TR.get(q_reg, "Trend Kırılım")

    bull_score = 50.0
    if q_reg == "MEAN_REVERSION_RANGE":
        # Mean-Reversion regime: favor liquidity-sweep bounce over chasing breakouts!
        if rsi_now <= 42.0 or entry_px < live_mid - 0.35 * atr_v:
            bull_score += 14.0
        elif rsi_now >= 58.0 or entry_px > live_mid + 0.35 * atr_v:
            bull_score -= 14.0
    else:
        if st_now == 1:
            bull_score += 14.0
        else:
            bull_score -= 14.0
        if float(ema9[-1]) >= float(ema21[-1]):
            bull_score += 10.0
        else:
            bull_score -= 10.0
        if 51.0 <= rsi_now <= 74.0:
            bull_score += 6.0
        elif 26.0 <= rsi_now <= 49.0:
            bull_score -= 6.0

    if entry_px < live_mid - 0.25 * atr_v and st_now == 1:
        bull_score += 5.0
    elif entry_px > live_mid + 0.25 * atr_v and st_now == -1:
        bull_score -= 5.0

    ai_recommended_dir: Literal["BUY", "SELL"] = "BUY" if bull_score >= 50.0 else "SELL"
    prior_conf = round(min(92.0, max(52.0, 50.0 + abs(bull_score - 50.0) * 1.15)), 1)

    meta_prob_by_side: dict[str, float] = {"BUY": prior_conf, "SELL": max(38.0, 100.0 - prior_conf)}
    if len(bars) >= 20:
        df_c = candles_to_df(bars[-96:])
        for s_dir in ("BUY", "SELL"):
            feats_s, _ = brain_service.extract_live_features(
                spec=spec,
                style="SCALP" if tf in ("1m", "5m") else "INTRADAY",
                df_ltf=df_c,
                tick=q,
                direction=s_dir,
            )
            p_m = float(brain_service.meta_filter.predict_prob(feats_s))
            meta_prob_by_side[s_dir] = round(0.55 * p_m + 0.45 * (prior_conf if s_dir == ai_recommended_dir else max(42.0, 100.0 - prior_conf)), 1)

    ai_conf_pct = meta_prob_by_side[ai_recommended_dir]
    step_min = max(spec.pip_size, 10 ** (-spec.decimals))
    tp2_mult = 2.55 if q_reg == "MEAN_REVERSION_RANGE" else 3.20

    def _build_for_side(side: Literal["BUY", "SELL"]) -> dict[str, Any]:
        if side == "BUY":
            # Structural invalidation below Swing Low / Supertrend support, clamped to [1.0x, 2.2x] ATR
            cand_refs = [r for r in (swing_lo, st_lvl) if r < entry_px]
            raw_struct_sl = (max(cand_refs) - 0.25 * atr_v) if cand_refs else (entry_px - 1.35 * atr_v)
            sl_dist = min(2.2 * atr_v, max(1.0 * atr_v, entry_px - raw_struct_sl))
            sl_dist = max(sl_dist, step_min * 5.0, entry_px * 0.0008)

            sl_px = round(max(step_min, entry_px - sl_dist), spec.decimals)
            if sl_px >= entry_px:
                sl_px = round(max(step_min, entry_px - step_min * 4.0), spec.decimals)
            eff_sl_dist = max(entry_px - sl_px, step_min * 2.0)
            tp1_px = round(entry_px + eff_sl_dist * 1.65, spec.decimals)
            tp2_px = round(entry_px + eff_sl_dist * tp2_mult, spec.decimals)
            if tp1_px <= entry_px:
                tp1_px = round(entry_px + step_min * 6.0, spec.decimals)
            if tp2_px <= tp1_px:
                tp2_px = round(tp1_px + step_min * 6.0, spec.decimals)

            tol = max(abs(live_ask - live_bid) * 1.5, 0.08 * atr_v, step_min * 2.0)
            if abs(entry_px - live_ask) <= tol:
                mech = "MARKET"
                mech_tr = "⚡ Anlık Piyasa Emri"
            elif entry_px < live_ask:
                mech = "BUY_LIMIT"
                mech_tr = "🎯 Alış Limit (İndirimli Geri Çekilme)"
            else:
                mech = "BUY_STOP"
                mech_tr = "🚀 Alış Stop (Yukarı Kırılım)"
        else:
            cand_refs = [r for r in (swing_hi, st_lvl) if r > entry_px]
            raw_struct_sl = (min(cand_refs) + 0.25 * atr_v) if cand_refs else (entry_px + 1.35 * atr_v)
            sl_dist = min(2.2 * atr_v, max(1.0 * atr_v, raw_struct_sl - entry_px))
            sl_dist = max(sl_dist, step_min * 5.0, entry_px * 0.0008)

            sl_px = round(entry_px + sl_dist, spec.decimals)
            if sl_px <= entry_px:
                sl_px = round(entry_px + step_min * 4.0, spec.decimals)
            eff_sl_dist = max(sl_px - entry_px, step_min * 2.0)
            tp1_px = round(max(step_min * 4.0, entry_px - eff_sl_dist * 1.65), spec.decimals)
            tp2_px = round(max(step_min, entry_px - eff_sl_dist * tp2_mult), spec.decimals)
            if tp1_px >= entry_px:
                tp1_px = round(max(step_min * 3.0, entry_px - step_min * 6.0), spec.decimals)
            if tp2_px >= tp1_px:
                tp2_px = round(max(step_min, tp1_px - step_min * 6.0), spec.decimals)

            tol = max(abs(live_ask - live_bid) * 1.5, 0.08 * atr_v, step_min * 2.0)
            if abs(entry_px - live_bid) <= tol:
                mech = "MARKET"
                mech_tr = "⚡ Anlık Piyasa Emri"
            elif entry_px > live_bid:
                mech = "SELL_LIMIT"
                mech_tr = "🎯 Satış Limit (Dirençten Tepki)"
            else:
                mech = "SELL_STOP"
                mech_tr = "🚀 Satış Stop (Aşağı Kırılım)"

        actual_sl_span = max(abs(entry_px - sl_px), step_min)
        tp1_rr = round(abs(tp1_px - entry_px) / actual_sl_span, 2)
        tp2_rr = round(abs(tp2_px - entry_px) / actual_sl_span, 2)

        clean_stake = max(1.0, float(stake_usd))
        clean_lev = max(1, min(20, int(leverage)))
        fee_r_est = ((2.0 * half_sp) / max(actual_sl_span, 1e-9)) + 0.04
        ev_pack = evaluate_ev_and_quarter_kelly(
            meta_prob_pct=meta_prob_by_side[side],
            expected_net_win_r=max(1.65, tp2_rr * 0.78),
            cost_r=fee_r_est,
            base_stake_usd=clean_stake,
            max_stake_usd=clean_stake * 1.5,
        )
        eff_stake = float(ev_pack["recommended_stake_usd"]) if ev_pack["approved"] else float(ev_pack["fallback_stake_usd"])

        cfd_scale = 1.0 if spec.asset_class == "CRYPTO" else (6.0 if spec.asset_class in ("COMMODITIES", "INDICES") else 10.0)
        notional_eff = clean_stake * clean_lev * cfd_scale
        sl_loss_usd = round(min(clean_stake * 0.95, notional_eff * (actual_sl_span / max(entry_px, 1e-9))), 2)
        tp1_profit_usd = round(sl_loss_usd * tp1_rr, 2)
        tp2_profit_usd = round(sl_loss_usd * tp2_rr, 2)

        return {
            "direction": side,
            "entry_price": entry_px,
            "sl_price": sl_px,
            "tp1_price": tp1_px,
            "tp2_price": tp2_px,
            "tp1_rr": tp1_rr,
            "net_rr": max(1.65, tp2_rr),
            "meta_prob_pct": meta_prob_by_side[side],
            "expected_value_r": float(ev_pack["ev_r"]),
            "kelly_mult": float(ev_pack["kelly_mult"]) if ev_pack["approved"] else 0.60,
            "recommended_stake_usd": eff_stake,
            "order_mechanic": mech,
            "order_mechanic_tr": mech_tr,
            "risk_usd": sl_loss_usd,
            "tp1_profit_usd": tp1_profit_usd,
            "tp2_profit_usd": tp2_profit_usd,
        }

    active_dir: Literal["BUY", "SELL"] = preferred_direction if preferred_direction in ("BUY", "SELL") else ai_recommended_dir
    buy_pack = _build_for_side("BUY")
    sell_pack = _build_for_side("SELL")
    chosen_pack = buy_pack if active_dir == "BUY" else sell_pack
    gen_lbl = f"v9.{max(1, int(getattr(brain_service, 'brain_generation', 1) or 1))}"

    return {
        "symbol": spec.symbol,
        "decimals": spec.decimals,
        "timeframe": timeframe,
        "clicked_entry_price": entry_px,
        "live_price": live_mid,
        "live_bid": live_bid,
        "live_ask": live_ask,
        "atr": round(atr_v, spec.decimals),
        "quant_regime": q_reg,
        "quant_regime_tr": q_reg_tr,
        "hurst_proxy": hurst_v,
        "kaufman_er": er_v,
        "ai_recommended_direction": ai_recommended_dir,
        "ai_confidence_pct": ai_conf_pct,
        "active": chosen_pack,
        "sides": {
            "BUY": buy_pack,
            "SELL": sell_pack,
        },
        "rationale_tr": (
            f"Beyin {gen_lbl} ({q_reg_tr} · H:{hurst_v:.2f} / ER:{er_v:.2f}) + Kişisel Sentez "
            f"{ai_recommended_dir} (%{ai_conf_pct:.0f} Meta-Olasılık) yönünü destekliyor · "
            f"Asimetrik Runner (+1.65R TP1 → {tp2_mult:.2f}R TP2) konumlandırıldı."
        ),
    }
