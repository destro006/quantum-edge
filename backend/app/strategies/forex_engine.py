"""Forex Majors Engine (Jesse / QuantConnect ORB + EMA Ribbon + ADX + Hidden Divergence)."""

from __future__ import annotations

import pandas as pd

from app.indicators.quant_filters import evaluate_live_entry_filters, v5_engine_metrics as _v5_engine_metrics
from app.market.indicators import (
    adx,
    atr,
    build_smc_markers_and_lines,
    detect_fair_value_gaps,
    detect_liquidity_sweeps,
    detect_mss_choch,
    detect_opening_range_breakout,
    detect_order_blocks,
    detect_rsi_macd_divergence,
    detect_session_levels,
    ema,
    rsi,
    volume_delta_zscore,
)
from app.models import ChartPriceLine, InstrumentSpec, TickSnapshot
from app.strategies.base import StrategyEngine, StrategyResult


class ForexMajorsEngine(StrategyEngine):
    key = "forex_majors"
    name = "ORB + EMA Ribbon + ADX Engine"
    description = (
        "Opening Range Breakout (ORB) + London/NY overlap momentum, "
        "20/50/200 Institutional EMA Ribbon, RSI/MACD hidden divergence, ADX (>25) trend filter, and spread gate."
    )

    def analyze(
        self,
        spec: InstrumentSpec,
        df_ltf: pd.DataFrame,
        df_htf: pd.DataFrame,
        tick: TickSnapshot,
        timeframe: str,
        news_guard_active: bool = False,
    ) -> StrategyResult:
        close = float(df_ltf["close"].iloc[-1])
        e20 = float(ema(df_ltf["close"], 20).iloc[-1])
        e50 = float(ema(df_ltf["close"], 50).iloc[-1])
        e200 = float(ema(df_ltf["close"], 200).iloc[-1])

        htf_e20 = float(ema(df_htf["close"], 20).iloc[-1])
        htf_e50 = float(ema(df_htf["close"], 50).iloc[-1])
        htf_close = float(df_htf["close"].iloc[-1])
        htf_bull = htf_close > htf_e20 and htf_e20 >= htf_e50
        htf_bear = htf_close < htf_e20 and htf_e20 <= htf_e50
        htf_bias = "HTF 4H Bullish" if htf_bull else ("HTF 4H Bearish" if htf_bear else "HTF 4H Neutral")

        adx_val = float(adx(df_ltf, 14).iloc[-1])
        rsi_val = float(rsi(df_ltf["close"], 14).iloc[-1])
        atr_val = float(atr(df_ltf, 14).iloc[-1] or spec.pip_size * 12)
        orb = detect_opening_range_breakout(df_ltf, spec.decimals)
        div = detect_rsi_macd_divergence(df_ltf)
        session = detect_session_levels(df_ltf)
        sweeps = detect_liquidity_sweeps(df_ltf, session["asia_high"], session["asia_low"], spec.decimals)
        mss = detect_mss_choch(df_ltf)
        fvgs = detect_fair_value_gaps(df_ltf, spec.decimals, max_items=2)
        obs = detect_order_blocks(df_ltf, spec.decimals, max_items=2)
        vol_stats = volume_delta_zscore(df_ltf)

        bull_pts = 0.0
        bear_pts = 0.0

        if htf_bull:
            bull_pts += 22
        elif htf_bear:
            bear_pts += 22

        # EMA Ribbon 20/50/200 alignment
        if e20 > e50 > e200 and close > e20:
            bull_pts += 28
        elif e20 < e50 < e200 and close < e20:
            bear_pts += 28
        elif close > e50:
            bull_pts += 16
        else:
            bear_pts += 16

        if orb["breakout"] == "BULL_ORB":
            bull_pts += 22
        elif orb["breakout"] == "BEAR_ORB":
            bear_pts += 22

        if div["hidden_bullish"]:
            bull_pts += 14
        if div["hidden_bearish"]:
            bear_pts += 14

        if mss["bull_mss"]:
            bull_pts += 10
        elif mss["bear_mss"]:
            bear_pts += 10

        if bull_pts >= bear_pts:
            direction = "BUY" if bull_pts >= 45 else "NEUTRAL"
            tech_score = min(98.0, bull_pts)
        else:
            direction = "SELL" if bear_pts >= 45 else "NEUTRAL"
            tech_score = min(98.0, bear_pts)

        raw_direction = direction
        v5_gate = evaluate_live_entry_filters(
            df_ltf,
            direction,
            style="INTRADAY",
            zones=obs + fvgs,
            asset_class=spec.asset_class,
            pip_size=spec.pip_size,
            price=close,
        )
        if not v5_gate["ok"]:
            direction = "NEUTRAL"
            tech_score = min(tech_score, 45.0)

        # ADX > 25 trend strength & overlap momentum
        mom_score = 48.0
        if adx_val >= 25.0:
            mom_score += 24.0
        elif adx_val >= 20.0:
            mom_score += 14.0

        if vol_stats["volume_ratio"] >= 1.15:
            mom_score += 12.0
        if session["in_overlap"] or session["in_london_kz"]:
            mom_score += 10.0

        # Spread-aware penalty
        spread_ok = tick.spread_pips <= spec.max_spread_pips
        if not spread_ok:
            mom_score -= 22.0

        mom_score = max(20.0, min(98.0, mom_score))

        risk = max(atr_val * 1.35, spec.pip_size * 12)
        half = min(risk * 0.15, atr_val * 0.15)
        entry_low = round(close - half, spec.decimals)
        entry_high = round(close + half, spec.decimals)
        entry_mid = round((entry_low + entry_high) / 2.0, spec.decimals)
        if raw_direction == "SELL":
            stop_loss = round(entry_mid + risk, spec.decimals)
            tp1 = round(max(spec.pip_size * 3, entry_mid - risk * 1.5), spec.decimals)
            tp2 = round(max(spec.pip_size * 2, min(tp1 - spec.pip_size, entry_mid - risk * 2.4)), spec.decimals)
            tp3 = round(max(spec.pip_size, min(tp2 - spec.pip_size, entry_mid - risk * 3.6)), spec.decimals)
        else:
            stop_loss = round(max(spec.pip_size, entry_mid - risk), spec.decimals)
            tp1 = round(entry_mid + risk * 1.5, spec.decimals)
            tp2 = round(entry_mid + risk * 2.4, spec.decimals)
            tp3 = round(entry_mid + risk * 3.6, spec.decimals)

        rr_ratio = round(abs(tp2 - entry_mid) / max(abs(entry_mid - stop_loss), 1e-9), 2)

        parts = []
        if orb["breakout"] != "NONE":
            parts.append("Opening Range Breakout")
        else:
            parts.append("EMA 20/50/200 Ribbon")
        if (direction == "BUY" and div["hidden_bullish"]) or (direction == "SELL" and div["hidden_bearish"]):
            parts.append("Hidden Divergence")
        if adx_val >= 25.0:
            parts.append(f"ADX {adx_val:.0f}")
        pattern_name = " + ".join(parts)

        lines, markers = build_smc_markers_and_lines(sweeps, mss, spec.decimals)
        lines.extend(
            [
                ChartPriceLine(id="orb-high", label="ORB High", price=orb["orb_high"], color="#F59E0B", style="dashed", category="ORB"),
                ChartPriceLine(id="orb-low", label="ORB Low", price=orb["orb_low"], color="#F59E0B", style="dashed", category="ORB"),
            ]
        )

        reasoning = (
            f"{htf_bias} | EMA20={e20:.{spec.decimals}f}, EMA50={e50:.{spec.decimals}f}, EMA200={e200:.{spec.decimals}f}. "
            f"ADX(14)={adx_val:.1f} ({'Trend Confirmed >25' if adx_val >= 25 else 'Developing'}), "
            f"ORB={orb['breakout']}, Spread={tick.spread_pips}/{spec.max_spread_pips} pips."
        )
        v5_veto_tr = v5_gate["veto_reason_tr"]
        if v5_veto_tr:
            htf_bias = v5_veto_tr
            reasoning = f"⛔ {v5_veto_tr}. " + reasoning

        return StrategyResult(
            direction=direction,
            technical_score=round(tech_score, 1),
            momentum_score=round(mom_score, 1),
            entry_low=entry_low,
            entry_high=entry_high,
            stop_loss=stop_loss,
            tp1=tp1,
            tp2=tp2,
            tp3=tp3,
            rr_ratio=rr_ratio,
            pattern_name=pattern_name,
            timeframe=timeframe.upper(),
            htf_bias=htf_bias,
            reasoning=reasoning,
            zones=obs + fvgs,
            price_lines=lines,
            markers=markers,
            engine_metrics={
                "adx": round(adx_val, 1),
                "orb_high": orb["orb_high"],
                "orb_low": orb["orb_low"],
                "orb_breakout": orb["breakout"],
                "hidden_bull_div": div["hidden_bullish"],
                "hidden_bear_div": div["hidden_bearish"],
                "spread_ok": spread_ok,
                "rsi": round(rsi_val, 1),
                **_v5_engine_metrics(v5_gate, raw_direction),
            },
        )
