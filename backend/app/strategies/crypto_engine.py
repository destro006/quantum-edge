"""Crypto Strategy Engine (Freqtrade NostalgiaForInfinity / Volatility Squeeze + Orderflow)."""

from __future__ import annotations

import pandas as pd

from app.indicators.quant_filters import evaluate_live_entry_filters, v5_engine_metrics as _v5_engine_metrics
from app.market.indicators import (
    anchored_vwap,
    atr,
    build_smc_markers_and_lines,
    detect_fair_value_gaps,
    detect_liquidity_sweeps,
    detect_mss_choch,
    detect_order_blocks,
    detect_session_levels,
    detect_volatility_squeeze,
    ema,
    rsi,
    volume_delta_zscore,
)
from app.models import ChartPriceLine, InstrumentSpec, TickSnapshot
from app.strategies.base import StrategyEngine, StrategyResult


class CryptoEngine(StrategyEngine):
    key = "crypto"
    name = "Freqtrade Squeeze + Orderflow Engine"
    description = (
        "MTF trend alignment (4H/1H + 15m/5m), BB-in-KC Volatility Squeeze, "
        "Volume Delta spike, Anchored VWAP, and Funding/OI divergence filter."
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
        closes_ltf = df_ltf.__dict__.get("_qe_close_s")
        if closes_ltf is None:
            closes_ltf = df_ltf["close"]
        closes_htf = df_htf.__dict__.get("_qe_close_s")
        if closes_htf is None:
            closes_htf = df_htf["close"]
        close = float(closes_ltf.iat[-1])
        ema20_ltf = float(ema(closes_ltf, 20).iat[-1])
        ema50_ltf = float(ema(closes_ltf, 50).iat[-1])
        ema200_ltf = float(ema(closes_ltf, 200).iat[-1])

        ema20_htf = float(ema(closes_htf, 20).iat[-1])
        ema50_htf = float(ema(closes_htf, 50).iat[-1])
        htf_close = float(closes_htf.iat[-1])

        htf_bull = htf_close > ema20_htf and ema20_htf >= ema50_htf * 0.998
        htf_bear = htf_close < ema20_htf and ema20_htf <= ema50_htf * 1.002
        htf_bias = "HTF 4H Bullish" if htf_bull else ("HTF 4H Bearish" if htf_bear else "HTF 4H Neutral")

        vwap_val = float(anchored_vwap(df_ltf).iat[-1])
        rsi_val = float(rsi(closes_ltf, 14).iat[-1])
        atr_val = float(atr(df_ltf, 14).iat[-1] or close * 0.006)
        squeeze = detect_volatility_squeeze(df_ltf)
        vol_stats = volume_delta_zscore(df_ltf)

        funding = tick.funding_rate if tick.funding_rate is not None else 0.0
        oi_delta = tick.open_interest_delta_pct if tick.open_interest_delta_pct is not None else 0.0

        # Directional bias scoring
        bull_pts = 0.0
        bear_pts = 0.0

        if htf_bull:
            bull_pts += 26
        elif htf_bear:
            bear_pts += 26

        if close > ema20_ltf > ema50_ltf:
            bull_pts += 22
        elif close < ema20_ltf < ema50_ltf:
            bear_pts += 22

        if close > vwap_val:
            bull_pts += 15
        else:
            bear_pts += 15

        if close > ema200_ltf:
            bull_pts += 10
        else:
            bear_pts += 10

        # SMC / Orderflow overlays
        session = detect_session_levels(df_ltf)
        sweeps = detect_liquidity_sweeps(df_ltf, session["asia_high"], session["asia_low"], spec.decimals)
        mss = detect_mss_choch(df_ltf)
        fvgs = detect_fair_value_gaps(df_ltf, spec.decimals)
        obs = detect_order_blocks(df_ltf, spec.decimals)

        if sweeps.get("bull_sweep") or mss.get("bull_mss"):
            bull_pts += 16
        if sweeps.get("bear_sweep") or mss.get("bear_mss"):
            bear_pts += 16

        if bull_pts >= bear_pts:
            direction = "BUY" if bull_pts >= 45 else "NEUTRAL"
            tech_score = min(98.0, bull_pts + (8.0 if squeeze["squeeze_release"] or squeeze["recent_squeeze"] else 0.0))
        else:
            direction = "SELL" if bear_pts >= 45 else "NEUTRAL"
            tech_score = min(98.0, bear_pts + (8.0 if squeeze["squeeze_release"] or squeeze["recent_squeeze"] else 0.0))

        # Quant v5 shared entry-quality gates (identical to walk-forward replay): CHOP<=53.5 unless
        # squeeze release + RV>=1.35, directional HTF alignment >= +0.20 on a sloped EMA100,
        # anti-climax & value-zone pullback, and crypto squeeze / signed-volume-delta flow confirmation.
        raw_direction = direction
        v5_gate = evaluate_live_entry_filters(
            df_ltf, direction, style="INTRADAY", zones=obs + fvgs,
            asset_class=spec.asset_class, pip_size=spec.pip_size, price=close,
        )
        if not v5_gate["ok"]:
            direction = "NEUTRAL"
            tech_score = min(tech_score, 45.0)

        # Momentum / Orderflow score (25% pillar)
        mom_score = 52.0
        if squeeze["squeeze_release"] or squeeze["recent_squeeze"]:
            mom_score += 18.0
        elif squeeze["squeeze_on"]:
            mom_score += 10.0

        if vol_stats["volume_ratio"] >= 1.15:
            mom_score += 14.0
        if (direction == "BUY" and vol_stats["delta_zscore"] > 0.3) or (
            direction == "SELL" and vol_stats["delta_zscore"] < -0.3
        ):
            mom_score += 10.0

        # Funding & OI filter: avoid crowded over-leveraged longs/shorts
        crowded_long = funding > 0.0008 and direction == "BUY"
        crowded_short = funding < -0.0008 and direction == "SELL"
        if not crowded_long and not crowded_short:
            mom_score += 6.0
        else:
            mom_score -= 12.0

        if direction == "BUY" and oi_delta > 0.5:
            mom_score += 5.0
        elif direction == "SELL" and oi_delta < -0.5:
            mom_score += 5.0

        mom_score = max(20.0, min(98.0, mom_score))

        # Dynamic ATR SL & 3-tier TP (1.5R, 2.5R, 4.0R), symmetrically centered on close
        risk = max(atr_val * 1.45, close * 0.003, spec.pip_size * 5)
        half = min(risk * 0.16, atr_val * 0.18)
        entry_low = round(close - half, spec.decimals)
        entry_high = round(close + half, spec.decimals)
        entry_mid = round((entry_low + entry_high) / 2.0, spec.decimals)
        if raw_direction == "SELL":
            stop_loss = round(entry_mid + risk, spec.decimals)
            tp1 = round(max(spec.pip_size * 3, entry_mid - risk * 1.5), spec.decimals)
            tp2 = round(max(spec.pip_size * 2, min(tp1 - spec.pip_size, entry_mid - risk * 2.5)), spec.decimals)
            tp3 = round(max(spec.pip_size, min(tp2 - spec.pip_size, entry_mid - risk * 4.0)), spec.decimals)
        else:
            stop_loss = round(max(spec.pip_size, entry_mid - risk), spec.decimals)
            tp1 = round(entry_mid + risk * 1.5, spec.decimals)
            tp2 = round(entry_mid + risk * 2.5, spec.decimals)
            tp3 = round(entry_mid + risk * 4.0, spec.decimals)

        rr_ratio = round(abs(tp2 - entry_mid) / max(abs(entry_mid - stop_loss), 1e-9), 2)

        pattern_parts = []
        if squeeze["squeeze_release"]:
            pattern_parts.append("Volatility Squeeze Breakout")
        elif squeeze["squeeze_on"]:
            pattern_parts.append("BB/KC Compression")
        else:
            pattern_parts.append("MTF VWAP Continuation")

        if sweeps.get("bull_sweep") and direction == "BUY":
            pattern_parts.append("SSL Sweep")
        elif sweeps.get("bear_sweep") and direction == "SELL":
            pattern_parts.append("BSL Sweep")
        if vol_stats["volume_ratio"] >= 1.2:
            pattern_parts.append("Orderflow Spike")
        pattern_name = " + ".join(pattern_parts)

        lines, markers = build_smc_markers_and_lines(sweeps, mss, spec.decimals)
        lines.extend(
            [
                ChartPriceLine(id="vwap", label="Anchored VWAP", price=round(vwap_val, spec.decimals), color="#60A5FA", style="dashed", category="LEVEL"),
            ]
        )

        deriv_txt = (
            f"Funding={funding * 100:.4f}%, OI Δ={oi_delta:+.2f}%."
            if tick.funding_rate is not None
            else "Funding/OI unavailable (futures API unreachable)."
        )
        reasoning = (
            f"{htf_bias} aligned with price {'above' if close > vwap_val else 'below'} Anchored VWAP ({vwap_val:.{spec.decimals}f}). "
            f"RSI(14)={rsi_val:.1f}, Vol Ratio={vol_stats['volume_ratio']}x, {deriv_txt}"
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
                "squeeze_on": squeeze["squeeze_on"],
                "squeeze_release": squeeze["squeeze_release"],
                "bb_width_pct": squeeze["bb_width_pct"],
                "vwap": round(vwap_val, spec.decimals),
                "volume_ratio": vol_stats["volume_ratio"],
                "delta_zscore": vol_stats["delta_zscore"],
                "funding_rate_pct": round(funding * 100, 4) if tick.funding_rate is not None else None,
                "oi_delta_pct": oi_delta,
                "rsi": round(rsi_val, 1),
                **_v5_engine_metrics(v5_gate, raw_direction),
            },
        )
