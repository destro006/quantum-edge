"""Gold & Commodities Engine (Institutional SMC / ICT + DXY Macro Correlation + USD News Guard)."""

from __future__ import annotations

import pandas as pd

from app.indicators.quant_filters import evaluate_live_entry_filters, v5_engine_metrics as _v5_engine_metrics
from app.market.indicators import (
    atr,
    build_smc_markers_and_lines,
    detect_fair_value_gaps,
    detect_liquidity_sweeps,
    detect_mss_choch,
    detect_order_blocks,
    detect_session_levels,
    ema,
    rsi,
    volume_delta_zscore,
)
from app.models import InstrumentSpec, TickSnapshot
from app.strategies.base import StrategyEngine, StrategyResult


class GoldSMCEngine(StrategyEngine):
    key = "gold_smc"
    name = "Institutional SMC / ICT + Macro Engine"
    description = (
        "London/NY Killzone liquidity sweeps (Asia High/Low stop hunts), MSS/CHoCH, "
        "Fair Value Gaps, Order Blocks, DXY inverse correlation, and High-Impact USD News Guard."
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
        atr_val = float(atr(df_ltf, 14).iloc[-1] or close * 0.0025)
        rsi_val = float(rsi(df_ltf["close"], 14).iloc[-1])

        ema20_htf = float(ema(df_htf["close"], 20).iloc[-1])
        ema50_htf = float(ema(df_htf["close"], 50).iloc[-1])
        htf_close = float(df_htf["close"].iloc[-1])
        htf_bull = htf_close > ema20_htf >= ema50_htf * 0.998
        htf_bear = htf_close < ema20_htf <= ema50_htf * 1.002
        htf_bias = "HTF 4H Bullish" if htf_bull else ("HTF 4H Bearish" if htf_bear else "HTF 4H Range")

        session = detect_session_levels(df_ltf)
        sweeps = detect_liquidity_sweeps(df_ltf, session["asia_high"], session["asia_low"], spec.decimals)
        mss = detect_mss_choch(df_ltf)
        fvgs = detect_fair_value_gaps(df_ltf, spec.decimals)
        obs = detect_order_blocks(df_ltf, spec.decimals)
        vol_stats = volume_delta_zscore(df_ltf)

        # Real DXY (ICE DX-Y.NYB) daily change; when unavailable the macro factor is simply skipped
        dxy = tick.dxy_proxy
        dxy_chg = tick.dxy_change_pct
        dxy_weakening: bool | None = (dxy_chg < 0) if dxy_chg is not None else None
        dxy_state = "unavailable" if dxy_weakening is None else ("Weakening" if dxy_weakening else "Firming")

        bull_fvg_count = sum(1 for z in fvgs if z.kind == "FVG_BULL")
        bear_fvg_count = sum(1 for z in fvgs if z.kind == "FVG_BEAR")
        bull_ob_count = sum(1 for z in obs if z.kind == "OB_BULL")
        bear_ob_count = sum(1 for z in obs if z.kind == "OB_BEAR")

        bull_pts = 0.0
        bear_pts = 0.0

        if htf_bull:
            bull_pts += 22
        elif htf_bear:
            bear_pts += 22

        if sweeps.get("bull_sweep"):
            bull_pts += 24
        if sweeps.get("bear_sweep"):
            bear_pts += 24

        if mss.get("bull_mss"):
            bull_pts += 20
        if mss.get("bear_mss"):
            bear_pts += 20

        if bull_fvg_count > 0:
            bull_pts += 14
        if bear_fvg_count > 0:
            bear_pts += 14

        if bull_ob_count > 0:
            bull_pts += 12
        if bear_ob_count > 0:
            bear_pts += 12

        if dxy_weakening is True:
            bull_pts += 8
        elif dxy_weakening is False:
            bear_pts += 8

        # Killzone weighting bonus
        kz_bonus = 8.0 if (session["in_london_kz"] or session["in_ny_kz"]) else 3.0

        if bull_pts >= bear_pts:
            direction = "BUY" if bull_pts >= 45 else "NEUTRAL"
            tech_score = min(98.0, bull_pts + kz_bonus)
        else:
            direction = "SELL" if bear_pts >= 45 else "NEUTRAL"
            tech_score = min(98.0, bear_pts + kz_bonus)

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

        # Momentum / Displacement score
        mom_score = 55.0
        if vol_stats["volume_ratio"] >= 1.2:
            mom_score += 18.0
        if (direction == "BUY" and vol_stats["delta_zscore"] > 0.25) or (
            direction == "SELL" and vol_stats["delta_zscore"] < -0.25
        ):
            mom_score += 15.0
        if session["in_london_kz"] or session["in_ny_kz"]:
            mom_score += 8.0
        mom_score = max(20.0, min(98.0, mom_score))

        # Widen stop loss if USD Red-Folder News Guard is active
        sl_mult = 2.0 if news_guard_active else 1.45
        risk = max(atr_val * sl_mult, spec.pip_size * 18)
        half = min(risk * 0.16, atr_val * 0.18)
        entry_low = round(close - half, spec.decimals)
        entry_high = round(close + half, spec.decimals)
        entry_mid = round((entry_low + entry_high) / 2.0, spec.decimals)

        if raw_direction == "SELL":
            stop_loss = round(entry_mid + risk, spec.decimals)
            tp1 = round(max(spec.pip_size * 3, entry_mid - risk * 1.6), spec.decimals)
            tp2 = round(max(spec.pip_size * 2, min(tp1 - spec.pip_size, entry_mid - risk * 2.8)), spec.decimals)
            tp3 = round(max(spec.pip_size, min(tp2 - spec.pip_size, entry_mid - risk * 4.2)), spec.decimals)
        else:
            stop_loss = round(max(spec.pip_size, entry_mid - risk), spec.decimals)
            tp1 = round(entry_mid + risk * 1.6, spec.decimals)
            tp2 = round(entry_mid + risk * 2.8, spec.decimals)
            tp3 = round(entry_mid + risk * 4.2, spec.decimals)

        rr_ratio = round(abs(tp2 - entry_mid) / max(abs(entry_mid - stop_loss), 1e-9), 2)

        kz_label = "NY Session" if session["in_ny_kz"] else ("London Session" if session["in_london_kz"] else "Institutional")
        parts = []
        if (direction == "BUY" and sweeps.get("bull_sweep")) or (direction == "SELL" and sweeps.get("bear_sweep")):
            parts.append(f"{kz_label} Liquidity Sweep")
        else:
            parts.append(f"{kz_label} Structure")
        if (direction == "BUY" and bull_fvg_count) or (direction == "SELL" and bear_fvg_count):
            parts.append(f"{'Bullish' if direction == 'BUY' else 'Bearish'} FVG")
        elif (direction == "BUY" and bull_ob_count) or (direction == "SELL" and bear_ob_count):
            parts.append("Order Block")
        if (direction == "BUY" and mss.get("bull_mss")) or (direction == "SELL" and mss.get("bear_mss")):
            parts.append("MSS")

        pattern_name = " + ".join(parts)
        lines, markers = build_smc_markers_and_lines(sweeps, mss, spec.decimals)

        dxy_txt = (
            f"DXY={dxy:.2f} ({dxy_state} {dxy_chg:+.2f}%), "
            if dxy is not None and dxy_chg is not None
            else "DXY unavailable, "
        )
        reasoning = (
            f"Asia Range [{session['asia_low']:.{spec.decimals}f} - {session['asia_high']:.{spec.decimals}f}]. "
            + dxy_txt
            + f"Unmitigated FVGs={len(fvgs)}, OBs={len(obs)}, RSI={rsi_val:.1f}. "
            + f"{'News Guard active: stops widened.' if news_guard_active else 'Clean macro window.'}"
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
                "session": session["session_name"],
                "asia_high": round(session["asia_high"], spec.decimals),
                "asia_low": round(session["asia_low"], spec.decimals),
                "dxy_proxy": dxy,
                "dxy_change_pct": dxy_chg,
                "fvg_count": len(fvgs),
                "ob_count": len(obs),
                "bull_mss": mss["bull_mss"],
                "bear_mss": mss["bear_mss"],
                "news_guard_active": news_guard_active,
                **_v5_engine_metrics(v5_gate, raw_direction),
            },
        )
