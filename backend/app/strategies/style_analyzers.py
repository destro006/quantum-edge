"""Method-specific trading style analyzers (Scalp 5m, Intraday 15m, Swing 4H) & strict signal sorter."""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from app.brain.cost_model import real_cost_model
from app.indicators.quant_filters import evaluate_live_entry_filters, v5_engine_metrics as _v5_engine_metrics
from app.market.indicators import (
    adx,
    anchored_vwap,
    atr,
    detect_fair_value_gaps,
    detect_order_blocks,
    ema,
    rsi,
    volume_delta_zscore,
)
from app.models import (
    ChartMarker,
    ChartPriceLine,
    Direction,
    InstrumentSpec,
    SignalRecord,
    TickSnapshot,
)
from app.strategies.base import StrategyResult
from app.strategies.registry import strategy_registry

STYLE_TIMEFRAMES: dict[str, str] = {
    "SCALP": "5m",
    "INTRADAY": "15m",
    "SWING": "4h",
}


def _parse_iso_ts(raw: str) -> float:
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()
    except Exception:
        return 0.0


def sort_signals_strict(signals: list[SignalRecord]) -> list[SignalRecord]:
    """Strict descending sort: confidence DESC -> rr_ratio DESC -> newest timestamp."""
    return sorted(
        signals,
        key=lambda s: (s.confidence, s.rr_ratio, _parse_iso_ts(s.created_at)),
        reverse=True,
    )


def _ema_trend(df: pd.DataFrame) -> Direction:
    icache = df.__dict__.get("_qe_memo")
    if icache is not None:
        hit = icache.get(("ema_trend",))
        if hit is not None:
            return hit
    closes_s = df.__dict__.get("_qe_close_s")
    if closes_s is None:
        closes_s = df["close"]
    close = float(closes_s.__dict__["_qe_np"][-1] if "_qe_np" in closes_s.__dict__ else closes_s.iat[-1])
    e20 = ema(closes_s, 20)
    e50 = ema(closes_s, 50)
    e20_arr = e20.__dict__.get("_qe_np")
    if e20_arr is not None:
        e20_now = float(e20_arr[-1])
        e20_prev = float(e20_arr[-4]) if len(e20_arr) >= 4 else float(e20_arr[0])
    else:
        e20_now = float(e20.iat[-1])
        e20_prev = float(e20.iat[-4]) if len(e20) >= 4 else float(e20.iat[0])
    e50_now = float(e50.__dict__["_qe_np"][-1] if "_qe_np" in e50.__dict__ else e50.iat[-1])

    if close > e20_now and e20_now >= e50_now * 0.9985 and e20_now >= e20_prev * 0.9995:
        res: Direction = "BUY"
    elif close < e20_now and e20_now <= e50_now * 1.0015 and e20_now <= e20_prev * 1.0005:
        res = "SELL"
    else:
        res = "NEUTRAL"
    if icache is not None:
        icache[("ema_trend",)] = res
    return res


class ScalpAnalyzer:
    """
    Ultra-fast 1m-5m Scalp Analyzer:
      - EMA 9 / EMA 21 pullback & micro-structure slope
      - Volume-delta bursts & RSI micro-momentum
      - Tight ATR Stop-Loss clamped to 0.15%-0.40% of entry
      - Fast TP1 (1.4R) / TP2 (2.2R) / TP3 (3.0R)
      - Strict spread check + 15m/1H Hard Trend-Lock alignment
    """

    style = "SCALP"

    def analyze(
        self,
        spec: InstrumentSpec,
        df_5m: pd.DataFrame,
        df_15m: pd.DataFrame,
        df_1h: pd.DataFrame,
        tick: TickSnapshot,
        news_guard_active: bool = False,
    ) -> StrategyResult:
        dec = spec.decimals
        closes = df_5m.__dict__.get("_qe_close_s")
        if closes is None:
            closes = df_5m["close"]
        e9 = ema(closes, 9)
        e21 = ema(closes, 21)
        e9_now = float(e9.iat[-1])
        e9_prev = float(e9.iat[-3]) if len(e9) >= 3 else float(e9.iat[0])
        e21_now = float(e21.iat[-1])
        atr_val = float(atr(df_5m, 14).iat[-1] or max(tick.price * 0.002, spec.pip_size * 5))
        rsi_val = float(rsi(closes, 14).iat[-1])
        rsi4_val = float(rsi(closes, 4).iat[-1])
        vwap_now = float(anchored_vwap(df_5m).iat[-1])
        vol = volume_delta_zscore(df_5m, lookback=24)

        dir_15m = _ema_trend(df_15m)
        dir_1h = _ema_trend(df_1h)
        qcols_5m = df_5m.__dict__.get("_qe_cols")
        if qcols_5m is not None:
            last_close = float(qcols_5m[4][-1])
            micro_high = float(qcols_5m[2][-16:].max())
            micro_low = float(qcols_5m[3][-16:].min())
        else:
            last_close = float(closes.iat[-1])
            micro_high = float(df_5m["high"].iloc[-16:].max())
            micro_low = float(df_5m["low"].iloc[-16:].min())

        # Strict Hard Trend-Lock: require aligned 15m AND 1H market structure before any Scalp entry
        bull_lock = dir_15m == "BUY" and dir_1h == "BUY"
        bear_lock = dir_15m == "SELL" and dir_1h == "SELL"
        near_e9_pullback = abs(last_close - e9_now) <= max(atr_val * 0.9, tick.price * 0.002)
        near_e21_pullback = abs(last_close - e21_now) <= max(atr_val * 1.15, tick.price * 0.0028)

        if bull_lock:
            direction: Direction = "BUY"
            htf_bias = "HTF 15m+1H Bullish Lock"
        elif bear_lock:
            direction = "SELL"
            htf_bias = "HTF 15m+1H Bearish Lock"
        else:
            direction = "NEUTRAL"
            htf_bias = f"Trend Kilidi Bekleniyor (15D:{dir_15m} / 1S:{dir_1h})"

        # Tight ATR stop with minimum ATR floor + 15% fee-erosion safety
        entry_mid = tick.price
        sl_min = entry_mid * (0.0060 if spec.asset_class == "CRYPTO" else 0.0015)
        sl_max = entry_mid * (0.0120 if spec.asset_class == "CRYPTO" else 0.0045)
        sl_dist = min(max(atr_val * 1.25, sl_min), sl_max)

        half_zone = min(sl_dist * 0.18, atr_val * 0.25)
        entry_low = round(entry_mid - half_zone, dec)
        entry_high = round(entry_mid + half_zone, dec)

        tp1_dist = max(sl_dist * 1.60, atr_val * 1.5)
        tp2_dist = max(sl_dist * 2.80, tp1_dist * 1.65)
        tp3_dist = max(sl_dist * 3.80, tp2_dist * 1.35)
        raw_direction: Direction = direction
        veto_type: str | None = None
        veto_reason_tr: str | None = None
        if bull_lock is False and bear_lock is False:
            veto_type = "TREND_LOCK"
            veto_reason_tr = f"Trend Kilidi Bekleniyor (15D:{dir_15m} / 1S:{dir_1h})"

        entry_mid = round((entry_low + entry_high) / 2.0, dec)
        if raw_direction == "SELL":
            stop_loss = round(entry_mid + sl_dist, dec)
            tp1 = round(max(spec.pip_size * 3, entry_mid - tp1_dist), dec)
            tp2 = round(max(spec.pip_size * 2, min(tp1 - spec.pip_size, entry_mid - tp2_dist)), dec)
            tp3 = round(max(spec.pip_size, min(tp2 - spec.pip_size, entry_mid - tp3_dist)), dec)
        else:
            stop_loss = round(max(spec.pip_size, entry_mid - sl_dist), dec)
            tp1 = round(entry_mid + tp1_dist, dec)
            tp2 = round(entry_mid + tp2_dist, dec)
            tp3 = round(entry_mid + tp3_dist, dec)

        rr_ratio = round(abs(tp2 - entry_mid) / max(abs(entry_mid - stop_loss), 1e-9), 2)
        planned_blended_rr = round(
            0.35 * (abs(tp1 - entry_mid) / max(abs(entry_mid - stop_loss), 1e-9))
            + 0.65 * (abs(tp2 - entry_mid) / max(abs(entry_mid - stop_loss), 1e-9)),
            2,
        )

        vwap_dist_atr = (entry_mid - vwap_now) / max(atr_val, 1e-9)
        ema9_dist_atr = (entry_mid - e9_now) / max(atr_val, 1e-9)
        cost_info = real_cost_model.evaluate_trade_cost(
            spec=spec,
            entry_price=entry_mid,
            stop_loss=stop_loss,
            tp1_price=tp1,
            utc_hour=datetime.now(timezone.utc).hour,
            atr_val=atr_val,
            hold_hours=0.75,
        )
        exhausted = False
        if direction == "BUY" and (rsi4_val > 78.0 or vwap_dist_atr > 1.35 or ema9_dist_atr > 1.25):
            exhausted = True
            direction = "NEUTRAL"
            veto_type = "RSI_EXHAUSTION"
            htf_bias = f"RSI(4) / Aşırı Alım Koruması (RSI4={rsi4_val:.1f}, VWAP={vwap_dist_atr:+.2f} ATR)"
            veto_reason_tr = htf_bias
        elif direction == "SELL" and (rsi4_val < 22.0 or vwap_dist_atr < -1.35 or ema9_dist_atr < -1.25):
            exhausted = True
            direction = "NEUTRAL"
            veto_type = "RSI_EXHAUSTION"
            htf_bias = f"RSI(4) / Aşırı Satım Koruması (RSI4={rsi4_val:.1f}, VWAP={vwap_dist_atr:+.2f} ATR)"
            veto_reason_tr = htf_bias
        elif direction in ("BUY", "SELL") and (cost_info.veto_fee_erosion or tp1_dist < cost_info.total_cost_px * 8.0):
            direction = "NEUTRAL"
            veto_type = "FEE_EROSION"
            pct_er = round(cost_info.cost_to_tp1_ratio * 100.0, 1)
            htf_bias = f"Komisyon/Spread Reddi: Maliyet TP1'in %{pct_er:.1f}'ini eritiyor (Sınır %15)"
            veto_reason_tr = htf_bias
        elif direction in ("BUY", "SELL") and (planned_blended_rr < 1.60 or rr_ratio < 1.60):
            direction = "NEUTRAL"
            veto_type = "RR_GEOMETRY"
            htf_bias = f"R:R Geometri Reddi (Planlanan 1:{planned_blended_rr:.2f} < 1:1.60)"
            veto_reason_tr = htf_bias

        # Score calculation
        tech_score = 54.0
        if (direction == "BUY" and bull_lock) or (direction == "SELL" and bear_lock):
            tech_score += 22.0
        elif (direction == "BUY" and dir_1h == "BUY") or (direction == "SELL" and dir_1h == "SELL"):
            tech_score += 12.0
        else:
            tech_score -= 10.0

        if (direction == "BUY" and e9_now > e21_now and e9_now >= e9_prev) or (
            direction == "SELL" and e9_now < e21_now and e9_now <= e9_prev
        ):
            tech_score += 12.0
        if near_e9_pullback or near_e21_pullback:
            tech_score += 8.0
        if tick.spread_pips > spec.max_spread_pips * 0.85:
            tech_score -= 16.0

        mom_score = 55.0
        if vol["volume_ratio"] >= 1.25:
            mom_score += min(22.0, (vol["volume_ratio"] - 1.0) * 24.0)
        if (direction == "BUY" and vol["delta_zscore"] > 0.3) or (direction == "SELL" and vol["delta_zscore"] < -0.3):
            mom_score += 14.0
        if (direction == "BUY" and 48.0 <= rsi_val <= 68.0) or (direction == "SELL" and 32.0 <= rsi_val <= 52.0):
            mom_score += 8.0
        if news_guard_active and spec.asset_class in ("COMMODITIES", "FOREX"):
            mom_score -= 10.0

        if exhausted or cost_info.veto_fee_erosion:
            tech_score = min(tech_score, 45.0)
            mom_score = min(mom_score, 48.0)

        zones = detect_order_blocks(df_5m, dec, max_items=2) + detect_fair_value_gaps(df_5m, dec, max_items=2)
        v5_metrics: dict[str, object] = {}
        if direction in ("BUY", "SELL"):
            v5_gate = evaluate_live_entry_filters(
                df_5m,
                direction,
                style="SCALP",
                zones=zones,
                asset_class=spec.asset_class,
                pip_size=spec.pip_size,
                price=entry_mid,
            )
            v5_metrics = _v5_engine_metrics(v5_gate, raw_direction)
            if not v5_gate["ok"]:
                direction = "NEUTRAL"
                veto_type = veto_type or "REGIME_FILTER"
                veto_reason_tr = veto_reason_tr or v5_gate["veto_reason_tr"]
                htf_bias = veto_reason_tr or htf_bias
                tech_score = min(tech_score, 45.0)
                mom_score = min(mom_score, 48.0)

        tech_score = max(15.0, min(98.0, tech_score))
        mom_score = max(15.0, min(98.0, mom_score))

        price_lines = [
            ChartPriceLine(id="scalp-ema9", label="EMA 9 (5m)", price=round(e9_now, dec), color="#38BDF8", style="dotted", category="LEVEL"),
            ChartPriceLine(id="scalp-ema21", label="EMA 21 (5m)", price=round(e21_now, dec), color="#D4A84B", style="dashed", category="LEVEL"),
            ChartPriceLine(id="scalp-hi", label="Micro High", price=round(micro_high, dec), color="#F2495C", style="dotted", category="LIQUIDITY"),
            ChartPriceLine(id="scalp-lo", label="Micro Low", price=round(micro_low, dec), color="#00C896", style="dotted", category="LIQUIDITY"),
        ]
        markers: list[ChartMarker] = []
        if direction in ("BUY", "SELL"):
            markers.append(
                ChartMarker(
                    time=int(df_5m["time"].iloc[-1]),
                    position="belowBar" if direction == "BUY" else "aboveBar",
                    color="#00C896" if direction == "BUY" else "#F2495C",
                    shape="arrowUp" if direction == "BUY" else "arrowDown",
                    text=f"Scalp {direction} (Vol {vol['volume_ratio']}x)",
                )
            )

        pattern = "EMA 9/21 Micro Pullback"
        if vol["volume_ratio"] >= 1.35:
            pattern = f"Volume Burst ({vol['volume_ratio']}x) + EMA 9/21 Scalp"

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
            pattern_name=pattern,
            timeframe="5M",
            htf_bias=htf_bias,
            reasoning=(
                f"5m EMA9 {e9_now:.{dec}f} vs EMA21 {e21_now:.{dec}f}, RSI {rsi_val:.1f}, "
                f"Delta Z {vol['delta_zscore']:+.2f}, tight ATR SL {sl_dist / entry_mid * 100:.2f}%."
            ),
            style="SCALP",
            zones=zones,
            price_lines=price_lines,
            markers=markers,
            engine_metrics={
                "style": "SCALP",
                "ema9": round(e9_now, dec),
                "ema21": round(e21_now, dec),
                "rsi": round(rsi_val, 1),
                "rsi4": round(rsi4_val, 1),
                "vwap_dist_atr": round(vwap_dist_atr, 2),
                "planned_blended_rr": planned_blended_rr,
                "cost_to_tp1_pct": round(cost_info.cost_to_tp1_ratio * 100.0, 2),
                "cost_vetoed": bool(cost_info.veto_fee_erosion),
                "veto_type": veto_type,
                "veto_reason_tr": veto_reason_tr,
                "raw_direction": raw_direction,
                "volume_ratio": vol["volume_ratio"],
                "delta_zscore": vol["delta_zscore"],
                "sl_pct": round(sl_dist / max(entry_mid, 1e-9) * 100.0, 2),
                "trend_lock_15m": dir_15m,
                "trend_lock_1h": dir_1h,
                **{k: v for k, v in v5_metrics.items() if k not in ("veto_type", "veto_reason_tr", "raw_direction")},
            },
        )


class IntradayAnalyzer:
    """
    Intraday Analyzer (15m - 1H):
      - Delegates to the pair-specific quantitative engine (SMC/ICT Killzones, Squeeze, ORB/VWAP).
    """

    style = "INTRADAY"

    def analyze(
        self,
        spec: InstrumentSpec,
        df_15m: pd.DataFrame,
        df_4h: pd.DataFrame,
        tick: TickSnapshot,
        timeframe: str = "15m",
        news_guard_active: bool = False,
    ) -> StrategyResult:
        engine = strategy_registry.get_engine(spec)
        res = engine.analyze(
            spec=spec,
            df_ltf=df_15m,
            df_htf=df_4h,
            tick=tick,
            timeframe=timeframe,
            news_guard_active=news_guard_active,
        )
        closes_15m = df_15m.__dict__.get("_qe_close_s")
        if closes_15m is None:
            closes_15m = df_15m["close"]
        atr_15m = float(atr(df_15m, 14).iat[-1] or max(tick.price * 0.002, spec.pip_size * 5))
        rsi4_val = float(rsi(closes_15m, 4).iat[-1])
        vwap_now = float(anchored_vwap(df_15m).iat[-1])
        e9_now = float(ema(closes_15m, 9).iat[-1])
        vwap_dist_atr = (tick.price - vwap_now) / max(atr_15m, 1e-9)
        ema9_dist_atr = (tick.price - e9_now) / max(atr_15m, 1e-9)
        cost_info = real_cost_model.evaluate_trade_cost(
            spec=spec,
            entry_price=tick.price,
            stop_loss=res.stop_loss,
            tp1_price=res.tp1,
            utc_hour=datetime.now(timezone.utc).hour,
            atr_val=atr_15m,
            hold_hours=2.5,
        )
        sl_dist_15m = max(abs(tick.price - res.stop_loss), 1e-9)
        tp1_r_15m = abs(res.tp1 - tick.price) / sl_dist_15m
        tp2_r_15m = abs(res.tp2 - tick.price) / sl_dist_15m
        planned_blended_rr = round(0.35 * tp1_r_15m + 0.65 * tp2_r_15m, 2)
        raw_direction = res.engine_metrics.get("raw_direction") or res.direction
        veto_type: str | None = res.engine_metrics.get("veto_type")  # preserve sub-engine v5 veto if set
        veto_reason_tr: str | None = res.engine_metrics.get("veto_reason_tr")
        if res.direction == "BUY" and (rsi4_val > 78.0 or vwap_dist_atr > 1.35 or ema9_dist_atr > 1.25):
            res.direction = "NEUTRAL"
            veto_type = "RSI_EXHAUSTION"
            res.htf_bias = f"RSI(4) / Aşırı Alım Koruması (RSI4={rsi4_val:.1f}, VWAP={vwap_dist_atr:+.2f} ATR)"
            veto_reason_tr = res.htf_bias
            res.technical_score = min(res.technical_score, 45.0)
        elif res.direction == "SELL" and (rsi4_val < 22.0 or vwap_dist_atr < -1.35 or ema9_dist_atr < -1.25):
            res.direction = "NEUTRAL"
            veto_type = "RSI_EXHAUSTION"
            res.htf_bias = f"RSI(4) / Aşırı Satım Koruması (RSI4={rsi4_val:.1f}, VWAP={vwap_dist_atr:+.2f} ATR)"
            veto_reason_tr = res.htf_bias
            res.technical_score = min(res.technical_score, 45.0)
        elif res.direction in ("BUY", "SELL") and (cost_info.veto_fee_erosion or abs(res.tp1 - tick.price) < cost_info.total_cost_px * 8.0):
            res.direction = "NEUTRAL"
            veto_type = "FEE_EROSION"
            pct_er = round(cost_info.cost_to_tp1_ratio * 100.0, 1)
            res.htf_bias = f"Komisyon/Spread Reddi: Maliyet TP1'in %{pct_er:.1f}'ini eritiyor (Sınır %15)"
            veto_reason_tr = res.htf_bias
            res.technical_score = min(res.technical_score, 45.0)
        elif res.direction in ("BUY", "SELL") and (planned_blended_rr < 1.60 or tp2_r_15m < 1.60):
            res.direction = "NEUTRAL"
            veto_type = "RR_GEOMETRY"
            res.htf_bias = f"R:R Geometri Reddi (Planlanan 1:{planned_blended_rr:.2f} < 1:1.60)"
            veto_reason_tr = res.htf_bias
            res.technical_score = min(res.technical_score, 46.0)

        res.style = "INTRADAY"
        res.engine_metrics = {
            **res.engine_metrics,
            "style": "INTRADAY",
            "rsi4": round(rsi4_val, 1),
            "vwap_dist_atr": round(vwap_dist_atr, 2),
            "planned_blended_rr": planned_blended_rr,
            "cost_to_tp1_pct": round(cost_info.cost_to_tp1_ratio * 100.0, 2),
            "cost_vetoed": bool(cost_info.veto_fee_erosion),
            "veto_type": veto_type,
            "veto_reason_tr": veto_reason_tr,
            "raw_direction": raw_direction,
        }
        return res


class SwingAnalyzer:
    """
    Multi-Day Swing Analyzer (4H - 1D equivalent macro view):
      - Evaluates macro 4H structure (EMA 50/200, ADX, major multi-day S/R levels, 0.50-0.618 Fib retracement)
      - Aligns with macro AI news trend
      - Targets high R:R extensions (TP1 2.0R, TP2 3.2R, TP3 5.0R — >= 1:3+)
    """

    style = "SWING"

    def analyze(
        self,
        spec: InstrumentSpec,
        df_4h: pd.DataFrame,
        tick: TickSnapshot,
        ai_sentiment: float = 0.0,
        news_guard_active: bool = False,
    ) -> StrategyResult:
        dec = spec.decimals
        closes = df_4h.__dict__.get("_qe_close_s")
        if closes is None:
            closes = df_4h["close"]
        e50 = ema(closes, 50)
        e200 = ema(closes, 200)
        e50_now = float(e50.iat[-1])
        e50_prev = float(e50.iat[-6]) if len(e50) >= 6 else float(e50.iat[0])
        e200_now = float(e200.iat[-1])
        atr_4h = float(atr(df_4h, 14).iat[-1] or max(tick.price * 0.008, spec.pip_size * 20))
        adx_4h = float(adx(df_4h, 14).iat[-1])
        rsi_4h = float(rsi(closes, 14).iat[-1])

        # Derive multi-day S/R from 4H bars (60 bars = 10 days, 180 bars = 30 days)
        qcols_4h = df_4h.__dict__.get("_qe_cols")
        if qcols_4h is not None:
            h_4h = qcols_4h[2]
            l_4h = qcols_4h[3]
            daily_high = float(h_4h[-18:].max())
            daily_low = float(l_4h[-18:].min())
            w_macro = min(len(h_4h), 120)
            macro_high = float(h_4h[-w_macro:].max())
            macro_low = float(l_4h[-w_macro:].min())
        else:
            macro_slice = df_4h.iloc[-min(len(df_4h), 120):]
            daily_high = float(df_4h["high"].iloc[-18:].max())
            daily_low = float(df_4h["low"].iloc[-18:].min())
            macro_high = float(macro_slice["high"].max())
            macro_low = float(macro_slice["low"].min())
        macro_range = max(macro_high - macro_low, atr_4h)

        # Deep 0.50-0.618 retracement zones
        fib_618_bull = macro_high - 0.618 * macro_range
        fib_618_bear = macro_low + 0.618 * macro_range

        bull_macro = e50_now >= e200_now and tick.price >= e200_now * 0.992 and e50_now >= e50_prev * 0.998
        bear_macro = e50_now <= e200_now and tick.price <= e200_now * 1.008 and e50_now <= e50_prev * 1.002

        if bull_macro and ai_sentiment >= -0.25:
            direction: Direction = "BUY"
            htf_bias = "Macro 4H/1D Bullish Structure"
        elif bear_macro and ai_sentiment <= 0.25:
            direction = "SELL"
            htf_bias = "Macro 4H/1D Bearish Structure"
        elif tick.price > e200_now and tick.price > e50_now and e50_now >= e50_prev:
            direction = "BUY"
            htf_bias = "Swing Bullish Continuation (EMA 50)"
        elif tick.price < e200_now and tick.price < e50_now and e50_now <= e50_prev:
            direction = "SELL"
            htf_bias = "Swing Bearish Continuation (EMA 50)"
        else:
            direction = "NEUTRAL"
            htf_bias = "Macro Consolidation"

        entry_mid = round(tick.price, dec)
        min_sl_pct = 0.0070 if spec.asset_class in ("CRYPTO", "INDICES") else 0.0035
        max_sl_pct = 0.0350 if spec.asset_class == "CRYPTO" else 0.0200
        sl_dist = min(max(atr_4h * 1.75, entry_mid * min_sl_pct), entry_mid * max_sl_pct)

        half_zone = min(sl_dist * 0.16, atr_4h * 0.25)
        entry_low = round(entry_mid - half_zone, dec)
        entry_high = round(entry_mid + half_zone, dec)
        entry_mid = round((entry_low + entry_high) / 2.0, dec)
        raw_direction: Direction = direction

        if raw_direction == "SELL":
            stop_loss = round(entry_mid + sl_dist, dec)
            tp1 = round(max(spec.pip_size * 3, entry_mid - sl_dist * 2.0), dec)
            tp2 = round(max(spec.pip_size * 2, min(tp1 - spec.pip_size, entry_mid - sl_dist * 3.2)), dec)
            tp3 = round(max(spec.pip_size, min(tp2 - spec.pip_size, entry_mid - sl_dist * 5.0)), dec)
        else:
            stop_loss = round(max(spec.pip_size, entry_mid - sl_dist), dec)
            tp1 = round(entry_mid + sl_dist * 2.0, dec)
            tp2 = round(entry_mid + sl_dist * 3.2, dec)
            tp3 = round(entry_mid + sl_dist * 5.0, dec)

        rr_ratio = round(abs(tp2 - entry_mid) / max(abs(entry_mid - stop_loss), 1e-9), 2)

        in_bull_ote = abs(entry_mid - fib_618_bull) <= atr_4h * 2.0 or abs(entry_mid - e50_now) <= atr_4h * 1.5
        in_bear_ote = abs(entry_mid - fib_618_bear) <= atr_4h * 2.0 or abs(entry_mid - e50_now) <= atr_4h * 1.5

        tech_score = 56.0
        if (direction == "BUY" and bull_macro) or (direction == "SELL" and bear_macro):
            tech_score += 22.0
        if (direction == "BUY" and in_bull_ote) or (direction == "SELL" and in_bear_ote):
            tech_score += 12.0
        if adx_4h >= 22.0:
            tech_score += 8.0

        mom_score = 54.0 + min(22.0, max(0.0, adx_4h - 12.0) * 1.1)
        if (direction == "BUY" and 46.0 <= rsi_4h <= 66.0) or (direction == "SELL" and 34.0 <= rsi_4h <= 54.0):
            mom_score += 12.0
        if (direction == "BUY" and ai_sentiment > 0.15) or (direction == "SELL" and ai_sentiment < -0.15):
            mom_score += 10.0

        zones = detect_order_blocks(df_4h, dec, max_items=3) + detect_fair_value_gaps(df_4h, dec, max_items=3)
        v5_swing_metrics: dict[str, object] = {}
        if direction in ("BUY", "SELL"):
            v5_gate = evaluate_live_entry_filters(
                df_4h,
                direction,
                style="SWING",
                zones=zones,
                asset_class=spec.asset_class,
                pip_size=spec.pip_size,
                price=entry_mid,
            )
            v5_swing_metrics = _v5_engine_metrics(v5_gate, raw_direction)
            if not v5_gate["ok"]:
                direction = "NEUTRAL"
                htf_bias = v5_gate["veto_reason_tr"] or htf_bias
                tech_score = min(tech_score, 45.0)
                mom_score = min(mom_score, 48.0)

        tech_score = max(15.0, min(98.0, tech_score))
        mom_score = max(15.0, min(98.0, mom_score))

        price_lines = [
            ChartPriceLine(id="swing-res", label="Major Daily Res", price=round(macro_high, dec), color="#F2495C", style="dashed", category="LIQUIDITY"),
            ChartPriceLine(id="swing-sup", label="Major Daily Sup", price=round(macro_low, dec), color="#00C896", style="dashed", category="LIQUIDITY"),
            ChartPriceLine(id="swing-d-hi", label="72H Swing High", price=round(daily_high, dec), color="#D4A84B", style="dotted", category="LEVEL"),
            ChartPriceLine(id="swing-d-lo", label="72H Swing Low", price=round(daily_low, dec), color="#38BDF8", style="dotted", category="LEVEL"),
            ChartPriceLine(
                id="swing-fib",
                label="Fib 0.618 OTE",
                price=round(fib_618_bull if direction != "SELL" else fib_618_bear, dec),
                color="#A78BFA",
                style="dotted",
                category="LEVEL",
            ),
        ]
        markers: list[ChartMarker] = []
        if direction in ("BUY", "SELL"):
            markers.append(
                ChartMarker(
                    time=int(df_4h["time"].iloc[-1]),
                    position="belowBar" if direction == "BUY" else "aboveBar",
                    color="#D4A84B",
                    shape="circle",
                    text=f"Swing {direction} 1:{rr_ratio}",
                )
            )

        pattern = "Macro 4H Retracement (EMA 50/200 + Fib 0.618)"
        if news_guard_active and spec.asset_class in ("COMMODITIES", "FOREX"):
            mom_score = max(25.0, mom_score - 8.0)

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
            pattern_name=pattern,
            timeframe="4H",
            htf_bias=htf_bias,
            reasoning=(
                f"Macro 4H EMA50 {e50_now:.{dec}f} vs EMA200 {e200_now:.{dec}f}, ADX {adx_4h:.1f}, "
                f"Daily Range {macro_low:.{dec}f}–{macro_high:.{dec}f}, Projected 1:{rr_ratio} swing target."
            ),
            style="SWING",
            zones=zones,
            price_lines=price_lines,
            markers=markers,
            engine_metrics={
                "style": "SWING",
                "ema50": round(e50_now, dec),
                "ema200": round(e200_now, dec),
                "adx_4h": round(adx_4h, 1),
                "rsi_4h": round(rsi_4h, 1),
                "macro_high": round(macro_high, dec),
                "macro_low": round(macro_low, dec),
                "sl_pct": round(sl_dist / max(entry_mid, 1e-9) * 100.0, 2),
                **v5_swing_metrics,
            },
        )


scalp_analyzer = ScalpAnalyzer()
intraday_analyzer = IntradayAnalyzer()
swing_analyzer = SwingAnalyzer()
