"""4-Pillar Unified Confluence & Signal Scoring Engine (0-100 Score)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING
import uuid

from app.ai.news_feed import get_economic_calendar
from app.brain.cost_model import real_cost_model
from app.execution.leverage import compute_safe_leverage, get_leverage_policy
from app.models import InstrumentSpec, PillarBreakdown, SignalRecord, SignalStatus, TickSnapshot
from app.strategies.base import StrategyResult

if TYPE_CHECKING:
    from app.veteran.models import PairStyleProfile


def _enforce_monotonic_levels(
    spec: InstrumentSpec,
    direction: str,
    entry_mid: float,
    stop_loss: float,
    tp1: float,
    tp2: float,
    tp3: float,
) -> tuple[float, float, float, float]:
    """Guarantee strict positive monotonic geometry:
    LONG:  0 < SL < entry < tp1 < tp2 < tp3
    SHORT: 0 < tp3 < tp2 < tp1 < entry < SL
    """
    dec = spec.decimals
    step = spec.pip_size
    if direction == "SELL":
        sl = round(max(stop_loss, entry_mid + step), dec)
        sl_dist = max(sl - entry_mid, step)
        t1 = round(max(step * 3, min(tp1, entry_mid - step)), dec)
        if t1 >= entry_mid:
            t1 = round(max(step * 3, entry_mid - sl_dist * 1.6), dec)
        t2 = round(max(step * 2, min(tp2, t1 - step)), dec)
        t3 = round(max(step, min(tp3, t2 - step)), dec)
        return sl, t1, t2, t3

    sl = round(max(step, min(stop_loss, entry_mid - step)), dec)
    sl_dist = max(entry_mid - sl, step)
    t1 = round(max(tp1, entry_mid + step), dec)
    if t1 <= entry_mid:
        t1 = round(entry_mid + sl_dist * 1.6, dec)
    t2 = round(max(tp2, t1 + step), dec)
    t3 = round(max(tp3, t2 + step), dec)
    return sl, t1, t2, t3


class ConfluenceScorer:
    """
    4-Pillar Weighted Scoring Gate:
      1. Technical Structure Score (40%)
      2. Volume / Momentum / Volatility Score (25%)
      3. AI News & Macro Sentiment Score (20%) — strict 50.0 neutral baseline (no inflation)
      4. Risk-to-Reward & Spread Gate (15%) — Minimum R:R >= 2.0 required (1.6 SCALP, 2.5 SWING).
    """

    QUALIFICATION_THRESHOLD = 75
    MIN_RR_RATIO = 2.0

    def evaluate(
        self,
        spec: InstrumentSpec,
        strategy: StrategyResult,
        tick: TickSnapshot,
        ai_sentiment: float,
        ai_summary: str,
        ai_provider: str,
        news_guard_active: bool = False,
        veteran_profile: "PairStyleProfile | None" = None,
        current_utc_hour: int | None = None,
        ml_win_prob: float | None = None,
        active_regime: str = "LOW_VOL",
        pair_tier: str = "ACTIVE",
    ) -> SignalRecord:
        tech_score = max(0.0, min(100.0, float(strategy.technical_score)))
        mom_score = max(0.0, min(100.0, float(strategy.momentum_score)))

        entry_mid = round((strategy.entry_low + strategy.entry_high) / 2.0, spec.decimals)
        metrics = strategy.engine_metrics or {}
        analyzer_veto_type = metrics.get("veto_type")
        analyzer_veto_reason = metrics.get("veto_reason_tr")
        raw_dir = str(metrics.get("raw_direction") or strategy.direction)
        geom_dir = strategy.direction if strategy.direction in ("BUY", "SELL") else (
            raw_dir if raw_dir in ("BUY", "SELL") else "BUY"
        )

        stop_loss, tp1, tp2, tp3 = _enforce_monotonic_levels(
            spec, geom_dir, entry_mid, strategy.stop_loss, strategy.tp1, strategy.tp2, strategy.tp3
        )
        geom_rr = round(abs(tp2 - entry_mid) / max(abs(entry_mid - stop_loss), 1e-9), 2)
        rr_ratio = geom_rr
        sl_pct = round(abs(stop_loss - entry_mid) / max(entry_mid, 1e-9) * 100.0, 2)

        eff_direction = strategy.direction

        # Honest AI News Pillar (20%): 50.0 baseline when no relevant news exists (zero inflation)
        has_news_data = bool(ai_provider and ai_provider.strip() not in ("", "—", "-") and abs(ai_sentiment) > 1e-6)
        if eff_direction == "BUY":
            directional_sent = ai_sentiment
        elif eff_direction == "SELL":
            directional_sent = -ai_sentiment
        else:
            directional_sent = 0.0

        if not has_news_data or eff_direction == "NEUTRAL":
            ai_score = 50.0
            if not has_news_data and not news_guard_active:
                ai_summary = "Nötr (Veri Yok · 50)"
        else:
            ai_score = max(0.0, min(100.0, 50.0 + directional_sent * 50.0))

        # Pillar 4: R:R + Spread gate (style-aware)
        style = getattr(strategy, "style", "INTRADAY")
        if style not in ("SCALP", "INTRADAY", "SWING"):
            style = "INTRADAY"
        min_rr = 1.6 if style == "SCALP" else (2.5 if style == "SWING" else self.MIN_RR_RATIO)
        max_spread = spec.max_spread_pips * (0.85 if style == "SCALP" else 1.0)
        if veteran_profile is not None:
            max_spread *= veteran_profile.max_spread_mult

        rr_ok = min(rr_ratio, float(strategy.rr_ratio)) >= min_rr
        spread_ratio = tick.spread_pips / max(max_spread, 1e-6)
        spread_ok = spread_ratio <= 1.0

        utc_hour = current_utc_hour if current_utc_hour is not None else datetime.now(timezone.utc).hour
        blacklisted_hour = bool(veteran_profile and utc_hour in veteran_profile.blacklisted_utc_hours)
        vol_ratio_metric = metrics.get("volume_ratio")
        low_volume_blocked = bool(
            veteran_profile
            and isinstance(vol_ratio_metric, (int, float))
            and vol_ratio_metric > 0
            and veteran_profile.min_volume_ratio > 0.90
            and vol_ratio_metric < veteran_profile.min_volume_ratio
        )
        extended_news_guard = news_guard_active
        if not extended_news_guard and veteran_profile and veteran_profile.news_blackout_min > 15:
            extended_news_guard = any(
                ev.impact == "HIGH" and -5 <= ev.minutes_until <= veteran_profile.news_blackout_min
                for ev in get_economic_calendar()
            )

        if rr_ok and spread_ok:
            rr_component = min(100.0, 68.0 + (rr_ratio - min_rr) * 18.0 + (1.0 - spread_ratio) * 14.0)
        elif not rr_ok:
            rr_component = max(10.0, rr_ratio * 22.0)
        else:
            rr_component = 18.0

        vol_breakout = "breakout" in strategy.pattern_name.lower() or "squeeze" in strategy.pattern_name.lower() or (
            isinstance(vol_ratio_metric, (int, float)) and vol_ratio_metric >= 1.65
        )
        killzone = real_cost_model.evaluate_killzone(spec, utc_hour, volatility_breakout=vol_breakout)
        cost_bd = real_cost_model.evaluate_trade_cost(
            spec=spec,
            entry_price=entry_mid,
            stop_loss=stop_loss,
            tp1_price=tp1,
            utc_hour=utc_hour,
            live_spread_pips=tick.spread_pips,
        )
        cost_to_tp1_pct = round(cost_bd.cost_to_tp1_ratio * 100.0, 1)

        # Fold bounded non-veto modifiers directly into Tech / Mom pillars so 40/25/20/15 sum == weighted_total
        ml_delta = ((ml_win_prob - 55.0) * 0.25) if ml_win_prob is not None else 0.0
        focus_delta = 3.5 if pair_tier == "FOCUS" else 0.0
        calib_delta = 0.0
        calib_reason = ""
        try:
            from app.brain.signal_learner import signal_learner

            calib_delta, calib_reason = signal_learner.get_calibration_adjustment(
                engine_key=spec.engine_key,
                symbol=spec.symbol,
                style=style,
                regime=active_regime,
                utc_hour=utc_hour,
            )
        except Exception:
            calib_delta = 0.0
            calib_reason = ""

        tech_score = max(0.0, min(100.0, tech_score + killzone.score_boost + ml_delta + focus_delta + calib_delta))
        mom_score = max(0.0, min(100.0, mom_score + killzone.score_boost * 0.5))

        effective_threshold = self.QUALIFICATION_THRESHOLD + killzone.threshold_delta
        block_reason: str | None = None
        feed_source_u = str(getattr(tick, "source", "") or "").upper()
        is_market_closed = tick.status == "MARKET_CLOSED" or not getattr(tick, "market_open", True)
        feed_locked = bool(
            not is_market_closed
            and (
                tick.status in ("DELAYED", "DISCONNECTED", "STALE")
                or "YEDEK" in feed_source_u
                or "YFINANCE" in feed_source_u
            )
        )

        # Quant v9 Hurst + Kaufman ER Regime Router + De Prado Meta-Labeling EV >= +0.18R Gate
        from app.quant.alpha_v9 import QUANT_REGIME_LABELS_TR, evaluate_ev_and_quarter_kelly

        live_f = metrics.get("live_features") if isinstance(metrics.get("live_features"), dict) else {}
        hurst_v = float(live_f.get("hurst_proxy", 0.52) or 0.52)
        er_v = float(live_f.get("kaufman_er_20", 0.35) or 0.35)
        q_regime = str(live_f.get("quant_regime") or ("TREND_EXPANSION" if hurst_v > 0.54 else ("MEAN_REVERSION_RANGE" if hurst_v < 0.46 else "NO_TRADE_NOISE_ZONE")))
        q_regime_tr = QUANT_REGIME_LABELS_TR.get(q_regime, "Trend Kırılım")
        eff_ml_prob = float(ml_win_prob if ml_win_prob is not None else 55.0)
        sl_dist_px = max(abs(entry_mid - stop_loss), spec.pip_size * 2.0, 1e-9)
        cost_r_est = cost_bd.total_cost_px / sl_dist_px
        payoff_b_est = max(1.50, min(3.40, rr_ratio * 0.85))
        ev_pack = evaluate_ev_and_quarter_kelly(
            meta_prob_pct=eff_ml_prob,
            expected_net_win_r=payoff_b_est,
            cost_r=cost_r_est,
            pair_rolling_expectancy_r=float(live_f.get("pair_rolling_expectancy_r", 0.0) or 0.0),
            pair_rolling_trades=int(live_f.get("pair_rolling_trades", 0) or 0),
        )
        ev_r_val = float(ev_pack["ev_r"])
        kelly_mult_val = float(ev_pack["kelly_mult"])

        # Unified Veto Propagation & Pillar Penalty Sync (NO Green 91 Risk bar under Fee/Spread/Quarantine/Unverified/Feed-Lock veto)
        if is_market_closed:
            eff_direction = "NEUTRAL"
            reopen_lbl = getattr(tick, "reopens_at_tr", "") or "Pazar akşamı"
            block_reason = (
                f"🌙 {spec.symbol} küresel piyasası şu an hafta sonu tatilinde (Açılış: {reopen_lbl}) — "
                "Kripto paritelerde 7/24 canlı işlem yapabilir veya Test & Simülasyon alanında strateji deneyebilirsiniz."
            )
        elif cost_bd.veto_fee_erosion or cost_to_tp1_pct > 15.0 or analyzer_veto_type == "FEE_EROSION":
            eff_direction = "NEUTRAL"
            rr_component = min(rr_component, 18.0)
            block_reason = (
                f"Komisyon/Spread Reddi: Maliyet TP1'in %{cost_to_tp1_pct:.1f}'ini eritiyor (Sınır %15)"
            )
        elif not spread_ok:
            eff_direction = "NEUTRAL"
            rr_component = min(rr_component, 18.0)
            block_reason = f"Spread Reddi: Güncel spread {tick.spread_pips} pip > maks {round(max_spread, 2)} pip"
        elif pair_tier == "QUARANTINED":
            eff_direction = "NEUTRAL"
            rr_component = min(rr_component, 18.0)
            block_reason = f"{spec.symbol} KARANTİNA altında — düşük 126G Walk-Forward beklentisi nedeniyle engellendi"
        elif pair_tier == "UNVERIFIED":
            eff_direction = "NEUTRAL"
            rr_component = min(rr_component, 18.0)
            block_reason = f"{spec.symbol} DOĞRULAMA BEKLİYOR (KİLİTLİ) — Walk-Forward tamamlanmadan yürütme kapalı"
        elif feed_locked:
            eff_direction = "NEUTRAL"
            rr_component = min(rr_component, 18.0)
            block_reason = f"{spec.symbol} VERİ KİLİTLİ ({tick.status}) — canlı spot akış olmadan yürütme kapalı"
        elif analyzer_veto_type == "RSI_EXHAUSTION":
            eff_direction = "NEUTRAL"
            tech_score = min(tech_score, 42.0)
            mom_score = min(mom_score, 45.0)
            block_reason = str(analyzer_veto_reason or strategy.htf_bias)
        elif analyzer_veto_type == "RR_GEOMETRY" or not rr_ok:
            eff_direction = "NEUTRAL"
            rr_component = min(rr_component, 20.0)
            block_reason = str(
                analyzer_veto_reason or f"R:R Geometri Reddi: Oran 1:{rr_ratio:.2f} < min 1:{min_rr:.2f}"
            )
        elif analyzer_veto_type == "TREND_LOCK":
            eff_direction = "NEUTRAL"
            tech_score = min(tech_score, 45.0)
            block_reason = str(analyzer_veto_reason or strategy.htf_bias)
        elif q_regime == "MEAN_REVERSION_RANGE" and vol_breakout and eff_direction != "NEUTRAL":
            eff_direction = "NEUTRAL"
            tech_score = min(tech_score, 44.0)
            block_reason = f"🛑 Bant Dönüşü Rejimi (Hurst {hurst_v:.2f} < 0.46): Yatay piyasada kırılım emri yasaklandı"
        elif q_regime == "NO_TRADE_NOISE_ZONE" and eff_direction != "NEUTRAL" and confidence_hint_low if (confidence_hint_low := (er_v < 0.22 and float(live_f.get("rvol_20", 1.0) or 1.0) < 0.85)) else False:
            eff_direction = "NEUTRAL"
            mom_score = min(mom_score, 44.0)
            block_reason = f"🛑 Gürültü Filtresi (Hurst {hurst_v:.2f} · ER {er_v:.2f}): Düşük verimlilik / komisyon koruması"
        elif ml_win_prob is not None and ml_win_prob < 38.0 and eff_direction != "NEUTRAL":
            eff_direction = "NEUTRAL"
            tech_score = min(tech_score, 48.0)
            block_reason = f"Meta-Labeling ML Filtresi: Düşük kazanma olasılığı (%{ml_win_prob:.0f})"
        elif has_news_data and eff_direction != "NEUTRAL" and directional_sent <= -0.45:
            eff_direction = "NEUTRAL"
            ai_score = min(ai_score, 20.0)
            block_reason = f"AI News Contradiction (sentiment {ai_sentiment:+.2f} opposes {strategy.direction})"
        elif blacklisted_hour:
            eff_direction = "NEUTRAL"
            tech_score = min(tech_score, 48.0)
            block_reason = f"Veteran Blacklist: {utc_hour:02d}:00 UTC düşük performans saati engellendi"
        elif style == "SCALP" and killzone.pause_micro_scalp and eff_direction != "NEUTRAL":
            eff_direction = "NEUTRAL"
            mom_score = min(mom_score, 42.0)
            block_reason = f"Düşük Likidite Seansı: {killzone.label_tr} içinde mikro scalp beklemeye alındı"
        elif low_volume_blocked:
            eff_direction = "NEUTRAL"
            mom_score = min(mom_score, 40.0)
            block_reason = f"Veteran Hacim Kapısı: Hacim {vol_ratio_metric:.2f}x < min {veteran_profile.min_volume_ratio:.2f}x"
        elif extended_news_guard and spec.asset_class in ("COMMODITIES", "FOREX"):
            eff_direction = "NEUTRAL"
            ai_score = min(ai_score, 25.0)
            blackout_m = veteran_profile.news_blackout_min if veteran_profile else 15
            block_reason = f"Yüksek Etkili USD Haber Kalkanı aktif (<{blackout_m}dk)"

        if eff_direction == "NEUTRAL" and not has_news_data:
            ai_score = 50.0

        tech_r = round(tech_score, 1)
        mom_r = round(mom_score, 1)
        ai_r = round(ai_score, 1)
        rr_r = round(rr_component, 1)

        weighted = round(tech_r * 0.40 + mom_r * 0.25 + ai_r * 0.20 + rr_r * 0.15, 1)
        if block_reason is not None and weighted >= 64.0:
            # Scale Tech/Mom down consistently BEFORE recomputing weighted so 4-pillar math stays exact
            scale = 0.72
            tech_r = round(max(10.0, tech_r * scale), 1)
            mom_r = round(max(10.0, mom_r * scale), 1)
            weighted = round(tech_r * 0.40 + mom_r * 0.25 + ai_r * 0.20 + rr_r * 0.15, 1)

        confidence = int(round(max(0.0, min(100.0, weighted))))

        status: SignalStatus
        if block_reason:
            status = "BLOCKED"
        elif eff_direction in ("BUY", "SELL") and confidence >= effective_threshold and ev_r_val >= 0.18:
            status = "QUALIFIED"
        else:
            status = "MONITORING"

        can_execute = bool(
            status == "QUALIFIED"
            and eff_direction in ("BUY", "SELL")
            and block_reason is None
            and ev_r_val >= 0.18
            and pair_tier not in ("QUARANTINED", "UNVERIFIED", "OBSERVATION")
            and not feed_locked
        )
        is_a_plus = bool(
            can_execute
            and confidence >= 84
            and (ml_win_prob is None or ml_win_prob >= 58.0)
            and rr_ratio >= 1.6
        )

        # Safe Leverage Cap: strictly <= 5x until 14-Day Forward Test Scorecard reaches APPROVED
        policy_max, _ = get_leverage_policy()
        scorecard_approved = False
        try:
            from app.brain.meta_learner import brain_service
            scorecard_approved = brain_service.scorecard.summary().get("verdict") == "APPROVED"
        except Exception:
            scorecard_approved = False
        eff_lev_cap = policy_max if scorecard_approved else min(policy_max, 5)

        if eff_direction in ("BUY", "SELL"):
            lev_plan = compute_safe_leverage(
                spec=spec,
                direction=eff_direction,
                entry_price=entry_mid,
                stop_loss=stop_loss,
                tp2=tp2,
                max_leverage=eff_lev_cap,
                enforce_safe_buffer=True,
            )
            eff_lev = lev_plan.leverage
            if ml_win_prob is not None and ml_win_prob < 50.0 and eff_lev > 3:
                eff_lev = max(3, int(round(eff_lev * 0.75)))
                lev_plan = compute_safe_leverage(
                    spec=spec,
                    direction=eff_direction,
                    entry_price=entry_mid,
                    stop_loss=stop_loss,
                    tp2=tp2,
                    max_leverage=eff_lev_cap,
                    requested_leverage=eff_lev,
                    enforce_safe_buffer=True,
                )
            roundtrip_cost_pct = (cost_bd.total_cost_px / max(entry_mid, 1e-9)) * 100.0
            tp1_move_pct = (abs(tp1 - entry_mid) / max(entry_mid, 1e-9)) * 100.0
            tp2_move_pct = (abs(tp2 - entry_mid) / max(entry_mid, 1e-9)) * 100.0
            proj_roe_tp1 = round(max(0.1, (tp1_move_pct - roundtrip_cost_pct) * lev_plan.leverage), 1)
            proj_roe_tp2 = round(max(proj_roe_tp1, (tp2_move_pct - roundtrip_cost_pct) * lev_plan.leverage), 1)
            eff_liq = lev_plan.liquidation_price
            eff_lev_out = lev_plan.leverage
            broker_ratio = lev_plan.broker_leverage_ratio
        else:
            eff_lev_out = 1
            proj_roe_tp1 = 0.0
            proj_roe_tp2 = 0.0
            eff_liq = 0.0
            broker_ratio = ""

        eff_reasoning = (
            f"{strategy.reasoning} | AI Kalibrasyon: {calib_reason}"
            if (abs(calib_delta) >= 0.1 and calib_reason)
            else strategy.reasoning
        )

        return SignalRecord(
            id=str(uuid.uuid4()),
            symbol=spec.symbol,
            display_name=spec.display_name,
            asset_class=spec.asset_class,
            engine_key=spec.engine_key,
            timeframe=strategy.timeframe,
            style=style,  # type: ignore[arg-type]
            htf_bias=strategy.htf_bias,
            direction=eff_direction,
            status=status,
            confidence=confidence,
            pillars=PillarBreakdown(
                technical_score=tech_r,
                momentum_score=mom_r,
                ai_sentiment_score=ai_r,
                rr_spread_score=rr_r,
                weighted_total=weighted,
            ),
            entry_low=strategy.entry_low,
            entry_high=strategy.entry_high,
            stop_loss=stop_loss,
            sl_pct=sl_pct,
            tp1=tp1,
            tp2=tp2,
            tp3=tp3,
            rr_ratio=rr_ratio,
            spread_pips=tick.spread_pips,
            pattern_name=strategy.pattern_name,
            ai_news_check=ai_summary,
            ai_provider=ai_provider,
            reasoning=eff_reasoning,
            block_reason=block_reason,
            recommended_leverage=eff_lev_out,
            projected_roe_pct=proj_roe_tp1,
            projected_roe_tp2_pct=proj_roe_tp2,
            liquidation_price=eff_liq,
            broker_leverage_ratio=broker_ratio,
            ml_win_prob=round(eff_ml_prob, 1),
            active_regime=active_regime,
            quant_regime=q_regime,
            quant_regime_tr=q_regime_tr,
            hurst_proxy=round(hurst_v, 3),
            kaufman_er=round(er_v, 3),
            meta_prob_pct=round(eff_ml_prob, 1),
            expected_value_r=round(ev_r_val, 3),
            kelly_mult=round(kelly_mult_val, 3),
            pair_tier=pair_tier if pair_tier in ("FOCUS", "FOCUS_FEED_LOCKED", "ACTIVE", "OBSERVATION", "QUARANTINED", "UNVERIFIED") else "UNVERIFIED",  # type: ignore[arg-type]
            cost_to_tp1_pct=cost_to_tp1_pct,
            killzone_label=killzone.label_tr,
            is_a_plus=is_a_plus,
            can_execute=can_execute,
            ai_news_has_data=has_news_data,
            news_guard_active=bool(extended_news_guard),
            created_at=datetime.now(timezone.utc).isoformat(),
        )


confluence_scorer = ConfluenceScorer()
