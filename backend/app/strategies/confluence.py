"""4-Pillar Unified Confluence & Signal Scoring Engine (0-100 Score)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING
import uuid

from app.ai.news_feed import get_economic_calendar
from app.brain.cost_model import real_cost_model
from app.execution.leverage import compute_safe_leverage
from app.models import InstrumentSpec, PillarBreakdown, SignalRecord, SignalStatus, TickSnapshot
from app.strategies.base import StrategyResult

if TYPE_CHECKING:
    from app.veteran.models import PairStyleProfile


class ConfluenceScorer:
    """
    4-Pillar Weighted Scoring Gate:
      1. Technical Structure Score (40%)
      2. Volume / Momentum / Volatility Score (25%)
      3. AI News & Macro Sentiment Score (20%)
      4. Risk-to-Reward & Spread Gate (15%) — Minimum R:R >= 2.0 required.
    Only signals scoring >= 75/100 qualify for instant alerts and auto-execution.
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
        tech_score = max(0.0, min(100.0, strategy.technical_score))
        mom_score = max(0.0, min(100.0, strategy.momentum_score))

        # Convert [-1.0, +1.0] sentiment to directional alignment score [0, 100]
        if strategy.direction == "BUY":
            directional_sent = ai_sentiment
        elif strategy.direction == "SELL":
            directional_sent = -ai_sentiment
        else:
            directional_sent = 0.0

        ai_score = max(0.0, min(100.0, 58.0 + directional_sent * 42.0))

        # Pillar 4: R:R + Spread gate (style-aware)
        style = getattr(strategy, "style", "INTRADAY")
        if style not in ("SCALP", "INTRADAY", "SWING"):
            style = "INTRADAY"
        min_rr = 1.6 if style == "SCALP" else (2.5 if style == "SWING" else self.MIN_RR_RATIO)
        max_spread = spec.max_spread_pips * (0.85 if style == "SCALP" else 1.0)
        if veteran_profile is not None:
            max_spread *= veteran_profile.max_spread_mult

        rr_ok = strategy.rr_ratio >= min_rr
        spread_ratio = tick.spread_pips / max(max_spread, 1e-6)
        spread_ok = spread_ratio <= 1.0

        utc_hour = current_utc_hour if current_utc_hour is not None else datetime.now(timezone.utc).hour
        blacklisted_hour = bool(veteran_profile and utc_hour in veteran_profile.blacklisted_utc_hours)
        vol_ratio_metric = strategy.engine_metrics.get("volume_ratio") if strategy.engine_metrics else None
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
            rr_component = min(100.0, 68.0 + (strategy.rr_ratio - min_rr) * 18.0 + (1.0 - spread_ratio) * 14.0)
        elif not rr_ok:
            rr_component = max(10.0, strategy.rr_ratio * 22.0)
        else:
            rr_component = 25.0

        weighted = (
            tech_score * 0.40
            + mom_score * 0.25
            + ai_score * 0.20
            + rr_component * 0.15
        )
        if ml_win_prob is not None:
            # Blend Meta-Labeling ML win probability smoothly (+/- 7.5 pts)
            weighted += (ml_win_prob - 55.0) * 0.18

        entry_mid = (strategy.entry_low + strategy.entry_high) / 2.0
        vol_breakout = "breakout" in strategy.pattern_name.lower() or "squeeze" in strategy.pattern_name.lower() or (
            isinstance(vol_ratio_metric, (int, float)) and vol_ratio_metric >= 1.65
        )
        killzone = real_cost_model.evaluate_killzone(spec, utc_hour, volatility_breakout=vol_breakout)
        cost_bd = real_cost_model.evaluate_trade_cost(
            spec=spec,
            entry_price=entry_mid,
            stop_loss=strategy.stop_loss,
            tp1_price=strategy.tp1,
            utc_hour=utc_hour,
            live_spread_pips=tick.spread_pips,
        )
        weighted += killzone.score_boost
        if pair_tier == "FOCUS":
            weighted += 2.5

        effective_threshold = self.QUALIFICATION_THRESHOLD + killzone.threshold_delta
        cost_to_tp1_pct = round(cost_bd.cost_to_tp1_ratio * 100.0, 1)

        block_reason: str | None = None
        # Contradictory breaking news, Fee-Erosion Veto, Killzone Chop, ML Meta-Filter & Veteran guards
        if strategy.direction != "NEUTRAL" and cost_bd.veto_fee_erosion:
            weighted = min(weighted, 60.0)
            block_reason = (
                f"Maliyet/Komisyon Kalkanı: Toplam maliyet TP1 hedefinin %{cost_to_tp1_pct:.1f}'ini eritiyor (>%15 veto)"
            )
        elif ml_win_prob is not None and ml_win_prob < 38.0 and strategy.direction != "NEUTRAL":
            weighted = min(weighted, 63.0)
            block_reason = f"Meta-Labeling ML Filtresi: Düşük kazanma olasılığı (%{ml_win_prob:.0f})"
        elif strategy.direction != "NEUTRAL" and directional_sent <= -0.45:
            weighted = min(weighted, 62.0)
            block_reason = f"AI News Contradiction (sentiment {ai_sentiment:+.2f} opposes {strategy.direction})"
        elif blacklisted_hour:
            weighted = min(weighted, 64.0)
            block_reason = f"Veteran Blacklist: {utc_hour:02d}:00 UTC düşük performans saati engellendi"
        elif style == "SCALP" and killzone.pause_micro_scalp and strategy.direction != "NEUTRAL":
            weighted = min(weighted, 66.0)
            block_reason = f"Düşük Likidite Seansı: {killzone.label_tr} içinde mikro scalp beklemeye alındı"
        elif low_volume_blocked:
            weighted = min(weighted, 66.0)
            block_reason = f"Veteran Volume Gate: Hacim {vol_ratio_metric:.2f}x < min {veteran_profile.min_volume_ratio:.2f}x"
        elif not rr_ok:
            weighted = min(weighted, 68.0)
            block_reason = f"R:R {strategy.rr_ratio} below 1:{min_rr} minimum gate"
        elif not spread_ok:
            weighted = min(weighted, 68.0)
            block_reason = f"Spread {tick.spread_pips} exceeds {round(max_spread, 2)} pips max"
        elif extended_news_guard and spec.asset_class in ("COMMODITIES", "FOREX"):
            weighted = min(weighted, 72.0)
            blackout_m = veteran_profile.news_blackout_min if veteran_profile else 15
            block_reason = f"Red-Folder High-Impact USD News Guard window (<{blackout_m}m)"

        confidence = int(round(max(0.0, min(100.0, weighted))))

        status: SignalStatus
        if block_reason:
            status = "BLOCKED"
        elif strategy.direction != "NEUTRAL" and confidence >= effective_threshold:
            status = "QUALIFIED"
        else:
            status = "MONITORING"

        is_a_plus = bool(
            status == "QUALIFIED"
            and confidence >= 84
            and (ml_win_prob is None or ml_win_prob >= 58.0)
            and strategy.rr_ratio >= 1.6
            and pair_tier != "QUARANTINED"
        )
        sl_pct = round(abs(entry_mid - strategy.stop_loss) / max(entry_mid, 1e-9) * 100.0, 2)
        lev_plan = compute_safe_leverage(
            spec=spec,
            direction=strategy.direction,
            entry_price=entry_mid,
            stop_loss=strategy.stop_loss,
            tp2=strategy.tp2,
            enforce_safe_buffer=True,
        )
        # Scale down slightly if ML prob is mediocre (<50%), never exceeding 1.5x safe liquidation buffer
        eff_lev = lev_plan.leverage
        if ml_win_prob is not None and ml_win_prob < 50.0 and eff_lev > 3:
            eff_lev = max(3, int(round(eff_lev * 0.75)))

        return SignalRecord(
            id=str(uuid.uuid4()),
            symbol=spec.symbol,
            display_name=spec.display_name,
            asset_class=spec.asset_class,
            engine_key=spec.engine_key,
            timeframe=strategy.timeframe,
            style=style,  # type: ignore[arg-type]
            htf_bias=strategy.htf_bias,
            direction=strategy.direction,
            status=status,
            confidence=confidence,
            pillars=PillarBreakdown(
                technical_score=round(tech_score, 1),
                momentum_score=round(mom_score, 1),
                ai_sentiment_score=round(ai_score, 1),
                rr_spread_score=round(rr_component, 1),
                weighted_total=round(weighted, 1),
            ),
            entry_low=strategy.entry_low,
            entry_high=strategy.entry_high,
            stop_loss=strategy.stop_loss,
            sl_pct=sl_pct,
            tp1=strategy.tp1,
            tp2=strategy.tp2,
            tp3=strategy.tp3,
            rr_ratio=strategy.rr_ratio,
            spread_pips=tick.spread_pips,
            pattern_name=strategy.pattern_name,
            ai_news_check=ai_summary,
            ai_provider=ai_provider,
            reasoning=strategy.reasoning,
            block_reason=block_reason,
            recommended_leverage=eff_lev,
            projected_roe_pct=lev_plan.projected_roe_pct,
            liquidation_price=lev_plan.liquidation_price,
            broker_leverage_ratio=lev_plan.broker_leverage_ratio,
            ml_win_prob=round(float(ml_win_prob if ml_win_prob is not None else 55.0), 1),
            active_regime=active_regime,
            pair_tier=pair_tier if pair_tier in ("FOCUS", "ACTIVE", "QUARANTINED") else "ACTIVE",  # type: ignore[arg-type]
            cost_to_tp1_pct=cost_to_tp1_pct,
            killzone_label=killzone.label_tr,
            is_a_plus=is_a_plus,
            created_at=datetime.now(timezone.utc).isoformat(),
        )


confluence_scorer = ConfluenceScorer()
