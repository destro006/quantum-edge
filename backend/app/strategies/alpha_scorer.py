"""Profit-Potential Ranking Engine (AlphaOpportunityScorer) with Hard Trend-Lock & Frequency Presets."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from app.market.indicators import (
    adx,
    choppiness_index,
    detect_session_levels,
    detect_volatility_squeeze,
    ema,
    volume_delta_zscore,
)
from app.models import (
    AlphaFactorBreakdown,
    AlphaFilterConfig,
    AlphaOpportunity,
    AlphaPreset,
    Direction,
    InstrumentSpec,
    SignalRecord,
    TickSnapshot,
    TrendRegime,
)
from app.strategies.base import StrategyResult

PRESET_DEFAULTS: dict[str, dict[str, Any]] = {
    "SNIPER": {
        "strictness": 88,
        "min_alpha_score": 88,
        "min_rr": 3.0,
        "strong_trend_only": True,
        "cooldown_minutes": 30,
    },
    "BALANCED": {
        "strictness": 55,
        "min_alpha_score": 78,
        "min_rr": 2.2,
        "strong_trend_only": False,
        "cooldown_minutes": 15,
    },
    "ACTIVE": {
        "strictness": 25,
        "min_alpha_score": 68,
        "min_rr": 1.6,
        "strong_trend_only": False,
        "cooldown_minutes": 5,
    },
}

# Strategy baseline historical expectancy priors (backtested win-rate & profit factor)
ENGINE_BASELINE_EXPECTANCY: dict[str, tuple[float, float]] = {
    "crypto": (61.5, 2.05),
    "gold_smc": (66.0, 2.38),
    "forex_majors": (59.0, 1.88),
}


def apply_preset_defaults(cfg: AlphaFilterConfig) -> AlphaFilterConfig:
    """Return normalized config applying 1-click preset rules when preset != CUSTOM."""
    if cfg.preset in PRESET_DEFAULTS:
        d = PRESET_DEFAULTS[cfg.preset]
        return cfg.model_copy(
            update={
                "strictness": d["strictness"],
                "min_alpha_score": d["min_alpha_score"],
                "min_rr": d["min_rr"],
                "strong_trend_only": d["strong_trend_only"],
                "cooldown_minutes": d["cooldown_minutes"],
            }
        )
    return cfg


def strictness_to_thresholds(strictness: int) -> tuple[int, float]:
    """Map smooth 0..100 strictness slider -> (min_alpha_score 60..95, min_rr 1.5..4.0)."""
    s = max(0, min(100, strictness)) / 100.0
    min_alpha = int(round(60 + s * 35))
    min_rr = round(1.5 + s * 2.5, 1)
    return min_alpha, min_rr


class AlphaOpportunityScorer:
    """
    Ranks every monitored instrument by 0-100 Alpha Score:
      - Projected Risk-to-Reward (30%)
      - Trend Strength & Momentum (25%)
      - Volatility Expansion Potential (20%)
      - AI News & Catalyst Alignment (15%)
      - Pair Historical Expectancy (10%)
    Enforces Hard Trend-Lock (4H + 1H alignment; zero counter-trend allowed).
    """

    def _tf_bias(self, df: pd.DataFrame) -> tuple[Direction, float]:
        close = float(df["close"].iloc[-1])
        e20 = ema(df["close"], 20)
        e50 = ema(df["close"], 50)
        e20_now = float(e20.iloc[-1])
        e20_prev = float(e20.iloc[-4]) if len(e20) >= 4 else float(e20.iloc[0])
        e50_now = float(e50.iloc[-1])
        slope_up = e20_now >= e20_prev * 0.9995
        slope_dn = e20_now <= e20_prev * 1.0005

        if close > e20_now and e20_now >= e50_now * 0.9985 and slope_up:
            return "BUY", 1.0
        if close < e20_now and e20_now <= e50_now * 1.0015 and slope_dn:
            return "SELL", 1.0
        return "NEUTRAL", 0.0

    def evaluate_hard_trend_lock(
        self,
        direction: Direction,
        df_ltf: pd.DataFrame,
        df_1h: pd.DataFrame,
        df_4h: pd.DataFrame,
    ) -> tuple[bool, str, TrendRegime, float]:
        adx_val = round(float(adx(df_ltf, 14).iloc[-1]), 1)
        dir_4h, _ = self._tf_bias(df_4h)
        dir_1h, _ = self._tf_bias(df_1h)

        if direction in ("BUY", "SELL") and dir_4h == direction and dir_1h == direction:
            regime: TrendRegime = "STRONG_TREND" if adx_val >= 25.0 else ("MODERATE_TREND" if adx_val >= 16.0 else "RANGING_CHOP")
            tag = "BULL" if direction == "BUY" else "BEAR"
            return True, f"4H + 1H {tag} LOCK", regime, adx_val

        return False, f"COUNTER-TREND BLOCKED (4H:{dir_4h} / 1H:{dir_1h})", "RANGING_CHOP", adx_val

    def _compute_expectancy(
        self,
        spec: InstrumentSpec,
        df_ltf: pd.DataFrame,
        direction: Direction,
    ) -> tuple[float, float, float]:
        """Fast rolling walk-forward expectancy blended with strategy prior."""
        base_wr, base_pf = ENGINE_BASELINE_EXPECTANCY.get(spec.engine_key, (60.0, 1.95))
        if len(df_ltf) < 40 or direction == "NEUTRAL":
            return base_wr, base_pf, 72.0

        closes = df_ltf["close"].to_numpy(dtype=float)[-90:]
        e20 = ema(df_ltf["close"], 20).to_numpy(dtype=float)[-90:]
        fwd = np.roll(closes, -6) - closes
        valid = np.arange(len(closes) - 6)
        if direction == "BUY":
            mask = closes[valid] > e20[valid]
            pnl = fwd[valid][mask]
        else:
            mask = closes[valid] < e20[valid]
            pnl = -fwd[valid][mask]

        if len(pnl) >= 8:
            empirical_wr = float((pnl > 0).mean() * 100.0)
            wins = float(pnl[pnl > 0].sum())
            losses = float(abs(pnl[pnl < 0].sum()))
            empirical_pf = wins / max(losses, 1e-9) if losses > 0 else 2.8
            win_rate = round(0.55 * base_wr + 0.45 * empirical_wr, 1)
            profit_factor = round(min(3.4, max(1.1, 0.55 * base_pf + 0.45 * empirical_pf)), 2)
        else:
            win_rate = base_wr
            profit_factor = base_pf

        score = max(35.0, min(99.0, (win_rate - 36.0) * 1.7 + (profit_factor - 1.0) * 22.0))
        return win_rate, profit_factor, round(score, 1)

    def score_opportunity(
        self,
        spec: InstrumentSpec,
        strategy: StrategyResult,
        signal: SignalRecord,
        tick: TickSnapshot,
        df_ltf: pd.DataFrame,
        df_1h: pd.DataFrame,
        df_4h: pd.DataFrame,
        ai_sentiment: float,
        filter_cfg: AlphaFilterConfig,
        cooldown_remaining_sec: int = 0,
        bandit_priority: float = 50.0,
    ) -> AlphaOpportunity:
        trend_locked, lock_label, regime, adx_val = self.evaluate_hard_trend_lock(
            signal.direction, df_ltf, df_1h, df_4h
        )

        # 1. Projected Risk-to-Reward (30%)
        entry_mid = (strategy.entry_low + strategy.entry_high) / 2.0
        risk = max(abs(entry_mid - strategy.stop_loss), spec.pip_size)
        if regime == "STRONG_TREND":
            target_px = (strategy.tp2 + strategy.tp3) / 2.0
            projected_rr = round(abs(target_px - entry_mid) / risk, 2)
        else:
            target_px = strategy.tp2
            projected_rr = strategy.rr_ratio
        projected_profit_pct = round(abs(target_px - entry_mid) / max(entry_mid, 1e-9) * 100.0, 2)
        rr_score = round(max(15.0, min(99.0, 50.0 + projected_rr * 15.5)), 1)

        # 2. Trend Strength & Momentum (25%) — HTF lock + ADX + directional efficiency ratio
        closes_20 = df_ltf["close"].to_numpy(dtype=float)[-21:]
        net_move = abs(closes_20[-1] - closes_20[0]) if len(closes_20) > 1 else 0.0
        total_path = float(np.abs(np.diff(closes_20)).sum()) if len(closes_20) > 1 else 1e-9
        efficiency = net_move / max(total_path, 1e-9)
        adx_component = min(44.0, adx_val * 1.38)
        lock_component = 38.0 if trend_locked else 8.0
        eff_component = min(22.0, efficiency * 55.0)
        trend_mom_score = round(max(15.0, min(99.0, lock_component + adx_component + eff_component)), 1)

        # 3. Volatility Expansion Potential (20%)
        squeeze = detect_volatility_squeeze(df_ltf)
        session = detect_session_levels(df_ltf)
        vol_stats = volume_delta_zscore(df_ltf)
        killzone_active = bool(session["in_london_kz"] or session["in_ny_kz"] or session["in_overlap"])
        squeeze_active = bool(squeeze["squeeze_release"] or squeeze["squeeze_on"])

        vol_exp_score = 52.0
        if squeeze["squeeze_release"]:
            vol_exp_score += 26.0
        elif squeeze["squeeze_on"]:
            vol_exp_score += 15.0
        if killzone_active:
            vol_exp_score += 14.0
        if vol_stats["volume_ratio"] >= 1.15:
            vol_exp_score += min(18.0, (vol_stats["volume_ratio"] - 1.0) * 20.0)
        vol_exp_score = round(max(20.0, min(99.0, vol_exp_score)), 1)

        # 4. AI News & Catalyst Alignment (15%) — strict 50.0 neutral baseline (no inflation)
        has_news = bool(signal.ai_news_has_data and signal.direction in ("BUY", "SELL"))
        if not has_news:
            ai_cat_score = 50.0
        else:
            dir_sent = ai_sentiment if signal.direction == "BUY" else -ai_sentiment
            ai_cat_score = round(max(0.0, min(100.0, 50.0 + dir_sent * 50.0)), 1)

        # 5. Pair Historical Expectancy (10%)
        win_rate_pct, profit_factor, exp_score = self._compute_expectancy(spec, df_ltf, signal.direction)

        weighted = (
            rr_score * 0.30
            + trend_mom_score * 0.25
            + vol_exp_score * 0.20
            + ai_cat_score * 0.15
            + exp_score * 0.10
        )

        # Blend Thompson Sampling bandit priority gently (+/- 3.0 pts)
        weighted += (bandit_priority - 50.0) * 0.08

        # Hard Trend-Lock enforcement: counter-trend setups cannot reach high Alpha Score
        if not trend_locked:
            weighted = min(weighted, 58.0)

        alpha_score = int(round(max(0.0, min(100.0, weighted))))
        spread_ok = tick.spread_pips <= spec.max_spread_pips

        filter_reasons: list[str] = []
        if not trend_locked:
            filter_reasons.append("Hard Trend-Lock failed (counter-trend / HTF mismatch)")
        if alpha_score < filter_cfg.min_alpha_score:
            filter_reasons.append(f"Alpha {alpha_score} < min {filter_cfg.min_alpha_score}")
        if projected_rr < filter_cfg.min_rr:
            filter_reasons.append(f"R:R 1:{projected_rr} < min 1:{filter_cfg.min_rr}")
        if filter_cfg.strong_trend_only and regime != "STRONG_TREND":
            filter_reasons.append(f"Regime {regime} (Strong Trend required)")
        if filter_cfg.asset_class != "ALL" and spec.asset_class != filter_cfg.asset_class:
            filter_reasons.append(f"Asset class {spec.asset_class} != {filter_cfg.asset_class}")
        if not spread_ok:
            filter_reasons.append(f"Spread {tick.spread_pips} > {spec.max_spread_pips} pips")

        passes_filter = len(filter_reasons) == 0
        sparkline = [round(float(v), spec.decimals) for v in df_ltf["close"].iloc[-24:].tolist()]
        chop_val = round(float(choppiness_index(df_ltf, 14).iloc[-1]), 1)

        return AlphaOpportunity(
            rank=0,
            signal_id=signal.id,
            symbol=spec.symbol,
            display_name=spec.display_name,
            asset_class=spec.asset_class,
            engine_key=spec.engine_key,
            timeframe=signal.timeframe,
            direction=signal.direction,
            price=tick.price,
            change_24h_pct=tick.change_24h_pct,
            alpha_score=alpha_score,
            factors=AlphaFactorBreakdown(
                rr_score=rr_score,
                trend_momentum_score=trend_mom_score,
                volatility_expansion_score=vol_exp_score,
                ai_catalyst_score=ai_cat_score,
                historical_expectancy_score=exp_score,
            ),
            projected_profit_pct=projected_profit_pct,
            rr_ratio=projected_rr,
            entry_low=strategy.entry_low,
            entry_high=strategy.entry_high,
            stop_loss=strategy.stop_loss,
            tp1=strategy.tp1,
            tp2=strategy.tp2,
            tp3=strategy.tp3,
            trend_lock_passed=trend_locked,
            trend_lock_label=lock_label,
            trend_regime=regime,
            adx=adx_val,
            chop_index=chop_val,
            squeeze_active=squeeze_active,
            killzone_active=killzone_active,
            ai_catalyst=signal.ai_news_check,
            win_rate_pct=win_rate_pct,
            profit_factor=profit_factor,
            spread_pips=tick.spread_pips,
            max_spread_pips=spec.max_spread_pips,
            spread_ok=spread_ok,
            sparkline=sparkline,
            passes_filter=passes_filter,
            filter_reasons=filter_reasons,
            cooldown_remaining_sec=cooldown_remaining_sec,
            recommended_leverage=signal.recommended_leverage,
            projected_roe_pct=signal.projected_roe_pct,
            liquidation_price=signal.liquidation_price,
            broker_leverage_ratio=signal.broker_leverage_ratio,
            ml_win_prob=signal.ml_win_prob,
            bandit_priority=round(bandit_priority, 1),
            active_regime=signal.active_regime,
            signal=signal,
        )


alpha_scorer = AlphaOpportunityScorer()
