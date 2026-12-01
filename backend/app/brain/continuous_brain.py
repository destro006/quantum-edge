"""
Continuous Institutional Quant v9 Retraining & Purged Embargo Curriculum Orchestrator (`FreqAI` + `De Prado`).

Provides the 1-Click `retrain_brain_quant_v9_and_verify` pipeline used by both
`Strateji Testi` (`/api/backtest/retrain-quant-v9`) and `Kurumsal Beyin / AI Eğitim` (`/api/evolution/retrain-quant-v9`):
  1. Purges stale negative-EV calibration habits in RAM & SQLite (`quantum_brain.db`),
  2. Extracts Qlib 20-feature Triple-Barrier events on historical candles (`0..60%` Train | `10-bar Embargo` | `60..100%` Unseen OOS),
  3. Fits `HistGradientBoostingClassifier` + Platt Calibration with Concurrency Uniqueness (`1/c_bar`) & 21-day Time Decay,
  4. Verifies positive out-of-sample mathematical expectancy (`EV > 0`, `E[R]_meta > E[R]_raw`, `PF > 1.25`),
  5. Persists lessons, rules & bumped `brain_version` into `Path(settings.brain_db_path)` and broadcasts via WebSocket.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import logging
import time
from typing import Any, Awaitable, Callable, Optional

from app.brain.triple_barrier import (
    DEFAULT_EMBARGO_BARS,
    fit_purged_embargo_meta_labeler,
    label_candles_triple_barrier_events,
)
from app.market.instruments import INSTRUMENTS, get_instrument

logger = logging.getLogger("quantum_edge.brain.continuous_v9")


async def retrain_brain_quant_v9_and_verify(
    symbols: Optional[list[str]] = None,
    timeframe: str = "15m",
    lookback_days: int = 30,
    starting_capital_usd: float = 100.0,
    stake_usd: float = 25.0,
    leverage: int = 3,
    allow_network: bool = True,
    persist_to_brain: bool = True,
    progress_cb: Optional[Callable[[dict[str, Any]], Awaitable[None]]] = None,
) -> dict[str, Any]:
    """
    Executes a full Quant v9 Meta-Labeling + Triple-Barrier + Purged 10-Bar Embargo retrain
    and verifies positive mathematical expectancy (`EV > 0`, `PF > 1.25`) on unseen OOS candles.
    """
    from app.backtest.blind_engine import (
        BlindBacktestConfig,
        train_and_verify_blind_mistakes,
        load_historical_candles_for_backtest,
    )
    from app.brain.meta_learner import brain_service
    from app.brain.signal_learner import signal_learner

    t0 = time.perf_counter()
    target_syms = [s for s in (symbols or ["XAUUSD", "BTC/USDT", "ETH/USDT", "SOL/USDT", "EURUSD", "NAS100"]) if s in INSTRUMENTS]
    if not target_syms:
        target_syms = ["XAUUSD", "BTC/USDT", "ETH/USDT"]

    # 1. Purge legacy negative-R rules from active CalibrationRuleEngine before Quant v9 re-fit
    if persist_to_brain:
        stale_keys = [
            k
            for k, rl in list(signal_learner._calibration_rules.items())
            if float(rl.get("expectancy_r", 0.0)) < -0.50 and "LEARNED_" not in k
        ]
        for sk in stale_keys:
            signal_learner._calibration_rules.pop(sk, None)

    # 2. Extract Triple-Barrier 20-Feature Qlib Events strictly on pre-embargo training slices (`0 .. 60% - 10 bars`)
    tb_events_all: list[dict[str, Any]] = []
    for idx_s, sym in enumerate(target_syms, start=1):
        spec = get_instrument(sym)
        candles, _ = await load_historical_candles_for_backtest(
            symbol=sym,
            timeframe=timeframe,
            lookback_days=lookback_days,
            allow_network=allow_network,
        )
        if len(candles) < 80:  # no/too few real candles: never learn from generated bars
            continue
        split_idx = max(55, min(len(candles) - 25, int(len(candles) * 0.60)))
        embargo_cut = max(50, split_idx - DEFAULT_EMBARGO_BARS)
        train_slice = candles[:embargo_cut]
        evs = await asyncio.to_thread(
            label_candles_triple_barrier_events,
            train_slice,
            sym,
            spec.asset_class,
            44,
            False,
        )
        tb_events_all.extend(evs)
        if progress_cb is not None:
            await progress_cb(
                {
                    "progress_pct": round((idx_s / max(len(target_syms), 1)) * 30.0, 1),
                    "current_symbol": f"Triple-Barrier Etiketleme: {sym}",
                    "completed_pairs": idx_s,
                    "total_pairs": len(target_syms),
                    "bars_scanned": len(train_slice) * idx_s,
                    "trades_found": len(tb_events_all),
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    "status": "RUNNING",
                }
            )

    # 3. Fit De Prado Purged + 10-Bar Embargo Meta-Labeling Classifier on 20 Qlib features
    meta_fit = await asyncio.to_thread(
        fit_purged_embargo_meta_labeler,
        tb_events_all,
        DEFAULT_EMBARGO_BARS,
    )
    if persist_to_brain and meta_fit.get("oos_gate_passed"):
        brain_service.meta_filter.load_fitted_artifact(meta_fit)

    # 4. Run 2-Stage Unseen Out-of-Sample Proof (`%60 Keşif & Quant v9 Eğitim -> %40 Dokunulmamış Saf Kör Kanıt`)
    bt_cfg = BlindBacktestConfig(
        mode_ui="EASY",
        scope_preset="CUSTOM",
        selected_symbol=target_syms[0],
        symbols=target_syms,
        strategy_source="PRO_BRAIN",
        compare_ab=True,
        timeframe=timeframe,  # type: ignore[arg-type]
        lookback_days=lookback_days,
        ml_blind_mode="TRAIN_AND_VERIFY_2STAGE",
        starting_capital_usd=starting_capital_usd,
        stake_usd=stake_usd,
        leverage=leverage,
        tp1_rr=1.45,
        tp1_partial_pct=25.0,
        breakeven_trigger_r=1.45,
        tp2_rr=3.20,
        trailing_atr_mult=3.0,
        min_rr=1.75,
        persist_lessons_to_brain=persist_to_brain,
    )
    bt_res = await train_and_verify_blind_mistakes(
        cfg=bt_cfg,
        progress_cb=progress_cb,
        allow_network=allow_network,
        persist_to_brain=persist_to_brain,
        extra_tb_lessons=tb_events_all,
    )
    bt_res["quant_v9_meta_report"] = {
        "framework": "DE_PRADO_TRIPLE_BARRIER_QLIB20_HURST_ER_V9",
        "feature_count": 20,
        "embargo_bars": DEFAULT_EMBARGO_BARS,
        "triple_barrier_events": len(tb_events_all),
        "meta_model_kind": meta_fit.get("kind"),
        "oos_gate_passed": bool(meta_fit.get("oos_gate_passed")),
        "oos_auc": meta_fit.get("oos_auc"),
        "oos_raw_expectancy_r": meta_fit.get("oos_raw_expectancy_r"),
        "oos_meta_expectancy_r": meta_fit.get("oos_meta_expectancy_r"),
        "oos_raw_pf": meta_fit.get("oos_raw_pf"),
        "oos_meta_pf": meta_fit.get("oos_meta_pf"),
        "empirical_win_b": meta_fit.get("empirical_win_b"),
        "retrained_at": datetime.now(timezone.utc).isoformat(),
    }
    return bt_res


MODE_LABELS_TR: dict[str, str] = {
    "SNIPER": "🎯 Keskin Nişancı",
    "BALANCED": "⚖️ Dengeli",
    "ACTIVE": "⚡ Aktif",
}


class ModeRegimeBandit:
    """
    Counterfactual 3-Mode Performance Learner (`SNIPER`, `BALANCED`, `ACTIVE`) across
    `(regime, volatility_bucket)` cells for Kurumsal Beyin:
      - Tracks net P&L, PF, win rate, EWMA EV(R), and live `fee_drag_ratio` (`fees / gross_profit`).
      - Auto-tightens `ACTIVE` / `BALANCED` live score floors (`+1.5 .. +8.0`) whenever live
        `fee_drag_ratio > 0.35` over `>= 4` trades so fee bleed stops automatically!
      - Recommends the optimal `🏆 AI Önerilen Canlı Borsa Modu` for the current market regime.
    """

    MODES: tuple[str, ...] = ("SNIPER", "BALANCED", "ACTIVE")

    def __init__(self) -> None:
        self.cells: dict[str, dict[str, float]] = {}
        self.mode_totals: dict[str, dict[str, float]] = {
            m: {
                "trades": 0.0,
                "wins": 0.0,
                "gross_profit_usd": 0.0,
                "gross_loss_usd": 0.0,
                "net_pnl_usd": 0.0,
                "total_fees_usd": 0.0,
                "sum_r": 0.0,
                "ewma_ev_r": 0.22 if m == "SNIPER" else (0.15 if m == "BALANCED" else 0.08),
            }
            for m in self.MODES
        }
        self.score_floor_bonus: dict[str, float] = {
            "SNIPER": 0.0,
            "BALANCED": 0.0,
            "ACTIVE": 0.0,
        }
        self.last_updated_at: str = ""

    @staticmethod
    def classify_volatility_bucket(atr_ratio: float | None) -> str:
        val = float(atr_ratio if atr_ratio is not None else 1.0)
        if val >= 1.30:
            return "ELEVATED"
        if val <= 0.80:
            return "LOW"
        return "NORMAL"

    @staticmethod
    def _cell_key(regime: str, vol_bucket: str, mode_id: str) -> str:
        r_clean = str(regime or "TREND_EXPANSION").strip().upper()
        v_clean = str(vol_bucket or "NORMAL").strip().upper()
        m_clean = str(mode_id or "BALANCED").strip().upper()
        return f"{r_clean}|{v_clean}|{m_clean}"

    def record_mode_outcome(
        self,
        *,
        mode_id: str,
        regime: str,
        volatility_bucket: str,
        gross_pnl_usd: float,
        net_pnl_usd: float,
        fee_usd: float,
        realized_r: float,
    ) -> dict[str, Any]:
        m = str(mode_id or "BALANCED").strip().upper()
        if m not in self.MODES:
            m = "BALANCED"
        v_bkt = str(volatility_bucket or "NORMAL").strip().upper()
        key = self._cell_key(regime, v_bkt, m)

        cell = self.cells.setdefault(
            key,
            {
                "trades": 0.0,
                "wins": 0.0,
                "gross_profit_usd": 0.0,
                "gross_loss_usd": 0.0,
                "net_pnl_usd": 0.0,
                "total_fees_usd": 0.0,
                "sum_r": 0.0,
                "ewma_ev_r": 0.15,
            },
        )
        tot = self.mode_totals[m]

        for bucket in (cell, tot):
            bucket["trades"] = float(bucket["trades"]) + 1.0
            if float(net_pnl_usd) > 0.0:
                bucket["wins"] = float(bucket["wins"]) + 1.0
            if float(gross_pnl_usd) > 0.0:
                bucket["gross_profit_usd"] = float(bucket["gross_profit_usd"]) + float(gross_pnl_usd)
            else:
                bucket["gross_loss_usd"] = float(bucket["gross_loss_usd"]) + abs(float(gross_pnl_usd))
            bucket["net_pnl_usd"] = float(bucket["net_pnl_usd"]) + float(net_pnl_usd)
            bucket["total_fees_usd"] = float(bucket["total_fees_usd"]) + max(0.0, float(fee_usd))
            bucket["sum_r"] = float(bucket["sum_r"]) + float(realized_r)
            bucket["ewma_ev_r"] = 0.78 * float(bucket["ewma_ev_r"]) + 0.22 * float(realized_r)

        # Self-tuning fee-drag shield for BALANCED & ACTIVE modes (global + regime-cell sensitive)
        t_cnt = int(tot["trades"])
        gp = float(tot["gross_profit_usd"])
        gl = float(tot["gross_loss_usd"])
        fees = float(tot["total_fees_usd"])
        fee_drag_ratio = fees / max(gp, 0.25)
        cell_fee_drag = (
            float(cell["total_fees_usd"]) / max(float(cell["gross_profit_usd"]), 0.25)
            if int(cell["trades"]) >= 3
            else 0.0
        )
        eff_fee_drag = max(fee_drag_ratio, cell_fee_drag)
        net_pf = (gp - fees) / max(gl, 0.15) if gp > fees else (gp / max(gl + fees, 0.15))

        if m in ("ACTIVE", "BALANCED") and t_cnt >= 3:
            cur_bonus = float(self.score_floor_bonus.get(m, 0.0))
            if eff_fee_drag > 0.35:
                self.score_floor_bonus[m] = round(min(8.0, cur_bonus + 1.5), 2)
            elif eff_fee_drag <= 0.22 and net_pf >= 1.35 and cur_bonus > 0.0:
                self.score_floor_bonus[m] = round(max(0.0, cur_bonus - 0.5), 2)

        self.last_updated_at = datetime.now(timezone.utc).isoformat()
        return {
            "mode_id": m,
            "fee_drag_ratio": round(fee_drag_ratio, 4),
            "score_floor_bonus": self.score_floor_bonus[m],
            "ewma_ev_r": round(float(tot["ewma_ev_r"]), 4),
        }

    def fee_drag_ratio_for(self, mode_id: str) -> float:
        tot = self.mode_totals.get(mode_id, {})
        gp = float(tot.get("gross_profit_usd", 0.0) or 0.0)
        fees = float(tot.get("total_fees_usd", 0.0) or 0.0)
        if fees <= 0.0:
            return 0.0
        return round(fees / max(gp, 0.25), 4)

    def recommend_live_mode(
        self,
        regime: str = "TREND_EXPANSION",
        volatility_bucket: str = "NORMAL",
    ) -> dict[str, Any]:
        best_mode = "SNIPER"
        best_score = -1e9
        prior_bias = {"SNIPER": 0.28, "BALANCED": 0.18, "ACTIVE": 0.06}
        stats_summary: dict[str, dict[str, Any]] = {}

        for m in self.MODES:
            tot = self.mode_totals[m]
            cell = self.cells.get(self._cell_key(regime, volatility_bucket, m))
            t_tot = int(tot["trades"])
            gp = float(tot["gross_profit_usd"])
            gl = float(tot["gross_loss_usd"])
            fees = float(tot["total_fees_usd"])
            net_usd = float(tot["net_pnl_usd"])
            fee_drag = fees / max(gp, 0.25) if fees > 0 else 0.0
            pf = round(max(0.0, gp) / max(gl + fees, 0.15), 2) if t_tot > 0 else 1.0
            wr = round((float(tot["wins"]) / max(1, t_tot)) * 100.0, 1) if t_tot > 0 else 0.0

            cell_ev = float(cell["ewma_ev_r"]) if cell and cell["trades"] >= 2 else float(tot["ewma_ev_r"])
            empirical_score = (
                cell_ev * 2.2
                + (net_usd * 0.12)
                + min(pf, 3.5) * 0.35
                - (max(0.0, fee_drag - 0.30) * 2.5)
            )
            weight_emp = min(1.0, t_tot / 8.0)
            blended = (1.0 - weight_emp) * prior_bias[m] + weight_emp * empirical_score

            # Never recommend a mode that has negative net P&L or heavy fee bleed once >= 4 trades exist
            if t_tot >= 4 and (net_usd < 0.0 or fee_drag > 0.42):
                blended -= 2.0

            stats_summary[m] = {
                "trades": t_tot,
                "win_rate_pct": wr,
                "net_pnl_usd": round(net_usd, 2),
                "profit_factor": pf,
                "fee_drag_ratio": round(fee_drag, 3),
                "ewma_ev_r": round(float(tot["ewma_ev_r"]), 3),
                "score_floor_bonus": float(self.score_floor_bonus.get(m, 0.0)),
                "composite_utility": round(blended, 3),
            }
            if blended > best_score:
                best_score = blended
                best_mode = m

        best_st = stats_summary[best_mode]
        active_drag = stats_summary["ACTIVE"]["fee_drag_ratio"]
        if best_st["trades"] < 3:
            reason_tr = (
                f"Canlı örneklem toplanırken komisyon/makas koruması en yüksek olan "
                f"{MODE_LABELS_TR[best_mode]} modu öneriliyor."
            )
        elif active_drag > 0.35 and best_mode != "ACTIVE":
            reason_tr = (
                f"Aktif modda komisyon yükü brüt kârın %{active_drag * 100:.0f}'ini aşarken "
                f"{MODE_LABELS_TR[best_mode]} PF {best_st['profit_factor']:.2f} ile pozitif ayrışıyor."
            )
        else:
            reason_tr = (
                f"{regime} ({volatility_bucket}) rejiminde en yüksek net beklenti "
                f"{MODE_LABELS_TR[best_mode]} modunda (Net {best_st['net_pnl_usd']:+.2f}$ · PF {best_st['profit_factor']:.2f})."
            )

        return {
            "recommended_mode": best_mode,
            "recommended_label_tr": MODE_LABELS_TR[best_mode],
            "reason_tr": reason_tr,
            "current_regime": regime,
            "volatility_bucket": volatility_bucket,
            "score_floor_adjustments": dict(self.score_floor_bonus),
            "mode_stats": stats_summary,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "cells": self.cells,
            "mode_totals": self.mode_totals,
            "score_floor_bonus": self.score_floor_bonus,
            "last_updated_at": self.last_updated_at,
        }

    def load_dict(self, data: dict[str, Any] | None) -> None:
        if not isinstance(data, dict):
            return
        if isinstance(data.get("cells"), dict):
            self.cells = {
                str(k): {str(sk): float(sv) for sk, sv in v.items() if isinstance(sv, (int, float))}
                for k, v in data["cells"].items()
                if isinstance(v, dict)
            }
        if isinstance(data.get("mode_totals"), dict):
            for m in self.MODES:
                raw_m = data["mode_totals"].get(m)
                if isinstance(raw_m, dict):
                    for sk, sv in raw_m.items():
                        if sk in self.mode_totals[m] and isinstance(sv, (int, float)):
                            self.mode_totals[m][sk] = float(sv)
        if isinstance(data.get("score_floor_bonus"), dict):
            for m in self.MODES:
                if m in data["score_floor_bonus"]:
                    self.score_floor_bonus[m] = round(
                        max(0.0, min(8.0, float(data["score_floor_bonus"][m] or 0.0))), 2
                    )
        self.last_updated_at = str(data.get("last_updated_at") or "")


mode_regime_bandit = ModeRegimeBandit()
