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
