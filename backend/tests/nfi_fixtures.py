"""
Shared test fixtures for the v12 NFI-X8 signal core.

Legacy fixtures were shaped for the retired v9-v11 engines (squeeze breakouts, SFP sweeps, EMA ribbons) and
produce no NFI-X8 / MultiMa transitions. These helpers reuse the app's own NFI-compatible curriculum
(`QuantumMetaLearner._build_in_memory_v9_curriculum_candles`): uptrends with dip reclaims, downtrends with
relief-rally rejections, failing dips and a choppy range — real triple-barrier winners and losers.
"""

from __future__ import annotations

import time
from typing import Any, Optional


def nfi_candles(
    base_price: float,
    *,
    seed: int = 0,
    count: int = 1400,
    end_ts: Optional[int] = None,
    tf_sec: int = 900,
) -> list[dict[str, Any]]:
    """`count` closed 15m-shaped candles ending at `end_ts` (default: the last fully closed bar before now)."""
    from app.brain.meta_learner import QuantumMetaLearner

    raw = QuantumMetaLearner._build_in_memory_v9_curriculum_candles(base_price=float(base_price), seed_offset=int(seed))
    while len(raw) < count:  # extend deterministically by appending another seeded cycle
        more = QuantumMetaLearner._build_in_memory_v9_curriculum_candles(
            base_price=float(raw[-1]["close"]), seed_offset=int(seed) + len(raw)
        )
        raw.extend(more)
    raw = raw[-count:]
    last_ts = int(end_ts if end_ts is not None else ((int(time.time()) // tf_sec) * tf_sec - tf_sec))
    first_ts = last_ts - (len(raw) - 1) * tf_sec
    return [{**b, "time": first_ts + i * tf_sec, "synthetic": False} for i, b in enumerate(raw)]


def approve_upstream_nfi_entry(monkeypatch: Any) -> None:
    """
    For tests of downstream mechanics (simulators, exits): stub the shared entry gate as if the QUALIFIED
    signal had already been approved upstream by `nfi_freqcore_v12` (exactly what the live engine loop
    guarantees before a signal can become QUALIFIED). Only the fields consumers read are returned.
    """
    import app.quant.alpha_v9 as alpha_v9

    def _approved(*_a: Any, **k: Any) -> dict[str, Any]:
        sig = k.get("base_signal")
        px = float(k.get("live_price") or 0.0)
        out: dict[str, Any] = {
            "approved": True,
            "action": "EXECUTE",
            "status": "CONFIRMED",
            "kelly_mult": 1.0,
            "features": {},
            "signal_engine": "NFI_FREQCORE_V12",
            "nfi_tag": "NFI_L1_DIP_RECLAIM",
            "quant_regime": "TREND_EXPANSION",
            "expected_value_r": 0.20,
            "recommended_stake_usd": float(k.get("base_stake_usd") or 25.0),
        }
        if sig is not None:  # mirror the upstream-approved signal's own levels
            entry = px or 0.5 * (float(sig.entry_low) + float(sig.entry_high))
            risk = abs(entry - float(sig.stop_loss)) or entry * 0.006
            d = 1.0 if str(getattr(sig, "direction", "BUY")).upper() == "BUY" else -1.0
            out.update(
                {
                    "direction": "BUY" if d > 0 else "SELL",
                    "entry_price": entry,
                    "stop_loss": float(sig.stop_loss),
                    "tp1": float(sig.tp1),
                    "tp2": float(sig.tp2),
                    "tp3": float(getattr(sig, "tp3", 0.0) or (entry + d * 3.5 * risk)),
                    "confluence_score": float(getattr(sig, "confidence", 70) or 70),
                    "net_rr": float(getattr(sig, "rr_ratio", 2.0) or 2.0),
                }
            )
        else:  # NFI geometry around the live price (direction from the caller's hint)
            d = -1.0 if str(k.get("fallback_direction") or "BUY").upper() == "SELL" else 1.0
            entry = px or 100.0
            risk = entry * 0.006
            out.update(
                {
                    "direction": "BUY" if d > 0 else "SELL",
                    "entry_price": entry,
                    "stop_loss": entry - d * risk,
                    "tp1": entry + d * 1.0 * risk,
                    "tp2": entry + d * 2.4 * risk,
                    "tp3": entry + d * 3.5 * risk,
                    "confluence_score": 74.0,
                    "net_rr": 2.3,
                }
            )
        return out

    import app.quant.alpha_v10 as alpha_v10

    def _approved_v10(*a: Any, **k: Any) -> dict[str, Any]:
        res = _approved(*a, **k)
        res.setdefault("engine_version", alpha_v10.QUANT_ENGINE_VERSION)
        return res

    monkeypatch.setattr(alpha_v9, "evaluate_quant_v9_entry", _approved)
    monkeypatch.setattr(alpha_v10, "evaluate_quant_v10_entry", _approved_v10)


def isolate_brain_globals(monkeypatch: Any) -> None:
    """
    Run a test against COPIES of the process-global brain state that blind-backtest lesson ingestion mutates
    (pruner focus/quarantine, bandit, calibration rules, versions, storage handle); `monkeypatch` restores the
    originals at teardown so later tests never inherit learned rules or a swapped storage.
    """
    import copy

    from app.brain.meta_learner import brain_service
    from app.brain.signal_learner import signal_learner

    for name in ("pruner", "bandit", "wf_pair_metrics", "meta_filter"):
        if hasattr(brain_service, name):
            monkeypatch.setattr(brain_service, name, copy.deepcopy(getattr(brain_service, name)))
    for name in ("lessons_cache", "source_counts"):
        if hasattr(brain_service, name):
            monkeypatch.setattr(brain_service, name, copy.copy(getattr(brain_service, name)))
    for name in (
        "storage", "brain_version", "brain_generation", "active_champion_id", "ml_training_samples_count",
        "max_trained_exit_ts", "last_evolution_at", "last_learned_lesson_tr", "total_lessons",
    ):
        if hasattr(brain_service, name):
            monkeypatch.setattr(brain_service, name, getattr(brain_service, name))
    monkeypatch.setattr(signal_learner, "_calibration_rules", dict(signal_learner._calibration_rules))
