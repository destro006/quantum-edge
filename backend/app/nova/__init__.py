"""
NOVA (`NOVA_CORTEX_V4`) — Non-Blocking, High-Density, AI Failure-Diagnosing & Self-Adapting Signal System.

V4 Upgrades:
  1. Non-Blocking Independent Closed-Candle Evaluation: `OPEN` positions never suppress subsequent valid setups.
  2. Deep Bidirectional (`6 AL + 6 SAT = 12` Specialists per Pair & Timeframe) Multi-Archetype Pool across 37 families
     (including 11 Premier ML/Kernel/Liquidity-Sweep/Wave-Pullback systems + `Supertrend(2.5)` responsive wave alignment).
  3. Closed-Loop Causal AI Failure-Pathology Cortex (`ai_postmortem.py`): analyzes every `SL_HIT` (`TP1_GIVEBACK`,
     `WICK_STOP_SWEEP`, `CHOP_WHIPSAW`, `COUNTER_WAVE_CRUSH`, `ENGINE_DRIFT`), reports to AI (Groq/Gemini/Quant-Cortex),
     and applies density-preserving dynamic exit/SL/archetype/bench adaptations.
  4. Causal Higher-Timeframe (HTF) Alignment, Crypto Taker CVD & Funding/OI, Gold/FX Killzone & Macro News Shield.
  5. Version-Scoped Immutable SQLite Forward Ledger (`qe_nova_signals.db`) + Bayesian Adaptive Specialist Weights.
"""

from __future__ import annotations

import asyncio

NOVA_ENGINE_ID: str = "NOVA"
NOVA_ENGINE_VERSION: str = "NOVA_CORTEX_V4"


async def init_nova_db() -> None:
    from app.nova.ai_postmortem import _connect_ai_table_sync
    from app.nova.config_state import get_nova_config_sync
    from app.nova.ledger import _connect_ledger_sync

    def _boot() -> None:
        get_nova_config_sync()
        conn = _connect_ledger_sync()
        conn.close()
        ai_conn = _connect_ai_table_sync()
        ai_conn.close()

    await asyncio.to_thread(_boot)


__all__ = ["NOVA_ENGINE_ID", "NOVA_ENGINE_VERSION", "init_nova_db"]
