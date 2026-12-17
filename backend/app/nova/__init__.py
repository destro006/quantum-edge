"""
NOVA (`NOVA_OMEGA_V2`) — Isolated Multi-Timeframe (15m · 30m · 1h · 4h) Quantitative Signal System.

V2 Upgrades:
  1. Causal Higher-Timeframe (HTF) Trend & Impulse Alignment (`15m -> 1h`, `30m -> 4h`, `1h -> 4h`).
  2. Crypto Taker CVD Orderflow & Live Funding/OI Crowd-Trap Veto (`crypto_orderflow.py`).
  3. Gold/FX Killzone Liquidity Filter & Live Macro News/Shockwave Shield (`news_risk.py`).
  4. `A+` / `A` Confluence Quality Grading & Regime-Adaptive TP1/TP2/Trail Exit Engine.
  5. Bayesian Self-Adaptive Specialist Weighting from Resolved Live Outcomes (`qe_nova_signals.db`).
"""

from __future__ import annotations

import asyncio

NOVA_ENGINE_ID: str = "NOVA"
NOVA_ENGINE_VERSION: str = "NOVA_OMEGA_V2"


async def init_nova_db() -> None:
    from app.nova.config_state import get_nova_config_sync
    from app.nova.ledger import _connect_ledger_sync

    def _boot() -> None:
        get_nova_config_sync()
        conn = _connect_ledger_sync()
        conn.close()

    await asyncio.to_thread(_boot)


__all__ = ["NOVA_ENGINE_ID", "NOVA_ENGINE_VERSION", "init_nova_db"]
