"""
NOVA (`NOVA_PAIR_TF_DNA_V7`) — Independent Multi-Timeframe (`1m · 5m · 10m · 15m · 30m · 1h · 4h`),
XAUUSD Microstructure-Specialized, Top 10 Crypto Sector-Regime & Self-Learning `MAE_R / MFE_R` AI Signal System.
"""

from __future__ import annotations

import asyncio

NOVA_ENGINE_ID: str = "NOVA"
# Pair x timeframe DNA councils (tools/nova_dna_v7_tournament.py). A version change archives the previous version's
# live-forward rows (ledger.py) so results of different engine logic are never mixed.
NOVA_ENGINE_VERSION: str = "NOVA_UNIFIED_HORIZON_BRAIN_V9"


async def init_nova_db() -> None:
    from app.nova.ai_postmortem import _connect_ai_table_sync
    from app.nova.config_state import get_nova_config_sync
    from app.nova.ledger import _connect_ledger_sync
    from app.nova.paper_learning import _connect_paper_outcomes_sync

    def _boot() -> None:
        get_nova_config_sync()
        conn = _connect_ledger_sync()
        conn.close()
        ai_conn = _connect_ai_table_sync()
        ai_conn.close()
        p_conn = _connect_paper_outcomes_sync()
        p_conn.close()

    await asyncio.to_thread(_boot)


__all__ = ["NOVA_ENGINE_ID", "NOVA_ENGINE_VERSION", "init_nova_db"]
