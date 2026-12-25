# Frozen verbatim from commit 1d31f59 (Anti-Gravity V6) for the XAUUSD fallback engine; only import paths
# were rewritten to this package. DO NOT EDIT: the V12 Gold tournament proves this code reproduces V6.
"""
NOVA (`NOVA_CORTEX_V5`) — Independent Multi-Timeframe (`1m · 5m · 10m · 15m · 30m · 1h · 4h`),
XAUUSD Microstructure-Specialized, Top 10 Crypto Sector-Regime & Self-Learning `MAE_R / MFE_R` AI Signal System.
"""

from __future__ import annotations

import asyncio

NOVA_ENGINE_ID: str = "NOVA"
NOVA_ENGINE_VERSION: str = "NOVA_CORTEX_V5"


async def init_nova_db() -> None:
    from app.nova.gold_v6.ai_postmortem import _connect_ai_table_sync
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
