"""
NOVA (`NOVA_ADAPTIVE_V2`) — Dynamic 50-Strategy Self-Adapting Multi-Timeframe (15m · 30m · 1h · 4h) Signal System.
"""

from __future__ import annotations

import asyncio

NOVA_ENGINE_ID: str = "NOVA"
NOVA_ENGINE_VERSION: str = "NOVA_ADAPTIVE_V2"


async def init_nova_db() -> None:
    from app.nova.config_state import get_nova_config_sync
    from app.nova.ledger import _connect_ledger_sync

    def _boot() -> None:
        get_nova_config_sync()
        conn = _connect_ledger_sync()
        conn.close()

    await asyncio.to_thread(_boot)


__all__ = ["NOVA_ENGINE_ID", "NOVA_ENGINE_VERSION", "init_nova_db"]
