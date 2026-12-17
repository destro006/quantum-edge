"""
NOVA (`NOVA_DUAL_WAVE_V3`) — Bidirectional (`5 AL + 5 SAT`) Responsive Wave-Aligned & Self-Adapting Signal System.
"""

from __future__ import annotations

import asyncio

NOVA_ENGINE_ID: str = "NOVA"
NOVA_ENGINE_VERSION: str = "NOVA_DUAL_WAVE_V3"


async def init_nova_db() -> None:
    from app.nova.config_state import get_nova_config_sync
    from app.nova.ledger import _connect_ledger_sync

    def _boot() -> None:
        get_nova_config_sync()
        conn = _connect_ledger_sync()
        conn.close()

    await asyncio.to_thread(_boot)


__all__ = ["NOVA_ENGINE_ID", "NOVA_ENGINE_VERSION", "init_nova_db"]
