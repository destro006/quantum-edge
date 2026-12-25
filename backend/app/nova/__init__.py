"""
NOVA (`NOVA_PAIR_TF_DNA_V7`) — Independent Multi-Timeframe (`1m · 5m · 10m · 15m · 30m · 1h · 4h`),
XAUUSD Microstructure-Specialized, Top 10 Crypto Sector-Regime & Self-Learning `MAE_R / MFE_R` AI Signal System.
"""

from __future__ import annotations

import asyncio

NOVA_ENGINE_ID: str = "NOVA"
# Pair x timeframe DNA councils (tools/nova_dna_v7_tournament.py). Every ledger row and paper outcome keeps the
# version that produced it (telemetry); a version change never deletes learning memory (ledger.py).
NOVA_ENGINE_VERSION: str = "NOVA_UNIFIED_HORIZON_BRAIN_V9"

# Versions whose resolved outcomes share the same R-multiple schema (entry / SL / TP1 / TP2 / realized_r) and
# specialist codes: their live-forward and paper outcomes stay usable learning evidence after an upgrade.
# The pre-V5 OMEGA / CORTEX_V4 schemas measured outcomes differently and remain excluded.
COMPATIBLE_ENGINE_VERSIONS: tuple[str, ...] = (
    "NOVA_CORTEX_V5",
    "NOVA_PAIR_TF_DNA_V7",
    "NOVA_STRUCTURAL_ALPHA_V8",
    "NOVA_UNIFIED_HORIZON_BRAIN_V9",
)


def compatible_versions(version: str | None = None) -> tuple[str, ...]:
    """The lineage `version` belongs to (itself first); an unknown version is only compatible with itself."""
    v = str(version or NOVA_ENGINE_VERSION)
    if v in COMPATIBLE_ENGINE_VERSIONS:
        return (v, *[x for x in COMPATIBLE_ENGINE_VERSIONS if x != v])
    return (v,)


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


__all__ = ["COMPATIBLE_ENGINE_VERSIONS", "NOVA_ENGINE_ID", "NOVA_ENGINE_VERSION", "compatible_versions", "init_nova_db"]
