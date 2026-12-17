"""
APEX (`APEX_TRUTH_V2`) Isolated, Toggleable Zero-Hallucination Dual-Book Signal & Market-Regime Engine.
"""

from __future__ import annotations

from app.apex.config_state import (
    get_apex_config,
    is_apex_enabled_fast,
    load_apex_config_sync,
    reset_apex_config_cache_for_tests,
    resolve_apex_db_path,
    update_apex_config,
    update_apex_config_sync,
)
from app.apex.ledger import init_apex_db, init_apex_db_sync
from app.apex.router import (
    APEX_ENGINE_ID,
    APEX_ENGINE_VERSION,
    background_apex_loop,
    build_apex_state_payload,
    clear_apex_runtime_caches,
    evaluate_apex_for_symbol,
    load_apex_registry_sync,
    router as apex_router,
)

__all__ = [
    "APEX_ENGINE_ID",
    "APEX_ENGINE_VERSION",
    "apex_router",
    "background_apex_loop",
    "build_apex_state_payload",
    "clear_apex_runtime_caches",
    "evaluate_apex_for_symbol",
    "get_apex_config",
    "init_apex_db",
    "init_apex_db_sync",
    "is_apex_enabled_fast",
    "load_apex_config_sync",
    "load_apex_registry_sync",
    "reset_apex_config_cache_for_tests",
    "resolve_apex_db_path",
    "update_apex_config",
    "update_apex_config_sync",
]
