"""Core Single-Source-of-Truth (`SSOT`) constants & utilities for Quantum Edge."""

from app.core.version import (
    ENGINE_ARCH,
    ENGINE_CODENAME,
    ENGINE_VERSION,
    ENGINE_VERSION_MAJOR,
    build_system_version_payload,
    format_engine_cycle_label_tr,
    make_backtest_job_id,
)

__all__ = [
    "ENGINE_ARCH",
    "ENGINE_CODENAME",
    "ENGINE_VERSION",
    "ENGINE_VERSION_MAJOR",
    "build_system_version_payload",
    "format_engine_cycle_label_tr",
    "make_backtest_job_id",
]
