"""
Authoritative Single Source of Truth (`SSOT`) Version Module for QUANTUM EDGE.

CRITICAL ARCHITECTURAL CONTRACT:
  1. `ENGINE_VERSION` (`"v11.0"`) is defined ONLY here in the backend and hydrated everywhere dynamically.
  2. NEVER concatenate `generation` onto `ENGINE_VERSION` as a decimal (e.g., FORBID `f"{ENGINE_VERSION}.{gen}"`).
  3. Always format version and AI learning cycle separately via `format_engine_cycle_label_tr(generation)`:
       `Motor: v11.0 · Eğitim Turu: #9`
"""

from __future__ import annotations

from typing import Any

ENGINE_VERSION: str = "v11.2"
ENGINE_VERSION_MAJOR: int = 11
ENGINE_CODENAME: str = "Kurumsal Quant"
ENGINE_ARCH: str = "QUANT_V11_ORDERFLOW_SMC_META"


def normalize_generation_num(generation: int | float | str | None) -> int:
    try:
        return max(1, int(float(generation or 1)))
    except (TypeError, ValueError):
        return 1


def format_engine_cycle_label_tr(generation: int | float | str | None = 1) -> str:
    """Formats unified version + AI learning cycle unambiguously (`Motor: v11.0 · Eğitim Turu: #N`)."""
    gen = normalize_generation_num(generation)
    return f"Motor: {ENGINE_VERSION} · Eğitim Turu: #{gen}"


def make_backtest_job_id(short_id: str) -> str:
    """Generates dynamic version-tagged backtest job ID (`bt-v11_0-<short_id>`)."""
    safe_ver = ENGINE_VERSION.replace(".", "_")
    return f"bt-{safe_ver}-{short_id}"


def build_system_version_payload(generation: int | float | str | None = 1) -> dict[str, Any]:
    gen = normalize_generation_num(generation)
    return {
        "version": ENGINE_VERSION,
        "engine_version": ENGINE_VERSION,
        "brain_version": ENGINE_VERSION_MAJOR,
        "codename": ENGINE_CODENAME,
        "engine_arch": ENGINE_ARCH,
        "generation": gen,
        "brain_generation": gen,
        "brain_generation_label": format_engine_cycle_label_tr(gen),
        "display_badge_tr": format_engine_cycle_label_tr(gen),
    }
