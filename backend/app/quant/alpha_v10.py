"""
Unified Institutional Quant v10 (`Orderflow + SMC + Killzone + Closed-Bar + Calibrated Meta-Labeling`)
canonical import facade shared across all 8 Quantum Edge execution modules.
"""

from __future__ import annotations

from app.quant.alpha_v9 import (
    EV_MIN_GATE_R,
    NAN_SAFE_DERIVATIVE_FEATURES,
    QUANT_CODE_TO_REGIME,
    QUANT_ENGINE_VERSION,
    QUANT_REGIME_CODES,
    QUANT_REGIME_LABELS_TR,
    QUANT_V10_EXIT_PARAMS,
    QUANT_V10_FEATURE_NAMES,
    compute_causal_quant_v9_arrays as compute_causal_quant_v10_arrays,
    compute_hurst_and_er_scalar,
    compute_qlib20_vector_at as compute_qlib_v10_vector_at,
    compute_stop_distance_risk_sizing_usd,
    ensure_finite_matrix,
    ensure_finite_vector,
    evaluate_ev_and_quarter_kelly,
    evaluate_primary_alpha_v9_at as evaluate_primary_alpha_v10_at,
    evaluate_quant_v9_entry as _evaluate_quant_v9_entry,
    get_correlation_cluster,
    get_pool80_universe_telemetry,
    is_explicit_structural_trap,
    manage_quant_v9_open_position as manage_quant_v10_open_position,
    row_to_qlib20_vector as row_to_qlib_v10_vector,
)


def evaluate_quant_v10_entry(*args, **kwargs) -> dict:
    res = _evaluate_quant_v9_entry(*args, **kwargs)
    if isinstance(res, dict):
        res.setdefault("engine_version", QUANT_ENGINE_VERSION)
    return res

__all__ = [
    "EV_MIN_GATE_R",
    "NAN_SAFE_DERIVATIVE_FEATURES",
    "QUANT_CODE_TO_REGIME",
    "QUANT_ENGINE_VERSION",
    "QUANT_REGIME_CODES",
    "QUANT_REGIME_LABELS_TR",
    "QUANT_V10_EXIT_PARAMS",
    "QUANT_V10_FEATURE_NAMES",
    "compute_causal_quant_v10_arrays",
    "compute_hurst_and_er_scalar",
    "compute_qlib_v10_vector_at",
    "ensure_finite_matrix",
    "ensure_finite_vector",
    "evaluate_ev_and_quarter_kelly",
    "evaluate_primary_alpha_v10_at",
    "evaluate_quant_v10_entry",
    "get_pool80_universe_telemetry",
    "manage_quant_v10_open_position",
    "row_to_qlib_v10_vector",
]
