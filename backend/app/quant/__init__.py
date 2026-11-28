"""Institutional Quant v9 Alpha, Hurst/ER Regime Routing, Qlib Factors & Quarter-Kelly EV Gate."""

from app.quant.alpha_v9 import (
    EV_MIN_GATE_R,
    QUANT_REGIME_LABELS_TR,
    QUANT_V9_FEATURE_NAMES,
    QuantRegimeType,
    compute_causal_quant_v9_arrays,
    compute_hurst_and_er_scalar,
    compute_qlib20_vector_at,
    evaluate_ev_and_quarter_kelly,
    evaluate_primary_alpha_v9_at,
    row_to_qlib20_vector,
)

__all__ = [
    "EV_MIN_GATE_R",
    "QUANT_REGIME_LABELS_TR",
    "QUANT_V9_FEATURE_NAMES",
    "QuantRegimeType",
    "compute_causal_quant_v9_arrays",
    "compute_hurst_and_er_scalar",
    "compute_qlib20_vector_at",
    "evaluate_ev_and_quarter_kelly",
    "evaluate_primary_alpha_v9_at",
    "row_to_qlib20_vector",
]
