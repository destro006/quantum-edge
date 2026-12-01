"""The reported holdout must not be used to choose the meta filter threshold."""

import numpy as np

from app.brain.triple_barrier import fit_purged_embargo_meta_labeler


def test_holdout_labels_do_not_choose_meta_threshold() -> None:
    rng = np.random.default_rng(714)
    rows = []
    for idx in range(160):
        signal = float(rng.normal())
        won = signal + float(rng.normal(scale=0.4)) > 0
        rows.append(
            {
                "symbol": "XAUUSD",
                "entry_idx": idx * 4,
                "exit_idx": idx * 4 + 2,
                "entry_time": 1_730_000_000 + idx * 3600,
                "pnl_r": 1.8 if won else -1.0,
                "features": {"hurst_proxy": signal, "kaufman_er_20": signal * 0.2},
            }
        )

    baseline = fit_purged_embargo_meta_labeler(rows)
    changed = [dict(row) for row in rows]
    for row in changed[-40:]:
        row["pnl_r"] = -1.0 if row["pnl_r"] > 0 else 1.8
    flipped = fit_purged_embargo_meta_labeler(changed)

    assert baseline["optimal_ev_threshold"] == flipped["optimal_ev_threshold"]
    assert baseline["selected_keep_ratio_oos"] == flipped["selected_keep_ratio_oos"]
    assert baseline["oos_raw_expectancy_r"] != flipped["oos_raw_expectancy_r"]
