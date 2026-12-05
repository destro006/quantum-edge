"""Statistical validation toolkit: each function on cases with a known answer."""

from __future__ import annotations

import math

import numpy as np
import pytest

from app.research import validation as V


def test_risk_return_basics() -> None:
    r = [1.0, -0.5, 2.0, -1.0, 0.5]
    assert V.max_drawdown(r) == pytest.approx(1.0)  # 2.5 -> 1.5
    assert V.profit_factor(r) == pytest.approx(3.5 / 1.5)
    assert V.calmar(r) == pytest.approx(2.0 / 1.0)
    assert V.sharpe([0.1] * 10) == 0.0  # no variance
    assert V.sortino([0.1, 0.2]) == 0.0  # no losing period
    assert V.max_drawdown([]) == 0.0


def test_norm_ppf_matches_known_quantiles() -> None:
    for p, z in ((0.5, 0.0), (0.975, 1.959964), (0.01, -2.326348), (0.999, 3.090232)):
        assert V._norm_ppf(p) == pytest.approx(z, abs=1e-5)


def test_bootstrap_ci_covers_the_true_mean() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(0.2, 1.0, 2000)
    lo, hi = V.block_bootstrap_ci(x, block=10, n_boot=500)
    assert lo < 0.2 < hi and hi - lo < 0.2


def test_mc_drawdown_brackets_the_actual_order() -> None:
    x = np.r_[np.full(50, 1.0), np.full(20, -1.0)]  # all losses at the end: a large actual drawdown
    mc = V.mc_drawdown(x, n_sims=500)
    # the actual order is the worst possible one: random orders are milder, and none can be worse
    assert mc["actual"] == 20.0 and mc["p50"] < mc["actual"] and mc["p99"] <= 20.0


def test_deflated_sharpe_penalises_many_trials() -> None:
    rng = np.random.default_rng(3)
    x = rng.normal(0.05, 1.0, 1000)  # true per-period SR 0.05
    one = V.deflated_sharpe(x, n_trials=1)["dsr"]
    many = V.deflated_sharpe(x, n_trials=100_000)["dsr"]
    assert one > 0.8 and many < one
    # pure noise selected from many trials is not significant
    noise = rng.normal(0.0, 1.0, 1000)
    assert V.deflated_sharpe(noise, n_trials=1000)["dsr"] < 0.5


def test_expected_max_sharpe_grows_with_trials() -> None:
    v = 1.0 / 1000
    assert V.expected_max_sharpe(1, v) == 0.0
    assert 0 < V.expected_max_sharpe(10, v) < V.expected_max_sharpe(10_000, v)


def test_pbo_detects_pure_noise_and_a_real_edge() -> None:
    rng = np.random.default_rng(5)
    noise = rng.normal(0, 1, (640, 20))
    assert V.pbo_cscv(noise, n_splits=8)["pbo"] > 0.3  # picking the best of noise does not carry over
    edge = noise.copy()
    edge[:, 0] += 0.5  # one configuration is genuinely better everywhere
    assert V.pbo_cscv(edge, n_splits=8)["pbo"] < 0.05
    assert math.isnan(V.pbo_cscv(noise[:, :1])["pbo"])
