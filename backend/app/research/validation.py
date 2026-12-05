"""
Statistical validation toolkit (pure functions, no I/O) for the strategy research and the evolution audit.

  * risk/return:  sharpe, sortino, max_drawdown, calmar, profit_factor
  * uncertainty:  block_bootstrap_ci (keeps serial dependence), mc_drawdown (trade-order permutation)
  * multiple testing:  deflated_sharpe (Bailey & Lopez de Prado 2014), pbo_cscv (Bailey et al. 2017,
                       combinatorially symmetric cross-validation)

Returns are per-period numbers (daily R, or per-trade R). Nothing here looks at prices or dates.
"""

from __future__ import annotations

from itertools import combinations
import math
from typing import Callable, Optional, Sequence

import numpy as np

EULER_GAMMA = 0.5772156649015329


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """Inverse standard normal (Acklam's rational approximation, |error| < 1.2e-9)."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0, 1)")
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02, 1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02, 6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00, -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00]
    lo, hi = 0.02425, 1 - 0.02425
    if p < lo:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    if p > hi:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)


# ----------------------------------------------------------------------------- risk / return
def sharpe(r: Sequence[float], periods_per_year: float = 365.0) -> float:
    x = np.asarray(r, dtype=float)
    if len(x) < 2 or x.std(ddof=1) == 0:
        return 0.0
    return float(x.mean() / x.std(ddof=1) * math.sqrt(periods_per_year))


def sortino(r: Sequence[float], periods_per_year: float = 365.0) -> float:
    x = np.asarray(r, dtype=float)
    down = x[x < 0]
    if len(x) < 2 or len(down) == 0:
        return 0.0
    dd = math.sqrt(float((down ** 2).sum()) / len(x))
    return float(x.mean() / dd * math.sqrt(periods_per_year)) if dd > 0 else 0.0


def max_drawdown(r: Sequence[float]) -> float:
    """Largest peak-to-trough fall of the cumulative sum (in the units of r, e.g. R)."""
    x = np.asarray(r, dtype=float)
    if len(x) == 0:
        return 0.0
    eq = np.cumsum(x)
    peak = np.maximum.accumulate(np.r_[0.0, eq])[1:]
    return float(np.max(peak - eq))


def calmar(r: Sequence[float]) -> float:
    dd = max_drawdown(r)
    return float(np.sum(r) / dd) if dd > 0 else float("inf") if np.sum(r) > 0 else 0.0


def profit_factor(r: Sequence[float]) -> float:
    x = np.asarray(r, dtype=float)
    gl = -x[x < 0].sum()
    return float(x[x > 0].sum() / gl) if gl > 0 else float("inf") if (x > 0).any() else 0.0


# ----------------------------------------------------------------------------- uncertainty
def block_bootstrap_ci(
    r: Sequence[float], stat: Callable[[np.ndarray], float] = np.mean, block: int = 20, n_boot: int = 2000,
    alpha: float = 0.05, seed: int = 7,
) -> tuple[float, float]:
    """Moving-block bootstrap confidence interval of `stat` (blocks keep runs of correlated trades together)."""
    x = np.asarray(r, dtype=float)
    n = len(x)
    if n == 0:
        return (float("nan"), float("nan"))
    block = max(1, min(block, n))
    rng = np.random.default_rng(seed)
    starts_max = n - block + 1
    k = int(math.ceil(n / block))
    vals = np.empty(n_boot)
    for i in range(n_boot):
        idx = (rng.integers(0, starts_max, size=k)[:, None] + np.arange(block)[None, :]).ravel()[:n]
        vals[i] = stat(x[idx])
    return (float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2)))


def mc_drawdown(r: Sequence[float], n_sims: int = 5000, seed: int = 11) -> dict[str, float]:
    """Max-drawdown distribution over random orderings of the same trades (the order luck in one backtest)."""
    x = np.asarray(r, dtype=float)
    if len(x) == 0:
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0, "actual": 0.0}
    rng = np.random.default_rng(seed)
    dds = np.array([max_drawdown(rng.permutation(x)) for _ in range(n_sims)])
    return {"p50": float(np.quantile(dds, 0.5)), "p95": float(np.quantile(dds, 0.95)), "p99": float(np.quantile(dds, 0.99)),
            "actual": max_drawdown(x)}


# ----------------------------------------------------------------------------- multiple testing
def expected_max_sharpe(n_trials: int, var_sr: float) -> float:
    """Expected maximum of n_trials Sharpe estimates under the null (true SR = 0), per period."""
    if n_trials <= 1:
        return 0.0
    sd = math.sqrt(max(var_sr, 0.0))
    return sd * ((1 - EULER_GAMMA) * _norm_ppf(1 - 1.0 / n_trials) + EULER_GAMMA * _norm_ppf(1 - 1.0 / (n_trials * math.e)))


def deflated_sharpe(r: Sequence[float], n_trials: int, var_sr_trials: Optional[float] = None) -> dict[str, float]:
    """Probability that the true (per-period) Sharpe exceeds the best Sharpe expected from n_trials unskilled
    tries, given the sample length, skew and kurtosis of r. var_sr_trials: variance of the per-period Sharpe
    across the trials; default = 1/T (the sampling variance of a zero-Sharpe series)."""
    x = np.asarray(r, dtype=float)
    t = len(x)
    if t < 3 or x.std(ddof=1) == 0:
        return {"dsr": 0.0, "sr": 0.0, "sr0": 0.0}
    sr = float(x.mean() / x.std(ddof=1))
    z = (x - x.mean()) / x.std(ddof=0)
    skew = float((z ** 3).mean())
    kurt = float((z ** 4).mean())
    var = var_sr_trials if var_sr_trials is not None else 1.0 / t
    sr0 = expected_max_sharpe(n_trials, var)
    den = math.sqrt(max(1e-12, 1 - skew * sr + (kurt - 1) / 4.0 * sr * sr))
    stat = (sr - sr0) * math.sqrt(t - 1) / den
    return {"dsr": _norm_cdf(stat), "sr": sr, "sr0": sr0, "skew": skew, "kurt": kurt, "t": t}


def pbo_cscv(m: np.ndarray, n_splits: int = 16, metric: Callable[[np.ndarray], float] | None = None) -> dict[str, float]:
    """Probability of Backtest Overfitting by CSCV. m: T x N matrix (rows = periods, columns = configurations).
    The rows are cut into n_splits blocks; every half/half combination picks the in-sample best configuration
    and records its out-of-sample rank. PBO = share of combinations where that rank is below the median."""
    metric = metric or (lambda a: float(a.mean() / a.std(ddof=1)) if len(a) > 1 and a.std(ddof=1) > 0 else 0.0)
    t, n = m.shape
    if n < 2 or t < n_splits * 2:
        return {"pbo": float("nan"), "combinations": 0}
    blocks = np.array_split(np.arange(t), n_splits)
    logits = []
    for ins in combinations(range(n_splits), n_splits // 2):
        is_idx = np.concatenate([blocks[i] for i in ins])
        oos_idx = np.concatenate([blocks[i] for i in range(n_splits) if i not in ins])
        is_perf = np.array([metric(m[is_idx, j]) for j in range(n)])
        oos_perf = np.array([metric(m[oos_idx, j]) for j in range(n)])
        best = int(np.argmax(is_perf))
        rank = (oos_perf < oos_perf[best]).sum() + 0.5 * ((oos_perf == oos_perf[best]).sum() - 1)
        w = (rank + 1) / (n + 1)
        logits.append(math.log(w / (1 - w)))
    lg = np.array(logits)
    return {"pbo": float((lg <= 0).mean()), "combinations": len(lg), "median_logit": float(np.median(lg))}
