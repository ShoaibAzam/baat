"""Statistics for judging backtests honestly.

Sharpe ratios here are per period (e.g. per day), not annualised, because
the formulas below are written that way. Annualise only for display.

- ``probabilistic_sharpe``: probability that the true Sharpe is above a
  benchmark, given the sample length, skew and fat tails of the returns
  (Bailey & Lopez de Prado, 2012).
- ``deflated_sharpe``: the same, but the benchmark is the Sharpe you'd
  expect from the best of ``n_trials`` attempts by luck alone (Bailey &
  Lopez de Prado, 2014). A value above 0.95 is roughly "significant at 5%
  after accounting for how many things were tried".
"""

import math

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

EULER_GAMMA = 0.5772156649015329


def sharpe(returns: pd.Series | np.ndarray) -> float:
    """Mean over standard deviation of per-period returns (not annualised)."""
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    if len(r) < 2:
        return math.nan
    sd = r.std(ddof=1)
    return float(r.mean() / sd) if sd > 0 else math.nan


def probabilistic_sharpe(sr: float, n_obs: int, skewness: float = 0.0, kurt: float = 3.0,
                         sr_benchmark: float = 0.0) -> float:
    """P(true Sharpe > ``sr_benchmark``). ``kurt`` is plain (not excess) kurtosis; normal = 3."""
    if not all(map(math.isfinite, (sr, skewness, kurt))) or n_obs < 2:
        return math.nan
    denom = 1 - skewness * sr + (kurt - 1) / 4 * sr ** 2
    if denom <= 0:
        return math.nan
    return float(norm.cdf((sr - sr_benchmark) * math.sqrt(n_obs - 1) / math.sqrt(denom)))


def expected_max_sharpe(sr_variance: float, n_trials: int) -> float:
    """Sharpe the best of ``n_trials`` unskilled strategies would show, on average."""
    if n_trials <= 1 or sr_variance <= 0:
        return 0.0
    n = n_trials
    return float(math.sqrt(sr_variance) * (
        (1 - EULER_GAMMA) * norm.ppf(1 - 1 / n) + EULER_GAMMA * norm.ppf(1 - 1 / (n * math.e))
    ))


def deflated_sharpe(returns, n_trials: int, sr_variance: float) -> dict:
    """Deflated Sharpe Ratio for one strategy's per-period returns.

    ``sr_variance`` is the variance of the (per-period) Sharpe ratios across
    all the trials; ``n_trials`` is how many were tried in total.
    Returns sharpe, psr (vs 0), sr_benchmark (expected best-of-N by luck) and dsr.
    """
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    sr = sharpe(r)
    if not math.isfinite(sr):
        return {"sharpe": math.nan, "psr": math.nan, "sr_benchmark": math.nan, "dsr": math.nan}
    sk = float(skew(r, bias=False)) if len(r) > 2 else 0.0
    ku = float(kurtosis(r, fisher=False, bias=False)) if len(r) > 3 else 3.0
    bench = expected_max_sharpe(sr_variance, n_trials)
    return {
        "sharpe": sr,
        "psr": probabilistic_sharpe(sr, len(r), sk, ku, 0.0),
        "sr_benchmark": bench,
        "dsr": probabilistic_sharpe(sr, len(r), sk, ku, bench),
    }
