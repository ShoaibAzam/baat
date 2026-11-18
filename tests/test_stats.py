import math

import numpy as np
import pytest
from scipy.stats import norm

from baat.experiments.stats import (
    deflated_sharpe, expected_max_sharpe, probabilistic_sharpe, sharpe,
)


def test_sharpe():
    r = np.array([0.01, -0.02, 0.03, 0.0])
    assert sharpe(r) == pytest.approx(r.mean() / r.std(ddof=1))
    assert math.isnan(sharpe([0.01]))


def test_psr_normal_case_by_hand():
    # normal returns (skew 0, kurt 3): z = SR * sqrt(T-1) / sqrt(1 + SR^2 / 2)
    sr, T = 0.1, 250
    z = sr * math.sqrt(T - 1) / math.sqrt(1 + sr ** 2 / 2)
    assert probabilistic_sharpe(sr, T) == pytest.approx(norm.cdf(z))


def test_fat_tails_and_negative_skew_lower_confidence():
    base = probabilistic_sharpe(0.1, 250)
    assert probabilistic_sharpe(0.1, 250, skewness=-1.0, kurt=8.0) < base


def test_expected_max_sharpe_grows_with_trials():
    v = 0.01
    assert expected_max_sharpe(v, 1) == 0.0
    vals = [expected_max_sharpe(v, n) for n in (2, 10, 100, 1000)]
    assert all(a < b for a, b in zip(vals, vals[1:]))
    n = 100
    expected = math.sqrt(v) * ((1 - 0.5772156649) * norm.ppf(1 - 1 / n)
                               + 0.5772156649 * norm.ppf(1 - 1 / (n * math.e)))
    assert expected_max_sharpe(v, n) == pytest.approx(expected)


def test_deflated_sharpe_falls_as_trials_rise():
    rng = np.random.default_rng(0)
    r = rng.normal(0.002, 0.02, 500)
    one = deflated_sharpe(r, n_trials=1, sr_variance=0.002)
    many = deflated_sharpe(r, n_trials=500, sr_variance=0.002)
    assert one["dsr"] == pytest.approx(one["psr"])
    assert many["dsr"] < one["dsr"]
    assert many["sr_benchmark"] > 0


def test_luck_is_not_significant():
    # best of 200 random strategies: its DSR should not look significant
    rng = np.random.default_rng(1)
    trials = rng.normal(0, 0.02, size=(200, 250))
    srs = np.array([sharpe(t) for t in trials])
    best = trials[srs.argmax()]
    res = deflated_sharpe(best, n_trials=200, sr_variance=srs.var(ddof=1))
    assert res["psr"] > 0.9          # looks great on its own...
    assert res["dsr"] < 0.95         # ...but not after accounting for 200 tries
