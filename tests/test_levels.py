"""Pins baat.levels to the output of the original v2_pdta.py functions.

Fixtures in tests/fixtures/sr_* were produced by running the original
functions on the reference data. If you change the S/R logic on purpose,
regenerate them and say so in the commit.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from baat.data import load_ohlcv
from baat.levels import build_sr_levels, cluster_levels, detect_pivots, rank_pivots
from tests.test_reference import pytestmark  # noqa: F401  (skip without reference data)

FIX = Path(__file__).parent / "fixtures"
CASES = {
    "btc_1h_2025-09": ("1h", "2025-09-01", "2025-10-01"),
    "btc_4h_train": ("4h", "2025-02-01", "2025-10-01"),
}


@pytest.mark.parametrize("case", CASES)
def test_levels_match_original(case):
    tf, start, end = CASES[case]
    df = load_ohlcv("BTCUSDT", tf, start=start, end=end)
    expected = pd.read_parquet(FIX / f"sr_{case}_levels.parquet")
    levels, tol = build_sr_levels(df)
    assert tol == pytest.approx(expected["tolerance"].iloc[0], rel=1e-12)
    pd.testing.assert_frame_equal(
        levels, expected.drop(columns="tolerance"), check_dtype=False, rtol=1e-12
    )


@pytest.mark.parametrize("case", CASES)
def test_ranked_pivots_match_original(case):
    tf, start, end = CASES[case]
    df = load_ohlcv("BTCUSDT", tf, start=start, end=end)
    expected = pd.read_parquet(FIX / f"sr_{case}_pivots.parquet")
    pd.testing.assert_frame_equal(rank_pivots(df, order=8), expected, check_dtype=False, rtol=1e-12)


def test_detect_pivots_simple():
    idx = pd.date_range("2025-01-01", periods=7, freq="1h", tz="UTC")
    df = pd.DataFrame({"high": [1, 2, 5, 2, 1, 2, 3], "low": [0, 1, 4, 1, -1, 1, 2]}, index=idx)
    hi, lo = detect_pivots(df, order=2)
    assert 2 in hi
    assert 4 in lo


def test_cluster_levels():
    assert cluster_levels(np.array([]), 1.0) == []
    clusters = cluster_levels(np.array([10.0, 10.5, 20.0, 9.8]), tolerance=1.0)
    assert [len(c) for c in clusters] == [3, 1]
