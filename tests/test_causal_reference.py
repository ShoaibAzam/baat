"""No-look-ahead check on the real reference data (1h, Aug-Sep 2025)."""

import pandas as pd

from baat.data import load_ohlcv
from baat.levels import levels_as_of, rolling_levels
from tests.test_reference import pytestmark  # noqa: F401  (skip without reference data)


def test_reference_rolling_matches_as_of_and_ignores_future():
    df = load_ohlcv("BTCUSDT", "1h", start="2025-08-01", end="2025-10-01")
    cut = pd.Timestamp("2025-09-15 12:00", tz="UTC")
    roll = rolling_levels(df, top=None, start="2025-09-15")

    # Same answer as computing from scratch with only the past available.
    past_only = df[df.index <= cut]
    expected, tol = levels_as_of(past_only, cut)
    got = roll[roll["asof"] == cut]
    assert (got["tolerance"] == tol).all()
    pd.testing.assert_series_equal(
        got["price"].reset_index(drop=True), expected["price"], check_names=False
    )

    # Rolling levels up to the cut are unaffected by what comes after it.
    roll_cut = rolling_levels(past_only, top=None, start="2025-09-15")
    pd.testing.assert_frame_equal(
        roll[roll["asof"] <= cut].reset_index(drop=True), roll_cut.reset_index(drop=True)
    )
