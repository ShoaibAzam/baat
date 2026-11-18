"""The causal S/R functions must never use information from after candle t."""

import numpy as np
import pandas as pd
import pytest

from baat.levels import confirmed_pivots, detect_pivots, levels_as_of, rolling_levels
from tests.conftest import make_candles

ORDER = 8
LOOKBACK = 300


@pytest.fixture(scope="module")
def df():
    return make_candles(n=1200, freq="1h", seed=7)


def scramble_after(df: pd.DataFrame, pos: int, seed: int = 1) -> pd.DataFrame:
    """Replace every candle after ``pos`` with wildly different (but valid) candles."""
    out = df.copy()
    future = make_candles(n=len(df) - pos - 1, freq="1h", seed=seed)
    scale = 3.0
    for c in ["open", "high", "low", "close"]:
        out.iloc[pos + 1:, out.columns.get_loc(c)] = future[c].to_numpy() * scale
    return out


# --- pivots -------------------------------------------------------------------

def test_confirmation_lag_and_edges(df):
    p = confirmed_pivots(df, ORDER)
    assert (p["confirmed_index"] == p["index"] + ORDER).all()
    assert p["index"].min() >= ORDER
    assert p["index"].max() <= len(df) - 1 - ORDER
    assert (p["confirmed_at"] == df.index[p["confirmed_index"]]).all()
    assert p["confirmed_index"].is_monotonic_increasing


def test_same_pivots_as_detect_pivots_away_from_edges(df):
    hi, lo = detect_pivots(df, ORDER)
    interior = lambda a: set(a[(a >= ORDER) & (a <= len(df) - 1 - ORDER)])
    p = confirmed_pivots(df, ORDER)
    assert set(p.loc[p["type"] == "high", "index"]) == interior(hi)
    assert set(p.loc[p["type"] == "low", "index"]) == interior(lo)


def test_pivot_appears_exactly_when_confirmed(df):
    p = confirmed_pivots(df, ORDER).iloc[5]
    i = int(p["index"])
    before = confirmed_pivots(df.iloc[: i + ORDER], ORDER)    # one candle short
    after = confirmed_pivots(df.iloc[: i + ORDER + 1], ORDER)
    assert i not in set(before["index"])
    assert i in set(after["index"])


def test_swing_measures_the_pivot_window(df):
    p = confirmed_pivots(df, ORDER)
    row = p[p["type"] == "high"].iloc[0]
    i = int(row["index"])
    window = df.iloc[i - ORDER: i + ORDER + 1]
    assert row["swing"] == pytest.approx(row["price"] - window["low"].min())


# --- no look-ahead --------------------------------------------------------------

@pytest.mark.parametrize("pos", [40, 333, 700, 1150])
def test_future_candles_do_not_change_levels(df, pos):
    t = df.index[pos]
    base, tol = levels_as_of(df, t, lookback=LOOKBACK)
    changed, tol2 = levels_as_of(scramble_after(df, pos), t, lookback=LOOKBACK)
    truncated, tol3 = levels_as_of(df.iloc[: pos + 1], t, lookback=LOOKBACK)
    assert tol == tol2 == tol3
    pd.testing.assert_frame_equal(base, changed)
    pd.testing.assert_frame_equal(base, truncated)


def test_future_candles_do_not_change_rolling_levels(df):
    pos = 800
    a = rolling_levels(df, lookback=LOOKBACK, top=None)
    b = rolling_levels(scramble_after(df, pos), lookback=LOOKBACK, top=None)
    cut = df.index[pos]
    pd.testing.assert_frame_equal(
        a[a["asof"] <= cut].reset_index(drop=True), b[b["asof"] <= cut].reset_index(drop=True)
    )
    # and the scrambled future really does change later levels
    assert not a[a["asof"] > cut].reset_index(drop=True).equals(b[b["asof"] > cut].reset_index(drop=True))


def test_timestamp_between_candles_uses_last_closed_candle(df):
    t = df.index[500]
    a, _ = levels_as_of(df, t, lookback=LOOKBACK)
    b, _ = levels_as_of(df, t + pd.Timedelta("30min"), lookback=LOOKBACK)
    pd.testing.assert_frame_equal(a, b)


# --- rolling == as-of ---------------------------------------------------------------

@pytest.mark.parametrize("pos", [30, 299, 300, 640, 1199])
def test_rolling_matches_levels_as_of(df, pos):
    roll = rolling_levels(df, lookback=LOOKBACK, top=None)
    t = df.index[pos]
    expected, tol = levels_as_of(df, t, lookback=LOOKBACK)
    got = roll[roll["asof"] == t]
    assert (got["tolerance"] == tol).all()
    pd.testing.assert_frame_equal(
        got.drop(columns=["asof", "tolerance"]).reset_index(drop=True),
        expected[got.columns.drop(["asof", "tolerance"])],
        check_dtype=False,
    )


def test_rolling_top_every_and_start(df):
    roll = rolling_levels(df, lookback=LOOKBACK, top=3, every=10, start=df.index[600])
    asofs = roll["asof"].unique()
    assert asofs.min() == df.index[600]
    assert (np.diff(df.index.get_indexer(asofs)) == 10).all()
    assert roll["rank"].max() <= 3


def test_no_levels_before_first_confirmed_pivot(df):
    first_conf = int(confirmed_pivots(df, ORDER)["confirmed_index"].min())
    roll = rolling_levels(df, lookback=LOOKBACK)
    assert roll["asof"].min() == df.index[first_conf]
    lv, _ = levels_as_of(df, df.index[first_conf - 1], lookback=LOOKBACK)
    assert lv.empty
