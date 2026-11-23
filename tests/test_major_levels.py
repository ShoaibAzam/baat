import numpy as np
import pandas as pd
import pytest

from baat.levels.major import major_levels, nearest_levels
from baat.signals import FeatureCache, LIBRARY
from baat.signals.conditions import in_range, major_resistance, major_support, rejected_major, room_to_major
from tests.conftest import make_candles


@pytest.fixture(scope="module")
def h1():
    return make_candles(n=24 * 450, freq="1h", seed=31)


def test_nearest_levels():
    idx = pd.RangeIndex(3)
    lv = pd.DataFrame({"a": [10.0, 10, np.nan], "b": [20.0, 20, np.nan], "c": [15.0, np.nan, np.nan]}, index=idx)
    below, above = nearest_levels(lv, pd.Series([16.0, 25.0, 5.0], index=idx))
    assert below.iloc[0] == 15 and above.iloc[0] == 20
    assert below.iloc[1] == 20 and np.isnan(above.iloc[1])
    assert np.isnan(below.iloc[2]) and np.isnan(above.iloc[2])


def test_major_levels_columns_and_causality():
    d = make_candles(n=500, freq="1D", seed=5)
    m = major_levels(d, lookback=200, top=4)
    assert {"lvl_1", "lvl_4", "prev_w_high", "prev_m_low"} <= set(m.columns)
    pos = 400
    scrambled = d.copy()
    scrambled.iloc[pos + 1:, :4] = scrambled.iloc[pos + 1:, :4].to_numpy()[::-1]
    pd.testing.assert_frame_equal(m.iloc[: pos + 1], major_levels(scrambled, lookback=200, top=4).iloc[: pos + 1])


def test_support_below_resistance_above_current_close(h1):
    c = FeatureCache(h1)
    s, r = major_support().evaluate(c), major_resistance().evaluate(c)
    assert ((s <= h1["close"]) | s.isna()).all() and ((r > h1["close"]) | r.isna()).all()
    assert s.notna().mean() > 0.5 and r.notna().mean() > 0.5


def test_room_and_range_conditions(h1):
    c = FeatureCache(h1)
    room1, room3 = room_to_major("long", 1.0).evaluate(c), room_to_major("long", 3.0).evaluate(c)
    assert (room3 <= room1).all()                         # more room required -> fewer candles qualify
    wide = in_range(max_er=1.0, min_width_atr=0.0, max_width_atr=1e9).evaluate(c)
    tight = in_range().evaluate(c)
    assert (tight <= wide).all() and tight.any()
    rej = rejected_major("long").evaluate(c)
    assert (h1["close"][rej] > h1["open"][rej]).all()


def test_range_trade_and_sr_aware_trend_have_no_look_ahead(h1):
    pos = len(h1) - 24 * 60
    scrambled = h1.copy()
    scrambled.iloc[pos + 1:, :4] = scrambled.iloc[pos + 1:, :4].to_numpy()[::-1]
    for s in (LIBRARY["range_trade"](), LIBRARY["trend_finalist"](system="ema100_room")):
        a, b = s.signals(h1), s.signals(scrambled)
        pd.testing.assert_frame_equal(a.iloc[: pos + 1], b.iloc[: pos + 1])
    sig = LIBRARY["range_trade"]().signals(h1)
    assert sig["long_entry"].any() and sig["short_entry"].any()
    assert (sig.loc[sig["long_entry"], "long_stop_level"] < sig.loc[sig["long_entry"], "long_target_level"]).all()
