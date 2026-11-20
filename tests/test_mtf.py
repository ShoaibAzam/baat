"""Multi-timeframe features: closed higher candles only, aligned to the base candles."""

import numpy as np
import pandas as pd
import pytest

from baat.data import resample
from baat.indicators import compute
from baat.signals import FeatureCache, ind, pattern_signal, price, touched_support
from tests.conftest import make_candles


@pytest.fixture(scope="module")
def m15():
    return make_candles(n=4000, freq="15min", seed=40)


def test_higher_value_appears_on_last_base_candle_of_the_higher_candle(m15):
    c = FeatureCache(m15)
    got = ind("ema", length=10, tf="1h").evaluate(c)
    h1 = resample(m15, "1h")
    ema = compute(h1, "ema", length=10).iloc[:, 0]
    t = h1.index[30]                                          # 1h candle 07:30 + ... covers 4 base candles
    v = ema.loc[t]
    assert got.loc[t + pd.Timedelta("45min")] == pytest.approx(v)            # known at its last 15m candle
    assert got.loc[t + pd.Timedelta("30min")] == pytest.approx(ema.loc[t - pd.Timedelta("1h")])  # not before
    assert got.loc[t + pd.Timedelta("1h") + pd.Timedelta("30min")] == pytest.approx(v)  # held until next close


def test_price_from_higher_timeframe(m15):
    c = FeatureCache(m15)
    d_close = price("close", tf="4h").evaluate(c)
    h4 = resample(m15, "4h")
    t = h4.index[5]
    assert d_close.loc[t + pd.Timedelta("3h45min")] == pytest.approx(h4["close"].loc[t])
    assert d_close.loc[t + pd.Timedelta("3h45min")] == pytest.approx(m15["close"].loc[t + pd.Timedelta("3h45min")])


def test_lower_or_mismatched_timeframe_rejected(m15):
    with pytest.raises(ValueError):
        ind("ema", tf="5m").evaluate(FeatureCache(m15))


@pytest.mark.parametrize("feature", [
    lambda: ind("ema", length=20, tf="4h") > 0,
    lambda: ind("rsi", tf="1h") > 50,
    lambda: pattern_signal("converging", tf="1h", k_atr=2.0),
    lambda: touched_support(tf="1h", lookback=200),
])
def test_mtf_features_have_no_look_ahead(m15, feature):
    pos = 3000
    scrambled = m15.copy()
    scrambled.iloc[pos + 1:, :4] = scrambled.iloc[pos + 1:, :4].to_numpy()[::-1]
    a = feature().evaluate(FeatureCache(m15))
    b = feature().evaluate(FeatureCache(scrambled))
    pd.testing.assert_series_equal(a.iloc[: pos + 1], b.iloc[: pos + 1])


def test_label_shows_timeframe():
    assert ind("ema", length=50, tf="1d").label == "ema(length=50)@1d"


def test_same_timeframe_is_a_no_op(m15):
    c = FeatureCache(m15)
    a = ind("rsi", tf="15m").evaluate(c)
    b = ind("rsi").evaluate(c)
    pd.testing.assert_series_equal(a, b)


def test_mtf_confluence_strategy_has_no_look_ahead_and_trades_less(m15):
    from baat.signals import LIBRARY
    strat = LIBRARY["mtf_confluence"](setup_family="converging", setup_tf="1h", trend_tf="4h",
                                      momentum_tf="1h", k_atr=2.0)
    base = LIBRARY["pattern_breakout"](family="converging", k_atr=2.0)
    pos = 3000
    scrambled = m15.copy()
    scrambled.iloc[pos + 1:, :4] = scrambled.iloc[pos + 1:, :4].to_numpy()[::-1]
    a, b = strat.signals(m15), strat.signals(scrambled)
    pd.testing.assert_frame_equal(a.iloc[: pos + 1], b.iloc[: pos + 1])
    assert a["long_entry"].sum() + a["short_entry"].sum() <= \
        base.signals(m15)["long_entry"].sum() + base.signals(m15)["short_entry"].sum() * 10


def test_hold_carries_values_forward():
    from baat.signals.core import Feature
    idx = pd.date_range("2025-01-01", periods=6, freq="15min", tz="UTC")
    df = pd.DataFrame({"close": [1.0] * 6}, index=idx)
    f = Feature(lambda c: pd.Series([np.nan, 5.0, np.nan, np.nan, np.nan, np.nan], index=idx), "x").hold(2)
    out = f.evaluate(FeatureCache(df))
    assert list(out.iloc[1:5].fillna(-1)) == [5.0, 5.0, 5.0, -1]


def test_or_else_fills_gaps():
    from baat.signals.core import Feature
    idx = pd.date_range("2025-01-01", periods=4, freq="15min", tz="UTC")
    df = pd.DataFrame({"close": [1.0] * 4}, index=idx)
    a = Feature(lambda c: pd.Series([1.0, np.nan, np.nan, 4.0], index=idx), "a")
    b = Feature(lambda c: pd.Series([9.0, 2.0, np.nan, 9.0], index=idx), "b")
    out = a.or_else(b).evaluate(FeatureCache(df))
    assert list(out.fillna(-1)) == [1.0, 2.0, -1.0, 4.0]


def test_room_to_resistance(m15):
    from baat.signals import room_to_resistance, room_to_support
    c = FeatureCache(m15)
    near = compute(m15, "sr_nearest", lookback=500)
    a = compute(m15, "atr").iloc[:, 0]
    room = (near["sr_resistance"] - m15["close"]) / a
    got = room_to_resistance(2.0, lookback=500).evaluate(c)
    assert got.equals(room.isna() | (room >= 2.0))
    assert 0 < got.mean() < 1
    # higher-timeframe version has no look-ahead
    pos = 3000
    scrambled = m15.copy()
    scrambled.iloc[pos + 1:, :4] = scrambled.iloc[pos + 1:, :4].to_numpy()[::-1]
    f = lambda: room_to_support(2.0, tf="1h", lookback=200)
    pd.testing.assert_series_equal(f().evaluate(FeatureCache(m15)).iloc[: pos + 1],
                                   f().evaluate(FeatureCache(scrambled)).iloc[: pos + 1])
