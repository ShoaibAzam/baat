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
