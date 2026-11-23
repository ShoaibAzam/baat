"""Every registered indicator must be look-ahead free; the registry API must behave."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from baat.indicators import add_indicators, available, compute, get, register
from baat.indicators import registry as reg
from tests.conftest import make_candles

# Small parameters so warm-up fits in the synthetic data.
TEST_PARAMS = {"sr_nearest": {"lookback": 200}, "sr_events": {"lookback": 200},
               "pattern_signals": {"k_atr": 2.0}, "confluence_zones": {"lookback": 200, "round_step": 5.0},
               "fib": {"k_atr": 2.0}, "structure": {"k_atr": 2.0}, "divergence": {"k_atr": 2.0},
               "anchored_vwap": {"k_atr": 2.0}, "major_levels": {"lookback": 200}}
SPARSE = {"sr_events", "pattern_signals", "divergence", "absorption", "confluence_zones", "structure"}


@pytest.fixture(scope="module")
def df():
    return make_candles(n=700, freq="1h", seed=5)


@pytest.mark.parametrize("name", sorted(available()))
def test_indicator_has_no_look_ahead(df, name):
    """Scramble every candle after `pos`: values up to `pos` must not change."""
    params = TEST_PARAMS.get(name, {})
    pos = 450
    future = make_candles(n=len(df) - pos - 1, freq="1h", seed=99)
    # different factor per column, so ratios between columns change too
    factors = np.r_[[2.0] * 4, np.linspace(3.0, 0.4, df.shape[1] - 4)]
    fut = (future * factors).set_axis(df.index[pos + 1:])
    fut["trades"] = fut["trades"].round().astype("int64")
    scrambled = pd.concat([df.iloc[: pos + 1], fut])
    a = compute(df, name, **params)
    b = compute(scrambled, name, **params)
    pd.testing.assert_frame_equal(a.iloc[: pos + 1], b.iloc[: pos + 1])
    if name not in SPARSE:   # sparse event indicators may legitimately have no events after pos
        assert not a.iloc[pos + 1:].equals(b.iloc[pos + 1:]), "indicator ignores new data?"


@pytest.mark.parametrize("name", sorted(available()))
def test_indicator_produces_values(df, name):
    out = compute(df, name, **TEST_PARAMS.get(name, {}))
    assert out.index.equals(df.index)
    tail = out.iloc[-100:]
    if name == "sr_nearest":
        # empty when price is beyond every known level; must be filled most of the time
        assert tail.notna().mean().min() > 0.5
    elif name == "sr_events":
        # flags always filled; level columns only on candles with an event
        flags = [c for c in out.columns if not c.endswith("_level")]
        assert tail[flags].notna().all().all() and out[flags].to_numpy().any()
    elif name == "major_levels":
        # lower-ranked levels exist only when there are that many; the strongest and the previous
        # week's levels are always there once warmed up (the test data is too short for a month)
        assert tail[["lvl_1", "prev_w_high", "prev_w_low"]].notna().all().all()
    elif name == "pattern_signals":
        assert out[["long_signal", "short_signal"]].notna().all().all()
    elif name in SPARSE:
        assert out.notna().to_numpy().any()          # produces values somewhere
    else:
        assert tail.notna().all().all()


def test_compute_rejects_unknown_params(df):
    with pytest.raises(TypeError, match="unknown parameters"):
        compute(df, "ema", lenght=5)
    with pytest.raises(KeyError, match="Unknown indicator"):
        compute(df, "nope")


def test_add_indicators_names_columns(df):
    out = add_indicators(df, ["obv", ("ema", {"length": 9}), ("ema", {"length": 21}), "macd"])
    assert {"obv", "ema_9", "ema_21", "macd", "macd_signal", "macd_hist"} <= set(out.columns)
    with pytest.raises(ValueError, match="Duplicate"):
        add_indicators(df, ["ema", "ema"])


def test_register_custom_indicator(df):
    @register("_test_range", "high minus low", scale=1.0)
    def _range(d, scale):
        return ((d["high"] - d["low"]) * scale).rename("range")
    try:
        out = compute(df, "_test_range", scale=2.0)
        assert out["range"].iloc[0] == pytest.approx(2 * (df["high"].iloc[0] - df["low"].iloc[0]))
        with pytest.raises(ValueError, match="already registered"):
            register("_test_range")(lambda d: d["close"])
    finally:
        reg._REGISTRY.pop("_test_range")
