"""Order flow, market structure, divergences, regime filters and trailing modes."""

import numpy as np
import pandas as pd
import pytest

from baat.indicators import compute
from baat.levels import zigzag
from tests.conftest import make_candles
from tests.test_patterns import from_closes, path


def test_cvd_and_delta():
    df = make_candles(n=200, seed=3)
    df["taker_buy_base"] = df["volume"] * np.linspace(0.3, 0.7, len(df))
    out = compute(df, "cvd")
    delta = 2 * df["taker_buy_base"] - df["volume"]
    pd.testing.assert_series_equal(out["cvd"], delta.cumsum(), check_names=False)
    rolled = compute(df, "cvd", length=10)["cvd"]
    pd.testing.assert_series_equal(rolled, delta.rolling(10).sum(), check_names=False)


def test_absorption_flags_heavy_volume_small_range():
    df = make_candles(n=300, seed=5)
    df["volume"] = 1.0 + np.random.default_rng(1).uniform(-0.1, 0.1, len(df))
    k = 250
    df.iloc[k, df.columns.get_loc("volume")] = 10.0
    mid = df["close"].iloc[k]
    df.iloc[k, df.columns.get_loc("high")] = mid + 0.01
    df.iloc[k, df.columns.get_loc("low")] = mid - 0.01
    df.iloc[k, df.columns.get_loc("open")] = mid
    flag = compute(df, "absorption")["absorption"]
    assert flag.iloc[k] == 1.0 and flag.iloc[200:].sum() == 1.0


def test_structure_trend_and_breaks():
    # higher highs and higher lows, then a break above the last swing high
    df = from_closes([100.0] * 20 + path(106, 102, 109, 105, 112, 108, 116, start=100.0))
    st = compute(df, "structure", k_atr=2.5)
    assert st["trend"].iloc[-1] == 1.0
    assert st["bos_up"].sum() >= 1 and st["choch_down"].sum() == 0
    k = int(np.flatnonzero(st["bos_up"].to_numpy())[-1])
    assert df["close"].iloc[k] > st["last_swing_high"].iloc[k] >= df["close"].iloc[k - 1]


def test_bearish_divergence_detected():
    # price: higher high; momentum on the second push is weaker (slower rise)
    first = list(np.linspace(100, 110, 11))[1:]
    drop = list(np.linspace(110, 104, 13))[1:]
    second = list(np.linspace(104, 111, 36))[1:]      # slow grind to a marginal new high
    after = list(np.linspace(111, 103, 17))[1:]
    df = from_closes([100.0] * 30 + first + drop + second + after)
    dv = compute(df, "divergence", source="rsi", k_atr=2.5)
    assert dv["bear_div"].sum() >= 1
    k = int(np.flatnonzero(dv["bear_div"].to_numpy())[0])
    z = zigzag(df, k_atr=2.5)
    assert k in set(z.loc[z["type"] == "high", "confirmed_index"])      # flagged at a swing's confirmation


def test_regime_formulas():
    df = make_candles(n=300, seed=8)
    er = compute(df, "efficiency_ratio", length=20).iloc[:, 0]
    c = df["close"]
    exp = (c - c.shift(20)).abs() / c.diff().abs().rolling(20).sum()
    pd.testing.assert_series_equal(er, exp, check_names=False)
    assert er.dropna().between(0, 1).all()
    chop = compute(df, "choppiness").iloc[:, 0].dropna()
    assert chop.between(0, 100).all()
    vp = compute(df, "vol_percentile", length=10, lookback=100).iloc[:, 0].dropna()
    assert vp.between(0, 1).all()


def test_chandelier_trail_follows_best_price():
    from baat.backtest import Risk, run_backtest
    from baat.indicators import atr
    from tests.test_backtest import COSTS, candles
    from tests.test_risk import Script, SLIP
    rows = [(100, 104, 99.8, 103.5), (103.5, 103.6, 101.0, 101.2), (101.2, 101.3, 99.0, 99.5)]
    df = candles(rows)
    res = run_backtest(df, Script({19: {"long_entry": True}}),
                       risk=Risk(target=None, trail_atr=1.0, trail_mode="chandelier"), costs=COSTS)
    t = res.trades.iloc[0]
    a = atr(df).to_numpy()
    expected = max(100.0 * (1 + SLIP) - 3.0, 104 - a[20], 104 - a[21])
    assert t.stop == pytest.approx(expected) and t.exit_reason == "moved_stop"
    with pytest.raises(ValueError):
        Risk(trail_mode="magic")
