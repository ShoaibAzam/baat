import numpy as np
import pandas as pd
import pytest

from baat.backtest import AtrStop, Risk, run_backtest
from baat.backtest.engine import risk_atr
from baat.experiments.entry_edge import adverse_excursion, stop_outcomes
from baat.signals import LIBRARY
from tests.conftest import make_candles


@pytest.fixture(scope="module")
def m15():
    return make_candles(n=24 * 4 * 160, freq="15min", seed=11)     # 160 days of 15m candles


def test_stop_outcomes_hand_example():
    # entry at open[1] = 100; long with a 5-point stop (95); the low of candle 3 touches 94
    df = pd.DataFrame({"open": [100, 100, 101, 99, 97, 96, 98], "high": [101, 102, 102, 100, 98, 99, 99],
                       "low": [99, 99, 100, 94, 96, 95, 97], "close": [100, 101, 99, 97, 96, 98, 98]}, dtype=float)
    ret, stopped = stop_outcomes(df, np.array([0]), np.array([1]), np.array([5.0]), [1, 4], cost=0.0)
    assert not stopped[0, 0] and ret[0, 0] == pytest.approx(0.01)       # held 1 candle: open[2]=101
    assert stopped[0, 1] and ret[0, 1] == pytest.approx(-0.05)          # stopped at 95 on candle 3
    # touched on the entry candle itself: fills at the stop (short from 101, stop 101.5)
    ret, stopped = stop_outcomes(df, np.array([1]), np.array([-1]), np.array([0.5]), [2], cost=0.0)
    assert stopped[0, 0] and ret[0, 0] == pytest.approx(-0.5 / 101)
    # a gap through the stop fills at the open: long from 100, stop 98, next candle opens at 90
    gap = pd.DataFrame({"open": [100, 100, 90, 91], "high": [100, 100.5, 92, 92],
                        "low": [99, 99.5, 89, 90], "close": [100, 100, 91, 91]}, dtype=float)
    ret, stopped = stop_outcomes(gap, np.array([0]), np.array([1]), np.array([2.0]), [2], cost=0.0)
    assert stopped[0, 0] and ret[0, 0] == pytest.approx(-0.10)
    adv = adverse_excursion(df, np.array([0]), np.array([1]), [1, 4], np.array([2.0]))
    assert adv[0, 0] == pytest.approx(0.5) and adv[0, 1] == pytest.approx(3.0)


def test_higher_timeframe_atr_is_causal_and_wider(m15):
    a15 = risk_atr(m15, Risk())
    a1d = risk_atr(m15, Risk(atr_tf="1d"))
    assert np.nanmedian(a1d) > 3 * np.nanmedian(a15)
    pos = 24 * 4 * 100
    scrambled = m15.copy()
    scrambled.iloc[pos + 1:, :4] = scrambled.iloc[pos + 1:, :4].to_numpy()[::-1]
    b1d = risk_atr(scrambled, Risk(atr_tf="1d"))
    np.testing.assert_array_equal(a1d[: pos + 1], b1d[: pos + 1])
    res = run_backtest(m15, LIBRARY["donchian_breakout"](), risk=Risk(stop=AtrStop(2.0), atr_tf="1d", target=None))
    assert "ATR on 1d" in Risk(atr_tf="1d").describe() and res.metrics["trades"] >= 0


@pytest.mark.parametrize("entry", ["pattern", "channel"])
def test_pattern_trend_no_look_ahead_and_trend_filter(m15, entry):
    kw = dict(entry=entry, trend_ma=20, min_categories=2, k_atr=2.0, exit_channel=10)
    strat = LIBRARY["pattern_trend"](**kw)
    pos = 24 * 4 * 120
    scrambled = m15.copy()
    scrambled.iloc[pos + 1:, :4] = scrambled.iloc[pos + 1:, :4].to_numpy()[::-1]
    a, b = strat.signals(m15), strat.signals(scrambled)
    pd.testing.assert_frame_equal(a.iloc[: pos + 1], b.iloc[: pos + 1])
    # the trend filter only removes entries
    loose = LIBRARY["pattern_trend"](**{**kw, "trend_ma": 0}).signals(m15)
    assert (a["long_entry"] <= loose["long_entry"]).all() and (a["short_entry"] <= loose["short_entry"]).all()
    assert a["long_exit"].any() and a["short_exit"].any()
    if entry == "pattern":
        assert "long_stop_level" in a and "long_target_level" in a


def test_multi_pattern_has_measured_move_target():
    s = LIBRARY["multi_pattern"]()
    assert s.long_target_level is not None and s.long_target_level.label == s.long_tp2_level.label


def test_real_funding_in_engine():
    df = make_candles(n=24 * 120, freq="1h", seed=3)
    s = LIBRARY["ema_trend"](length=50)
    base = run_backtest(df, s, risk=Risk(), direction="long")
    f = pd.Series(0.001, index=pd.date_range(df.index[0], df.index[-1], freq="8h"))
    pay = run_backtest(df, s, risk=Risk(), direction="long", funding=f)
    get = run_backtest(df, s, risk=Risk(), direction="long", funding=-f)
    assert pay.metrics["funding"] > base.metrics["funding"] > 0 > get.metrics["funding"]
    # paying shrinks the account (smaller later positions), receiving grows it, so they don't mirror exactly
    assert pay.metrics["funding"] == pytest.approx(-get.metrics["funding"], rel=0.3)
    short = run_backtest(df, s, risk=Risk(), direction="short", funding=f)
    assert short.metrics["funding"] < 0                       # shorts receive positive funding
    # outside the real data's range the flat rate applies again
    part = f[f.index < df.index[len(df) // 2]]
    mixed = run_backtest(df, s, risk=Risk(), direction="long", funding=part)
    assert mixed.metrics["funding"] != pay.metrics["funding"]


def test_flush_candle():
    from baat.signals import FeatureCache, flush_candle
    df = make_candles(n=300, freq="4h", seed=4)
    i = 250
    lo = df["close"].iloc[i - 1] * 0.85
    df.iloc[i, df.columns.get_loc("low")] = lo
    df.iloc[i, df.columns.get_loc("high")] = df["close"].iloc[i - 1] * 1.01
    df.iloc[i, df.columns.get_loc("close")] = df["close"].iloc[i - 1] * 1.0
    df.iloc[i, df.columns.get_loc("open")] = df["close"].iloc[i - 1]
    df.iloc[i, df.columns.get_loc("volume")] = df["volume"].iloc[i - 30:i].mean() * 5
    sig = flush_candle().evaluate(FeatureCache(df))
    assert sig.iloc[i] and sig.sum() < 10
