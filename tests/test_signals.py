import numpy as np
import pandas as pd
import pytest

from baat.backtest import EmaCross, Risk, run_backtest
from baat.backtest.costs import BINANCE_USDM
from baat.data.schema import conform
from baat.indicators import compute
from baat.signals import (
    LIBRARY, Condition, FeatureCache, RuleStrategy, close, ind, touched_support,
)
from tests.conftest import make_candles


@pytest.fixture(scope="module")
def df():
    return make_candles(n=1500, freq="1h", seed=21)


def ev(x, df):
    return x.evaluate(FeatureCache(df))


def test_comparisons_and_combinators(df):
    rsi = ind("rsi", length=14)
    r = compute(df, "rsi", length=14).iloc[:, 0]
    assert ev(rsi < 30, df).equals((r < 30).fillna(False))
    combo = (rsi < 30) | ((rsi > 70) & ~(close > 1e9))
    assert ev(combo, df).equals(((r < 30) | (r > 70)).fillna(False))
    assert "rsi(length=14) < 30" in combo.label


def test_nan_compares_false(df):
    # warm-up rows are NaN; conditions there must be False, not error or True
    out = ev(ind("sma", length=50) > 0, df)
    assert not out.iloc[:49].any() and out.iloc[49:].all()


def test_arithmetic_and_transforms(df):
    c = df["close"]
    f = (close - ind("sma", length=10)) / 2
    pd.testing.assert_series_equal(ev(f, df), ((c - c.rolling(10).mean()) / 2), check_names=False)
    assert ev(close.rising(3), df).equals((c.diff(3) > 0))
    pd.testing.assert_series_equal(ev(close.shift(2), df), c.shift(2), check_names=False)
    with pytest.raises(ValueError, match="future"):
        close.shift(-1)


def test_crosses(df):
    fast, slow = ind("ema", length=5), ind("ema", length=20)
    up = ev(fast.crosses_above(slow), df)
    down = ev(fast.crosses_below(slow), df)
    assert up.sum() > 5 and down.sum() > 5 and not (up & down).any()


def test_within(df):
    c = ev(close.rising(1).within(3), df)
    raw = df["close"].diff() > 0
    assert c.equals(raw.astype(int).rolling(3, min_periods=1).max() > 0)


def test_unknown_indicator_or_column_fails_early(df):
    with pytest.raises(KeyError):
        ind("nope")
    with pytest.raises(KeyError, match="no column"):
        ev(ind("macd", column="nope") > 0, df)


def test_feature_cache_computes_once(df, monkeypatch):
    calls = []
    import baat.signals.core as core
    real = core.compute
    monkeypatch.setattr(core, "compute", lambda d, n, **p: calls.append(n) or real(d, n, **p))
    obv = ind("obv")
    strat = RuleStrategy(long_entry=obv.rising(5), short_entry=obv.falling(5), long_exit=obv.falling(10))
    strat.signals(df)
    assert calls.count("obv") == 1


def test_rules_ema_cross_matches_class(df):
    a = LIBRARY["rules_ema_cross"](fast=5, slow=20).signals(df)
    b = EmaCross(5, 20).signals(df)
    pd.testing.assert_frame_equal(a, b, check_dtype=False)
    risk, costs = Risk(), BINANCE_USDM.with_(min_notional=0)
    ra = run_backtest(df, LIBRARY["rules_ema_cross"](fast=5, slow=20), risk=risk, costs=costs)
    rb = run_backtest(df, EmaCross(5, 20), risk=risk, costs=costs)
    pd.testing.assert_series_equal(ra.equity, rb.equity)


SMALL = {"lookback": 200}


def small_params(name):
    return SMALL if name.startswith("sr_") else {}


@pytest.mark.parametrize("name", sorted(LIBRARY))
def test_library_strategies_have_no_look_ahead(df, name):
    strat = LIBRARY[name](**small_params(name))
    pos = 1000
    fut = make_candles(n=len(df) - pos - 1, freq="1h", seed=77).set_axis(df.index[pos + 1:]) * 1.0
    fut["trades"] = fut["trades"].astype("int64")
    scrambled = pd.concat([df.iloc[: pos + 1], conform(fut * np.r_[[1.3] * 4, [2.0] * 5])])
    a, b = strat.signals(df), strat.signals(scrambled)
    pd.testing.assert_frame_equal(a.iloc[: pos + 1], b.iloc[: pos + 1])


def test_touched_support_matches_definition(df):
    lv_events = compute(df, "sr_events", lookback=200)
    sig = ev(touched_support(lookback=200), df)
    assert sig.equals(lv_events["touched_support"].astype(bool))
    hits = lv_events[lv_events["touched_support"]]
    assert len(hits) > 0
    i = df.index.get_loc(hits.index[0])
    L = hits["touched_support_level"].iloc[0]
    assert df["close"].iloc[i - 1] > L and df["open"].iloc[i] > L
    assert df["low"].iloc[i] <= L < df["close"].iloc[i]


def test_describe_lists_rules():
    s = LIBRARY["sr_bounce_obv"]()
    text = s.describe()
    assert "touched_support" in text and "obv() rising(10)" in text
    assert any(line.split() == ["long_exit", "-"] for line in text.splitlines())
    assert "long_stop_level" in text  # level features are listed when set


def test_donchian_breakout_rules(df):
    sig = LIBRARY["donchian_breakout"](entry=20, exit=10).signals(df)
    c, h, l = df["close"], df["high"], df["low"]
    assert sig["long_entry"].equals((c > h.rolling(20).max().shift(1)))
    assert sig["long_exit"].equals((c < l.rolling(10).min().shift(1)))
    assert sig["long_entry"].sum() > 0


def test_trend_strategies_carry_vol_target_risk():
    for name in ("donchian_breakout", "ema_trend"):
        r = LIBRARY[name]().default_risk
        assert r.sizing == "vol_target" and r.target_rule is None


def test_score_and_at_least(df):
    from baat.signals import at_least, score
    a, b, c = close.rising(1), close.rising(3), ind("rsi") > 50
    cache = FeatureCache(df)
    sc = score(a, (b, 2), c).evaluate(cache)
    exp = a.evaluate(cache).astype(float) + 2 * b.evaluate(cache).astype(float) + c.evaluate(cache).astype(float)
    pd.testing.assert_series_equal(sc, exp, check_names=False)
    assert at_least(3, a, (b, 2), c).evaluate(cache).equals(exp >= 3)
    assert "at least 2 of" in at_least(2, a, b, c).label


def test_with_filters_only_narrows_entries(df):
    base = LIBRARY["rules_ema_cross"](fast=5, slow=20)
    filt = base.with_filters(long=ind("rsi") > 60, short=ind("rsi") < 40, name="x")
    a, b = base.signals(df), filt.signals(df)
    assert (b["long_entry"] <= a["long_entry"]).all() and (b["short_entry"] <= a["short_entry"]).all()
    assert b["long_entry"].sum() < a["long_entry"].sum()
    assert b["long_exit"].equals(a["long_exit"])        # exits unchanged
    assert base.name == "rules_ema_cross_5_20"          # original untouched


def test_category_score_counts_each_category_once(df):
    from baat.signals import at_least_categories, category_score
    cache = FeatureCache(df)
    m1, m2, m3 = ind("rsi") > 50, ind("macd") > 0, close.rising(3)       # three momentum-ish
    t1 = close > ind("ema", length=50)
    sc = category_score(momentum=[m1, m2, m3], trend=t1).evaluate(cache)
    mom_any = (m1.evaluate(cache) | m2.evaluate(cache) | m3.evaluate(cache)).astype(float)
    pd.testing.assert_series_equal(sc, mom_any + t1.evaluate(cache).astype(float), check_names=False)
    assert sc.max() <= 2                                       # never more than one per category
    weighted = category_score(momentum=([m1], 2.0), trend=t1).evaluate(cache)
    assert weighted.max() <= 3
    cond = at_least_categories(2, momentum=[m1, m2], trend=t1)
    assert cond.evaluate(cache).equals(category_score(momentum=[m1, m2], trend=t1).evaluate(cache) >= 2)
    assert "momentum" in cond.label and "trend" in cond.label
