import numpy as np
import pandas as pd
import pytest

from baat.edge.compression import expansion_study, forward_stats
from baat.indicators import compute
from baat.signals import FeatureCache, bb_squeeze, compression, inside_bar, narrow_range
from baat.signals.core import Condition
from tests.conftest import make_candles


@pytest.fixture(scope="module")
def df():
    return make_candles(n=1200, freq="1h", seed=17)


def test_inside_bar_and_nr7_definitions(df):
    c = FeatureCache(df)
    ib = inside_bar().evaluate(c)
    exp = (df["high"] <= df["high"].shift(1)) & (df["low"] >= df["low"].shift(1))
    assert ib.equals(exp.fillna(False))
    nr = narrow_range(7).evaluate(c)
    rng = df["high"] - df["low"]
    assert nr.iloc[6:].equals((rng <= rng.rolling(7).min()).iloc[6:])
    assert not nr.iloc[:6].any()


def test_bb_width_rank_is_a_percentile(df):
    r = compute(df, "bb_width_rank").iloc[:, 0].dropna()
    assert r.between(0, 1).all()
    assert bb_squeeze(0.2).evaluate(FeatureCache(df)).mean() == pytest.approx((r <= 0.2).sum() / len(df), abs=1e-9)


def test_forward_stats_by_hand(df):
    fs = forward_stats(df, horizon=3, norm_lookback=100)
    i = 500
    typ = fs["typical_atr"].iloc[i]
    hi, lo = df["high"].iloc[i + 1:i + 4].max(), df["low"].iloc[i + 1:i + 4].min()
    assert fs["range"].iloc[i] == pytest.approx((hi - lo) / typ)
    assert fs["drift"].iloc[i] == pytest.approx((df["close"].iloc[i + 3] - df["close"].iloc[i]) / typ)
    assert fs["range"].iloc[-1:].isna().all() and fs["move"].iloc[-3:].isna().all()


def test_expansion_study_counts_onsets_only(df):
    st = expansion_study(df, compression("inside"), horizon=6, runs=20)
    mask = inside_bar().evaluate(FeatureCache(df)).to_numpy()
    onsets = mask & ~np.r_[False, mask[:-1]]
    assert st.summary["onsets"] <= onsets.sum() and st.summary["onsets"] > 0
    assert len(st.baseline) == 20


def test_expansion_study_detects_a_planted_effect(df):
    # condition that fires right before the largest forward ranges must beat random
    fs = forward_stats(df, horizon=6)
    big = fs["range"] > fs["range"].quantile(0.9)
    cond = Condition(lambda c: big.reindex(c.df.index).fillna(False), "planted")
    st = expansion_study(df, cond, horizon=6, runs=50)
    assert st.summary["random_range_ge"] == 0.0
