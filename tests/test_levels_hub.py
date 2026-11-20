"""Levels hub: period/session levels, volume profile, anchored VWAP, confluence zones."""

import numpy as np
import pandas as pd
import pytest

from baat.levels.hub import (
    anchored_vwap, confluence_zones, period_levels, session_levels, volume_profile, _profile,
)
from baat.levels import zigzag
from tests.conftest import make_candles


@pytest.fixture(scope="module")
def m15():
    return make_candles(n=24 * 4 * 20, freq="15min", seed=50, start="2025-03-03")   # 20 days from a Monday


def test_previous_day_levels(m15):
    p = period_levels(m15, "D")
    day2 = m15.loc["2025-03-04"]
    day1 = m15.loc["2025-03-03"]
    assert (p.loc["2025-03-04", "prev_d_high"] == day1["high"].max()).all()
    assert (p.loc["2025-03-04", "prev_d_low"] == day1["low"].min()).all()
    assert (p.loc["2025-03-04", "d_open"] == day2["open"].iloc[0]).all()
    assert p.loc["2025-03-03", "prev_d_high"].isna().all()          # nothing known on the first day


def test_weekly_levels_start_monday(m15):
    p = period_levels(m15, "W")
    wk1 = m15.loc["2025-03-03":"2025-03-09"]
    assert (p.loc["2025-03-10", "prev_w_high"] == wk1["high"].max()).all()


def test_session_levels_known_only_after_the_session(m15):
    s = session_levels(m15)
    asia = m15.loc["2025-03-04 00:00":"2025-03-04 07:45"]
    assert s.loc[pd.Timestamp("2025-03-04 07:45", tz="UTC"), "asia_high"] == asia["high"].max()
    assert s.loc[pd.Timestamp("2025-03-04 07:30", tz="UTC"), "asia_high"] != asia["high"].max() or \
        m15.loc["2025-03-03 00:00":"2025-03-03 07:45", "high"].max() == asia["high"].max()


def test_profile_poc_and_value_area():
    # most volume traded around 105: POC there, value area around it
    h = np.array([101, 106, 106, 106, 110.0])
    l = np.array([100, 104, 104, 104, 109.0])
    v = np.array([1, 10, 10, 10, 1.0])
    poc, vah, val = _profile(h, l, v, bins=10, value_share=0.7)
    assert 104 <= poc <= 106 and val >= 103 and vah <= 107


def test_volume_profile_uses_previous_day(m15):
    vp = volume_profile(m15, "D")
    assert vp.loc["2025-03-03"].isna().all().all()
    d1 = m15.loc["2025-03-03"]
    assert vp.loc["2025-03-04", "d_poc"].iloc[0] == pytest.approx(
        _profile(d1["high"].to_numpy(), d1["low"].to_numpy(), d1["volume"].to_numpy(), 50, 0.7)[0])


def test_anchored_vwap_from_confirmed_swing_low(m15):
    av = anchored_vwap(m15, "swing_low", k_atr=2.0)
    z = zigzag(m15, k_atr=2.0)
    lo = z[z["type"] == "low"].iloc[1]
    k, a = int(lo.confirmed_index), int(lo["index"])
    tp = (m15["high"] + m15["low"] + m15["close"]) / 3
    seg = slice(a, k + 1)
    exp = (tp.iloc[seg] * m15["volume"].iloc[seg]).sum() / m15["volume"].iloc[seg].sum()
    assert av.iloc[k] == pytest.approx(exp)
    assert np.isnan(av.iloc[: int(z[z["type"] == "low"].iloc[0].confirmed_index)]).all()


def test_confluence_zones_count_distinct_kinds(m15):
    z = confluence_zones(m15, zone_atr=1.0, min_types=2, k_atr=2.0, lookback=300, round_step=5.0)
    c = m15["close"]
    ok = z["zone_above_1"].notna()
    assert (z.loc[ok, "zone_above_1"] > c[ok]).all()
    ok = z["zone_below_1"].notna()
    assert (z.loc[ok, "zone_below_1"] <= c[ok]).all()
    assert (z["zone_above_1_strength"].dropna() >= 2).all()
    assert z["zone_above_1_strength"].max() <= 8               # at most the number of level kinds


def test_zone_conditions(m15):
    from baat.signals import FeatureCache, at_zone, zone_level
    c = FeatureCache(m15)
    p = dict(lookback=300, round_step=5.0, k_atr=2.0)
    tgt = zone_level("long", 1, **p).evaluate(c)
    assert (tgt.dropna() > m15["close"][tgt.notna()]).all()
    near = at_zone("long", max_atr=1.0, **p).evaluate(c)
    assert near.dtype == bool and 0 < near.mean() < 1
