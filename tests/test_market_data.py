import numpy as np
import pandas as pd
import pytest

from baat.signals import FeatureCache, LIBRARY, days_to_expiry, funding_rate, open_interest_change, taker_buy_share
from baat.signals.market_data import cme_gap_levels, known_asof
from tests.conftest import make_candles


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("BAAT_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("BAAT_TEST_SETS", str(tmp_path / "none.json"))
    (tmp_path / "derivs").mkdir()
    return tmp_path / "derivs"


def test_known_asof_waits_for_the_candle_close():
    base = pd.date_range("2024-01-01", periods=6, freq="4h", tz="UTC")
    known = pd.DatetimeIndex([pd.Timestamp("2024-01-01 06:00", tz="UTC")])
    s = known_asof([5.0], known, base, pd.Timedelta(hours=4))
    # the 04:00 candle closes at 08:00, after 06:00: first to see it; the 00:00 candle (closes 04:00) doesn't
    assert np.isnan(s.iloc[0]) and s.iloc[1] == 5.0 and s.iloc[-1] == 5.0


def test_funding_feature_is_causal_and_missing_is_nan(store):
    df = make_candles(n=24 * 10, freq="1h", start="2024-01-01", seed=1)
    times = pd.date_range("2024-01-01", periods=30, freq="8h", tz="UTC")
    rate = np.where(times >= pd.Timestamp("2024-01-05", tz="UTC"), 0.001, 0.0001)
    pd.DataFrame({"funding_rate": rate, "interval_hours": 8.0}, index=times.rename("time")).to_parquet(
        store / "AAAUSDT_funding.parquet")
    c = FeatureCache(df, symbol="AAAUSDT")
    f = funding_rate(1).evaluate(c)
    assert f[pd.Timestamp("2024-01-03 12:00", tz="UTC")] == pytest.approx(0.0001 * 3 * 365)
    # the first high payment (Jan 5 00:00) is first visible on the candle closing then (Jan 4 23:00 open)
    assert f[pd.Timestamp("2024-01-04 22:00", tz="UTC")] == pytest.approx(0.0001 * 3 * 365)
    assert f[pd.Timestamp("2024-01-04 23:00", tz="UTC")] > 0.0001 * 3 * 365
    assert funding_rate(1).evaluate(FeatureCache(df, symbol="NOPEUSDT")).isna().all()
    assert funding_rate(1).evaluate(FeatureCache(df)).isna().all()


def test_oi_and_taker_features(store):
    df = make_candles(n=24 * 20, freq="1h", start="2024-01-01", seed=2)
    t = pd.date_range("2024-01-01", periods=20 * 24 * 12, freq="5min", tz="UTC")
    oi = np.where(t >= pd.Timestamp("2024-01-10", tz="UTC"), 2e6, 1e6)
    pd.DataFrame({"open_interest_value": oi, "account_ratio": 1.5}, index=t.rename("time")).to_parquet(
        store / "AAAUSDT_metrics.parquet")
    flow = make_candles(n=20 * 96, freq="15min", start="2024-01-01", seed=3)
    flow["taker_buy_quote"] = flow["quote_volume"] * 0.6
    flow.to_parquet(store / "AAAUSDT_flow_15m.parquet")
    c = FeatureCache(df, symbol="AAAUSDT")
    ch = open_interest_change(2).evaluate(c)
    assert ch[pd.Timestamp("2024-01-08", tz="UTC")] == pytest.approx(0.0)
    assert ch[pd.Timestamp("2024-01-11", tz="UTC")] == pytest.approx(1.0)
    assert ch[pd.Timestamp("2024-01-09 22:00", tz="UTC")] == pytest.approx(0.0)    # not seen early
    tb = taker_buy_share(24).evaluate(c)
    assert tb.dropna().iloc[-1] == pytest.approx(0.6)


def test_days_to_expiry():
    idx = pd.date_range("2024-03-28", periods=48, freq="1h", tz="UTC")       # Thu-Fri; Mar 29 2024 = quarterly
    c = FeatureCache(make_candles(n=48, freq="1h", start="2024-03-28").set_axis(idx))
    d = days_to_expiry("quarterly").evaluate(c)
    assert d[pd.Timestamp("2024-03-29 06:00", tz="UTC")] == pytest.approx(1 / 24)    # closes 07:00, expiry 08:00
    assert d[pd.Timestamp("2024-03-29 07:00", tz="UTC")] == 0.0          # closes at the expiry
    assert d[pd.Timestamp("2024-03-29 08:00", tz="UTC")] > 80                          # next one is in June
    w = days_to_expiry("weekly").evaluate(c)
    assert w[pd.Timestamp("2024-03-29 08:00", tz="UTC")] == pytest.approx(7.0 - 1 / 24)


def test_cme_gap_levels_track_unfilled_gaps_causally():
    days = pd.DatetimeIndex(["2024-01-04", "2024-01-05", "2024-01-08", "2024-01-09", "2024-01-10"], tz="UTC")
    d = pd.DataFrame({"open": [100, 101, 110, 109, 103], "high": [102, 102, 112, 110, 105],
                      "low": [99, 100, 108, 104, 100], "close": [101, 101, 109, 105, 104]}, index=days)
    lv = cme_gap_levels(d, 0.01)
    assert np.isnan(lv.iloc[1]) and lv.iloc[2] == 101 and lv.iloc[3] == 101
    assert np.isnan(lv.iloc[4])        # filled on Jan 10 (low 100 reaches 101)


def test_trend_flow_vetoes_entries_only_where_data_says_so(store):
    df = make_candles(n=24 * 200, freq="1h", start="2024-01-01", seed=5).resample("4h").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
    plain = LIBRARY["trend_finalist"](system="ema150").signals(df, FeatureCache(df, symbol="NODATA"))
    no_data = LIBRARY["trend_flow"](max_funding=0.5).signals(df, FeatureCache(df, symbol="NODATA"))
    pd.testing.assert_series_equal(plain["long_entry"], no_data["long_entry"])
    times = pd.date_range("2024-01-01", "2024-08-01", freq="8h", tz="UTC")
    pd.DataFrame({"funding_rate": 0.002}, index=times.rename("time")).to_parquet(store / "HOTUSDT_funding.parquet")
    hot = LIBRARY["trend_flow"](max_funding=0.5).signals(df, FeatureCache(df, symbol="HOTUSDT"))
    first_day = pd.Timestamp("2024-01-02", tz="UTC")
    assert not hot["long_entry"][hot.index >= first_day].any()
    assert LIBRARY["regime_component"]("bull_flow", max_funding=0.5).name.startswith("flow_ema150")
