"""SMA, OBV, MACD, Bollinger and ADX against pandas-ta 0.4.71b0 output."""

from pathlib import Path

import pandas as pd
import pytest

from baat.data import load_ohlcv
from baat.indicators import compute
from tests.test_reference import pytestmark  # noqa: F401

FIX = Path(__file__).parent / "fixtures" / "indicators2_btc_1h_2025-09.parquet"


@pytest.fixture(scope="module")
def data():
    df = load_ohlcv("BTCUSDT", "1h", start="2025-09-01", end="2025-10-01")
    return df, pd.read_parquet(FIX)


@pytest.mark.parametrize("col,name,params,ours", [
    ("sma_20", "sma", {"length": 20}, "sma_20"),
    ("obv", "obv", {}, "obv"),
    ("macd", "macd", {}, "macd"),
    ("macd_signal", "macd", {}, "macd_signal"),
    ("macd_hist", "macd", {}, "macd_hist"),
    ("bb_lower", "bollinger", {}, "bb_lower"),
    ("bb_upper", "bollinger", {}, "bb_upper"),
])
def test_exact_match(data, col, name, params, ours):
    df, exp = data
    got = compute(df, name, **params)[ours]
    assert got.isna().sum() == exp[col].isna().sum()
    pd.testing.assert_series_equal(got, exp[col], check_names=False, rtol=1e-9, check_freq=False)


@pytest.mark.parametrize("col", ["adx", "plus_di", "minus_di"])
def test_adx_converges(data, col):
    """ADX warm-up differs slightly from pandas-ta; after 100 candles they agree."""
    df, exp = data
    got = compute(df, "adx")
    pd_col = {"adx": "adx", "plus_di": "dmp", "minus_di": "dmn"}[col]
    pd.testing.assert_series_equal(
        got[col].iloc[100:], exp[pd_col].iloc[100:], check_names=False, rtol=1e-3, check_freq=False
    )
