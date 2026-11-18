"""Pins baat.indicators to pandas-ta output (fixture generated with pandas-ta 0.4.71b0)."""

from pathlib import Path

import pandas as pd
import pytest

from baat.data import load_ohlcv
from baat.indicators import atr, ema, rsi, vwap
from tests.test_reference import pytestmark  # noqa: F401

FIX = Path(__file__).parent / "fixtures" / "indicators_btc_1h_2025-09.parquet"


@pytest.fixture(scope="module")
def data():
    df = load_ohlcv("BTCUSDT", "1h", start="2025-09-01", end="2025-10-01")
    return df, pd.read_parquet(FIX)


@pytest.mark.parametrize(
    "col,fn",
    [
        ("ema_9", lambda d: ema(d["close"], 9)),
        ("ema_21", lambda d: ema(d["close"], 21)),
        ("rsi_14", lambda d: rsi(d["close"], 14)),
        ("atr_14", lambda d: atr(d, 14)),
        ("vwap", lambda d: vwap(d)),
    ],
)
def test_matches_pandas_ta(data, col, fn):
    df, expected = data
    got = fn(df)
    exp = expected[col]
    # pandas-ta emits RSI during warm-up; baat leaves those NaN. Compare the rest.
    if col == "rsi_14":
        assert got.isna().sum() == 14
    else:
        assert got.isna().sum() == exp.isna().sum(), "warm-up length differs"
    valid = got.notna()
    pd.testing.assert_series_equal(
        got[valid], exp[valid], check_names=False, rtol=1e-9, check_freq=False
    )
