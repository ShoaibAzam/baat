import numpy as np
import pandas as pd
import pytest

from baat.data.schema import conform


def make_candles(n=600, start="2025-03-01", freq="1min", seed=0) -> pd.DataFrame:
    """Random-walk candles in the canonical format."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n, freq=freq, tz="UTC", name="open_time")
    close = 100 + rng.normal(0, 0.5, n).cumsum()
    open_ = np.r_[100.0, close[:-1]]
    spread = rng.uniform(0.05, 0.5, n)
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    vol = rng.uniform(1, 10, n)
    df = pd.DataFrame(
        {
            "open": open_, "high": high, "low": low, "close": close, "volume": vol,
            "quote_volume": vol * close, "trades": rng.integers(10, 100, n),
            "taker_buy_base": vol / 2, "taker_buy_quote": vol * close / 2,
        },
        index=idx,
    )
    return conform(df)


@pytest.fixture
def candles():
    return make_candles()
