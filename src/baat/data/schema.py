"""The canonical candle frame every part of baat reads and writes.

- Index: ``pd.DatetimeIndex`` named ``open_time``, tz-aware UTC, sorted,
  unique. Each row is the candle that *opens* at that time.
- Columns (lowercase), in this order:

  ``open, high, low, close, volume``           price and base-asset volume
  ``quote_volume``                             volume in the quote asset (USDT)
  ``trades``                                   number of trades in the candle
  ``taker_buy_base, taker_buy_quote``          volume where the aggressor bought

Sell-side taker volume is ``volume - taker_buy_base``.
"""

import pandas as pd

OHLCV = ["open", "high", "low", "close", "volume"]
EXTRA = ["quote_volume", "trades", "taker_buy_base", "taker_buy_quote"]
COLUMNS = OHLCV + EXTRA

INDEX_NAME = "open_time"

# Binance interval name -> pandas offset alias
TIMEFRAMES = {
    "1m": "1min",
    "3m": "3min",
    "5m": "5min",
    "15m": "15min",
    "30m": "30min",
    "1h": "1h",
    "2h": "2h",
    "4h": "4h",
    "6h": "6h",
    "8h": "8h",
    "12h": "12h",
    "1d": "1D",
}


def timeframe_delta(timeframe: str) -> pd.Timedelta:
    """Return the candle length for a timeframe name such as ``"1h"``."""
    try:
        return pd.Timedelta(TIMEFRAMES[timeframe])
    except KeyError:
        raise ValueError(
            f"Unknown timeframe {timeframe!r}; expected one of {list(TIMEFRAMES)}"
        ) from None


def conform(df: pd.DataFrame) -> pd.DataFrame:
    """Return ``df`` with canonical column order and dtypes.

    Columns from ``EXTRA`` are optional: frames that only carry OHLCV are
    allowed, extra columns are kept only if they are canonical.
    """
    missing = [c for c in OHLCV if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    cols = [c for c in COLUMNS if c in df.columns]
    out = df[cols].copy()
    for c in cols:
        out[c] = out[c].astype("int64" if c == "trades" else "float64")
    out.index.name = INDEX_NAME
    return out
