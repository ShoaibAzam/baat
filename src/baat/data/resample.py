"""Aggregate candles to a coarser timeframe."""

import pandas as pd

from .schema import COLUMNS, conform, timeframe_delta, TIMEFRAMES

AGG = {
    "open": "first",
    "high": "max",
    "low": "min",
    "close": "last",
    "volume": "sum",
    "quote_volume": "sum",
    "trades": "sum",
    "taker_buy_base": "sum",
    "taker_buy_quote": "sum",
}


def _infer_step(df: pd.DataFrame) -> pd.Timedelta:
    diffs = df.index.to_series().diff().dropna()
    if diffs.empty:
        raise ValueError("Need at least two candles to infer the source timeframe")
    return diffs.mode().iloc[0]


def resample(df: pd.DataFrame, timeframe: str, drop_partial: bool = True) -> pd.DataFrame:
    """Resample a canonical frame to ``timeframe`` (e.g. ``"4h"``).

    Bins are labelled by their open time and aligned to UTC midnight, which
    matches Binance's own candles. With ``drop_partial`` (default), bins that
    don't contain every source candle are dropped, so a candle is only
    produced when it is complete; this also removes the partial first/last
    bin and bins that straddle a data gap.
    """
    target = timeframe_delta(timeframe)
    source = _infer_step(df)
    if target < source or target % source != pd.Timedelta(0):
        raise ValueError(f"Cannot resample {source} candles to {timeframe}")

    agg = {c: AGG[c] for c in COLUMNS if c in df.columns}
    grouped = df.resample(TIMEFRAMES[timeframe], label="left", closed="left")
    out = grouped.agg(agg)
    if drop_partial:
        expected = int(target / source)
        out = out[grouped["close"].count() == expected]
    else:
        out = out.dropna(subset=["close"])
    return conform(out)
