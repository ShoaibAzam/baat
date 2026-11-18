"""Sanity checks for canonical candle frames."""

import pandas as pd

from .schema import OHLCV, timeframe_delta


class DataValidationError(ValueError):
    """Raised when a candle frame breaks one of the canonical rules."""


def find_gaps(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Return the gaps in ``df``: one row per jump larger than one candle.

    Columns: ``after`` (last candle before the gap), ``before`` (first candle
    after it) and ``missing`` (number of candles absent).
    """
    step = timeframe_delta(timeframe)
    idx = df.index.to_series()
    diffs = idx.diff()
    mask = diffs > step
    return pd.DataFrame(
        {
            "after": idx.shift(1)[mask].values,
            "before": idx[mask].values,
            "missing": (diffs[mask] / step - 1).astype(int).values,
        }
    )


def validate_ohlcv(
    df: pd.DataFrame,
    timeframe: str | None = None,
    allow_gaps: bool = False,
) -> pd.DataFrame:
    """Check ``df`` against the canonical rules and return it unchanged.

    Checks: required columns, UTC index, sorted, unique, no NaNs, OHLC
    consistency (low <= open/close <= high), non-negative volume, and, when
    ``timeframe`` is given, that candles sit on that grid with no gaps
    (gaps are allowed with ``allow_gaps=True``).
    """
    problems = []

    missing = [c for c in OHLCV if c not in df.columns]
    if missing:
        raise DataValidationError(f"Missing required columns: {missing}")

    idx = df.index
    if not isinstance(idx, pd.DatetimeIndex):
        raise DataValidationError("Index must be a DatetimeIndex")
    if idx.tz is None or str(idx.tz) != "UTC":
        problems.append(f"index must be tz-aware UTC (got {idx.tz})")
    if not idx.is_monotonic_increasing:
        problems.append("index is not sorted ascending")
    if idx.has_duplicates:
        problems.append(f"{int(idx.duplicated().sum())} duplicate timestamps")

    nan_cols = [c for c in df.columns if df[c].isna().any()]
    if nan_cols:
        problems.append(f"NaNs in columns {nan_cols}")

    bad_high = df["high"] < df[["open", "close", "low"]].max(axis=1)
    bad_low = df["low"] > df[["open", "close", "high"]].min(axis=1)
    if bad_high.any():
        problems.append(f"{int(bad_high.sum())} rows with high below open/close/low")
    if bad_low.any():
        problems.append(f"{int(bad_low.sum())} rows with low above open/close/high")
    if (df["volume"] < 0).any():
        problems.append("negative volume")

    if timeframe is not None and len(df) > 1:
        step = timeframe_delta(timeframe)
        off_grid = (idx - idx[0]) % step != pd.Timedelta(0)
        if off_grid.any():
            problems.append(f"{int(off_grid.sum())} candles off the {timeframe} grid")
        diffs = idx.to_series().diff().dropna()
        if (diffs < step).any():
            problems.append(f"candles closer together than {timeframe}")
        if not allow_gaps:
            gaps = find_gaps(df, timeframe)
            if len(gaps):
                problems.append(
                    f"{len(gaps)} gaps ({int(gaps['missing'].sum())} missing candles), "
                    f"first after {gaps['after'].iloc[0]}"
                )

    if problems:
        raise DataValidationError("; ".join(problems))
    return df
