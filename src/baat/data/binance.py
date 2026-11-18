"""Parse Binance kline files (data.binance.vision CSV or zip) into canonical frames."""

from pathlib import Path
from typing import Iterable

import pandas as pd

from .schema import COLUMNS, conform

KLINE_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "quote_volume", "trades",
    "taker_buy_base", "taker_buy_quote", "ignore",
]


def _to_utc(ts: pd.Series) -> pd.DatetimeIndex:
    # Binance spot files switched from milliseconds to microseconds on
    # 2025-01-01. A microsecond epoch for any date after 1973 is > 1e14,
    # while a millisecond epoch stays below that until the year 5138.
    unit = "us" if int(ts.iloc[0]) > 10**14 else "ms"
    return pd.DatetimeIndex(pd.to_datetime(ts, unit=unit, utc=True))


def read_kline_file(path: str | Path) -> pd.DataFrame:
    """Read one Binance kline file (``.csv`` or the ``.zip`` holding it)."""
    path = Path(path)
    raw = pd.read_csv(path, header=None, names=KLINE_COLUMNS)
    # Some Binance files ship a header row; drop it if present.
    if not str(raw.iloc[0, 0]).strip().lstrip("-").isdigit():
        raw = raw.iloc[1:]
    raw["open_time"] = pd.to_numeric(raw["open_time"])
    df = raw.set_index(_to_utc(raw["open_time"]))
    df = df[COLUMNS].apply(pd.to_numeric)
    return conform(df.sort_index())


def read_kline_files(paths: Iterable[str | Path]) -> pd.DataFrame:
    """Read and concatenate several kline files, dropping overlapping rows."""
    frames = [read_kline_file(p) for p in paths]
    if not frames:
        raise ValueError("No kline files given")
    df = pd.concat(frames).sort_index()
    return df[~df.index.duplicated(keep="first")]
