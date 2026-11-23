"""Market data: parse, validate, resample, download and load OHLCV candles.

Every function here speaks one canonical frame (see ``schema``): a UTC
DatetimeIndex of candle open times and lowercase columns.
"""

from .schema import COLUMNS, OHLCV, TIMEFRAMES, timeframe_delta
from .validate import DataValidationError, find_gaps, validate_ohlcv
from .resample import resample
from .binance import read_kline_file, read_kline_files
from .load import btc_daily_close, load_ohlcv, data_dir
from .reference import read_manifest, verify_reference

__all__ = [
    "btc_daily_close",
    "COLUMNS", "OHLCV", "TIMEFRAMES", "timeframe_delta",
    "DataValidationError", "find_gaps", "validate_ohlcv",
    "resample", "read_kline_file", "read_kline_files",
    "load_ohlcv", "data_dir", "read_manifest", "verify_reference",
]
