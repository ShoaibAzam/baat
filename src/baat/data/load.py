"""One entry point for getting candles: ``load_ohlcv``."""

import os
from pathlib import Path

import pandas as pd

from .binance import read_kline_files
from .reference import default_version, reference_dir, split_bounds
from .resample import resample
from .schema import TIMEFRAMES, timeframe_delta
from .validate import validate_ohlcv


def data_dir() -> Path:
    """Root of the data folder: ``$BAAT_DATA_DIR`` or ``<repo>/data``."""
    env = os.environ.get("BAAT_DATA_DIR")
    if env:
        return Path(env)
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").exists():
            return parent / "data"
    return Path.cwd() / "data"


def _utc(ts) -> pd.Timestamp:
    ts = pd.Timestamp(ts)
    return ts.tz_localize("UTC") if ts.tz is None else ts.tz_convert("UTC")


def _slice(df: pd.DataFrame, start, end) -> pd.DataFrame:
    if start is not None:
        df = df[df.index >= _utc(start)]
    if end is not None:
        df = df[df.index < _utc(end)]
    return df


def _load_reference(symbol: str, timeframe: str, version: str) -> pd.DataFrame:
    folder = reference_dir(version)
    path = folder / f"{symbol}-{timeframe}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    # Not stored: resample from the coarsest stored timeframe that divides it.
    target = timeframe_delta(timeframe)
    stored = []
    for f in folder.glob(f"{symbol}-*.parquet"):
        tf = f.stem[len(symbol) + 1:]
        if tf in TIMEFRAMES:
            d = timeframe_delta(tf)
            if d <= target and target % d == pd.Timedelta(0):
                stored.append((d, f))
    if not stored:
        raise FileNotFoundError(f"No reference data for {symbol} {timeframe} in {folder}")
    return resample(pd.read_parquet(max(stored)[1]), timeframe)


def _load_cache(symbol: str, timeframe: str) -> pd.DataFrame:
    from .download import raw_dir

    root = data_dir()
    folder = raw_dir(symbol, "1m", root)
    # Downloaded or manually placed monthly files, zipped or extracted, in any subfolder.
    zips = sorted(set(folder.rglob(f"{symbol}-1m-*.zip")) | set(folder.rglob(f"{symbol}-1m-*.csv")))
    if not zips:
        raise FileNotFoundError(
            f"No 1m files for {symbol} in {folder}; download them there "
            "(scripts/download_binance.py or manually, .zip or .csv)"
        )
    cache = root / "cache" / f"{symbol}-1m.parquet"
    newest_raw = max(z.stat().st_mtime for z in zips)
    if cache.exists() and cache.stat().st_mtime >= newest_raw:
        df = pd.read_parquet(cache)
    else:
        df = read_kline_files(zips)
        validate_ohlcv(df, "1m", allow_gaps=True)
        cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache, compression="zstd")
    return df if timeframe == "1m" else resample(df, timeframe)


def load_ohlcv(
    symbol: str = "BTCUSDT",
    timeframe: str = "1h",
    source: str = "reference",
    version: str | None = None,
    split: str | None = None,
    start=None,
    end=None,
) -> pd.DataFrame:
    """Load canonical candles.

    Parameters
    ----------
    source : ``"reference"`` (default) reads the frozen dataset committed in
        the repo; ``"cache"`` reads whatever has been downloaded to
        ``data/raw`` (cached as parquet under ``data/cache``).
    split : a split named in the manifest (``"train"``, ``"holdout"``, ...;
        reference only) restricts to its date range. Use the holdout
        sparingly. Raises ValueError if the symbol has no candles there
        (e.g. a coin listed later or delisted earlier).
    start, end : optional bounds (``end`` exclusive); naive values are UTC.
    """
    timeframe_delta(timeframe)  # validates the name
    version = version or default_version()
    if source == "reference":
        from ..validation.ledger import check_version_open
        check_version_open(version)          # test sets (v4, vaults) only open inside a recorded test
        df = _load_reference(symbol, timeframe, version)
        if split is not None:
            lo, hi = split_bounds(split, version)
            full = df
            df = _slice(df, lo, hi)
            if df.empty:
                have = f"{full.index[0]:%Y-%m-%d} to {full.index[-1]:%Y-%m-%d}" if len(full) else "nothing"
                raise ValueError(f"{symbol} has no {timeframe} candles in split {split!r} "
                                 f"({lo:%Y-%m-%d} to {hi:%Y-%m-%d}) of reference {version}; "
                                 f"its data covers {have}")
    elif source == "cache":
        if split is not None:
            raise ValueError("split only applies to source='reference'")
        df = _load_cache(symbol, timeframe)
    else:
        raise ValueError(f"Unknown source {source!r}; use 'reference' or 'cache'")
    out = _slice(df, start, end)
    out.attrs["symbol"] = symbol             # lets features find the coin's other data (funding, ...)
    return out


BTC_FALLBACK = ("v3",)


def btc_daily_close(version: str | None = None) -> pd.Series:
    """BTCUSDT daily closes from reference ``version``, or, if that set has no BTC (e.g. v4 and
    the vault B sets, which hold other coins), from the first of ``BTC_FALLBACK`` and the
    default version that does. BTC is context there (the market regime), not the test subject."""
    tried = []
    for v in dict.fromkeys([version or default_version(), *BTC_FALLBACK, default_version()]):
        try:
            return load_ohlcv("BTCUSDT", "1d", version=v)["close"]
        except FileNotFoundError:
            tried.append(v)
    raise FileNotFoundError(f"No BTCUSDT daily data in reference sets {tried}")
