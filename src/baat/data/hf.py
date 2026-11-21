"""Binance klines from the Hugging Face dataset ``rogerdehe/klines-binance``.

Layout (from the dataset card): ``{market}/{timeframe}/{PAIR}.parquet`` with
markets ``spot`` (2017-08 to 2025-05, pairs like ``BTC_USDT``) and
``futures`` (USDT perpetuals, 2020-05 to 2026-07, pairs like
``BTC_USDT_USDT``, delisted pairs included), timeframes 1m to 1d. Columns:
``date`` (UTC candle open), ``open, high, low, close, volume``. Some futures
pairs also have ``-mark`` and ``-funding_rate`` files.

The dataset has no taker-buy volume, quote volume or trade count, so the
order-flow indicators (CVD, taker buy ratio) are unavailable on it.
"""

from pathlib import Path

import pandas as pd

from .schema import conform

REPO_ID = "rogerdehe/klines-binance"
MARKETS = ("spot", "futures")


def hf_pair(symbol: str, market: str) -> str:
    """BTCUSDT -> BTC_USDT (spot) or BTC_USDT_USDT (futures)."""
    if not symbol.endswith("USDT"):
        raise ValueError(f"Only USDT pairs are in this dataset, got {symbol!r}")
    base = symbol[:-4]
    return f"{base}_USDT" if market == "spot" else f"{base}_USDT_USDT"


def hf_file(symbol: str, market: str = "futures", timeframe: str = "1m", kind: str = "") -> str:
    """Path inside the dataset; kind '' (OHLCV), 'mark' or 'funding_rate'."""
    if market not in MARKETS:
        raise ValueError(f"market must be one of {MARKETS}")
    suffix = f"-{kind}" if kind else ""
    return f"{market}/{timeframe}/{hf_pair(symbol, market)}{suffix}.parquet"


def read_hf_parquet(path: str | Path) -> pd.DataFrame:
    """One dataset file as a canonical candle frame (UTC index, lowercase OHLCV columns)."""
    raw = pd.read_parquet(path)
    if "date" in raw.columns:
        raw = raw.set_index("date")
    idx = pd.DatetimeIndex(pd.to_datetime(raw.index, utc=True))
    df = raw.set_axis(idx)
    df.columns = [str(c).lower() for c in df.columns]
    df = df[~df.index.duplicated(keep="first")].sort_index()
    return conform(df.astype({c: float for c in ("open", "high", "low", "close", "volume") if c in df}))


def read_hf_funding(path: str | Path) -> pd.DataFrame:
    """A funding-rate file as a frame with a UTC index and a ``funding_rate`` column (if recognisable)."""
    raw = pd.read_parquet(path)
    if "date" in raw.columns:
        raw = raw.set_index("date")
    raw.index = pd.DatetimeIndex(pd.to_datetime(raw.index, utc=True), name="time")
    cols = [c for c in raw.columns if "fund" in str(c).lower()] or [c for c in raw.columns if str(c).lower() in ("open", "close")]
    out = raw[[cols[0]]].rename(columns={cols[0]: "funding_rate"}).astype(float)
    return out[~out.index.duplicated()].sort_index()


def download_hf(symbols, market: str = "futures", timeframe: str = "1m", dest: Path | None = None,
                funding: bool = True, log=print) -> dict:
    """Download dataset files for ``symbols`` into ``dest`` (default data/raw/hf).

    Uses ``huggingface_hub`` (``pip install huggingface_hub``): files already
    downloaded are reused, interrupted downloads resume. Returns
    {symbol: {"ohlcv": path, "funding": path or None}}. Missing pairs are
    reported and skipped.
    """
    try:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import EntryNotFoundError
    except ImportError as e:  # pragma: no cover - depends on the user's environment
        raise SystemExit("This needs huggingface_hub: pip install huggingface_hub") from e
    from .load import data_dir

    dest = Path(dest) if dest else data_dir() / "raw" / "hf"
    out = {}
    for sym in symbols:
        try:
            p = hf_hub_download(REPO_ID, hf_file(sym, market, timeframe), repo_type="dataset", local_dir=dest)
        except EntryNotFoundError:
            log(f"  {sym}: no {market} {timeframe} file in the dataset, skipped")
            continue
        fp = None
        if funding and market == "futures":
            try:
                fp = hf_hub_download(REPO_ID, hf_file(sym, market, "8h", "funding_rate"), repo_type="dataset",
                                     local_dir=dest)
            except EntryNotFoundError:
                pass
        out[sym] = {"ohlcv": Path(p), "funding": Path(fp) if fp else None}
        log(f"  {sym}: {Path(p).name}" + (" + funding" if fp else ""))
    return out
