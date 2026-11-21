"""Binance klines from the Hugging Face dataset ``rogerdehe/klines-binance``.

Layout (from the dataset card): ``{market}/{timeframe}/{PAIR}.parquet`` with
markets ``spot`` (pairs like ``BTC_USDT``; BTCUSDT runs 2020-01 to late 2026 as of 2026-11) and
``futures`` (USDT perpetuals, 2020-05 to 2026-07, pairs like
``BTC_USDT_USDT``, delisted pairs included), timeframes 1m to 1d. Columns:
``date`` (UTC candle open), ``open, high, low, close, volume``. Some futures
pairs also have ``-mark`` and ``-funding_rate`` files.

The dataset has no taker-buy volume, quote volume or trade count, so the
order-flow indicators (CVD, taker buy ratio) are unavailable on it.
"""

from pathlib import Path

import numpy as np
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
    import sys
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as e:  # pragma: no cover - depends on the user's environment
        raise SystemExit(
            f"Could not import huggingface_hub ({type(e).__name__}: {e}).\n"
            f"This Python is {sys.executable}; install it for this one with:\n"
            f"  {sys.executable} -m pip install huggingface_hub") from e
    try:   # where the "file not in the repo" error lives differs between versions
        from huggingface_hub.errors import EntryNotFoundError
    except ImportError:  # pragma: no cover
        try:
            from huggingface_hub.utils import EntryNotFoundError
        except ImportError:
            EntryNotFoundError = FileNotFoundError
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


def clean_candles(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop rows that break the candle rules (NaNs, low above open/close, ...).

    Returns the cleaned frame and counts of what was dropped, so a third-party
    file with a few bad rows can still be used, and the damage is reported.
    """
    cols = [c for c in ("open", "high", "low", "close", "volume") if c in df]
    bad = {
        "nan": df[cols].isna().any(axis=1),
        "non_positive_price": (df[["open", "high", "low", "close"]] <= 0).any(axis=1),
        "ohlc_inconsistent": ((df["low"] > df[["open", "close"]].min(axis=1))
                              | (df["high"] < df[["open", "close"]].max(axis=1))),
        "negative_volume": df["volume"] < 0,
    }
    drop = pd.Series(False, index=df.index)
    report = {}
    for name, mask in bad.items():
        mask = mask & ~drop
        report[name] = int(mask.sum())
        drop |= mask
    return df[~drop], report


def compare_frames(new: pd.DataFrame, ref: pd.DataFrame) -> dict:
    """How closely two candle frames agree where they overlap (same timeframe).

    Price differences are relative to the reference close; volume as a ratio.
    Spot vs futures prices differ by the basis (typically a few hundredths of
    a percent), so compare like with like for a strict check.
    """
    common = new.index.intersection(ref.index)
    lo, hi = max(new.index.min(), ref.index.min()), min(new.index.max(), ref.index.max())
    out = {"overlap_start": lo, "overlap_end": hi, "common_rows": len(common),
           "only_in_reference": int(((ref.index >= lo) & (ref.index <= hi)).sum()) - len(common),
           "only_in_new": int(((new.index >= lo) & (new.index <= hi)).sum()) - len(common)}
    if not len(common):
        return out
    # compare plain arrays on the shared timestamps: no index alignment involved,
    # so differences in index precision or pandas version can't get in the way
    a = new[~new.index.duplicated()].reindex(common)
    b = ref[~ref.index.duplicated()].reindex(common)
    for col in ("open", "high", "low", "close"):
        x, y = a[col].to_numpy(float), b[col].to_numpy(float)
        d = np.abs(x - y) / y
        out[f"{col}_diff_median"] = float(np.nanmedian(d))
        out[f"{col}_diff_max"] = float(np.nanmax(d))
        if col == "close":
            out["close_diff_p99"] = float(np.nanquantile(d, 0.99))
            out["identical_close_share"] = float(np.mean(x == y))
    va, vb = a["volume"].to_numpy(float), b["volume"].to_numpy(float)
    ok = vb > 0
    out["volume_ratio_median"] = float(np.median(va[ok] / vb[ok])) if ok.any() else float("nan")
    return out
