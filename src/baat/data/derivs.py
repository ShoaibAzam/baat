"""Derivatives data: funding, open interest, long/short ratios and order flow.

Source: the Hugging Face dataset ``linxy/USDT-M_Perpetual_Futures`` (MIT), a
daily-updated mirror of Binance's public futures data (data.binance.vision)
for every **currently trading** USDT-M perpetual. Delisted coins are not in
it, so it supplements the main candle data (which has them) rather than
replacing it.

Per symbol, three kinds are used:

- ``funding``:  ``{SYM}/{SYM}_fundingRate.parquet`` -> UTC index (funding time),
  columns ``funding_rate``, ``interval_hours``
- ``metrics``:  ``{SYM}/{SYM}_metrics.parquet`` (5-minute snapshots) -> UTC index,
  columns ``open_interest``, ``open_interest_value``, ``top_account_ratio``,
  ``top_position_ratio``, ``account_ratio``, ``taker_buy_sell_ratio``
- ``flow``:     ``{SYM}/{SYM}_{tf}.parquet`` klines with taker volume -> canonical
  candle frame incl. ``quote_volume``, ``trades``, ``taker_buy_base``, ``taker_buy_quote``

Downloaded files go to ``data/raw/hf_derivs``; cleaned frames are stored in
``data/derivs/{SYM}_{kind}.parquet`` and read back with ``load_funding``,
``load_metrics`` and ``load_flow``.
"""

from pathlib import Path

import numpy as np
import pandas as pd

REPO_ID = "linxy/USDT-M_Perpetual_Futures"
KINDS = ("funding", "metrics", "flow")

METRIC_COLUMNS = {
    "sum_open_interest": "open_interest",
    "sum_open_interest_value": "open_interest_value",
    "count_toptrader_long_short_ratio": "top_account_ratio",
    "sum_toptrader_long_short_ratio": "top_position_ratio",
    "count_long_short_ratio": "account_ratio",
    "sum_taker_long_short_vol_ratio": "taker_buy_sell_ratio",
}


def remote_file(symbol: str, kind: str, tf: str = "15m") -> str:
    if kind == "funding":
        return f"{symbol}/{symbol}_fundingRate.parquet"
    if kind == "metrics":
        return f"{symbol}/{symbol}_metrics.parquet"
    if kind == "flow":
        return f"{symbol}/{symbol}_{tf}.parquet"
    raise ValueError(f"kind must be one of {KINDS}")


def _utc_index(values) -> pd.DatetimeIndex:
    """Millisecond epochs (numbers) or date strings -> UTC DatetimeIndex."""
    s = pd.Series(values)
    if pd.api.types.is_numeric_dtype(s):
        unit = "ms" if s.dropna().abs().median() > 1e11 else "s"
        return pd.DatetimeIndex(pd.to_datetime(s, unit=unit, utc=True))
    return pd.DatetimeIndex(pd.to_datetime(s, utc=True))


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df[df.index.notna()]


def read_funding(path) -> pd.DataFrame:
    raw = pd.read_parquet(path)
    out = pd.DataFrame({"funding_rate": pd.to_numeric(raw["last_funding_rate"], errors="coerce").to_numpy()},
                       index=_utc_index(raw["calc_time"]).rename("time"))
    if "funding_interval_hours" in raw:
        out["interval_hours"] = pd.to_numeric(raw["funding_interval_hours"], errors="coerce").to_numpy()
    return _clean(out.dropna(subset=["funding_rate"]))


def read_metrics(path) -> pd.DataFrame:
    raw = pd.read_parquet(path)
    cols = {k: v for k, v in METRIC_COLUMNS.items() if k in raw}
    out = pd.DataFrame({v: pd.to_numeric(raw[k], errors="coerce").to_numpy() for k, v in cols.items()},
                       index=_utc_index(raw["create_time"]).rename("time"))
    return _clean(out.dropna(how="all"))


def read_flow(path) -> pd.DataFrame:
    """Klines with taker volume -> canonical candle frame (UTC index of candle open times)."""
    from .schema import conform

    raw = pd.read_parquet(path)
    out = pd.DataFrame({
        "open": raw["open"], "high": raw["high"], "low": raw["low"], "close": raw["close"],
        "volume": raw["volume"], "quote_volume": raw.get("quote_volume"), "trades": raw.get("count"),
        "taker_buy_base": raw.get("taker_buy_volume"), "taker_buy_quote": raw.get("taker_buy_quote_volume"),
    }).apply(pd.to_numeric, errors="coerce")
    out.index = _utc_index(raw["open_time"]).rename("open_time")
    out = _clean(out.dropna(subset=["open", "high", "low", "close"]))
    out = out[[c for c in out.columns if c in ("open", "high", "low", "close", "volume") or out[c].notna().any()]]
    if "trades" in out:
        out["trades"] = out["trades"].fillna(0).round().astype("int64")
    return conform(out)


READERS = {"funding": read_funding, "metrics": read_metrics, "flow": read_flow}


def store_dir() -> Path:
    from .load import data_dir
    return data_dir() / "derivs"


def store_path(symbol: str, kind: str, tf: str = "15m") -> Path:
    suffix = f"flow_{tf}" if kind == "flow" else kind
    return store_dir() / f"{symbol}_{suffix}.parquet"


def download_derivs(symbols, kinds=("funding", "metrics"), tf: str = "15m", dest: Path | None = None,
                    log=print) -> dict:
    """Download, clean and store the given kinds for each symbol. Returns {symbol: {kind: rows}}.

    Uses ``huggingface_hub`` (``pip install -e ".[hf]"``); files already
    downloaded are reused. Symbols or kinds missing from the dataset are
    reported and skipped (e.g. delisted coins).
    """
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as e:  # pragma: no cover - depends on the user's environment
        raise SystemExit("This needs huggingface_hub: python -m pip install -e \".[hf]\"") from e
    try:
        from huggingface_hub.errors import EntryNotFoundError
    except ImportError:  # pragma: no cover
        from huggingface_hub.utils import EntryNotFoundError
    from .load import data_dir

    dest = Path(dest) if dest else data_dir() / "raw" / "hf_derivs"
    store_dir().mkdir(parents=True, exist_ok=True)
    out = {}
    for sym in symbols:
        out[sym] = {}
        for kind in kinds:
            try:
                p = hf_hub_download(REPO_ID, remote_file(sym, kind, tf), repo_type="dataset", local_dir=dest)
            except EntryNotFoundError:
                log(f"  {sym} {kind}: not in the dataset (delisted or not available), skipped")
                continue
            df = READERS[kind](p)
            df.to_parquet(store_path(sym, kind, tf), compression="zstd")
            out[sym][kind] = len(df)
            span = f"{df.index[0]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d}" if len(df) else "empty"
            log(f"  {sym} {kind}: {len(df):,} rows, {span}")
    return out


def _load(symbol: str, kind: str, tf: str = "15m") -> pd.DataFrame:
    from ..validation.ledger import check_symbol_open
    check_symbol_open(symbol)            # test-set coins (v4, vault B) only open inside a recorded test
    p = store_path(symbol, kind, tf)
    if not p.exists():
        raise FileNotFoundError(f"No {kind} data for {symbol} in {store_dir()}: run scripts/import_derivs.py")
    return pd.read_parquet(p)


def load_funding(symbol: str) -> pd.DataFrame:
    return _load(symbol, "funding")


def load_metrics(symbol: str) -> pd.DataFrame:
    return _load(symbol, "metrics")


def load_flow(symbol: str, tf: str = "15m") -> pd.DataFrame:
    return _load(symbol, "flow", tf)


def funding_summary(f: pd.DataFrame) -> dict:
    """Average funding per year (as paid by longs), share of negative periods, extremes."""
    if f.empty:
        return {}
    hours = f["interval_hours"].fillna(8) if "interval_hours" in f else pd.Series(8.0, index=f.index)
    per_year = (f["funding_rate"] * (365 * 24 / hours)).mean()
    return {"start": f.index[0], "end": f.index[-1], "payments": len(f), "mean_per_year": float(per_year),
            "negative_share": float((f["funding_rate"] < 0).mean()),
            "max": float(f["funding_rate"].max()), "min": float(f["funding_rate"].min())}


def compare_candles(new: pd.DataFrame, ref: pd.DataFrame) -> dict:
    """Agreement of two candle frames on shared timestamps (close difference, volume ratio)."""
    common = new.index.intersection(ref.index)
    if not len(common):
        return {"common": 0}
    a = new.loc[common, "close"].to_numpy(float)
    b = ref.loc[common, "close"].to_numpy(float)
    d = np.abs(a - b) / b
    va, vb = new.loc[common, "volume"].to_numpy(float), ref.loc[common, "volume"].to_numpy(float)
    ok = vb > 0
    return {"common": len(common), "close_diff_median": float(np.median(d)), "close_diff_max": float(d.max()),
            "identical_close_share": float((a == b).mean()),
            "volume_ratio_median": float(np.median(va[ok] / vb[ok])) if ok.any() else float("nan")}
