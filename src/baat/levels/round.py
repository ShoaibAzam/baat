"""Round-number (psychological) levels, in the same format as ``rolling_levels``."""

import numpy as np
import pandas as pd

from ..indicators import atr


def auto_step(close) -> np.ndarray:
    """A round-number step that fits the price: a power of ten near 5% of it.

    BTC at 30,000 -> 1,000; ETH at 2,000 -> 100; BNB at 300 -> 10;
    SOL at 25 -> 1; XRP at 0.50 -> 0.01. Uses only each candle's own close.
    """
    c = np.asarray(close, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(c > 0, 10.0 ** np.floor(np.log10(c / 20.0)), np.nan)


def round_levels(
    df: pd.DataFrame,
    step: float | str = "auto",
    per_side: int = 2,
    major_every: int = 5,
    atr_mult: float = 0.15,
    atr_period: int = 14,
) -> pd.DataFrame:
    """The ``per_side`` multiples of ``step`` below and above each candle's close.

    Rows: asof, rank, price, tolerance (same columns as ``rolling_levels``).
    Multiples of ``step x major_every`` (e.g. every $5,000) get rank 1, the
    rest rank 2. Uses only the close of the ``asof`` candle, so it's causal.
    ``step="auto"`` picks the step from each candle's price (``auto_step``),
    so the same setting works for BTC and for a coin trading at $0.50.
    """
    close = df["close"].to_numpy(float)
    a = atr(df, atr_period).to_numpy()
    st = auto_step(close) if isinstance(step, str) else np.full(len(close), float(step))
    st = st[:, None]
    base = np.floor(close[:, None] / st) * st                 # highest multiple <= close
    mult = np.r_[np.arange(-(per_side - 1), 1), np.arange(1, per_side + 1)][None, :]
    prices = np.round(base + mult * st, 10)
    n, k = prices.shape
    ratio = np.round(prices / (st * major_every), 6)
    major = np.isclose(ratio, np.round(ratio))
    a = np.where(np.isnan(st[:, 0]), np.nan, a)
    out = pd.DataFrame({
        "asof": np.repeat(df.index, k),
        "rank": np.where(major, 1, 2).ravel(),
        "price": prices.ravel(),
        "tolerance": np.repeat(atr_mult * a, k),
    })
    return out[~np.isnan(out["tolerance"])].reset_index(drop=True)
