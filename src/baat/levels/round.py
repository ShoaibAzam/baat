"""Round-number (psychological) levels, in the same format as ``rolling_levels``."""

import numpy as np
import pandas as pd

from ..indicators import atr


def round_levels(
    df: pd.DataFrame,
    step: float = 1000.0,
    per_side: int = 2,
    major_every: int = 5,
    atr_mult: float = 0.15,
    atr_period: int = 14,
) -> pd.DataFrame:
    """The ``per_side`` multiples of ``step`` below and above each candle's close.

    Rows: asof, rank, price, tolerance (same columns as ``rolling_levels``).
    Multiples of ``step x major_every`` (e.g. every $5,000) get rank 1, the
    rest rank 2. Uses only the close of the ``asof`` candle, so it's causal.
    """
    close = df["close"].to_numpy(float)
    a = atr(df, atr_period).to_numpy()
    base = np.floor(close / step) * step                      # highest multiple <= close
    offsets = np.r_[np.arange(-(per_side - 1), 1), np.arange(1, per_side + 1)] * step
    prices = base[:, None] + offsets[None, :]
    n, k = prices.shape
    major = np.isclose(np.mod(prices, step * major_every), 0) | np.isclose(
        np.mod(prices, step * major_every), step * major_every)
    out = pd.DataFrame({
        "asof": np.repeat(df.index, k),
        "rank": np.where(major, 1, 2).ravel(),
        "price": prices.ravel(),
        "tolerance": np.repeat(atr_mult * a, k),
    })
    return out[~np.isnan(out["tolerance"])].reset_index(drop=True)
