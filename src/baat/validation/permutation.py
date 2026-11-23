"""Shuffled price paths: the same candles in a random order.

Each candle is described relative to the one before it: the gap from the
previous close to its open, and its high, low and close relative to its own
open (all in log terms). Shuffling these candle "shapes" and rebuilding the
prices keeps every candle's size, the overall distribution of moves and the
start and end prices, but destroys trends, momentum and any pattern a
strategy could use (and also volatility clustering). A strategy run on many
such paths shows what its rules earn when there is nothing to find; a real
edge should beat almost all of them (a Monte Carlo permutation test, as in
Timothy Masters' "Permutation and Randomization Tests for Trading System
Development").

Volume and the other columns move with their candle.
"""

import numpy as np
import pandas as pd


def permute_candles(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """A shuffled copy of ``df`` (same index, same first candle, same final close)."""
    if len(df) < 3:
        return df.copy()
    rng = np.random.default_rng(seed)
    o, h, l, c = (np.log(df[k].to_numpy(float)) for k in ("open", "high", "low", "close"))
    gap = o[1:] - c[:-1]
    hi, lo, body = h[1:] - o[1:], l[1:] - o[1:], c[1:] - o[1:]
    p = rng.permutation(len(df) - 1)
    gap, hi, lo, body = gap[p], hi[p], lo[p], body[p]
    new_c = c[0] + np.cumsum(gap + body)
    new_o = np.r_[c[0], new_c[:-1]] + gap
    out = df.copy()
    out["open"] = np.exp(np.r_[o[0], new_o])
    out["high"] = np.exp(np.r_[h[0], new_o + hi])
    out["low"] = np.exp(np.r_[l[0], new_o + lo])
    out["close"] = np.exp(np.r_[c[0], new_c])
    others = [col for col in df.columns if col not in ("open", "high", "low", "close")]
    for col in others:
        v = df[col].to_numpy()
        out[col] = np.r_[v[:1], v[1:][p]]
    return out


def symbol_seed(seed: int, symbol: str) -> int:
    """A stable per-coin seed (Python's hash() changes between runs)."""
    return (seed * 1_000_003 + sum((i + 1) * ord(ch) for i, ch in enumerate(symbol))) % (2 ** 32)
