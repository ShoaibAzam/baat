"""Does volatility compression predict a bigger move? (research summary, section 1.4)

For each compression *onset* (the first candle of a run of compressed
candles, so overlapping candles aren't counted twice), measure what happens
over the next ``horizon`` candles:

- **range**: highest high minus lowest low, in units of the *typical* ATR
  (the median ATR over the last ``norm_lookback`` candles). The typical ATR
  is used instead of the current ATR because compressed candles have a
  small current ATR, which would make any later move look large.
- **move**: absolute close-to-close change, same units;
- **drift**: signed close-to-close change (compression isn't expected to
  predict direction).

The same statistics for random candles (same count, drawn many times) show
what to expect without compression.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..indicators import atr
from ..signals import FeatureCache


@dataclass
class ExpansionStudy:
    onsets: pd.DataFrame          # one row per compression onset with forward stats
    summary: dict
    baseline: pd.DataFrame        # one row per random draw


def forward_stats(df: pd.DataFrame, horizon: int, norm_lookback: int = 100) -> pd.DataFrame:
    """Forward range/move/drift for every candle, in typical-ATR units."""
    h, l, c = (df[k].to_numpy(float) for k in ("high", "low", "close"))
    n = len(df)
    typical = atr(df).rolling(norm_lookback).median().to_numpy()
    fwd_hi = pd.Series(h[::-1]).rolling(horizon).max().to_numpy()[::-1]   # max of h[t..t+horizon-1]
    fwd_lo = pd.Series(l[::-1]).rolling(horizon).min().to_numpy()[::-1]
    hi = np.full(n, np.nan)
    lo = np.full(n, np.nan)
    hi[:-1], lo[:-1] = fwd_hi[1:], fwd_lo[1:]                               # candles t+1 .. t+horizon
    end = np.full(n, np.nan)
    end[: n - horizon] = c[horizon:]
    return pd.DataFrame({
        "typical_atr": typical,
        "range": (hi - lo) / typical,
        "move": np.abs(end - c) / typical,
        "drift": (end - c) / typical,
    }, index=df.index)


def expansion_study(df: pd.DataFrame, condition, horizon: int = 12, start=None, norm_lookback: int = 100,
                    runs: int = 500, seed: int = 0) -> ExpansionStudy:
    """Compare the forward range after compression onsets with random candles."""
    mask = condition.evaluate(FeatureCache(df)).to_numpy()
    onset = mask & ~np.r_[False, mask[:-1]]
    fs = forward_stats(df, horizon, norm_lookback)
    valid = fs[["range", "move"]].notna().all(axis=1).to_numpy().copy()
    if start is not None:
        t0 = pd.Timestamp(start)
        t0 = t0.tz_localize("UTC") if t0.tz is None else t0
        valid &= df.index >= t0
    pick = onset & valid
    on = fs[pick]
    rng = np.random.default_rng(seed)
    pool = np.flatnonzero(valid)
    k = int(pick.sum())
    rows = []
    for i in range(runs if k else 0):
        idx = rng.choice(pool, size=k, replace=False)
        sub = fs.iloc[idx]
        rows.append({"run": i, "range": sub["range"].mean(), "move": sub["move"].mean(),
                     "drift": sub["drift"].mean()})
    base = pd.DataFrame(rows)
    summary = {
        "onsets": k,
        "range": float(on["range"].mean()) if k else np.nan,
        "move": float(on["move"].mean()) if k else np.nan,
        "drift": float(on["drift"].mean()) if k else np.nan,
        "random_range": float(base["range"].median()) if k else np.nan,
        "random_move": float(base["move"].median()) if k else np.nan,
        "random_range_ge": float((base["range"] >= on["range"].mean()).mean()) if k else np.nan,
        "random_move_ge": float((base["move"] >= on["move"].mean()).mean()) if k else np.nan,
    }
    return ExpansionStudy(on, summary, base)
