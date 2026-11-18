import numpy as np
import pandas as pd
from scipy.signal import argrelextrema


def detect_pivots(df: pd.DataFrame, order: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Positions of swing highs and lows.

    A swing high is a candle whose high is >= the highs of the ``order``
    candles on each side (lows likewise). Note that this needs ``order``
    candles *after* the pivot, so a pivot is only known ``order`` candles
    later, and equal neighbouring highs both count.

    Returns integer positions ``(high_idx, low_idx)``.
    """
    high_idx = argrelextrema(df["high"].to_numpy(), np.greater_equal, order=order)[0]
    low_idx = argrelextrema(df["low"].to_numpy(), np.less_equal, order=order)[0]
    return high_idx, low_idx


def rank_pivots(df: pd.DataFrame, order: int = 5) -> pd.DataFrame:
    """Rank pivots by the size of the swing around them.

    For a swing high, the swing is measured against the lows of the
    ``order`` candles on each side (and the pivot candle itself); for a swing
    low, against the highs. Rank 1 is the largest swing.

    Columns: timestamp, price, type ('high'/'low'), index (position),
    period_min_price, period_max_price, period_avg_price, max_price_diff,
    avg_price_diff, price_diff_pct, rank. Sorted by rank.
    """
    high_idx, low_idx = detect_pivots(df, order=order)
    highs, lows = df["high"].to_numpy(), df["low"].to_numpy()

    rows = [
        {"timestamp": df.index[i], "price": highs[i], "type": "high", "index": i} for i in high_idx
    ] + [
        {"timestamp": df.index[i], "price": lows[i], "type": "low", "index": i} for i in low_idx
    ]
    if not rows:
        return pd.DataFrame()

    pivots = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)

    stats = []
    for i, price, kind in zip(pivots["index"], pivots["price"], pivots["type"]):
        lo, hi = max(0, i - order), min(len(df), i + order + 1)
        if kind == "high":
            window = lows[lo:hi]
            diffs = price - window
        else:
            window = highs[lo:hi]
            diffs = window - price
        max_diff = float(np.max(diffs))
        stats.append(
            (float(np.min(window)), float(np.max(window)), float(np.mean(window)),
             max_diff, float(np.mean(diffs)), max_diff / price * 100)
        )
    cols = ["period_min_price", "period_max_price", "period_avg_price",
            "max_price_diff", "avg_price_diff", "price_diff_pct"]
    pivots[cols] = pd.DataFrame(stats, columns=cols)
    pivots["rank"] = pivots["max_price_diff"].rank(ascending=False, method="min").astype(int)
    return pivots.sort_values("rank").reset_index(drop=True)
