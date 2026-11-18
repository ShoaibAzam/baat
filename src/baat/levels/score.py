import numpy as np
import pandas as pd

from ..indicators import atr
from .cluster import cluster_levels
from .pivots import detect_pivots, rank_pivots


def level_tolerance(df: pd.DataFrame, atr_mult: float = 0.15, atr_period: int = 14) -> float:
    """Half-width of a level band: ``atr_mult`` x the median ATR over ``df``."""
    return float(np.nanmedian(atr(df, atr_period, method="sma")) * atr_mult)


def build_sr_levels(
    df: pd.DataFrame,
    pivot_order: int = 8,
    atr_mult: float = 0.15,
    atr_period: int = 14,
) -> tuple[pd.DataFrame, float]:
    """Find and score support/resistance levels in ``df``.

    1. Detect swing highs/lows (``pivot_order`` candles each side).
    2. Cluster all pivot prices with a tolerance of ``atr_mult`` x median ATR.
    3. For each cluster, count pivots inside ``mean +/- tolerance`` and score::

           score = sum(1/rank) * touches**1.5 / (1 + mean_rank / 10)

       where ``rank`` is each touching pivot's swing-size rank.

    Returns ``(levels, tolerance)``; ``levels`` has columns price, touches,
    band_low, band_high, composite_score, avg_pivot_rank, rank (1 = best),
    sorted best first.
    """
    tol = level_tolerance(df, atr_mult, atr_period)

    high_idx, low_idx = detect_pivots(df, order=pivot_order)
    pivot_idx = np.concatenate([high_idx, low_idx])
    pivot_prices = np.concatenate([df["high"].to_numpy()[high_idx], df["low"].to_numpy()[low_idx]])

    ranked = rank_pivots(df, order=pivot_order)
    rank_of = dict(zip(ranked["index"], ranked["rank"])) if len(ranked) else {}

    rows = []
    for cluster in cluster_levels(pivot_prices, tolerance=tol):
        price = float(np.mean(cluster))
        band_low, band_high = price - tol, price + tol
        touching = pivot_idx[(pivot_prices >= band_low) & (pivot_prices <= band_high)]
        ranks = [rank_of[i] for i in touching if i in rank_of]
        if ranks:
            avg_rank = np.mean(ranks)
            score = sum(1.0 / r for r in ranks) * len(touching) ** 1.5 / (1 + avg_rank / 10.0)
        else:
            avg_rank, score = np.nan, 0.0
        rows.append(
            {
                "price": price,
                "touches": int(len(touching)),
                "band_low": band_low,
                "band_high": band_high,
                "composite_score": score,
                "avg_pivot_rank": avg_rank,
            }
        )

    levels = pd.DataFrame(rows)
    levels = levels.sort_values(
        ["composite_score", "touches", "price"], ascending=[False, False, True]
    ).reset_index(drop=True)
    levels["rank"] = levels["composite_score"].rank(ascending=False, method="min").astype(int)
    return levels, tol
