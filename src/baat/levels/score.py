import numpy as np
import pandas as pd
from scipy.stats import rankdata

from ..indicators import atr
from .cluster import cluster_levels
from .pivots import detect_pivots, rank_pivots


def level_tolerance(df: pd.DataFrame, atr_mult: float = 0.15, atr_period: int = 14) -> float:
    """Half-width of a level band: ``atr_mult`` x the median ATR over ``df``."""
    return float(np.nanmedian(atr(df, atr_period, method="sma")) * atr_mult)


LEVEL_COLUMNS = ["price", "touches", "band_low", "band_high", "composite_score", "avg_pivot_rank", "rank"]


def score_level_arrays(prices: np.ndarray, ranks: np.ndarray, tol: float) -> dict[str, np.ndarray]:
    """Array version of ``score_levels`` (no pandas; used in tight loops).

    Returns a dict of equal-length arrays keyed by ``LEVEL_COLUMNS``, sorted
    best level first.
    """
    prices = np.asarray(prices, dtype=float)
    ranks = np.asarray(ranks, dtype=float)
    clusters = cluster_levels(prices, tolerance=tol)
    k = len(clusters)
    price = np.array([np.mean(c) for c in clusters], dtype=float)
    touches = np.zeros(k, dtype=int)
    score = np.zeros(k)
    avg_rank = np.full(k, np.nan)
    for j in range(k):
        inside = (prices >= price[j] - tol) & (prices <= price[j] + tol)
        touches[j] = int(inside.sum())
        r = ranks[inside]
        r = r[~np.isnan(r)]
        if len(r):
            avg_rank[j] = float(np.mean(r))
            score[j] = sum(1.0 / x for x in r) * touches[j] ** 1.5 / (1 + avg_rank[j] / 10.0)
    order = np.lexsort((price, -touches, -score))  # score desc, touches desc, price asc
    price, touches, score, avg_rank = price[order], touches[order], score[order], avg_rank[order]
    level_rank = rankdata(-score, method="min").astype(int) if k else np.zeros(0, dtype=int)
    return {
        "price": price, "touches": touches, "band_low": price - tol, "band_high": price + tol,
        "composite_score": score, "avg_pivot_rank": avg_rank, "rank": level_rank,
    }


def score_levels(prices: np.ndarray, ranks: np.ndarray, tol: float) -> pd.DataFrame:
    """Cluster pivot prices into levels and score them.

    ``prices`` and ``ranks`` are aligned arrays: one entry per pivot, ``rank``
    being its swing-size rank (1 = largest swing). Each cluster becomes a
    level ``mean +/- tol``; every pivot inside that band counts as a touch,
    and the level scores::

        score = sum(1/rank) * touches**1.5 / (1 + mean_rank / 10)

    Returns columns price, touches, band_low, band_high, composite_score,
    avg_pivot_rank, rank (1 = best), sorted best first.
    """
    return pd.DataFrame(score_level_arrays(prices, ranks, tol), columns=LEVEL_COLUMNS)


def build_sr_levels(
    df: pd.DataFrame,
    pivot_order: int = 8,
    atr_mult: float = 0.15,
    atr_period: int = 14,
) -> tuple[pd.DataFrame, float]:
    """Find and score support/resistance levels using the whole of ``df``.

    Note: this looks at every candle in ``df``, including candles after each
    pivot and unconfirmed pivots near the end, so it is for charting and
    exploration only. For anything that simulates trading, use
    ``levels_as_of`` / ``rolling_levels``.

    1. Detect swing highs/lows (``pivot_order`` candles each side).
    2. Cluster pivot prices with a tolerance of ``atr_mult`` x median ATR.
    3. Score each level (see ``score_levels``).

    Returns ``(levels, tolerance)``.
    """
    tol = level_tolerance(df, atr_mult, atr_period)
    high_idx, low_idx = detect_pivots(df, order=pivot_order)
    pivot_idx = np.concatenate([high_idx, low_idx])
    pivot_prices = np.concatenate([df["high"].to_numpy()[high_idx], df["low"].to_numpy()[low_idx]])
    ranked = rank_pivots(df, order=pivot_order)
    rank_of = dict(zip(ranked["index"], ranked["rank"])) if len(ranked) else {}
    ranks = np.array([rank_of.get(i, np.nan) for i in pivot_idx], dtype=float)
    return score_levels(pivot_prices, ranks, tol), tol
