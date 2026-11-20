"""Support/resistance levels: pivots -> clusters -> scored levels.

Two ways to get levels:

- ``build_sr_levels(df)``: looks at the whole window at once, including
  candles after each pivot. Identical to the original exploration script
  (tests pin it). Use it for charts and exploration only.
- ``levels_as_of(df, t)`` / ``rolling_levels(df)``: only use what was known
  at each candle. Use these for anything that simulates trading.
"""

from .cluster import cluster_levels
from .pivots import detect_pivots, rank_pivots
from .score import build_sr_levels, level_tolerance, score_levels
from .causal import confirmed_pivots, levels_as_of, rolling_levels
from .round import round_levels
from .swings import zigzag
from .fib import fib_levels

__all__ = [
    "cluster_levels", "detect_pivots", "rank_pivots", "build_sr_levels", "level_tolerance",
    "score_levels", "confirmed_pivots", "levels_as_of", "rolling_levels", "round_levels", "zigzag", "fib_levels",
]
