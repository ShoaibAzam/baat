"""Build strategies from conditions, plug and play.

    from baat.signals import RuleStrategy, ind, close, touched_support, touched_resistance

    strategy = RuleStrategy(
        long_entry=touched_support() & ind("obv").rising(10),
        short_entry=touched_resistance() & ind("obv").falling(10),
        long_exit=ind("rsi") > 70,
        name="my_idea",
    )
    run_backtest(df, strategy, risk=Risk(...))

Anything registered in ``baat.indicators`` can be used through ``ind(name, ...)``.
"""

from .conditions import (
    broke_resistance, broke_support, close, high, ind, low, near_resistance, near_support,
    open_, price, touched_resistance, touched_support, volume,
)
from .core import NEVER, Condition, Feature, FeatureCache, RuleStrategy
from .library import LIBRARY

__all__ = [
    "Condition", "Feature", "FeatureCache", "RuleStrategy", "NEVER", "LIBRARY",
    "ind", "price", "close", "open_", "high", "low", "volume",
    "touched_support", "touched_resistance", "broke_resistance", "broke_support",
    "near_support", "near_resistance",
]
