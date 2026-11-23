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
    COMPRESSION, bb_squeeze, broke_resistance, broke_support, close, compression, high, ind,
    inside_bar, low, low_volatility, narrow_range, near_resistance, near_support, open_,
    pattern_level, pattern_signal, price, room_to_resistance, room_to_support,
    fib, fib_target, in_fib_zone, cvd_rising, cvd_falling, absorption, structure_trend, structure_break,
    divergence, trending, ranging, zone_level, at_zone, level,
    touched_resistance, touched_support, volume,
    major_support, major_resistance, room_to_major, in_range, rejected_major,
    btc_regime, btc_bull, btc_bear, flush_candle,
)
from .market_data import (
    crowded_longs, cme_gap, days_to_expiry, funding_rate, long_short_ratio, open_interest_change, taker_buy_share,
)
from .core import (
    NEVER, Condition, Feature, FeatureCache, RuleStrategy, at_least, at_least_categories, category_score,
    score,
)
from .library import LIBRARY

__all__ = [
    "Condition", "Feature", "FeatureCache", "RuleStrategy", "NEVER", "LIBRARY", "score", "at_least", "category_score", "at_least_categories",
    "ind", "price", "close", "open_", "high", "low", "volume",
    "touched_support", "touched_resistance", "broke_resistance", "broke_support",
    "near_support", "near_resistance",
    "bb_squeeze", "narrow_range", "inside_bar", "low_volatility", "compression", "COMPRESSION",
    "pattern_signal", "pattern_level", "room_to_resistance", "room_to_support",
    "fib", "fib_target", "in_fib_zone", "cvd_rising", "cvd_falling", "absorption", "structure_trend",
    "structure_break", "divergence", "trending", "ranging", "zone_level", "at_zone", "level",
    "major_support", "major_resistance", "room_to_major", "in_range", "rejected_major",
    "btc_regime", "btc_bull", "btc_bear", "flush_candle",
    "funding_rate", "open_interest_change", "long_short_ratio", "taker_buy_share", "days_to_expiry", "cme_gap",
    "crowded_longs",
]
