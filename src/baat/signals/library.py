"""Named starting strategies built with the condition builder.

These are hypotheses to test, not recommendations. Each factory takes
keyword parameters, so ``scripts/backtest.py --strategy sr_bounce --param top=3``
works.
"""

from .conditions import (
    broke_resistance, broke_support, close, ind, touched_resistance, touched_support, volume,
)
from .core import RuleStrategy


def ema_cross(fast: int = 9, slow: int = 21) -> RuleStrategy:
    """Long when the fast EMA crosses above the slow one, short on the opposite cross."""
    f, s = ind("ema", length=fast), ind("ema", length=slow)
    up, down = f.crosses_above(s), f.crosses_below(s)
    return RuleStrategy(long_entry=up, long_exit=down, short_entry=down, short_exit=up,
                        name=f"rules_ema_cross_{fast}_{slow}", params=dict(fast=fast, slow=slow))


def sr_bounce(top: int = 5, lookback: int = 720) -> RuleStrategy:
    """Buy when a support level holds, sell short when a resistance level holds."""
    p = dict(top=top, lookback=lookback)
    return RuleStrategy(long_entry=touched_support(**p), short_entry=touched_resistance(**p),
                        name="sr_bounce", notes="level held on the touch candle", params=p)


def sr_bounce_obv(top: int = 5, lookback: int = 720, obv_bars: int = 10) -> RuleStrategy:
    """sr_bounce, but only when OBV agrees (rising for longs, falling for shorts)."""
    p = dict(top=top, lookback=lookback)
    obv = ind("obv")
    return RuleStrategy(
        long_entry=touched_support(**p) & obv.rising(obv_bars),
        short_entry=touched_resistance(**p) & obv.falling(obv_bars),
        name="sr_bounce_obv", notes="bounce confirmed by OBV direction",
        params={**p, "obv_bars": obv_bars},
    )


def sr_bounce_trend(top: int = 5, lookback: int = 720, ema: int = 200) -> RuleStrategy:
    """sr_bounce, only in the direction of the trend (price above/below a long EMA)."""
    p = dict(top=top, lookback=lookback)
    trend = ind("ema", length=ema)
    return RuleStrategy(
        long_entry=touched_support(**p) & (close > trend),
        short_entry=touched_resistance(**p) & (close < trend),
        name="sr_bounce_trend", notes="bounces with the trend only", params={**p, "ema": ema},
    )


def sr_breakout(top: int = 5, lookback: int = 720, buffer_atr: float = 0.25) -> RuleStrategy:
    """Buy a close above resistance, short a close below support."""
    p = dict(top=top, lookback=lookback, buffer_atr=buffer_atr)
    return RuleStrategy(long_entry=broke_resistance(**p), short_entry=broke_support(**p),
                        name="sr_breakout", notes="close beyond a level by buffer_atr ATR", params=p)


def sr_breakout_volume(top: int = 5, lookback: int = 720, buffer_atr: float = 0.25,
                       volume_mult: float = 1.5, taker: float = 0.55) -> RuleStrategy:
    """sr_breakout confirmed by high volume and aggressive buyers (or sellers)."""
    p = dict(top=top, lookback=lookback, buffer_atr=buffer_atr)
    loud = volume > volume_mult * ind("volume_sma", length=20)
    tbr = ind("taker_buy_ratio")
    return RuleStrategy(
        long_entry=broke_resistance(**p) & loud & (tbr > taker),
        short_entry=broke_support(**p) & loud & (tbr < 1 - taker),
        name="sr_breakout_volume", notes="breakout with volume and taker-flow confirmation",
        params={**p, "volume_mult": volume_mult, "taker": taker},
    )


LIBRARY = {
    "rules_ema_cross": ema_cross,
    "sr_bounce": sr_bounce,
    "sr_bounce_obv": sr_bounce_obv,
    "sr_bounce_trend": sr_bounce_trend,
    "sr_breakout": sr_breakout,
    "sr_breakout_volume": sr_breakout_volume,
}
