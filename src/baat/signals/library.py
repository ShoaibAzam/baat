"""Named starting strategies built with the condition builder.

These are hypotheses to test, not recommendations. Each factory takes
keyword parameters, so ``scripts/backtest.py --strategy sr_bounce --param top=3``
works.
"""

from .conditions import (
    broke_resistance, broke_support, close, ind, touched_resistance, touched_support, volume,
)
from ..backtest.risk import LevelStop, LevelTarget, Risk
from .conditions import near_resistance, near_support
from .core import RuleStrategy


def ema_cross(fast: int = 9, slow: int = 21) -> RuleStrategy:
    """Long when the fast EMA crosses above the slow one, short on the opposite cross."""
    f, s = ind("ema", length=fast), ind("ema", length=slow)
    up, down = f.crosses_above(s), f.crosses_below(s)
    return RuleStrategy(long_entry=up, long_exit=down, short_entry=down, short_exit=up,
                        name=f"rules_ema_cross_{fast}_{slow}", params=dict(fast=fast, slow=slow))


def _levels(**p):
    """Features for the touched level and the nearest opposite level (for level stops/targets)."""
    ev = lambda col: ind("sr_events", column=col, **p)
    near = lambda col: ind("sr_nearest", column=col, top=p["top"], lookback=p["lookback"])
    return dict(
        long_stop_level=ev("touched_support_level"), short_stop_level=ev("touched_resistance_level"),
        long_target_level=near("sr_resistance"), short_target_level=near("sr_support"),
    )


def sr_bounce(top: int = 5, lookback: int = 720) -> RuleStrategy:
    """Buy when a support level holds, sell short when a resistance level holds."""
    p = dict(top=top, lookback=lookback)
    return RuleStrategy(long_entry=touched_support(**p), short_entry=touched_resistance(**p),
                        name="sr_bounce", notes="level held on the touch candle", params=p,
                        **_levels(**p))


def sr_bounce_level_risk(top: int = 5, lookback: int = 720, stop_buffer: float = 0.5,
                         min_reward: float = 1.5) -> RuleStrategy:
    """sr_bounce with the stop just beyond the level and the target before the next level."""
    s = sr_bounce(top=top, lookback=lookback)
    s.name = "sr_bounce_level_risk"
    s.notes = "stop beyond the touched level, target before the next level"
    s.params = {**s.params, "stop_buffer": stop_buffer, "min_reward": min_reward}
    s.default_risk = Risk(stop=LevelStop(stop_buffer), target=LevelTarget(), min_reward_r=min_reward)
    return s


def sr_limit_bounce(top: int = 5, lookback: int = 720, near_atr: float = 1.0, limit_bars: int = 3,
                    stop_buffer: float = 0.5, min_reward: float = 1.5) -> RuleStrategy:
    """Rest a limit order AT the support (or resistance) when price comes near it.

    Closest to what the edge study measured: the order fills at the level
    itself, the stop sits just beyond it, the target just before the next
    level, and trades offering less than ``min_reward`` R are skipped.
    """
    p = dict(top=top, lookback=lookback)
    sup = ind("sr_nearest", column="sr_support", **p)
    res = ind("sr_nearest", column="sr_resistance", **p)
    return RuleStrategy(
        long_entry=near_support(atr_mult=near_atr, **p),
        short_entry=near_resistance(atr_mult=near_atr, **p),
        long_entry_price=sup, short_entry_price=res,
        long_stop_level=sup, short_stop_level=res,
        long_target_level=res, short_target_level=sup,
        name="sr_limit_bounce", notes="limit order resting at the level",
        params={**p, "near_atr": near_atr, "limit_bars": limit_bars,
                "stop_buffer": stop_buffer, "min_reward": min_reward},
        default_risk=Risk(entry="limit", limit_bars=limit_bars, stop=LevelStop(stop_buffer),
                          target=LevelTarget(), min_reward_r=min_reward),
    )


def sr_bounce_obv(top: int = 5, lookback: int = 720, obv_bars: int = 10) -> RuleStrategy:
    """sr_bounce, but only when OBV agrees (rising for longs, falling for shorts)."""
    p = dict(top=top, lookback=lookback)
    obv = ind("obv")
    return RuleStrategy(
        long_entry=touched_support(**p) & obv.rising(obv_bars),
        short_entry=touched_resistance(**p) & obv.falling(obv_bars),
        name="sr_bounce_obv", notes="bounce confirmed by OBV direction",
        params={**p, "obv_bars": obv_bars}, **_levels(**p),
    )


def sr_bounce_trend(top: int = 5, lookback: int = 720, ema: int = 200) -> RuleStrategy:
    """sr_bounce, only in the direction of the trend (price above/below a long EMA)."""
    p = dict(top=top, lookback=lookback)
    trend = ind("ema", length=ema)
    return RuleStrategy(
        long_entry=touched_support(**p) & (close > trend),
        short_entry=touched_resistance(**p) & (close < trend),
        name="sr_bounce_trend", notes="bounces with the trend only", params={**p, "ema": ema},
        **_levels(**p),
    )


def _breakout_levels(**p):
    """Stop beyond the level just broken (it should now act as support/resistance)."""
    ev = lambda col: ind("sr_events", column=col, **p)
    near = lambda col: ind("sr_nearest", column=col, top=p["top"], lookback=p["lookback"])
    return dict(
        long_stop_level=ev("broke_resistance_level"), short_stop_level=ev("broke_support_level"),
        long_target_level=near("sr_resistance"), short_target_level=near("sr_support"),
    )


def sr_breakout(top: int = 5, lookback: int = 720, buffer_atr: float = 0.25) -> RuleStrategy:
    """Buy a close above resistance, short a close below support."""
    p = dict(top=top, lookback=lookback, buffer_atr=buffer_atr)
    return RuleStrategy(long_entry=broke_resistance(**p), short_entry=broke_support(**p),
                        name="sr_breakout", notes="close beyond a level by buffer_atr ATR", params=p,
                        **_breakout_levels(**p))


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
        params={**p, "volume_mult": volume_mult, "taker": taker}, **_breakout_levels(**p),
    )


LIBRARY = {
    "rules_ema_cross": ema_cross,
    "sr_bounce": sr_bounce,
    "sr_bounce_level_risk": sr_bounce_level_risk,
    "sr_limit_bounce": sr_limit_bounce,
    "sr_bounce_obv": sr_bounce_obv,
    "sr_bounce_trend": sr_bounce_trend,
    "sr_breakout": sr_breakout,
    "sr_breakout_volume": sr_breakout_volume,
}
