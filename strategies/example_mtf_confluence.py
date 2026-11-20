"""Example: multi-timeframe confluence, built by hand so every piece is visible.

    python scripts/backtest.py --file strategies/example_mtf_confluence.py --tf 15m

The idea (longs; shorts mirror it):
  - daily:  the trend is up (daily close above the daily 50 EMA)       -> context
  - 4h:     a bull flag or rectangle broke out in the last 6 hours     -> setup
  - 1h:     momentum agrees (1h RSI above 50)                          -> confirmation
  - 15m:    a fresh breakout of the last 2 hours' high                 -> entry trigger
  - taker flow on 15m favours buyers                                   -> confirmation
and require the setup + trigger, plus at least 2 of the 3 confirmations.

Higher-timeframe values only appear once their candle has closed, so there is
no look-ahead. Stops and targets come from the 4h pattern; the trade is then
managed (stop to entry at +1R, trailing at 3 ATR).
Change any line; anything in `baat.indicators` can be used through ind(...).
"""

from baat.backtest import risk_preset
from baat.signals import (
    RuleStrategy, at_least, close, high, ind, low, pattern_level, pattern_signal, price,
)

HOLD = 24                     # setup stays active for 24 x 15m = 6 hours

# context and confirmations
daily_up = price("close", tf="1d") > ind("ema", length=50, tf="1d")
rsi_1h = ind("rsi", length=14, tf="1h")
flow = ind("taker_buy_ratio", length=4)

# 4h setups: flags or rectangles (rectangles also after a failed break)
flag_up = pattern_signal("flag", side="long", tf="4h").within(HOLD)
flag_dn = pattern_signal("flag", side="short", tf="4h").within(HOLD)
rect_up = pattern_signal("rectangle", side="long", tf="4h").within(HOLD)
rect_dn = pattern_signal("rectangle", side="short", tf="4h").within(HOLD)

# stop/target: the flag's levels, or the rectangle's if it was a rectangle setup
def level(which):
    flag = pattern_level("flag", which, tf="4h")
    rect = pattern_level("rectangle", which, tf="4h")
    return flag.or_else(rect).hold(HOLD)


# 15m entry trigger
breakout_up = close > high.rolling_max(8).shift(1)
breakout_dn = close < low.rolling_min(8).shift(1)

strategy = RuleStrategy(
    long_entry=(flag_up | rect_up) & breakout_up & at_least(2, daily_up, rsi_1h > 50, flow > 0.5),
    short_entry=(flag_dn | rect_dn) & breakout_dn & at_least(2, ~daily_up, rsi_1h < 50, flow < 0.5),
    long_stop_level=level("long_stop"),
    short_stop_level=level("short_stop"),
    long_target_level=level("long_target"),
    short_target_level=level("short_target"),
    name="example_mtf_confluence",
    # pattern levels, then stop to entry at +1R and trail at 3 ATR; compare with
    # --risk-preset pattern (no management) or pattern_partial (take half at +1R)
    default_risk=risk_preset("pattern_managed"),
)
