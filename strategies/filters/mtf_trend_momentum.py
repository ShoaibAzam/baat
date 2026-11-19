"""Confluence filter: add multi-timeframe confirmation to any rule-based strategy.

    python scripts/backtest.py --strategy sr_bounce --tf 15m --filter strategies/filters/mtf_trend_momentum.py

A long entry from the base strategy is only taken when at least 3 of these 4
agree (shorts mirror it):
  1. daily trend up:     daily close above the daily 50 EMA
  2. 4h trend up:        4h 20 EMA above the 4h 50 EMA
  3. 1h momentum:        1h RSI above 50
  4. buyers active now:  taker buy ratio above 0.5 on the strategy's own candles

Higher-timeframe values only count once their candle has closed.
Change the conditions or the required count to taste.
"""

from baat.signals import at_least, ind, price

daily_up = price("close", tf="1d") > ind("ema", length=50, tf="1d")
h4_up = ind("ema", length=20, tf="4h") > ind("ema", length=50, tf="4h")
h1_rsi = ind("rsi", length=14, tf="1h")
takers = ind("taker_buy_ratio", length=4)

long_filter = at_least(3, daily_up, h4_up, h1_rsi > 50, takers > 0.5)
short_filter = at_least(3, ~daily_up, ~h4_up, h1_rsi < 50, takers < 0.5)
