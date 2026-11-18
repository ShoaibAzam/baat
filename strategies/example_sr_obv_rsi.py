"""Example strategy file: copy this, change the rules, then run

    python scripts/backtest.py --file strategies/example_sr_obv_rsi.py

The file must define a variable called `strategy`. Any registered indicator
can be used via ind(name, ...); see `python -c "from baat.indicators import
available; print(available())"` for the list.
"""

from baat.signals import RuleStrategy, ind, touched_resistance, touched_support

obv = ind("obv")
rsi = ind("rsi", length=14)

strategy = RuleStrategy(
    # Buy when support holds, OBV has risen over 10 candles and RSI isn't overbought
    long_entry=touched_support(top=5) & obv.rising(10) & (rsi < 60),
    # Short when resistance holds, OBV has fallen and RSI isn't oversold
    short_entry=touched_resistance(top=5) & obv.falling(10) & (rsi > 40),
    # Leave early if momentum turns stretched; otherwise the stop/target decide
    long_exit=rsi > 75,
    short_exit=rsi < 25,
    name="example_sr_obv_rsi",
)
