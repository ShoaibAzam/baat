"""Question 2: does trading only with the daily trend fix the multi-pattern strategy?

Same strategy as experiments/multi_pattern.py (4h setups, which held up on
v2), with an optional daily trend filter: longs only while the daily close is
above its N-day simple average, shorts only while below. trend_ma=0 means no
filter (the v2 baseline). Longs, shorts and both are run separately, so the
results show which side carries the profit and whether the filter helps it.

The evaluation starts after ~210 days of 15m candles in every combination,
so the 200-day average is ready and all combinations cover the same period.

Run:  python scripts/run_experiment.py experiments/multi_pattern_trend.py --split train --symbols BTCUSDT,ETHUSDT,SOLUSDT,BNBUSDT,XRPUSDT
"""

from baat.experiments import Experiment
from baat.signals import LIBRARY, ind, price


def multi_pattern_trend(min_categories: int = 3, trend_ma: int = 0, setup_tf: str = "4h"):
    strat = LIBRARY["multi_pattern"](setup_tf=setup_tf, min_categories=min_categories)
    if not trend_ma:
        return strat
    up = price("close", tf="1d") > ind("sma", length=trend_ma, tf="1d")
    return strat.with_filters(long=up, short=~up, name=f"{strat.name}+trend{trend_ma}")


EXPERIMENT = Experiment(
    name="multi_pattern_trend",
    strategy=multi_pattern_trend,
    grid={"min_categories": [3, 4], "trend_ma": [0, 100, 200]},
    timeframes=["15m"],
    directions=["long", "short", "both"],
    folds=4,
    warmup=20_000,      # ~208 days of 15m candles: the 200-day average is ready in every combination
    random_runs=20,
    notes="Question 2: daily trend filter on/off, longs vs shorts.",
)
