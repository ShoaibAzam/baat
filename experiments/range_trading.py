"""Is range trading between major daily S/R worth pursuing?

range_trade: only while a coin is ranging (a major daily support and resistance
2.5-12 daily ATRs apart, daily efficiency ratio low), buy a rejection at major
support and sell a rejection at major resistance. Major levels: the strongest
daily pivots of the last year plus the previous week/month high and low.

  max_er      0.25 = only clearly sideways markets | 0.35 = a bit more permissive
  near_atr    how close (daily ATRs) the candle must come to the level: 0.3 | 0.6
  risk        to_opposite  stop just beyond the level, target just before the opposite one
              half_mid     half at the middle of the range, rest at the opposite level,
                           stop to entry after the first half
  timeframe   1h or 4h entries

Read it against random entries (random >= under 5%), and in the "By market
regime" table: range trading should earn in bear/sideways markets, where trend
following struggles.

Run:  python scripts/run_experiment.py experiments/range_trading.py --version v3 --split train --jobs 8 --symbols "..."
"""

from baat.backtest import Risk
from baat.backtest.risk import RISK_PRESETS, LevelStop
from baat.experiments import Experiment

EXPERIMENT = Experiment(
    name="range_trading",
    strategy="range_trade",
    grid={"max_er": [0.25, 0.35], "near_atr": [0.3, 0.6]},
    risks={
        "to_opposite": RISK_PRESETS["range"],
        "half_mid": Risk(stop=LevelStop(0.25), target=None, atr_tf="1d",
                         take_profits=(("tp1", 0.5), ("tp2", 0.5)), ladder_breakeven=True),
    },
    timeframes=["1h", "4h"],
    directions=["both"],
    folds=4,
    warmup=200,
    warmup_days=210,
    random_runs=20,
    notes="Range trading between major daily S/R, with a ranging-market filter.",
)
