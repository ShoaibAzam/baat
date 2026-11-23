"""Finalists, part 2: the pattern_trend versions (15m entries), on the same window as finalists_4h.py.

  channel_long   channel-breakout longs only (the v2 finalist without its shorts)
  channel_both   the v2 finalist as it was: channel longs and shorts
  hybrid         channel-breakout longs + pattern-breakdown shorts

All: daily 200-day trend filter, 3-category confluence, 20-candle 4h channel exit,
stop 2 daily ATRs, close after one week at the latest (the best setup on v2).

Run:  python scripts/run_experiment.py experiments/finalists_15m.py --version v3 --split train --jobs 8 --symbols "..."
"""

from dataclasses import replace

from baat.backtest import AtrStop, Risk
from baat.experiments import Experiment
from baat.signals import LIBRARY


def finalist_15m(system: str = "channel_long"):
    entry = "hybrid" if system == "hybrid" else "channel"
    s = LIBRARY["pattern_trend"](entry=entry, exit_channel=20)
    if system == "channel_long":
        s = replace(s, short_entry=None, short_exit=None, params=dict(s.params), name=s.name + "_long")
    return s


EXPERIMENT = Experiment(
    name="finalists_15m",
    strategy=finalist_15m,
    grid={"system": ["channel_long", "channel_both", "hybrid"]},
    risks={"d2_1w": Risk(stop=AtrStop(2.0), atr_tf="1d", target=None, max_bars=672)},
    timeframes=["15m"],
    directions=["both"],
    folds=4,
    warmup=500,
    warmup_days=210,
    random_runs=20,
    notes="Finalists (15m): pattern_trend channel longs, channel both sides, hybrid.",
)
