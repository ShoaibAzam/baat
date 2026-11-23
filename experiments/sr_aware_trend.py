"""Do trend trades do better when they know about major daily resistance?

EMA 100 trend (4h, long only, the best simple rule on v3), with and without the
condition "at least N daily ATRs of room to the next major daily resistance"
(major levels: strongest daily pivots of the last year + previous week/month
high and low). Same evaluation window as the finalists.

  ema100   no S/R check (the benchmark)
  room1 / room2 / room3   entries need 1 / 2 / 3 daily ATRs of room

Run:  python scripts/run_experiment.py experiments/sr_aware_trend.py --version v3 --split train --jobs 8 --symbols "..."
"""

from baat.experiments import Experiment
from baat.signals import LIBRARY


def sr_aware(variant: str = "ema100"):
    if variant == "ema100":
        return LIBRARY["trend_finalist"](system="ema100")
    s = LIBRARY["trend_finalist"](system="ema100_room", room_atr=float(variant[4:]))
    s.name = f"finalist_ema100_{variant}"
    return s


EXPERIMENT = Experiment(
    name="sr_aware_trend",
    strategy=sr_aware,
    grid={"variant": ["ema100", "room1", "room2", "room3"]},
    timeframes=["4h"],
    directions=["both"],
    folds=4,
    warmup=200,
    warmup_days=210,
    random_runs=20,
    notes="EMA 100 trend with and without room to the next major daily resistance.",
)
