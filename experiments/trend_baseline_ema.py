"""Trend-following baseline, second family: price vs a sloping EMA.

Run:  python scripts/run_experiment.py experiments/trend_baseline_ema.py
"""

from baat.backtest import AtrStop, Risk
from baat.experiments import Experiment

EXPERIMENT = Experiment(
    name="trend_baseline_ema",
    strategy="ema_trend",
    grid={"length": [30, 50, 100], "slope_bars": [3, 5, 10]},
    risks={
        "vol25": Risk(sizing="vol_target", vol_target=0.25, stop=AtrStop(3.0), target=None, max_leverage=2.0),
    },
    timeframes=["4h", "6h"],
    directions=["long", "both"],
    folds=4,
)
