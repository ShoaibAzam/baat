"""Squeeze breakout: channel breakout shortly after compression, with a 200-EMA trend filter.

Run:  python scripts/run_experiment.py experiments/squeeze_breakout.py
"""

from baat.experiments import Experiment

EXPERIMENT = Experiment(
    name="squeeze_breakout",
    strategy="squeeze_breakout",
    grid={"squeeze": ["bb", "nr7", "inside", "atr"], "channel": [20]},
    timeframes=["1h", "4h"],
    directions=["long", "both"],
    folds=4,
)
