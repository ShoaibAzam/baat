"""Compression as a filter on the EMA-trend lead (research summary, section 1.4).

Note: the expansion study found compression is followed by *smaller* moves
on this data, so a gain is not expected; this checks whether the filter helps
anyway (e.g. by skipping bad entries). The EMA settings are the earlier best
(6h, EMA 50, slope 10) - a choice made after seeing results, which the trial
count accounts for.

Run:  python scripts/run_experiment.py experiments/compression_filters.py
"""

from baat.experiments import Experiment

EXPERIMENT = Experiment(
    name="ema_trend_compression_filter",
    strategy="ema_trend_filtered",
    grid={"length": [50], "slope_bars": [10], "squeeze": ["none", "bb", "nr7", "inside", "atr"]},
    timeframes=["4h", "6h"],
    directions=["long"],
    folds=4,
)
