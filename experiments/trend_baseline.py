"""Trend-following baseline: the benchmark other ideas have to beat.

Donchian channel breakouts (enter on a close beyond the N-candle high/low,
exit on the shorter channel) on 4h and 6h, long-only and long+short, with
volatility-targeted sizing (25%/yr per position, 3 ATR protective stop, no
target), following the research summary's recommendation (section 1.1).

Run:  python scripts/run_experiment.py experiments/trend_baseline.py
"""

from baat.backtest import AtrStop, Risk
from baat.experiments import Experiment

EXPERIMENT = Experiment(
    name="trend_baseline_donchian",
    strategy="donchian_breakout",
    grid={"entry": [20, 30, 40, 55], "exit": [10, 20]},
    risks={
        "vol25": Risk(sizing="vol_target", vol_target=0.25, stop=AtrStop(3.0), target=None, max_leverage=2.0),
    },
    timeframes=["4h", "6h"],
    directions=["long", "both"],
    folds=4,
    notes="Section 1.1 of the research summary. Single asset, 10 months: expect low power.",
)
