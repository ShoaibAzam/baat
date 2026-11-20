"""Multi-pattern strategy with different stop rules (logged, so the comparison is counted).

The pattern's own stop (its invalidation level) can be far from the entry.
These variants cap the stop distance, keeping the pattern stop when it is
closer. Everything else is the strategy's default (pattern_ladder).

Run:  python scripts/run_experiment.py experiments/multi_pattern_stops.py
"""

from baat.backtest import risk_preset
from baat.experiments import Experiment

EXPERIMENT = Experiment(
    name="multi_pattern_stop_caps",
    strategy="multi_pattern",
    grid={"setup_tf": ["4h"], "min_categories": [3]},
    risks={
        "pattern stop": risk_preset("pattern_ladder"),
        "cap 1.5%": risk_preset("pattern_ladder", max_stop_pct=0.015),
        "cap 1%": risk_preset("pattern_ladder", max_stop_pct=0.01),
        "cap 4 ATR": risk_preset("pattern_ladder", max_stop_atr=4.0),
    },
    timeframes=["15m"],
    directions=["both"],
    folds=4,
    warmup=500,
    random_runs=20,
)
