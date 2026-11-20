"""Every chart pattern at once, with category-aware confluence (the owner's combined experiment).

Whichever pattern (cup and handle, flag/pennant, rectangle, triangle/wedge,
head and shoulders, double top/bottom, spring/upthrust) breaks out on the
setup timeframe, is triggered on 15m, and passes the confluence check, is
traded: stop at the pattern's invalidation, TP1 at the next confluence zone
(or the Fibonacci projection), TP2 at the measured move.

The grid varies the setup timeframe and how many confluence categories must
agree. With 8 months of data the trade counts are small: read the results
as a smoke test of the machinery, not as validation.

Run:  python scripts/run_experiment.py experiments/multi_pattern.py
"""

from baat.experiments import Experiment

EXPERIMENT = Experiment(
    name="multi_pattern_confluence",
    strategy="multi_pattern",
    grid={"setup_tf": ["1h", "4h"], "min_categories": [2, 3, 4]},
    timeframes=["15m"],
    directions=["both"],
    folds=4,
    warmup=500,
    random_runs=20,
)
