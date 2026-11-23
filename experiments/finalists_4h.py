"""Finalists, part 1: the simple trend benchmark, and our building blocks added to it one at a time.

All on 4h candles, same coins, same evaluation window as finalists_15m.py
(warmup_days: every coin's evaluation starts 210 days after its first candle,
so the 200-day average is ready and both files cover the same dates).

  ema100 / ema150 / ema200   EMA trend, long only (EMA 100 on 4h was the best rule on v3)
  ema100_conf                + 3-category confluence on entries
  ema100_ma200               + daily 200-day trend filter on entries
  ema100_pshort              + pattern shorts in downtrends (the one block with clear evidence)
  donchian                   Donchian 20/10, long only (second benchmark)

Compare both files together, by median Sharpe across coins and the worst coin:
    python scripts/summarize_experiment.py finalists_4h finalists_15m

Run:  python scripts/run_experiment.py experiments/finalists_4h.py --version v3 --split train --jobs 8 --symbols "..."
"""

from baat.experiments import Experiment
from baat.signals.library import FINALIST_SYSTEMS

EXPERIMENT = Experiment(
    name="finalists_4h",
    strategy="trend_finalist",
    grid={"system": list(FINALIST_SYSTEMS)},
    timeframes=["4h"],
    directions=["both"],          # long-only systems simply have no short entries
    folds=4,
    warmup=200,
    warmup_days=210,
    random_runs=20,
    notes="Finalists (4h): EMA trend benchmark, building blocks added one at a time, Donchian.",
)
