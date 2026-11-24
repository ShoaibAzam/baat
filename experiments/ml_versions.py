"""Versions of the ML ranking model to compare (scripts/ml_model.py compare).

Add as many as you like; every run is logged (experiments/ml_trials.jsonl) and counted.
The first four are the comparisons any learned model must beat.
"""

from baat.experiments.ml import Version

VERSIONS = [
    Version("random rankings, 4h", model="random"),
    Version("momentum 24h rank, 4h", model="momentum"),
    Version("ridge, 4h", model="ridge"),
    Version("lgbm, 4h", model="lgbm"),
    Version("lgbm, 12h", model="lgbm", horizon=12),
    Version("lgbm, 24h", model="lgbm", horizon=24),
    Version("lgbm, 4h, long only", model="lgbm", long_only=True),
]

# Round 2 (added after round 1): the 4h signal is the strongest (IC 0.039) but turnover eats it.
# Trade less: smooth each coin's predictions over a day (6 rebalances) and/or keep holdings while
# they stay in the top/bottom 40%.
VERSIONS += [
    Version("lgbm, 4h, band 40%", model="lgbm", band=0.4),
    Version("lgbm, 4h, smoothed 1 day", model="lgbm", smooth=6),
    Version("lgbm, 4h, smoothed 1 day, band 40%", model="lgbm", smooth=6, band=0.4),
    Version("lgbm, 4h, smoothed 2 days, band 40%", model="lgbm", smooth=12, band=0.4),
    Version("lgbm, 24h, band 40%", model="lgbm", horizon=24, band=0.4),
]
