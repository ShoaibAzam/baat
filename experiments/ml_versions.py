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
