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

# Round 3 (added after round 2): robustness of "lgbm, 24h, band 40%" (+47%/yr, Sharpe 1.28 in the
# comparison window, chosen after seeing results): neighbouring settings, other seeds, a
# volatility target. Also run on the extra early window (stage "early").
VERSIONS += [
    Version("lgbm, 24h, band 30%", model="lgbm", horizon=24, band=0.3),
    Version("lgbm, 24h, band 50%", model="lgbm", horizon=24, band=0.5),
    Version("lgbm, 12h, band 40%", model="lgbm", horizon=12, band=0.4),
    Version("lgbm, 24h, top/bottom 10%, band 30%", model="lgbm", horizon=24, quantile=0.1, band=0.3),
    Version("lgbm, 24h, top/bottom 30%, band 50%", model="lgbm", horizon=24, quantile=0.3, band=0.5),
    Version("lgbm, 24h, band 40%, seed 1", model="lgbm", horizon=24, band=0.4, seed=1),
    Version("lgbm, 24h, band 40%, seed 2", model="lgbm", horizon=24, band=0.4, seed=2),
    Version("lgbm, 24h, band 40%, 20% vol target", model="lgbm", horizon=24, band=0.4, vol_target=0.20),
    Version("ridge, 24h, band 40%", model="ridge", horizon=24, band=0.4),
    Version("random, 24h, band 40%", model="random", horizon=24, band=0.4),
]

# Round 4 (written 2026-11-24 before running it). Every version below is run on BOTH the compare
# window (2023-07 to 2024-12) and the early window (2022-01 to 2023-06).
# (train_every=4 added before any round-4 result existed: the first launch timed out.)
# SELECTION RULE, fixed now: the round-4 version with the highest LOWER of its two Sharpe ratios is
# the ML candidate for the gate; ties within 0.05 go to the simpler version (fewer seeds, no derivs).
S3 = (0, 1, 2)
VERSIONS += [
    Version("R4 lgbm 24h band40 3seeds", model="lgbm", train_every=4, horizon=24, band=0.4, seeds=S3),
    Version("R4 lgbm 24h band40 derivs", model="lgbm", train_every=4, horizon=24, band=0.4, derivs=True),
    Version("R4 lgbm 24h band40 derivs 3seeds", model="lgbm", train_every=4, horizon=24, band=0.4, derivs=True, seeds=S3),
    Version("R4 lgbm 12h-target daily band40 3seeds", model="lgbm", train_every=4, horizon=12, rebalance=24, band=0.4, seeds=S3),
    Version("R4 lgbm 12h-target daily band40 derivs 3seeds", model="lgbm", train_every=4, horizon=12, rebalance=24, band=0.4,
            derivs=True, seeds=S3),
    Version("R4 lgbm 4h-target daily band40 derivs 3seeds", model="lgbm", train_every=4, horizon=4, rebalance=24, band=0.4,
            derivs=True, seeds=S3),
    Version("R4 lgbm 48h 2-day band40 derivs 3seeds", model="lgbm", train_every=4, horizon=48, rebalance=48, band=0.4,
            derivs=True, seeds=S3),
    Version("R4 lgbm 72h-target daily band40 derivs 3seeds", model="lgbm", train_every=4, horizon=72, rebalance=24, band=0.4,
            derivs=True, seeds=S3),
]
