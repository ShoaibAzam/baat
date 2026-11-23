"""Question 4: do the exits cut winners short?

Same entries (4h setups, 3 or 4 confluence categories), different exits:

  ladder         current default: half at TP1 (next zone / Fibonacci), half at TP2
                 (measured move), stop to entry after TP1, 3 ATR trail after 2R
  measured_move  everything at the pattern's measured-move target (before 2026-11-23 this
                 silently fell back to 2R: the strategy didn't set a single target level)
  fixed_2r       target at 2x the risk
  fixed_3r       target at 3x the risk
  tp1_then_trail half at TP1, the rest trails at 3 ATR from the best price (no TP2)
  trail_3atr     no target; trail 3 ATR from the best price once 1R in profit
  trail_5atr     the same with a 5 ATR trail: lets big trends run longest
  time_1w        no target; close after one week (pure "does the entry work" exit)

Every exit keeps the pattern stop. Compare return per drawdown and Sharpe
(not just return), and in the trade detail table: average win vs loss, how
many trades reached 3R ("reach 3R") and how much winners gave back.

Run:  python scripts/run_experiment.py experiments/multi_pattern_exits.py --split train --symbols BTCUSDT,ETHUSDT,SOLUSDT,BNBUSDT,XRPUSDT
"""

from dataclasses import replace

from baat.backtest.risk import PATTERN, RISK_PRESETS, RMultipleTarget
from baat.experiments import Experiment

no_target = dict(target=None, min_reward_r=None)

EXPERIMENT = Experiment(
    name="multi_pattern_exits",
    strategy="multi_pattern",
    grid={"setup_tf": ["4h"], "min_categories": [3, 4]},
    risks={
        "ladder": RISK_PRESETS["pattern_ladder"],
        "measured_move": PATTERN,
        "fixed_2r": replace(PATTERN, target=RMultipleTarget(2.0), min_reward_r=None),
        "fixed_3r": replace(PATTERN, target=RMultipleTarget(3.0), min_reward_r=None),
        "tp1_then_trail": replace(PATTERN, **no_target, take_profits=(("tp1", 0.5),), ladder_min_r=1.0,
                                  trail_atr=3.0, trail_after_r=1.0, trail_mode="chandelier"),
        "trail_3atr": replace(PATTERN, **no_target, trail_atr=3.0, trail_after_r=1.0, trail_mode="chandelier"),
        "trail_5atr": replace(PATTERN, **no_target, trail_atr=5.0, trail_after_r=1.0, trail_mode="chandelier"),
        "time_1w": replace(PATTERN, **no_target, max_bars=672),
    },
    timeframes=["15m"],
    directions=["both"],
    folds=4,
    warmup=500,
    random_runs=20,
    notes="Question 4: same entries, eight exit styles.",
)
