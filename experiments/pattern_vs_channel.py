"""Phase B, the deciding test: do pattern entries beat a plain channel breakout?

Both versions of pattern_trend share everything except the entry trigger:
daily 200-day trend filter, 3-category confluence, 1% risk per trade, the
same stops (1 or 2 daily ATRs from the entry: the stop study showed 1 daily
ATR earns the most per unit of risk on a one-week hold, 2 survives more
pullbacks) and the same exits:

  entry          pattern (a 4h pattern broke out, 15m trigger) | channel (close above the 20-candle 4h high)
  exit_channel   0 = no channel exit | 20 = close below the 20-candle 4h low (trend follower's exit)
  risk           d1_3r / d2_3r        stop 1 / 2 daily ATRs; target at 3x the risk
                 d1_trail / d2_trail  no target; chandelier trail 2 daily ATRs once 1R in profit
                 d1_1w / d2_1w        no target; close after one week at the latest

Read: if "pattern" beats "channel" on most coins with the same exits, patterns
are worth keeping as the entry. If not, they belong as a filter (or not at all).

Run:  python scripts/run_experiment.py experiments/pattern_vs_channel.py --split train --symbols BTCUSDT,ETHUSDT,SOLUSDT,BNBUSDT,XRPUSDT
"""

from baat.backtest import AtrStop, Risk
from baat.backtest.risk import RMultipleTarget
from baat.experiments import Experiment

trail = dict(target=None, trail_atr=2.0, trail_after_r=1.0, trail_mode="chandelier")
risks = {}
for k in (1, 2):
    stop = dict(stop=AtrStop(float(k)), atr_tf="1d")
    risks[f"d{k}_3r"] = Risk(**stop, target=RMultipleTarget(3.0))
    risks[f"d{k}_trail"] = Risk(**stop, **trail)
    risks[f"d{k}_1w"] = Risk(**stop, target=None, max_bars=672)

EXPERIMENT = Experiment(
    name="pattern_vs_channel",
    strategy="pattern_trend",
    grid={"entry": ["pattern", "channel"], "exit_channel": [0, 20]},
    risks=risks,
    timeframes=["15m"],
    directions=["both"],
    folds=4,
    warmup=20_000,      # ~208 days of 15m candles: the 200-day trend average is ready everywhere
    random_runs=20,
    notes="Phase B: pattern entries vs channel entries, same trend filter, confluence, stops and exits.",
)
