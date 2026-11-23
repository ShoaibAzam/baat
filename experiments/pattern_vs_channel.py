"""Phase B, the deciding test: do pattern entries beat a plain channel breakout?

Both versions of pattern_trend share everything except the entry trigger:
daily 200-day trend filter, 3-category confluence, 1% risk per trade, stop
2 daily ATRs from the entry (wide enough for the first pullback; see the
stop study in scripts/entry_study.py), and the same exits:

  entry          pattern (a 4h pattern broke out, 15m trigger) | channel (close above the 20-candle 4h high)
  exit_channel   0 = no channel exit | 20 = close below the 20-candle 4h low (trend follower's exit)
  risk           3r      target at 3x the risk
                 trail   no target; chandelier trail 2 daily ATRs once 1R in profit
                 1w      no target; close after one week at the latest

Read: if "pattern" beats "channel" on most coins with the same exits, patterns
are worth keeping as the entry. If not, they belong as a filter (or not at all).

Run:  python scripts/run_experiment.py experiments/pattern_vs_channel.py --split train --symbols BTCUSDT,ETHUSDT,SOLUSDT,BNBUSDT,XRPUSDT
"""

from baat.backtest import AtrStop, Risk
from baat.backtest.risk import RMultipleTarget
from baat.experiments import Experiment

stop = dict(stop=AtrStop(2.0), atr_tf="1d")

EXPERIMENT = Experiment(
    name="pattern_vs_channel",
    strategy="pattern_trend",
    grid={"entry": ["pattern", "channel"], "exit_channel": [0, 20]},
    risks={
        "3r": Risk(**stop, target=RMultipleTarget(3.0)),
        "trail": Risk(**stop, target=None, trail_atr=2.0, trail_after_r=1.0, trail_mode="chandelier"),
        "1w": Risk(**stop, target=None, max_bars=672),
    },
    timeframes=["15m"],
    directions=["both"],
    folds=4,
    warmup=20_000,      # ~208 days of 15m candles: the 200-day trend average is ready everywhere
    random_runs=20,
    notes="Phase B: pattern entries vs channel entries, same trend filter, confluence, stops and exits.",
)
