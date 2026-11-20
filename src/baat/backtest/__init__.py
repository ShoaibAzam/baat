"""Simulate a strategy with a starting budget, costs and risk rules, candle by candle.

    from baat.backtest import run_backtest, Risk, BINANCE_USDM, EmaCross
    result = run_backtest(df, EmaCross(9, 21), risk=Risk(risk_per_trade=0.01))
    result.metrics, result.trades, result.equity

Timing: a strategy's signal on candle ``t`` (known when ``t`` closes) is
executed at the open of candle ``t+1``. Stops and targets are checked
inside every candle the position is open, assuming the worse case when a
candle reaches both.
"""

from .costs import BINANCE_SPOT, BINANCE_USDM, PROFILES, CostModel
from .risk import (
    AtrStop, AtrTarget, LevelStop, LevelTarget, PercentStop, Risk, RMultipleTarget,
    RISK_PRESETS, parse_stop, parse_target, risk_preset,
)
from .strategy import STRATEGIES, EmaCross, RandomEntries, Strategy
from .engine import BacktestResult, run_backtest
from .metrics import buy_and_hold, compute_metrics, random_entry_benchmark

__all__ = [
    "BINANCE_SPOT", "BINANCE_USDM", "PROFILES", "CostModel", "Risk",
    "AtrStop", "LevelStop", "PercentStop", "AtrTarget", "RMultipleTarget", "LevelTarget",
    "parse_stop", "parse_target", "RISK_PRESETS", "risk_preset",
    "STRATEGIES", "EmaCross", "RandomEntries", "Strategy",
    "BacktestResult", "run_backtest",
    "buy_and_hold", "compute_metrics", "random_entry_benchmark",
]
