"""Validation without waiting: checks on seen data, then one-shot tests on unseen data.

- ``cscv`` / ``cpcv``: how often picking the best of several candidates in one part of
  history picks a loser in another (probability of backtest overfitting), and the
  out-of-sample Sharpe of the "pick the best" process over many train/test cuts.
- ``permutation``: the strategy on shuffled price paths (same candles, random order),
  which have no trend or pattern to find; a real edge should beat almost all of them.
- ``ledger``: the test sets (v4 and the sealed vaults), how often each has been used,
  the bar a test must clear, and a guard that keeps their candles closed outside a test.
- ``criteria``: the pass/fail criteria a hypothesis file states in advance.
"""

from .criteria import evaluate_criteria, parse_criteria
from .cscv import cpcv_selection, cpcv_splits, pbo
from .ledger import (
    SealedDataError, check_version_open, check_symbol_open, ledger_entries, load_test_sets, next_use, uses,
)
from .permutation import permute_candles

__all__ = [
    "pbo", "cpcv_splits", "cpcv_selection", "permute_candles", "parse_criteria", "evaluate_criteria",
    "SealedDataError", "check_version_open", "check_symbol_open", "ledger_entries", "load_test_sets",
    "next_use", "uses",
]
