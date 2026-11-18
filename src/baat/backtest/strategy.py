"""Strategies produce entry/exit signals; the engine and risk rules do the rest.

A strategy is any object with a ``name`` and a ``signals(df)`` method
returning a DataFrame on ``df.index`` with boolean columns ``long_entry``,
``long_exit``, ``short_entry``, ``short_exit``. A signal on row ``t`` must
only use candles up to ``t``; it is executed at the next candle's open.

Roadmap step 3 adds a condition builder (``touches_support() &
obv_rising(10)``) on top of this interface.
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd

from ..indicators import compute

SIGNAL_COLUMNS = ["long_entry", "long_exit", "short_entry", "short_exit"]


class Strategy(Protocol):
    name: str

    def signals(self, df: pd.DataFrame) -> pd.DataFrame: ...


def empty_signals(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(False, index=df.index, columns=SIGNAL_COLUMNS)


@dataclass
class EmaCross:
    """Go long when the fast EMA crosses above the slow one, short when it crosses below.

    Each cross also exits the opposite position. A simple, well-understood
    strategy used to check the engine, not a recommendation.
    """

    fast: int = 9
    slow: int = 21

    @property
    def name(self) -> str:
        return f"ema_cross_{self.fast}_{self.slow}"

    def signals(self, df: pd.DataFrame) -> pd.DataFrame:
        f = compute(df, "ema", length=self.fast).iloc[:, 0]
        s = compute(df, "ema", length=self.slow).iloc[:, 0]
        above = f > s
        valid = f.notna() & s.notna() & f.shift(1).notna() & s.shift(1).notna()
        up = above & ~above.shift(1, fill_value=False) & valid
        down = ~above & above.shift(1, fill_value=False) & valid
        out = empty_signals(df)
        out["long_entry"] = up
        out["short_exit"] = up
        out["short_entry"] = down
        out["long_exit"] = down
        return out


@dataclass
class RandomEntries:
    """Enter at random candles (coin flip for side); exits come from risk rules only.

    Used as a benchmark: a real strategy should beat random entries that use
    the same risk rules and costs.
    """

    rate: float = 0.02  # chance of an entry signal on any candle
    seed: int = 0

    @property
    def name(self) -> str:
        return f"random_{self.rate}_{self.seed}"

    def signals(self, df: pd.DataFrame) -> pd.DataFrame:
        rng = np.random.default_rng(self.seed)
        fire = rng.random(len(df)) < self.rate
        long = rng.random(len(df)) < 0.5
        out = empty_signals(df)
        out["long_entry"] = fire & long
        out["short_entry"] = fire & ~long
        return out


STRATEGIES = {"ema_cross": EmaCross, "random": RandomEntries}
