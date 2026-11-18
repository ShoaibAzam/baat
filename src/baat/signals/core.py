"""Building blocks for rule-based strategies.

Features are lazy columns (an indicator, a price, or arithmetic on them);
comparing features gives Conditions; Conditions combine with ``&``, ``|``
and ``~``. Nothing is computed until a strategy is evaluated on data, and
each indicator is computed once per run however many rules use it.

    rsi = ind("rsi", length=14)
    fast, slow = ind("ema", length=9), ind("ema", length=21)
    entry = (rsi < 30) & fast.crosses_above(slow) & ind("obv").rising(10)

Every value at row ``t`` only uses candles up to ``t``; signals execute at
the next candle's open.
"""

from dataclasses import dataclass, field
import operator
from typing import Callable

import numpy as np
import pandas as pd

from ..backtest.strategy import SIGNAL_COLUMNS
from ..indicators import compute


class FeatureCache:
    """Computes each (indicator, parameters) once per data frame."""

    def __init__(self, df: pd.DataFrame):
        self.df = df
        self._store: dict = {}

    def indicator(self, name: str, **params) -> pd.DataFrame:
        key = (name, tuple(sorted(params.items())))
        if key not in self._store:
            self._store[key] = compute(self.df, name, **params)
        return self._store[key]


# --- features ------------------------------------------------------------------

def _wrap(x) -> "Feature":
    if isinstance(x, Feature):
        return x
    if isinstance(x, (int, float, np.number)):
        return Feature(lambda cache, v=float(x): pd.Series(v, index=cache.df.index), f"{x:g}")
    raise TypeError(f"Can't use {type(x).__name__} in a rule")


class Feature:
    """A lazily computed numeric column."""

    def __init__(self, fn: Callable[[FeatureCache], pd.Series], label: str):
        self._fn = fn
        self.label = label

    def evaluate(self, cache: FeatureCache) -> pd.Series:
        return self._fn(cache).astype(float)

    def __repr__(self) -> str:
        return self.label

    # arithmetic -> Feature
    def _arith(self, other, op, sym, swap=False):
        a, b = (_wrap(other), self) if swap else (self, _wrap(other))
        return Feature(lambda c: op(a.evaluate(c), b.evaluate(c)), f"({a.label} {sym} {b.label})")

    def __add__(self, o): return self._arith(o, operator.add, "+")
    def __radd__(self, o): return self._arith(o, operator.add, "+", swap=True)
    def __sub__(self, o): return self._arith(o, operator.sub, "-")
    def __rsub__(self, o): return self._arith(o, operator.sub, "-", swap=True)
    def __mul__(self, o): return self._arith(o, operator.mul, "*")
    def __rmul__(self, o): return self._arith(o, operator.mul, "*", swap=True)
    def __truediv__(self, o): return self._arith(o, operator.truediv, "/")
    def __rtruediv__(self, o): return self._arith(o, operator.truediv, "/", swap=True)

    # comparisons -> Condition (NaN compares False)
    def _cmp(self, other, op, sym):
        b = _wrap(other)
        return Condition(lambda c: op(self.evaluate(c), b.evaluate(c)), f"{self.label} {sym} {b.label}")

    def __gt__(self, o): return self._cmp(o, operator.gt, ">")
    def __ge__(self, o): return self._cmp(o, operator.ge, ">=")
    def __lt__(self, o): return self._cmp(o, operator.lt, "<")
    def __le__(self, o): return self._cmp(o, operator.le, "<=")

    # transformations
    def shift(self, n: int = 1) -> "Feature":
        """Value ``n`` candles ago (``n`` must be >= 0: no peeking ahead)."""
        if n < 0:
            raise ValueError("shift(n) needs n >= 0; negative shifts would look into the future")
        return Feature(lambda c: self.evaluate(c).shift(n), f"{self.label}[{n} ago]")

    def change(self, n: int = 1) -> "Feature":
        """Difference from ``n`` candles ago."""
        return Feature(lambda c: self.evaluate(c).diff(n), f"change({self.label}, {n})")

    def rolling_mean(self, n: int) -> "Feature":
        return Feature(lambda c: self.evaluate(c).rolling(n).mean(), f"mean({self.label}, {n})")

    def rolling_max(self, n: int) -> "Feature":
        """Highest value over the last ``n`` candles (including this one)."""
        return Feature(lambda c: self.evaluate(c).rolling(n).max(), f"max({self.label}, {n})")

    def rolling_min(self, n: int) -> "Feature":
        """Lowest value over the last ``n`` candles (including this one)."""
        return Feature(lambda c: self.evaluate(c).rolling(n).min(), f"min({self.label}, {n})")

    def rising(self, n: int = 1) -> "Condition":
        """Higher than ``n`` candles ago."""
        return Condition(lambda c: self.evaluate(c).diff(n) > 0, f"{self.label} rising({n})")

    def falling(self, n: int = 1) -> "Condition":
        """Lower than ``n`` candles ago."""
        return Condition(lambda c: self.evaluate(c).diff(n) < 0, f"{self.label} falling({n})")

    def crosses_above(self, other) -> "Condition":
        """Above ``other`` now, at or below it on the previous candle."""
        b = _wrap(other)

        def fn(c):
            a_, b_ = self.evaluate(c), b.evaluate(c)
            return (a_ > b_) & (a_.shift(1) <= b_.shift(1))
        return Condition(fn, f"{self.label} crosses above {b.label}")

    def crosses_below(self, other) -> "Condition":
        """Below ``other`` now, at or above it on the previous candle."""
        b = _wrap(other)

        def fn(c):
            a_, b_ = self.evaluate(c), b.evaluate(c)
            return (a_ < b_) & (a_.shift(1) >= b_.shift(1))
        return Condition(fn, f"{self.label} crosses below {b.label}")


# --- conditions ----------------------------------------------------------------

class Condition:
    """A lazily computed True/False column. Combine with ``&``, ``|``, ``~``."""

    def __init__(self, fn: Callable[[FeatureCache], pd.Series], label: str):
        self._fn = fn
        self.label = label

    def evaluate(self, cache: FeatureCache) -> pd.Series:
        out = self._fn(cache)
        return out.fillna(False).astype(bool) if out.dtype != bool else out

    def __and__(self, other: "Condition") -> "Condition":
        return Condition(lambda c: self.evaluate(c) & other.evaluate(c), f"({self.label} and {other.label})")

    def __or__(self, other: "Condition") -> "Condition":
        return Condition(lambda c: self.evaluate(c) | other.evaluate(c), f"({self.label} or {other.label})")

    def __invert__(self) -> "Condition":
        return Condition(lambda c: ~self.evaluate(c), f"not {self.label}")

    def within(self, n: int) -> "Condition":
        """True if this condition was true on any of the last ``n`` candles (including now)."""
        return Condition(lambda c: self.evaluate(c).astype(int).rolling(n, min_periods=1).max() > 0,
                         f"{self.label} within {n}")

    def __repr__(self) -> str:
        return self.label


NEVER = Condition(lambda c: pd.Series(False, index=c.df.index), "never")


# --- strategy ------------------------------------------------------------------

PRICE_FIELDS = [
    "long_entry_price", "short_entry_price", "long_stop_level", "short_stop_level",
    "long_target_level", "short_target_level",
]


@dataclass
class RuleStrategy:
    """A strategy assembled from conditions.

    Any rule left as None never fires. A long position closes on
    ``long_exit`` (or the risk rules' stop/target); likewise for shorts. If
    ``long_entry`` and ``short_entry`` fire together, neither is taken.

    Optional price features feed the risk rules:

    - ``long_entry_price`` / ``short_entry_price``: where to rest a limit
      order (used when ``Risk(entry="limit")``), e.g. the support level;
    - ``long_stop_level`` / ``short_stop_level``: level for ``LevelStop``;
    - ``long_target_level`` / ``short_target_level``: level for ``LevelTarget``.

    ``default_risk`` is the risk setup the strategy was designed for; scripts
    use it unless told otherwise.
    """

    long_entry: Condition | None = None
    long_exit: Condition | None = None
    short_entry: Condition | None = None
    short_exit: Condition | None = None
    long_entry_price: Feature | None = None
    short_entry_price: Feature | None = None
    long_stop_level: Feature | None = None
    short_stop_level: Feature | None = None
    long_target_level: Feature | None = None
    short_target_level: Feature | None = None
    name: str = "rules"
    notes: str = ""
    params: dict = field(default_factory=dict)
    default_risk: object = None

    def signals(self, df: pd.DataFrame, cache: FeatureCache | None = None) -> pd.DataFrame:
        """Evaluate every rule on ``df``. Pass a shared ``cache`` to reuse indicators across strategies."""
        if cache is None or cache.df is not df:
            cache = FeatureCache(df)
        cols = {}
        for col in SIGNAL_COLUMNS:
            rule = getattr(self, col) or NEVER
            s = rule.evaluate(cache)
            if not s.index.equals(df.index):
                raise ValueError(f"Rule for {col} returned a different index")
            cols[col] = s
        for col in PRICE_FIELDS:
            feat = getattr(self, col)
            if feat is not None:
                cols[col] = feat.evaluate(cache)
        return pd.DataFrame(cols, index=df.index)

    def describe(self) -> str:
        lines = [f"Strategy {self.name}" + (f": {self.notes}" if self.notes else "")]
        for col in SIGNAL_COLUMNS + PRICE_FIELDS:
            rule = getattr(self, col)
            if rule is not None or col in SIGNAL_COLUMNS:
                lines.append(f"  {col:<18} {rule.label if rule is not None else '-'}")
        if self.default_risk is not None:
            lines.append(f"  {'default risk':<18} {self.default_risk.describe()}")
        return "\n".join(lines)
