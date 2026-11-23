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

Multi-timeframe: any indicator or price can be taken from a higher
timeframe with ``tf=``, e.g. ``ind("ema", length=50, tf="1d")`` on 15m
candles. A higher-timeframe value only appears once its candle has closed
and holds until the next one closes.
"""

from dataclasses import dataclass, field
import operator
from typing import Callable

import numpy as np
import pandas as pd

from ..backtest.strategy import SIGNAL_COLUMNS
from ..indicators import compute


def _step(index: pd.DatetimeIndex) -> pd.Timedelta:
    diffs = index.to_series().diff().dropna()
    return diffs.mode().iloc[0] if len(diffs) else pd.Timedelta(0)


def align_higher(values: pd.DataFrame | pd.Series, higher_step: pd.Timedelta,
                 base_index: pd.DatetimeIndex, base_step: pd.Timedelta):
    """Put higher-timeframe values on the base candles, using closed candles only.

    A higher candle opening at T covers [T, T + higher_step). Its value
    becomes known when the last base candle inside it closes, i.e. on the
    base row labelled T + higher_step - base_step, and holds until the next
    higher candle completes.
    """
    known_at = values.index + higher_step - base_step
    return values.set_axis(known_at).reindex(base_index, method="ffill")


class FeatureCache:
    """Computes each (indicator, parameters, timeframe) once per data frame."""

    def __init__(self, df: pd.DataFrame, symbol: str | None = None):
        self.df = df
        # the coin, for features that read its other data (funding, open interest, ...);
        # load_ohlcv records it in df.attrs
        self.symbol = symbol or df.attrs.get("symbol")
        self._store: dict = {}
        self._higher: dict = {}
        self.base_step = _step(df.index)

    def higher(self, tf: str) -> pd.DataFrame:
        """``df`` resampled to timeframe ``tf`` (complete candles only)."""
        from ..data import resample, timeframe_delta

        if tf not in self._higher:
            step = timeframe_delta(tf)
            if step <= self.base_step or step % self.base_step != pd.Timedelta(0):
                raise ValueError(f"tf={tf} must be a higher timeframe that the base candles divide into")
            self._higher[tf] = resample(self.df, tf)
        return self._higher[tf]

    def _is_base(self, tf: str | None) -> bool:
        from ..data import timeframe_delta

        return tf is None or timeframe_delta(tf) == self.base_step

    def indicator(self, name: str, tf: str | None = None, **params) -> pd.DataFrame:
        """A registered indicator on the base candles, or on timeframe ``tf`` aligned to them."""
        if self._is_base(tf):
            tf = None                      # same timeframe as the strategy: use the candles as they are
        key = (name, tf, tuple(sorted(params.items())))
        if key not in self._store:
            if tf is None:
                self._store[key] = compute(self.df, name, **params)
            else:
                from ..data import timeframe_delta

                values = compute(self.higher(tf), name, **params)
                self._store[key] = align_higher(values, timeframe_delta(tf), self.df.index, self.base_step)
        return self._store[key]

    def column(self, field: str, tf: str | None = None) -> pd.Series:
        """A raw candle column on the base candles, or on ``tf`` aligned to them."""
        if self._is_base(tf):
            return self.df[field]
        key = ("__column__", field, tf)
        if key not in self._store:
            from ..data import timeframe_delta

            self._store[key] = align_higher(self.higher(tf)[field], timeframe_delta(tf), self.df.index,
                                            self.base_step)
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

    def abs(self) -> "Feature":
        """Absolute value."""
        return Feature(lambda c: self.evaluate(c).abs(), f"abs({self.label})")

    def or_else(self, other) -> "Feature":
        """This value where known, otherwise ``other``'s (e.g. one pattern's stop, else another's)."""
        b = _wrap(other)
        return Feature(lambda c: self.evaluate(c).fillna(b.evaluate(c)), f"{self.label} or {b.label}")

    def hold(self, n: int) -> "Feature":
        """Carry the last known value forward for up to ``n`` candles (e.g. a pattern's stop level)."""
        return Feature(lambda c: self.evaluate(c).ffill(limit=n), f"{self.label} held {n}")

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


# --- confluence -----------------------------------------------------------------------

def score(*items) -> Feature:
    """How many conditions are true on each candle (or a weighted sum).

    Items are conditions, or ``(condition, weight)`` pairs:
    ``score(trend_up, (pattern, 2), obv_rising) >= 3``.
    """
    pairs = [(it, 1.0) if isinstance(it, Condition) else (it[0], float(it[1])) for it in items]
    if not pairs:
        raise ValueError("score() needs at least one condition")

    def fn(cache):
        total = pd.Series(0.0, index=cache.df.index)
        for cond, w in pairs:
            total = total + w * cond.evaluate(cache).astype(float)
        return total

    label = ", ".join(cond.label if w == 1 else f"{cond.label} x{w:g}" for cond, w in pairs)
    return Feature(fn, f"score[{label}]")


def category_score(**categories) -> Feature:
    """Confluence counted by category: each category scores at most one point (or its weight).

    Keyword arguments are categories, each a condition or a list of
    conditions; ``(conditions, weight)`` sets a weight:

        category_score(trend=[daily_up, structure_up], momentum=[rsi_ok, macd_up],
                       flow=cvd_rising, level=(in_zone, 2))

    A category counts if *any* of its conditions is true, so three momentum
    oscillators agreeing still count once (they measure the same thing).
    """
    norm = {}
    for name, val in categories.items():
        weight = 1.0
        if isinstance(val, tuple) and len(val) == 2 and isinstance(val[1], (int, float)):
            val, weight = val
        conds = [val] if isinstance(val, Condition) else list(val)
        if not conds:
            continue
        norm[name] = (conds, float(weight))
    if not norm:
        raise ValueError("category_score() needs at least one category")

    def fn(cache):
        total = pd.Series(0.0, index=cache.df.index)
        for conds, w in norm.values():
            any_true = pd.Series(False, index=cache.df.index)
            for cond in conds:
                any_true = any_true | cond.evaluate(cache)
            total = total + w * any_true.astype(float)
        return total

    label = ", ".join(f"{n}" + (f" x{w:g}" if w != 1 else "") for n, (_, w) in norm.items())
    return Feature(fn, f"categories[{label}]")


def at_least_categories(k: float, **categories) -> Condition:
    """True when at least ``k`` categories agree (see ``category_score``)."""
    sc = category_score(**categories)
    return Condition(lambda c: sc.evaluate(c) >= k, f"at least {k:g} of {sc.label}")


def at_least(k: float, *items) -> Condition:
    """True when at least ``k`` of the conditions (or weight) agree: confluence."""
    sc = score(*items)
    return Condition(lambda c: sc.evaluate(c) >= k, f"at least {k:g} of {sc.label[5:]}")


# --- strategy ------------------------------------------------------------------

PRICE_FIELDS = [
    "long_entry_price", "short_entry_price", "long_stop_level", "short_stop_level",
    "long_target_level", "short_target_level",
    "long_tp1_level", "long_tp2_level", "long_tp3_level",
    "short_tp1_level", "short_tp2_level", "short_tp3_level",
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
    - ``long_target_level`` / ``short_target_level``: level for ``LevelTarget``;
    - ``long_tp1_level`` ... ``short_tp3_level``: levels for the risk's
      ``take_profits`` ladder (e.g. Fibonacci projections, confluence zones).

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
    long_tp1_level: Feature | None = None
    long_tp2_level: Feature | None = None
    long_tp3_level: Feature | None = None
    short_tp1_level: Feature | None = None
    short_tp2_level: Feature | None = None
    short_tp3_level: Feature | None = None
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

    def with_filters(self, long: Condition | None = None, short: Condition | None = None,
                     name: str | None = None) -> "RuleStrategy":
        """A copy whose entries also require ``long`` / ``short`` (e.g. a confluence check).

        Exits, prices, levels and default risk are unchanged. Use it to add
        multi-timeframe or multi-indicator confirmation to any strategy.
        """
        from dataclasses import replace

        new = replace(self, params=dict(self.params))
        if long is not None and new.long_entry is not None:
            new.long_entry = new.long_entry & long
        if short is not None and new.short_entry is not None:
            new.short_entry = new.short_entry & short
        new.name = name or f"{self.name}+filtered"
        return new

    def describe(self) -> str:
        lines = [f"Strategy {self.name}" + (f": {self.notes}" if self.notes else "")]
        for col in SIGNAL_COLUMNS + PRICE_FIELDS:
            rule = getattr(self, col)
            if rule is not None or col in SIGNAL_COLUMNS:
                lines.append(f"  {col:<18} {rule.label if rule is not None else '-'}")
        if self.default_risk is not None:
            lines.append(f"  {'default risk':<18} {self.default_risk.describe()}")
        return "\n".join(lines)
