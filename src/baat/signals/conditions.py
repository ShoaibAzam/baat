"""Ready-made features and conditions for building strategies."""

import pandas as pd

from ..indicators import get
from .core import Condition, Feature


def ind(name: str, column: str | None = None, **params) -> Feature:
    """A registered indicator as a feature.

    ``column`` picks one output of multi-column indicators (e.g.
    ``ind("macd", column="macd_signal")``); by default the first column.
    """
    get(name)  # fail early on unknown names

    def fn(cache):
        out = cache.indicator(name, **params)
        if column is None:
            return out.iloc[:, 0]
        if column not in out.columns:
            raise KeyError(f"{name} has no column {column!r}; columns: {list(out.columns)}")
        return out[column]

    args = ", ".join(f"{k}={v}" for k, v in params.items())
    label = f"{name}({args})" + (f".{column}" if column else "")
    return Feature(fn, label)


def price(field: str = "close") -> Feature:
    """A raw candle column: open, high, low, close, volume, ..."""
    return Feature(lambda c: c.df[field], field)


close, open_, high, low, volume = (price(f) for f in ("close", "open", "high", "low", "volume"))


# --- S/R events -------------------------------------------------------------------

def _sr_event(column: str, label: str, **params) -> Condition:
    def fn(cache):
        return cache.indicator("sr_events", **params)[column].astype(bool)
    args = ", ".join(f"{k}={v}" for k, v in params.items())
    return Condition(fn, f"{label}({args})")


def touched_support(**params) -> Condition:
    """This candle dipped to a known support level from above and closed back above it.

    The level must have been known before the candle opened. Parameters go to
    the ``sr_events`` indicator (lookback, top, pivot_order, atr_mult, buffer_atr).
    """
    return _sr_event("touched_support", "touched_support", **params)


def touched_resistance(**params) -> Condition:
    """This candle rose to a known resistance level from below and closed back below it."""
    return _sr_event("touched_resistance", "touched_resistance", **params)


def broke_resistance(**params) -> Condition:
    """Closed above a known resistance level (by ``buffer_atr`` ATR) after closing below it."""
    return _sr_event("broke_resistance", "broke_resistance", **params)


def broke_support(**params) -> Condition:
    """Closed below a known support level (by ``buffer_atr`` ATR) after closing above it."""
    return _sr_event("broke_support", "broke_support", **params)


def near_support(atr_mult: float = 0.5, **params) -> Condition:
    """Close is within ``atr_mult`` ATR above the nearest known support."""
    sup = ind("sr_nearest", column="sr_support", **params)
    return (close - sup <= atr_mult * ind("atr")) & (close >= sup)


def near_resistance(atr_mult: float = 0.5, **params) -> Condition:
    """Close is within ``atr_mult`` ATR below the nearest known resistance."""
    res = ind("sr_nearest", column="sr_resistance", **params)
    return (res - close <= atr_mult * ind("atr")) & (close <= res)


# --- volatility compression ---------------------------------------------------------

def bb_squeeze(pct: float = 0.2, length: int = 20, lookback: int = 120) -> Condition:
    """Bollinger bandwidth in the lowest ``pct`` of the last ``lookback`` candles."""
    return ind("bb_width_rank", length=length, lookback=lookback) <= pct


def narrow_range(n: int = 7) -> Condition:
    """This candle has the smallest high-low range of the last ``n`` (NR7 by default)."""
    return ind("nr", length=n) > 0.5


def inside_bar() -> Condition:
    """This candle's range is inside the previous candle's."""
    return ind("inside_bar") > 0.5


def low_volatility(ratio: float = 0.8, length: int = 14, lookback: int = 100) -> Condition:
    """ATR below ``ratio`` x its median over the last ``lookback`` candles."""
    return ind("atr_ratio", length=length, lookback=lookback) < ratio


COMPRESSION = {
    "bb": bb_squeeze,
    "nr7": narrow_range,
    "inside": inside_bar,
    "atr": low_volatility,
}


def compression(kind: str, **params) -> Condition:
    """One of the compression conditions by name: 'bb', 'nr7', 'inside', 'atr'."""
    if kind not in COMPRESSION:
        raise ValueError(f"compression kind must be one of {list(COMPRESSION)}")
    return COMPRESSION[kind](**params)


# --- chart patterns ------------------------------------------------------------------

def pattern_signal(family: str, side: str = "long", k_atr: float = 3.0, only: str = "") -> Condition:
    """True on the candle a chart pattern of ``family`` breaks out in ``side``'s direction.

    Families: double, head_shoulders, spring, cup_handle, flag, converging.
    """
    col = f"{side}_signal"
    return ind("pattern_signals", column=col, family=family, k_atr=k_atr, only=only) > 0.5


def pattern_level(family: str, which: str, k_atr: float = 3.0, only: str = "") -> Feature:
    """The pattern's stop or target level on its trigger candle: which = long_stop, long_target, ..."""
    return ind("pattern_signals", column=which, family=family, k_atr=k_atr, only=only)
