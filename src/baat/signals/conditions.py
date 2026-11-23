"""Ready-made features and conditions for building strategies."""

import numpy as np
import pandas as pd

from ..indicators import get
from .core import Condition, Feature


def ind(name: str, column: str | None = None, tf: str | None = None, **params) -> Feature:
    """A registered indicator as a feature.

    ``column`` picks one output of multi-column indicators (e.g.
    ``ind("macd", column="macd_signal")``); by default the first column.
    ``tf`` computes it on a higher timeframe (e.g. ``tf="4h"``) and aligns it
    to the strategy's candles using closed higher candles only.
    """
    get(name)  # fail early on unknown names

    def fn(cache):
        out = cache.indicator(name, tf=tf, **params)
        if column is None:
            return out.iloc[:, 0]
        if column not in out.columns:
            raise KeyError(f"{name} has no column {column!r}; columns: {list(out.columns)}")
        return out[column]

    args = ", ".join(f"{k}={v}" for k, v in params.items())
    label = f"{name}({args})" + (f".{column}" if column else "") + (f"@{tf}" if tf else "")
    return Feature(fn, label)


def price(field: str = "close", tf: str | None = None) -> Feature:
    """A raw candle column: open, high, low, close, volume, ...; ``tf`` for a higher timeframe's."""
    return Feature(lambda c: c.column(field, tf), field + (f"@{tf}" if tf else ""))


close, open_, high, low, volume = (price(f) for f in ("close", "open", "high", "low", "volume"))


# --- S/R events -------------------------------------------------------------------

def _sr_event(column: str, label: str, tf: str | None = None, **params) -> Condition:
    def fn(cache):
        return cache.indicator("sr_events", tf=tf, **params)[column].fillna(0).astype(bool)
    args = ", ".join(f"{k}={v}" for k, v in params.items())
    return Condition(fn, f"{label}({args})" + (f"@{tf}" if tf else ""))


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

def pattern_signal(family: str, side: str = "long", k_atr: float = 3.0, only: str = "",
                   tf: str | None = None) -> Condition:
    """True on the candle a chart pattern of ``family`` breaks out in ``side``'s direction.

    Families: double, head_shoulders, spring, cup_handle, flag, converging.
    With ``tf`` (e.g. "4h") the pattern is found on that timeframe; the signal
    then stays true on the strategy's candles until the next higher candle
    closes (combine with ``.within(n)`` to keep it longer).
    """
    col = f"{side}_signal"
    return ind("pattern_signals", column=col, tf=tf, family=family, k_atr=k_atr, only=only) > 0.5


def pattern_level(family: str, which: str, k_atr: float = 3.0, only: str = "",
                  tf: str | None = None) -> Feature:
    """The pattern's stop or target level on its trigger candle: which = long_stop, long_target, ..."""
    return ind("pattern_signals", column=which, tf=tf, family=family, k_atr=k_atr, only=only)


# --- room to the next level (optional confluence) --------------------------------------

def room_to_resistance(min_atr: float = 3.0, tf: str | None = None, top: int = 5,
                       lookback: int = 720) -> Condition:
    """At least ``min_atr`` ATR between the close and the nearest S/R level above it.

    Use as a confluence check for longs ("is there room to run before the
    next resistance?"), e.g. with daily levels: ``room_to_resistance(4, tf="1d", lookback=120)``.
    ATR and levels are measured on ``tf``. True when there is no level above
    (nothing in the way).
    """
    res = ind("sr_nearest", column="sr_resistance", tf=tf, top=top, lookback=lookback)
    a = ind("atr", tf=tf)
    room = (res - price("close", tf=tf)) / a

    def fn(c):
        r = room.evaluate(c)
        return r.isna() | (r >= min_atr)
    return Condition(fn, f"room_to_resistance >= {min_atr:g} ATR" + (f"@{tf}" if tf else ""))


def room_to_support(min_atr: float = 3.0, tf: str | None = None, top: int = 5,
                    lookback: int = 720) -> Condition:
    """At least ``min_atr`` ATR between the close and the nearest S/R level below it (for shorts)."""
    sup = ind("sr_nearest", column="sr_support", tf=tf, top=top, lookback=lookback)
    a = ind("atr", tf=tf)
    room = (price("close", tf=tf) - sup) / a

    def fn(c):
        r = room.evaluate(c)
        return r.isna() | (r >= min_atr)
    return Condition(fn, f"room_to_support >= {min_atr:g} ATR" + (f"@{tf}" if tf else ""))


# --- Fibonacci ------------------------------------------------------------------------

def fib(column: str, k_atr: float = 3.0, tf: str | None = None) -> Feature:
    """A Fibonacci column: fib_382/500/618/786, ext_1272/1618/2000, proj_1000/1618,
    retracement, fib_dir, fib_a, fib_b, fib_c (see ``baat.levels.fib``)."""
    return ind("fib", column=column, k_atr=k_atr, tf=tf)


def in_fib_zone(lo: float = 0.5, hi: float = 0.618, side: str = "long", k_atr: float = 3.0,
                tf: str | None = None) -> Condition:
    """Price has pulled back between ``lo`` and ``hi`` of the latest leg in ``side``'s direction.

    For longs the leg must be up (a pullback in an up move); for shorts, down.
    """
    d = 1 if side == "long" else -1
    retr = fib("retracement", k_atr, tf)
    direction = fib("fib_dir", k_atr, tf)
    return Condition(lambda c: (direction.evaluate(c) == d) & retr.evaluate(c).between(lo, hi),
                     f"in_fib_zone({lo:g}-{hi:g}, {side})" + (f"@{tf}" if tf else ""))


def fib_target(kind: str = "proj", ratio: float = 1.0, k_atr: float = 3.0, tf: str | None = None) -> Feature:
    """A Fibonacci target price: kind 'proj' (from the pullback low/high) or 'ext' (from A)."""
    return fib(f"{kind}_{int(ratio * 1000)}", k_atr, tf)


# --- order flow, structure, divergence, regime ------------------------------------------

def cvd_rising(n: int = 10, tf: str | None = None) -> Condition:
    """Cumulative volume delta higher than ``n`` candles ago (aggressive buyers in control)."""
    return ind("cvd", column="cvd", tf=tf).rising(n)


def cvd_falling(n: int = 10, tf: str | None = None) -> Condition:
    return ind("cvd", column="cvd", tf=tf).falling(n)


def absorption(within: int = 1, tf: str | None = None) -> Condition:
    """Heavy volume on a small-range candle in the last ``within`` candles."""
    return (ind("absorption", tf=tf) > 0.5).within(within)


def structure_trend(side: str = "long", k_atr: float = 3.0, tf: str | None = None) -> Condition:
    """Swing structure agrees: higher highs and lows (long) or lower highs and lows (short)."""
    t = ind("structure", column="trend", k_atr=k_atr, tf=tf)
    return t > 0.5 if side == "long" else t < -0.5


def structure_break(kind: str = "bos", side: str = "long", k_atr: float = 3.0, tf: str | None = None,
                    within: int = 1) -> Condition:
    """Break of structure (``kind='bos'``, with the trend) or change of character (``'choch'``, against it)."""
    col = f"{kind}_{'up' if side == 'long' else 'down'}"
    return (ind("structure", column=col, k_atr=k_atr, tf=tf) > 0.5).within(within)


def divergence(source: str = "rsi", side: str = "long", k_atr: float = 3.0, tf: str | None = None,
               within: int = 12) -> Condition:
    """Bullish (long) or bearish (short) regular divergence of ``source`` in the last ``within`` candles."""
    col = "bull_div" if side == "long" else "bear_div"
    return (ind("divergence", column=col, source=source, k_atr=k_atr, tf=tf) > 0.5).within(within)


def trending(min_er: float = 0.3, length: int = 20, tf: str | None = None) -> Condition:
    """Efficiency ratio at least ``min_er``: price is moving in a fairly straight line."""
    return ind("efficiency_ratio", length=length, tf=tf) >= min_er


def ranging(min_chop: float = 61.8, length: int = 14, tf: str | None = None) -> Condition:
    """Choppiness index at least ``min_chop``: a sideways, overlapping market."""
    return ind("choppiness", length=length, tf=tf) >= min_chop


# --- confluence zones and other hub levels ---------------------------------------------

def zone_level(side: str = "long", n: int = 1, tf: str | None = None, **params) -> Feature:
    """Price of the ``n``-th confluence zone ahead of a trade: above for longs (targets), below for shorts."""
    col = f"zone_{'above' if side == 'long' else 'below'}_{n}"
    return ind("confluence_zones", column=col, tf=tf, **params)


def at_zone(side: str = "long", max_atr: float = 0.5, min_strength: int = 2, tf: str | None = None,
            **params) -> Condition:
    """Price is within ``max_atr`` ATR of a confluence zone behind the trade (support for longs,
    resistance for shorts) that has at least ``min_strength`` kinds of level."""
    where = "below" if side == "long" else "above"
    zone = ind("confluence_zones", column=f"zone_{where}_1", tf=tf, **params)
    strength = ind("confluence_zones", column=f"zone_{where}_1_strength", tf=tf, **params)
    dist = (price("close", tf=tf) - zone).abs() / ind("atr", tf=tf)
    return Condition(lambda c: (dist.evaluate(c) <= max_atr) & (strength.evaluate(c) >= min_strength),
                     f"at_{'support' if side == 'long' else 'resistance'}_zone(<= {max_atr:g} ATR, "
                     f">= {min_strength} kinds)" + (f"@{tf}" if tf else ""))


def level(name: str, column: str, tf: str | None = None, **params) -> Feature:
    """Any hub level as a feature, e.g. ``level("period_levels", "prev_d_high")`` or
    ``level("volume_profile", "w_poc", period="W")`` or ``level("anchored_vwap", "avwap_swing_low")``."""
    return ind(name, column=column, tf=tf, **params)


# --- major (higher-timeframe) S/R and ranges ---------------------------------------------

def _major(which: str, tf: str = "1d", **params) -> Feature:
    def f(c):
        from ..levels.major import nearest_levels
        below, above = nearest_levels(c.indicator("major_levels", tf=tf, **params), c.column("close"))
        return below if which == "support" else above
    extra = ", ".join(f"{k}={v}" for k, v in params.items())
    return Feature(f, f"major_{which}({extra})@{tf}")


def major_support(tf: str = "1d", **params) -> Feature:
    """The nearest major level at or below the current close (strongest ``tf`` pivots + previous
    week/month high and low; see ``baat.levels.major``). NaN if there is none."""
    return _major("support", tf, **params)


def major_resistance(tf: str = "1d", **params) -> Feature:
    """The nearest major level above the current close. NaN if there is none."""
    return _major("resistance", tf, **params)


def room_to_major(side: str = "long", min_atr: float = 2.0, tf: str = "1d", **params) -> Condition:
    """At least ``min_atr`` ``tf``-ATRs to the next major level in the trade's direction
    (resistance for longs, support for shorts), or no such level at all."""
    lvl = major_resistance(tf, **params) if side == "long" else major_support(tf, **params)
    a = ind("atr", tf=tf)

    def f(c):
        lv, cl, at = lvl.evaluate(c), c.column("close"), a.evaluate(c)
        dist = (lv - cl) if side == "long" else (cl - lv)
        return (lv.isna() | (dist >= min_atr * at)) & at.notna()
    return Condition(f, f"room_to_major_{'resistance' if side == 'long' else 'support'}(>= {min_atr:g} ATR)@{tf}")


def in_range(tf: str = "1d", min_width_atr: float = 2.5, max_width_atr: float = 12.0, max_er: float = 0.3,
             er_length: int = 20, **params) -> Condition:
    """Price sits between a major support and resistance ``min_width_atr``-``max_width_atr``
    ``tf``-ATRs apart, and the ``tf`` market isn't trending (efficiency ratio at most ``max_er``)."""
    sup, res = major_support(tf, **params), major_resistance(tf, **params)
    a, er = ind("atr", tf=tf), ind("efficiency_ratio", length=er_length, tf=tf)

    def f(c):
        width = (res.evaluate(c) - sup.evaluate(c)) / a.evaluate(c)
        return (width >= min_width_atr) & (width <= max_width_atr) & (er.evaluate(c) <= max_er)
    return Condition(f, f"in_range({min_width_atr:g}-{max_width_atr:g} ATR, er <= {max_er:g})@{tf}")


def rejected_major(side: str = "long", near_atr: float = 0.5, tf: str = "1d", **params) -> Condition:
    """This candle reached a major level and was rejected: for longs, the low came within
    ``near_atr`` ``tf``-ATRs of major support (or below it) and the candle closed above the
    support and above its open. Shorts mirror it at major resistance."""
    a = ind("atr", tf=tf)
    lvl = major_support(tf, **params) if side == "long" else major_resistance(tf, **params)
    sup_or_res = lvl

    def f(c):
        lv, at = sup_or_res.evaluate(c), a.evaluate(c)
        o, h, l, cl = (c.column(k) for k in ("open", "high", "low", "close"))
        if side == "long":
            return (l <= lv + near_atr * at) & (cl > lv) & (cl > o)
        return (h >= lv - near_atr * at) & (cl < lv) & (cl < o)
    return Condition(f, f"rejected_major_{'support' if side == 'long' else 'resistance'}(<= {near_atr:g} ATR)@{tf}")


# --- market regime (BTC vs its n-day EMA) ---------------------------------------------------

_BTC_CACHE: dict = {}


def _btc_daily_close(version: str | None) -> pd.Series:
    from ..data.load import btc_daily_close
    from ..data.reference import default_version
    v = version or default_version()
    if v not in _BTC_CACHE:
        _BTC_CACHE[v] = btc_daily_close(v)     # falls back to v3 for sets without BTC
    return _BTC_CACHE[v]


def btc_regime(ema_days: int = 100, version: str | None = None) -> Feature:
    """1 while BTC's daily close is above its ``ema_days`` EMA, 0 below, NaN before enough history.

    Daily values come from closed daily candles only: on base candles, the
    regime of day D is known from day D's last candle on (``align_higher``).
    Works on any coin's candles (BTC data is loaded from the reference set).
    """
    from .core import align_higher

    def f(c):
        close = _btc_daily_close(version)
        up = (close > close.ewm(span=ema_days, adjust=False).mean()).astype(float)
        up[close.expanding().count() < ema_days] = np.nan
        return align_higher(up, pd.Timedelta(days=1), c.df.index, c.base_step)
    return Feature(f, f"btc_regime(ema {ema_days}d)")


def btc_bull(ema_days: int = 100, version: str | None = None) -> Condition:
    """BTC above its ``ema_days`` EMA (unknown regime counts as neither bull nor bear)."""
    r = btc_regime(ema_days, version)
    return Condition(lambda c: r.evaluate(c) == 1.0, f"btc_bull(ema {ema_days}d)")


def btc_bear(ema_days: int = 100, version: str | None = None) -> Condition:
    r = btc_regime(ema_days, version)
    return Condition(lambda c: r.evaluate(c) == 0.0, f"btc_bear(ema {ema_days}d)")


def flush_candle(min_range_atr: float = 2.5, close_from_low: float = 0.6, volume_mult: float = 2.0,
                 volume_lookback: int = 20) -> Condition:
    """A forced-selling flush that was bought: range of at least ``min_range_atr`` ATR, closing in the
    upper ``1 - close_from_low`` of the range, on ``volume_mult``x the average volume (a price/volume
    stand-in for a liquidation cascade that stopped)."""
    a, v = ind("atr"), volume.rolling_mean(volume_lookback).shift(1)

    def f(c):
        o, h, l, cl, vol = (c.column(k) for k in ("open", "high", "low", "close", "volume"))
        rng = h - l
        return ((rng >= min_range_atr * a.evaluate(c)) & (cl >= l + close_from_low * rng)
                & (vol >= volume_mult * v.evaluate(c)))
    return Condition(f, f"flush_candle(range >= {min_range_atr:g} ATR, close in top {1 - close_from_low:.0%}, "
                        f"volume >= {volume_mult:g}x)")
