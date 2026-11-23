"""Plug-in registry: every indicator is available by name with the same call.

    from baat.indicators import compute, add_indicators, available

    compute(df, "obv")                       # -> DataFrame with column "obv"
    compute(df, "ema", length=50)            # -> column "ema_50"
    df2 = add_indicators(df, ["obv", ("ema", {"length": 50}), ("rsi", {"length": 14})])

Contract for every indicator (checked by tests for all registered ones):

- takes the canonical candle frame (plus keyword parameters) and returns
  values on the same index;
- the value at row ``t`` uses only candles up to and including ``t``, so it
  is known when candle ``t`` closes and can be acted on at the next open.

To add one, write a function and decorate it with ``@register(...)``.
"""

from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

from . import core


@dataclass(frozen=True)
class IndicatorSpec:
    name: str
    func: Callable[..., pd.Series | pd.DataFrame]
    defaults: dict = field(default_factory=dict)
    description: str = ""


_REGISTRY: dict[str, IndicatorSpec] = {}


def register(name: str, description: str = "", **defaults):
    """Decorator adding ``func(df, **params)`` to the registry under ``name``."""
    def wrap(func):
        if name in _REGISTRY:
            raise ValueError(f"Indicator {name!r} is already registered")
        _REGISTRY[name] = IndicatorSpec(name, func, dict(defaults), description)
        return func
    return wrap


def get(name: str) -> IndicatorSpec:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(f"Unknown indicator {name!r}; available: {sorted(_REGISTRY)}") from None


def available() -> dict[str, str]:
    """Registered indicator names with their descriptions and default parameters."""
    return {n: f"{s.description} (defaults: {s.defaults})" for n, s in sorted(_REGISTRY.items())}


def compute(df: pd.DataFrame, name: str, **params) -> pd.DataFrame:
    """Compute a registered indicator; always returns a DataFrame on ``df.index``."""
    spec = get(name)
    unknown = set(params) - set(spec.defaults)
    if unknown:
        raise TypeError(f"{name} got unknown parameters {sorted(unknown)}; accepts {sorted(spec.defaults)}")
    out = spec.func(df, **{**spec.defaults, **params})
    if isinstance(out, pd.Series):
        out = out.to_frame(out.name or name)
    if not out.index.equals(df.index):
        raise ValueError(f"Indicator {name} returned a different index")
    return out


def add_indicators(df: pd.DataFrame, specs) -> pd.DataFrame:
    """Return ``df`` with indicator columns appended.

    ``specs`` items are a name (``"obv"``) or ``(name, {params})``.
    """
    frames = [df]
    for item in specs:
        name, params = (item, {}) if isinstance(item, str) else item
        frames.append(compute(df, name, **params))
    out = pd.concat(frames, axis=1)
    dupes = out.columns[out.columns.duplicated()].tolist()
    if dupes:
        raise ValueError(f"Duplicate indicator columns {dupes}; use different parameters")
    return out


# --- built-in indicators ---------------------------------------------------------

@register("sma", "Simple moving average of close", length=20)
def _sma(df, length):
    return core.sma(df["close"], length)


@register("ema", "Exponential moving average of close", length=20)
def _ema(df, length):
    return core.ema(df["close"], length)


@register("rsi", "Relative Strength Index (0-100)", length=14)
def _rsi(df, length):
    return core.rsi(df["close"], length)


@register("atr", "Average True Range (Wilder)", length=14)
def _atr(df, length):
    return core.atr(df, length)


@register("vwap", "VWAP of typical price, reset daily (UTC)", anchor="D")
def _vwap(df, anchor):
    return core.vwap(df, anchor)


@register("obv", "On-Balance Volume")
def _obv(df):
    return core.obv(df)


@register("macd", "MACD line, signal and histogram", fast=12, slow=26, signal=9)
def _macd(df, fast, slow, signal):
    return core.macd(df["close"], fast, slow, signal)


@register("bollinger", "Bollinger Bands (lower, mid, upper)", length=20, std=2.0)
def _bollinger(df, length, std):
    return core.bollinger(df["close"], length, std)


@register("adx", "Trend strength (ADX) with +DI / -DI", length=14)
def _adx(df, length):
    return core.adx(df, length)


@register("taker_buy_ratio", "Share of volume bought by takers (0-1)", length=1)
def _taker_buy_ratio(df, length):
    return core.taker_buy_ratio(df, length)


@register("donchian", "Donchian channel: highest high / lowest low of the last N candles", length=20)
def _donchian(df, length):
    upper = df["high"].rolling(length).max()
    lower = df["low"].rolling(length).min()
    return pd.DataFrame({f"dc_upper_{length}": upper, f"dc_lower_{length}": lower,
                         f"dc_mid_{length}": (upper + lower) / 2})


# --- volatility compression ---------------------------------------------------------

@register("bb_width", "Bollinger bandwidth: (upper - lower) / middle", length=20, std=2.0)
def _bb_width(df, length, std):
    b = core.bollinger(df["close"], length, std)
    return ((b["bb_upper"] - b["bb_lower"]) / b["bb_mid"]).rename(f"bb_width_{length}")


@register("bb_width_rank", "Where today's Bollinger bandwidth ranks among the last N (0-1, low = squeeze)",
          length=20, std=2.0, lookback=120)
def _bb_width_rank(df, length, std, lookback):
    w = _bb_width(df, length, std)
    return w.rolling(lookback).rank(pct=True).rename(f"bb_width_rank_{length}_{lookback}")


@register("nr", "Narrow-range candle: 1 if this candle's range is the smallest of the last N (NR7 = 7)",
          length=7)
def _nr(df, length):
    rng = df["high"] - df["low"]
    is_min = rng <= rng.rolling(length).min()
    return is_min.astype(float).where(rng.rolling(length).count() == length).rename(f"nr{length}")


@register("inside_bar", "1 if the candle's high-low sits inside the previous candle's")
def _inside_bar(df):
    inside = (df["high"] <= df["high"].shift(1)) & (df["low"] >= df["low"].shift(1))
    return inside.astype(float).where(df["high"].shift(1).notna()).rename("inside_bar")


@register("atr_ratio", "ATR relative to its median over the last N candles (below 1 = quieter than usual)",
          length=14, lookback=100)
def _atr_ratio(df, length, lookback):
    a = core.atr(df, length)
    return (a / a.rolling(lookback).median()).rename(f"atr_ratio_{length}_{lookback}")


@register("volume_sma", "Simple moving average of volume", length=20)
def _volume_sma(df, length):
    return df["volume"].rolling(length).mean().rename(f"volume_sma_{length}")


@register("sr_nearest", "Nearest causal S/R level below and above the close",
          lookback=720, top=5, pivot_order=8, atr_mult=0.15)
def _sr_nearest(df, lookback, top, pivot_order, atr_mult):
    from ..levels import rolling_levels  # imported here to avoid a circular import

    lv = rolling_levels(df, lookback=lookback, pivot_order=pivot_order, atr_mult=atr_mult, top=top)
    close = df["close"].reindex(lv["asof"]).to_numpy()
    lv = lv.assign(close=close)
    below = lv[lv["price"] <= lv["close"]].sort_values("price").groupby("asof").last()
    above = lv[lv["price"] > lv["close"]].sort_values("price").groupby("asof").first()
    return pd.DataFrame({
        "sr_support": below["price"], "sr_support_rank": below["rank"],
        "sr_resistance": above["price"], "sr_resistance_rank": above["rank"],
    }).reindex(df.index)


@register("sr_events", "Support/resistance touches and breaks on each candle (causal levels)",
          lookback=720, top=5, pivot_order=8, atr_mult=0.15, buffer_atr=0.0)
def _sr_events(df, lookback, top, pivot_order, atr_mult, buffer_atr):
    """What candle ``t`` did relative to levels known as of ``t-1``.

    touched_support     previous close above the level, opened above it, low
                        reached it, closed back above it (the level held)
    touched_resistance  mirror image from below
    broke_resistance    previous close at/below the level, close above
                        level + buffer_atr x ATR
    broke_support       previous close at/above the level, close below
                        level - buffer_atr x ATR

    ``*_level`` columns give the level involved (the highest support touched
    or broken, the lowest resistance), for stops placed beyond the level.
    """
    import numpy as np

    from ..levels import rolling_levels

    lv = rolling_levels(df, lookback=lookback, pivot_order=pivot_order, atr_mult=atr_mult, top=top)
    n = len(df)
    pos = df.index.get_indexer(lv["asof"])
    keep = (pos >= 0) & (pos + 1 < n)
    pos, L = pos[keep], lv["price"].to_numpy(float)[keep]
    t = pos + 1
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    a = core.atr(df).to_numpy()[pos]
    prev = c[pos]

    events = {
        "touched_support": (prev > L) & (o[t] > L) & (l[t] <= L) & (c[t] > L),
        "touched_resistance": (prev < L) & (o[t] < L) & (h[t] >= L) & (c[t] < L),
        "broke_resistance": (prev <= L) & (c[t] > L + buffer_atr * a),
        "broke_support": (prev >= L) & (c[t] < L - buffer_atr * a),
    }
    out = pd.DataFrame(index=df.index)
    pick = {"touched_support": "max", "broke_support": "max",
            "touched_resistance": "min", "broke_resistance": "min"}
    for name, mask in events.items():
        flag = np.zeros(n, dtype=bool)
        flag[t[mask]] = True
        out[name] = flag
        levels = pd.Series(L[mask], index=t[mask]).groupby(level=0).agg(pick[name])
        col = np.full(n, np.nan)
        col[levels.index.to_numpy()] = levels.to_numpy()
        out[f"{name}_level"] = col
    return out


@register("pattern_signals", "Chart-pattern breakouts (trigger candles) with their stop and target levels",
          family="converging", k_atr=3.0, only="")
def _pattern_signals(df, family, k_atr, only):
    """One row per candle: 1 on the candle a pattern triggers, plus its levels.

    Columns: long_signal, short_signal (0/1), long_stop / long_target /
    short_stop / short_target on trigger candles (NaN elsewhere), and
    pattern_code (index into ``baat.patterns.PATTERN_NAMES``). ``family``
    may be one family, a comma-separated list, or "all" (every family at
    once). ``only`` is an optional comma-separated list of pattern names to
    keep, e.g. "falling wedge,ascending triangle".
    """
    import numpy as np

    from ..levels import zigzag
    from ..patterns import ALL_FAMILIES, combine, detect   # imported here to avoid a circular import

    if family == "all" or "," in family:
        fams = ALL_FAMILIES if family == "all" else [f.strip() for f in family.split(",")]
        swings = zigzag(df, k_atr=k_atr)
        # when several patterns trigger on the same candle, the first family listed wins
        found = combine([detect(df, f, swings=swings).assign(_prio=i) for i, f in enumerate(fams)])
        if len(found):
            found = found.sort_values(["signal_pos", "_prio"], kind="stable")
            found = found.drop_duplicates(subset=["signal_pos"], keep="first")
    else:
        found = detect(df, family, k_atr=k_atr)
    if only:
        keep = {x.strip() for x in only.split(",") if x.strip()}
        found = found[found["pattern"].isin(keep)]
    n = len(df)
    out = {k: np.zeros(n) for k in ("long_signal", "short_signal")}
    out.update({k: np.full(n, np.nan) for k in ("long_stop", "long_target", "short_stop", "short_target",
                                                  "pattern_code")})
    from ..patterns import PATTERN_NAMES
    for ev in found.itertuples():
        side = "long" if ev.direction > 0 else "short"
        k = int(ev.signal_pos)
        out[f"{side}_signal"][k] = 1.0
        out["pattern_code"][k] = PATTERN_NAMES.index(ev.pattern) if ev.pattern in PATTERN_NAMES else -1
        out[f"{side}_stop"][k] = ev.stop_level
        out[f"{side}_target"][k] = ev.target_level
    return pd.DataFrame(out, index=df.index)


@register("fib", "Fibonacci retracements/extensions/projections of the latest confirmed swing leg", k_atr=3.0)
def _fib(df, k_atr):
    from ..levels import fib_levels   # imported here to avoid a circular import

    return fib_levels(df, k_atr=k_atr)


# --- order flow ------------------------------------------------------------------------

@register("cvd", "Cumulative volume delta from taker volume (buys minus sells); length>0 = rolling sum",
          length=0)
def _cvd(df, length):
    if "taker_buy_base" not in df.columns:
        # data without taker volume: no value, so conditions using it are never true
        nan = pd.Series(float("nan"), index=df.index)
        return pd.DataFrame({"cvd": nan, "delta": nan})
    delta = 2 * df["taker_buy_base"] - df["volume"]
    cvd = delta.cumsum() if not length else delta.rolling(length).sum()
    return pd.DataFrame({"cvd": cvd, "delta": delta})


@register("absorption", "Heavy volume on a small range (someone absorbing aggressive orders): 1/0",
          length=50, vol_z=2.0, range_z=-0.5)
def _absorption(df, length, vol_z, range_z):
    v = df["volume"]
    rng = (df["high"] - df["low"]) / core.atr(df)
    zv = (v - v.rolling(length).mean()) / v.rolling(length).std()
    zr = (rng - rng.rolling(length).mean()) / rng.rolling(length).std()
    flag = ((zv >= vol_z) & (zr <= range_z)).astype(float).where(zv.notna() & zr.notna())
    return flag.rename("absorption")


# --- market structure and divergences --------------------------------------------------

@register("structure", "Market structure from confirmed swings: trend state, break of structure, change of character",
          k_atr=3.0)
def _structure(df, k_atr):
    """trend: +1 higher highs and higher lows, -1 lower highs and lower lows, 0 mixed.
    bos_up / bos_down: close breaks the last swing high (low) in the direction of the trend.
    choch_up / choch_down: close breaks the last swing high (low) against a down (up) trend."""
    import numpy as np

    from ..levels import zigzag

    s = zigzag(df, k_atr=k_atr)
    n, c = len(df), df["close"].to_numpy(float)
    trend = np.full(n, np.nan)
    last_hi, last_lo = np.full(n, np.nan), np.full(n, np.nan)
    highs, lows = [], []
    conf = s["confirmed_index"].to_numpy(int)
    j = 0
    state, lh, ll = np.nan, np.nan, np.nan
    for t in range(n):
        while j < len(s) and conf[j] <= t:
            (highs if s.iloc[j]["type"] == "high" else lows).append(float(s.iloc[j]["price"]))
            if len(highs) >= 2 and len(lows) >= 2:
                hh, hl = highs[-1] > highs[-2], lows[-1] > lows[-2]
                state = 1.0 if hh and hl else -1.0 if (not hh and not hl) else 0.0
            lh = highs[-1] if highs else np.nan
            ll = lows[-1] if lows else np.nan
            j += 1
        trend[t], last_hi[t], last_lo[t] = state, lh, ll
    prev_c = np.r_[np.nan, c[:-1]]
    up = (c > last_hi) & (prev_c <= last_hi)
    dn = (c < last_lo) & (prev_c >= last_lo)
    return pd.DataFrame({
        "trend": trend, "last_swing_high": last_hi, "last_swing_low": last_lo,
        "bos_up": (up & (trend >= 0)).astype(float), "bos_down": (dn & (trend <= 0)).astype(float),
        "choch_up": (up & (trend < 0)).astype(float), "choch_down": (dn & (trend > 0)).astype(float),
    }, index=df.index)


@register("divergence", "Regular divergence at confirmed swings: price makes a new extreme, the source doesn't",
          source="rsi", k_atr=3.0)
def _divergence(df, source, k_atr):
    """bear_div = 1 on the candle confirming a swing high that is higher than the previous swing high
    while ``source`` (rsi, macd, obv or cvd) was lower; bull_div mirrors it at swing lows."""
    import numpy as np

    from ..levels import zigzag

    src = {"rsi": lambda: core.rsi(df["close"], 14), "macd": lambda: core.macd(df["close"])["macd"],
           "obv": lambda: core.obv(df), "cvd": lambda: _cvd(df, 0)["cvd"]}
    if source not in src:
        raise ValueError(f"divergence source must be one of {list(src)}")
    x = src[source]().to_numpy(float)
    s = zigzag(df, k_atr=k_atr)
    n = len(df)
    bear, bull = np.zeros(n), np.zeros(n)
    for kind, out, sign in (("high", bear, 1), ("low", bull, -1)):
        sw = s[s["type"] == kind]
        for a, b in zip(sw.iloc[:-1].itertuples(), sw.iloc[1:].itertuples()):
            pa, pb = x[int(a.index)], x[int(b.index)]
            if np.isfinite(pa) and np.isfinite(pb) and sign * (b.price - a.price) > 0 and sign * (pb - pa) < 0:
                out[int(b.confirmed_index)] = 1.0
    return pd.DataFrame({"bear_div": bear, "bull_div": bull}, index=df.index)


# --- regime ------------------------------------------------------------------------------

@register("choppiness", "Choppiness index (high = ranging, low = trending), 0-100", length=14)
def _choppiness(df, length):
    import numpy as np

    tr_sum = core.true_range(df).rolling(length).sum()
    span = df["high"].rolling(length).max() - df["low"].rolling(length).min()
    return (100 * np.log10(tr_sum / span) / np.log10(length)).rename(f"chop_{length}")


@register("efficiency_ratio", "Kaufman efficiency ratio: net move / path length (1 = straight trend, 0 = noise)",
          length=20)
def _efficiency_ratio(df, length):
    c = df["close"]
    return ((c - c.shift(length)).abs() / c.diff().abs().rolling(length).sum()).rename(f"er_{length}")


@register("vol_percentile", "Where recent realised volatility ranks among the last N candles (0-1)",
          length=24, lookback=500)
def _vol_percentile(df, length, lookback):
    import numpy as np

    vol = np.log(df["close"]).diff().rolling(length).std()
    return vol.rolling(lookback).rank(pct=True).rename("vol_percentile")


# --- levels hub ----------------------------------------------------------------------------

@register("major_levels", "Strongest pivot levels of the last N candles plus previous week/month high and low "
          "(use with tf='1d' for major daily S/R)", lookback=365, top=6, pivot_order=5, atr_mult=0.25)
def _major_levels(df, lookback, top, pivot_order, atr_mult):
    from ..levels.major import major_levels
    return major_levels(df, lookback=lookback, top=top, pivot_order=pivot_order, atr_mult=atr_mult)


@register("period_levels", "Previous day/week/month high, low, close and current open", period="D")
def _period_levels(df, period):
    from ..levels.hub import period_levels
    return period_levels(df, period)


@register("session_levels", "High/low of the last completed Asia, London and New York sessions (UTC)")
def _session_levels(df):
    from ..levels.hub import session_levels
    return session_levels(df)


@register("volume_profile", "Previous period's point of control and value area high/low", period="D", bins=50)
def _volume_profile(df, period, bins):
    from ..levels.hub import volume_profile
    return volume_profile(df, period, bins)


@register("anchored_vwap", "VWAP anchored at the latest confirmed swing low/high, or week/month start",
          anchor="swing_low", k_atr=3.0)
def _anchored_vwap(df, anchor, k_atr):
    from ..levels.hub import anchored_vwap
    return anchored_vwap(df, anchor, k_atr)


@register("confluence_zones", "Nearest zones above/below where different kinds of levels cluster",
          zone_atr=0.5, min_types=2, k_atr=3.0, lookback=720, round_step="auto")
def _confluence_zones(df, zone_atr, min_types, k_atr, lookback, round_step):
    from ..levels.hub import confluence_zones
    return confluence_zones(df, zone_atr=zone_atr, min_types=min_types, k_atr=k_atr, lookback=lookback,
                            round_step=round_step)
