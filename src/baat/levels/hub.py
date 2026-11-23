"""Levels hub: reference levels from many sources, and confluence zones where they cluster.

Sources (all causal: each level is only used once it is known):

- ``period_levels``: previous day / week / month high, low and close, and
  the current period's open;
- ``session_levels``: high and low of the most recent completed Asia
  (00-08 UTC), London (07-16) and New York (13-21) session;
- ``volume_profile``: previous period's point of control (most traded
  price) and value area high/low (the range holding 70% of volume);
- ``anchored_vwap``: VWAP from the latest confirmed swing low / high, or
  from the start of the week / month.

``confluence_zones`` collects these plus S/R pivots, round numbers and
Fibonacci levels, and groups levels that sit within ``zone_atr`` ATR of
each other. A zone's *strength* is the number of **different kinds** of
level in it, so three Fibonacci ratios bunched together count once.
"""

import numpy as np
import pandas as pd

from ..indicators import core


def _period_key(index: pd.DatetimeIndex, period: str):
    naive = index.tz_convert("UTC").tz_localize(None)
    return naive.to_period({"D": "D", "W": "W-SUN", "M": "M"}[period])


def period_levels(df: pd.DataFrame, period: str = "D") -> pd.DataFrame:
    """Previous complete period's high/low/close and the current period's open."""
    key = _period_key(df.index, period)
    g = df.groupby(key)
    agg = pd.DataFrame({"high": g["high"].max(), "low": g["low"].min(), "close": g["close"].last(),
                        "open": g["open"].first()})
    prev = agg.shift(1)
    p = period.lower()
    return pd.DataFrame({
        f"prev_{p}_high": prev["high"].reindex(key).to_numpy(),
        f"prev_{p}_low": prev["low"].reindex(key).to_numpy(),
        f"prev_{p}_close": prev["close"].reindex(key).to_numpy(),
        f"{p}_open": agg["open"].reindex(key).to_numpy(),
    }, index=df.index)


SESSIONS = {"asia": (0, 8), "london": (7, 16), "ny": (13, 21)}


def session_levels(df: pd.DataFrame) -> pd.DataFrame:
    """High and low of the most recent *completed* Asia, London and New York sessions (UTC hours)."""
    out = {}
    hours = df.index.hour + df.index.minute / 60
    day = df.index.normalize()
    step = df.index.to_series().diff().mode().iloc[0]
    for name, (a, b) in SESSIONS.items():
        inside = (hours >= a) & (hours < b)
        g = df[inside].groupby(day[inside])
        hi, lo = g["high"].max(), g["low"].min()
        # known once the session's last candle has closed
        known = pd.DatetimeIndex(hi.index) + pd.Timedelta(hours=b) - step
        out[f"{name}_high"] = pd.Series(hi.to_numpy(), index=known).reindex(df.index, method="ffill")
        out[f"{name}_low"] = pd.Series(lo.to_numpy(), index=known).reindex(df.index, method="ffill")
    return pd.DataFrame(out, index=df.index)


def _profile(h, l, v, bins, value_share):
    lo, hi = np.nanmin(l), np.nanmax(h)
    if not np.isfinite(lo) or hi <= lo:
        return np.nan, np.nan, np.nan
    edges = np.linspace(lo, hi, bins + 1)
    vol = np.zeros(bins)
    for hh, ll, vv in zip(h, l, v):
        i0 = min(int((ll - lo) / (hi - lo) * bins), bins - 1)
        i1 = min(int((hh - lo) / (hi - lo) * bins), bins - 1)
        vol[i0: i1 + 1] += vv / (i1 - i0 + 1)           # spread each candle's volume over its range
    poc = int(vol.argmax())
    a, b, total = poc, poc, vol[poc]
    while total < value_share * vol.sum() and (a > 0 or b < bins - 1):
        left = vol[a - 1] if a > 0 else -1
        right = vol[b + 1] if b < bins - 1 else -1
        if right >= left:
            b += 1; total += vol[b]
        else:
            a -= 1; total += vol[a]
    mid = (edges[:-1] + edges[1:]) / 2
    return mid[poc], edges[b + 1], edges[a]


def volume_profile(df: pd.DataFrame, period: str = "D", bins: int = 50, value_share: float = 0.7) -> pd.DataFrame:
    """Previous complete period's point of control and value area (high/low)."""
    key = _period_key(df.index, period)
    rows = {}
    for k, grp in df.groupby(key):
        rows[k] = _profile(grp["high"].to_numpy(), grp["low"].to_numpy(), grp["volume"].to_numpy(), bins,
                           value_share)
    prof = pd.DataFrame.from_dict(rows, orient="index", columns=["poc", "vah", "val"]).shift(1)
    p = period.lower()
    return pd.DataFrame({f"{p}_poc": prof["poc"].reindex(key).to_numpy(),
                         f"{p}_vah": prof["vah"].reindex(key).to_numpy(),
                         f"{p}_val": prof["val"].reindex(key).to_numpy()}, index=df.index)


def anchored_vwap(df: pd.DataFrame, anchor: str = "swing_low", k_atr: float = 3.0) -> pd.Series:
    """VWAP of the typical price from an anchor: the latest confirmed swing low/high, or week/month start.

    For swing anchors the line starts at the swing's extreme candle but is
    only shown from the candle that confirmed the swing.
    """
    tp = (df["high"] + df["low"] + df["close"]) / 3
    pv, v = (tp * df["volume"]).to_numpy(), df["volume"].to_numpy()
    if anchor in ("W", "M"):
        key = _period_key(df.index, anchor)
        out = (pd.Series(pv, index=df.index).groupby(key).cumsum()
               / pd.Series(v, index=df.index).groupby(key).cumsum())
        return out.rename(f"avwap_{anchor.lower()}")
    from .swings import zigzag

    kind = {"swing_low": "low", "swing_high": "high"}[anchor]
    s = zigzag(df, k_atr=k_atr)
    s = s[s["type"] == kind]
    cpv, cv = np.r_[0, np.cumsum(pv)], np.r_[0, np.cumsum(v)]
    n = len(df)
    out = np.full(n, np.nan)
    conf = s["confirmed_index"].to_numpy(int)
    idx = s["index"].to_numpy(int)
    for j in range(len(s)):
        start, end = conf[j], (conf[j + 1] if j + 1 < len(s) else n)
        a = idx[j]
        t = np.arange(start, end)
        out[start:end] = (cpv[t + 1] - cpv[a]) / (cv[t + 1] - cv[a])
    return pd.Series(out, index=df.index, name=f"avwap_{anchor}")


def level_sources(df: pd.DataFrame, k_atr: float = 3.0, lookback: int = 720, round_step: float | str = "auto",
                  include: tuple = ("pivot", "round", "fib", "day", "week", "session", "profile", "vwap")):
    """All reference levels per candle: list of (column array, kind) pairs."""
    from .causal import rolling_levels
    from .fib import fib_levels
    from .round import round_levels

    n = len(df)
    cols = []
    if "pivot" in include:
        lv = rolling_levels(df, lookback=lookback, top=5)
        pos = df.index.get_indexer(lv["asof"])
        for r in range(1, 6):
            arr = np.full(n, np.nan)
            sel = lv["rank"].to_numpy() == r
            arr[pos[sel]] = lv["price"].to_numpy()[sel]
            cols.append((arr, "pivot"))
    if "round" in include:
        rl = round_levels(df, step=round_step, per_side=2)
        pos = df.index.get_indexer(rl["asof"])
        k = 4
        prices = rl["price"].to_numpy().reshape(-1, k) if len(rl) % k == 0 else None
        if prices is not None:
            rows = pos.reshape(-1, k)[:, 0]
            for j in range(k):
                arr = np.full(n, np.nan)
                arr[rows] = prices[:, j]
                cols.append((arr, "round"))
    if "fib" in include:
        f = fib_levels(df, k_atr=k_atr)
        for c in ("fib_382", "fib_500", "fib_618", "fib_786", "ext_1272", "ext_1618", "proj_1000", "proj_1618"):
            cols.append((f[c].to_numpy(), "fib"))
    if "day" in include:
        p = period_levels(df, "D")
        for c in p.columns:
            cols.append((p[c].to_numpy(), "day"))
    if "week" in include:
        p = period_levels(df, "W")
        for c in p.columns:
            cols.append((p[c].to_numpy(), "week"))
    if "session" in include:
        s = session_levels(df)
        for c in s.columns:
            cols.append((s[c].to_numpy(), "session"))
    if "profile" in include:
        for per in ("D", "W"):
            vp = volume_profile(df, per)
            for c in vp.columns:
                cols.append((vp[c].to_numpy(), "profile"))
    if "vwap" in include:
        for anchor in ("swing_low", "swing_high", "W"):
            cols.append((anchored_vwap(df, anchor, k_atr).to_numpy(), "vwap"))
    return cols


def confluence_zones(df: pd.DataFrame, zone_atr: float = 0.5, min_types: int = 2, k_atr: float = 3.0,
                     lookback: int = 720, round_step: float | str = "auto", include: tuple | None = None) -> pd.DataFrame:
    """Nearest confluence zones above and below the close on each candle.

    Columns: zone_above_1/2 and zone_below_1/2 (zone price = mean of its
    levels), their ``*_strength`` (number of distinct level kinds), and
    ``zone_kinds_above_1`` etc. are not included to keep it numeric.
    Only zones with at least ``min_types`` kinds count.
    """
    kw = {} if include is None else {"include": include}
    srcs = level_sources(df, k_atr=k_atr, lookback=lookback, round_step=round_step, **kw)
    kinds = sorted({k for _, k in srcs})
    kind_id = np.array([kinds.index(k) for _, k in srcs])
    L = np.column_stack([a for a, _ in srcs]) if srcs else np.empty((len(df), 0))
    a = core.atr(df).to_numpy()
    c = df["close"].to_numpy(float)
    n = len(df)
    out = {k: np.full(n, np.nan) for k in ("zone_above_1", "zone_above_2", "zone_below_1", "zone_below_2",
                                         "zone_above_1_strength", "zone_above_2_strength",
                                         "zone_below_1_strength", "zone_below_2_strength")}
    for t in range(n):
        if not np.isfinite(a[t]):
            continue
        row = L[t]
        ok = np.isfinite(row)
        if ok.sum() < 2:
            continue
        p, kid = row[ok], kind_id[ok]
        order = np.argsort(p)
        p, kid = p[order], kid[order]
        tol = zone_atr * a[t]
        zones, start = [], 0
        for i in range(1, len(p) + 1):
            if i == len(p) or p[i] - p[i - 1] > tol:
                zp, zk = p[start:i], set(kid[start:i].tolist())
                if len(zk) >= min_types:
                    zones.append((float(zp.mean()), len(zk)))
                start = i
        above = [z for z in zones if z[0] > c[t]]
        below = [z for z in zones if z[0] <= c[t]][::-1]
        for name, lst in (("above", above), ("below", below)):
            for r in (1, 2):
                if len(lst) >= r:
                    out[f"zone_{name}_{r}"][t] = lst[r - 1][0]
                    out[f"zone_{name}_{r}_strength"][t] = lst[r - 1][1]
    return pd.DataFrame(out, index=df.index)
