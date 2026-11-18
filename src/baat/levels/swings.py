"""Causal ZigZag swing points.

A swing high is confirmed once price falls ``k_atr`` x ATR below the
highest high since the last swing low (and vice versa for swing lows). The
swing is dated at its extreme candle (``index``) but only *known* at the
candle that confirmed it (``confirmed_index``); anything acting on swings
must use the confirmation time, never the extreme.
"""

import numpy as np
import pandas as pd

from ..indicators import atr

SWING_COLUMNS = ["index", "timestamp", "type", "price", "confirmed_index", "confirmed_at", "atr"]


def zigzag(df: pd.DataFrame, k_atr: float = 3.0, atr_period: int = 14) -> pd.DataFrame:
    """Alternating swing highs and lows, each with the candle that confirmed it.

    Uses each candle's high and low, and the ATR as of that candle. Rows are
    in confirmation order (which is also time order).
    """
    h, l = df["high"].to_numpy(float), df["low"].to_numpy(float)
    a = atr(df, atr_period).to_numpy()
    n = len(df)
    finite = np.flatnonzero(np.isfinite(a))
    if len(finite) == 0:
        return pd.DataFrame(columns=SWING_COLUMNS)
    i0 = int(finite[0])
    direction = 0                       # 0 undecided, +1 rising (tracking highs), -1 falling
    hi_v, hi_i, lo_v, lo_i = h[i0], i0, l[i0], i0
    rows = []

    def add(idx, kind, price, conf):
        rows.append((idx, kind, price, conf, a[conf]))

    for i in range(i0 + 1, n):
        th = k_atr * a[i]
        if direction >= 0 and h[i] > hi_v:
            hi_v, hi_i = h[i], i
        if direction <= 0 and l[i] < lo_v:
            lo_v, lo_i = l[i], i
        if direction == 0:
            if h[i] - lo_v >= th and lo_i < i:
                add(lo_i, "low", lo_v, i)
                direction = 1
                seg = h[lo_i: i + 1]
                hi_i = lo_i + int(np.argmax(seg)); hi_v = h[hi_i]
            elif hi_v - l[i] >= th and hi_i < i:
                add(hi_i, "high", hi_v, i)
                direction = -1
                seg = l[hi_i: i + 1]
                lo_i = hi_i + int(np.argmin(seg)); lo_v = l[lo_i]
        elif direction == 1:
            if hi_v - l[i] >= th:
                add(hi_i, "high", hi_v, i)
                direction = -1
                seg = l[hi_i: i + 1]
                lo_i = hi_i + int(np.argmin(seg)); lo_v = l[lo_i]
        else:
            if h[i] - lo_v >= th:
                add(lo_i, "low", lo_v, i)
                direction = 1
                seg = h[lo_i: i + 1]
                hi_i = lo_i + int(np.argmax(seg)); hi_v = h[hi_i]

    if not rows:
        return pd.DataFrame(columns=SWING_COLUMNS)
    idx, kind, price, conf, at = map(np.array, zip(*rows))
    return pd.DataFrame({
        "index": idx.astype(int), "timestamp": df.index[idx.astype(int)], "type": kind,
        "price": price.astype(float), "confirmed_index": conf.astype(int),
        "confirmed_at": df.index[conf.astype(int)], "atr": at.astype(float),
    })
