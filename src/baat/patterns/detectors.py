"""Chart-pattern detectors built on causal swings (research summary, section 3).

Each detector returns one row per pattern instance:

    signal_pos   candle whose close completes the pattern (the trigger);
                 everything used is known at that close
    direction    +1 expects a rise, -1 a fall
    pattern      name, e.g. "double bottom"
    points       the pattern's key (position, price) points, for charts
    neckline     the trigger price, where the pattern has one

The trade (or the accuracy test) enters at the next candle's open.
Patterns:

- **double bottom / top**: two swing lows within ``tol_atr`` ATR of each
  other with a swing high between them at least ``depth_atr`` ATR above
  (mirror for tops); triggers on the first close beyond the middle swing
  (the neckline) within ``max_wait`` candles of the second low's
  confirmation, unless price first breaks below the lows.
- **inverse head and shoulders / head and shoulders**: five swings
  L1 H1 L2 H2 L3 with the head L2 at least ``head_atr`` ATR below both
  shoulders and the shoulders within ``tol_atr`` ATR of each other;
  triggers on a close above the higher of H1/H2, unless price first breaks
  below the head.
- **spring / upthrust** (Wyckoff): a quiet trading range (last
  ``range_len`` candles spanning less than ``max_range_atr`` ATR), a candle
  that pierces the range low but closes back inside on volume above
  ``vol_mult`` x the median, with buyers in control (taker buy ratio > 0.5);
  upthrust mirrors it at the range high.
"""

import numpy as np
import pandas as pd

from ..indicators import atr
from ..levels import zigzag

PATTERN_COLUMNS = ["pattern", "signal_pos", "signal_time", "direction", "neckline", "points"]


def _trigger(c, l, h, start, wait, neckline, invalid, direction):
    """First candle from ``start`` that closes beyond the neckline before invalidation."""
    n = len(c)
    for k in range(start, min(start + wait, n)):
        if direction > 0:
            if l[k] < invalid:
                return None
            if c[k] > neckline:
                return k
        else:
            if h[k] > invalid:
                return None
            if c[k] < neckline:
                return k
    return None


def double_patterns(df: pd.DataFrame, swings: pd.DataFrame, tol_atr: float = 0.5,
                    depth_atr: float = 2.0, max_span: int = 200, max_wait: int = 50) -> pd.DataFrame:
    """Double bottoms (direction +1) and double tops (-1)."""
    c, l, h = (df[k].to_numpy(float) for k in ("close", "low", "high"))
    s = swings.reset_index(drop=True)
    rows = []
    for j in range(2, len(s)):
        a, m, b = s.iloc[j - 2], s.iloc[j - 1], s.iloc[j]
        if a.type != b.type or b["index"] - a["index"] > max_span:
            continue
        atr_b = b.atr
        d = 1 if b.type == "low" else -1
        if abs(b.price - a.price) > tol_atr * atr_b:
            continue
        if d * (m.price - (max(a.price, b.price) if d > 0 else min(a.price, b.price))) < depth_atr * atr_b:
            continue
        invalid = min(a.price, b.price) if d > 0 else max(a.price, b.price)
        k = _trigger(c, l, h, int(b.confirmed_index), max_wait, m.price, invalid, d)
        if k is None:
            continue
        rows.append({"pattern": "double bottom" if d > 0 else "double top", "signal_pos": k,
                     "direction": d, "neckline": m.price,
                     "points": [(int(a["index"]), a.price), (int(m["index"]), m.price),
                                (int(b["index"]), b.price)]})
    return _finish(df, rows)


def head_shoulders(df: pd.DataFrame, swings: pd.DataFrame, tol_atr: float = 1.0,
                   head_atr: float = 0.5, max_span: int = 300, max_wait: int = 50) -> pd.DataFrame:
    """Inverse head and shoulders (direction +1) and head and shoulders tops (-1)."""
    c, l, h = (df[k].to_numpy(float) for k in ("close", "low", "high"))
    s = swings.reset_index(drop=True)
    rows = []
    for j in range(4, len(s)):
        p1, n1, hd, n2, p3 = (s.iloc[j - 4 + q] for q in range(5))
        if p1.type != p3.type or p3["index"] - p1["index"] > max_span:
            continue
        d = 1 if p3.type == "low" else -1
        at = p3.atr
        if abs(p1.price - p3.price) > tol_atr * at:
            continue
        if d * (min(p1.price, p3.price) - hd.price if d > 0 else hd.price - max(p1.price, p3.price)) < head_atr * at:
            continue
        neck = max(n1.price, n2.price) if d > 0 else min(n1.price, n2.price)
        k = _trigger(c, l, h, int(p3.confirmed_index), max_wait, neck, hd.price, d)
        if k is None:
            continue
        rows.append({"pattern": "inverse head and shoulders" if d > 0 else "head and shoulders",
                     "signal_pos": k, "direction": d, "neckline": neck,
                     "points": [(int(x["index"]), x.price) for x in (p1, n1, hd, n2, p3)]})
    return _finish(df, rows)


def springs(df: pd.DataFrame, range_len: int = 48, max_range_atr: float = 6.0, vol_mult: float = 1.5,
            taker: float = 0.5, min_gap: int | None = None) -> pd.DataFrame:
    """Wyckoff springs (direction +1) and upthrusts (-1) out of a quiet range."""
    a = atr(df).shift(1)                                   # as of the previous candle
    rng_hi = df["high"].rolling(range_len).max().shift(1)  # range made by earlier candles only
    rng_lo = df["low"].rolling(range_len).min().shift(1)
    med_vol = df["volume"].rolling(range_len).median().shift(1)
    quiet = (rng_hi - rng_lo) < max_range_atr * a
    heavy = df["volume"] > vol_mult * med_vol
    tbr = (df["taker_buy_base"] / df["volume"]) if "taker_buy_base" in df else pd.Series(0.5, index=df.index)
    spring = quiet & heavy & (df["low"] < rng_lo) & (df["close"] > rng_lo) & (tbr > taker)
    upthrust = quiet & heavy & (df["high"] > rng_hi) & (df["close"] < rng_hi) & (tbr < 1 - taker)
    gap = min_gap if min_gap is not None else range_len // 2
    rows = []
    for mask, d, name, edge in [(spring, 1, "spring", rng_lo), (upthrust, -1, "upthrust", rng_hi)]:
        last = -10**9
        for k in np.flatnonzero(mask.to_numpy()):
            if k - last < gap:
                continue
            last = k
            rows.append({"pattern": name, "signal_pos": int(k), "direction": d,
                         "neckline": float(edge.iloc[k]),
                         "points": [(int(k - range_len), float(rng_hi.iloc[k])),
                                    (int(k - range_len), float(rng_lo.iloc[k])), (int(k), float(edge.iloc[k]))]})
    return _finish(df, rows)


def _finish(df, rows):
    out = pd.DataFrame(rows, columns=[c for c in PATTERN_COLUMNS if c != "signal_time"])
    out.insert(2, "signal_time", df.index[out["signal_pos"].astype(int)] if len(out) else pd.DatetimeIndex([]))
    out = out.drop_duplicates(subset=["pattern", "signal_pos"])
    return out.sort_values("signal_pos", kind="stable").reset_index(drop=True)


PATTERNS = {
    "double": double_patterns,
    "head_shoulders": head_shoulders,
    "spring": springs,
}


def detect(df: pd.DataFrame, family: str, k_atr: float = 3.0, swings: pd.DataFrame | None = None,
           **params) -> pd.DataFrame:
    """Run one pattern family ('double', 'head_shoulders', 'spring')."""
    if family not in PATTERNS:
        raise ValueError(f"family must be one of {list(PATTERNS)}")
    if family == "spring":
        return springs(df, **params)
    if swings is None:
        swings = zigzag(df, k_atr=k_atr)
    return PATTERNS[family](df, swings, **params)
