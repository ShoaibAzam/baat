"""Chart-pattern detectors built on causal swings (research summary, section 3).

Each detector returns one row per pattern instance:

    signal_pos   candle whose close completes the pattern (the trigger);
                 everything used is known at that close
    direction    +1 expects a rise, -1 a fall
    pattern      name, e.g. "double bottom"
    points       the pattern's key (position, price) points, for charts
    neckline     the trigger price, where the pattern has one
    stop_level   where the pattern is invalidated (a natural stop)
    target_level measured-move target (pattern height projected from the breakout)
    start_pos    first candle of the pattern (for charts)
    lines        line segments to draw, [((pos0, price0), (pos1, price1)), ...]
    curve        optional list of (pos, price) for a smooth shape (e.g. the cup)

The trade (or the accuracy test) enters at the next candle's open. More
patterns (cup and handle, flags, wedges, triangles) live in ``shapes.py``.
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

PATTERN_COLUMNS = ["pattern", "signal_pos", "signal_time", "direction", "neckline", "stop_level",
                   "target_level", "start_pos", "points", "lines", "curve"]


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
        height = abs(m.price - invalid)
        rows.append({"pattern": "double bottom" if d > 0 else "double top", "signal_pos": k,
                     "direction": d, "neckline": m.price, "stop_level": invalid,
                     "target_level": m.price + d * height, "start_pos": int(a["index"]),
                     "points": [(int(a["index"]), a.price), (int(m["index"]), m.price),
                                (int(b["index"]), b.price)],
                     "lines": [((int(a["index"]), m.price), (k, m.price))]})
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
                     "signal_pos": k, "direction": d, "neckline": neck, "stop_level": hd.price,
                     "target_level": neck + d * abs(neck - hd.price), "start_pos": int(p1["index"]),
                     "points": [(int(x["index"]), x.price) for x in (p1, n1, hd, n2, p3)],
                     "lines": [((int(n1["index"]), neck), (k, neck))]})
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
    if "taker_buy_base" in df:
        tbr = df["taker_buy_base"] / df["volume"]
        buyers, sellers = tbr > taker, tbr < 1 - taker
    else:                                   # no taker volume in the data: skip that check
        buyers = sellers = pd.Series(True, index=df.index)
    spring = quiet & heavy & (df["low"] < rng_lo) & (df["close"] > rng_lo) & buyers
    upthrust = quiet & heavy & (df["high"] > rng_hi) & (df["close"] < rng_hi) & sellers
    gap = min_gap if min_gap is not None else range_len // 2
    rows = []
    for mask, d, name, edge in [(spring, 1, "spring", rng_lo), (upthrust, -1, "upthrust", rng_hi)]:
        last = -10**9
        for k in np.flatnonzero(mask.to_numpy()):
            if k - last < gap:
                continue
            last = k
            top, bot = float(rng_hi.iloc[k]), float(rng_lo.iloc[k])
            rows.append({"pattern": name, "signal_pos": int(k), "direction": d,
                         "neckline": float(edge.iloc[k]),
                         "stop_level": float(df["low"].iloc[k] if d > 0 else df["high"].iloc[k]),
                         "target_level": top if d > 0 else bot, "start_pos": int(k - range_len),
                         "points": [(int(k), float(df["low"].iloc[k] if d > 0 else df["high"].iloc[k]))],
                         "lines": [((int(k - range_len), top), (int(k), top)),
                                   ((int(k - range_len), bot), (int(k), bot))]})
    return _finish(df, rows)


def mirror_df(df: pd.DataFrame) -> pd.DataFrame:
    """Price-negated copy: a bearish pattern becomes the bullish one (ATR is unchanged)."""
    m = df.copy()
    m["open"], m["close"] = -df["open"], -df["close"]
    m["high"], m["low"] = -df["low"], -df["high"]
    if "taker_buy_base" in df:
        m["taker_buy_base"] = df["volume"] - df["taker_buy_base"]
    return m


def mirror_swings(swings: pd.DataFrame) -> pd.DataFrame:
    m = swings.copy()
    m["price"] = -m["price"]
    m["type"] = m["type"].map({"high": "low", "low": "high"})
    return m


def unmirror(out: pd.DataFrame, rename: dict) -> pd.DataFrame:
    """Map detections found on the mirrored data back to real prices."""
    if out.empty:
        return out
    o = out.copy()
    for col in ("neckline", "stop_level", "target_level"):
        o[col] = -o[col]
    o["direction"] = -o["direction"]
    o["pattern"] = o["pattern"].map(lambda x: rename.get(x, x))
    o["points"] = o["points"].map(lambda pts: [(p, -v) for p, v in pts])
    o["lines"] = o["lines"].map(lambda ls: [((a, -u), (b, -v)) for (a, u), (b, v) in ls])
    o["curve"] = o["curve"].map(lambda cv: None if cv is None else [(p, -v) for p, v in cv])
    return o


def combine(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Stack detection tables in time order, skipping empty ones.

    (pandas warns when empty tables are concatenated with full ones.)
    """
    full = [f for f in frames if len(f)]
    if not full:
        return frames[0].iloc[0:0] if frames else pd.DataFrame(columns=PATTERN_COLUMNS)
    out = full[0] if len(full) == 1 else pd.concat(full, ignore_index=True)
    return out.sort_values("signal_pos", kind="stable").reset_index(drop=True)


def _finish(df, rows):
    for r in rows:
        r.setdefault("curve", None)
        r.setdefault("lines", [])
    out = pd.DataFrame(rows, columns=[c for c in PATTERN_COLUMNS if c != "signal_time"])
    out.insert(2, "signal_time", df.index[out["signal_pos"].astype(int)] if len(out) else df.index[:0])
    out = out.drop_duplicates(subset=["pattern", "signal_pos"])
    return out.sort_values("signal_pos", kind="stable").reset_index(drop=True)


def _shapes():
    from . import shapes
    return {"cup_handle": shapes.cup_and_handle, "flag": shapes.flags, "converging": shapes.converging,
            "rectangle": shapes.rectangles}


PATTERNS = {
    "double": double_patterns,
    "head_shoulders": head_shoulders,
    "spring": springs,
    "cup_handle": None,      # filled lazily from shapes.py (avoids a circular import)
    "flag": None,
    "converging": None,      # wedges and triangles
    "rectangle": None,       # trading ranges, fake-outs allowed
}


def detect(df: pd.DataFrame, family: str, k_atr: float = 3.0, swings: pd.DataFrame | None = None,
           **params) -> pd.DataFrame:
    """Run one pattern family: double, head_shoulders, spring, cup_handle, flag, converging, rectangle."""
    if family not in PATTERNS:
        raise ValueError(f"family must be one of {list(PATTERNS)}")
    if family == "spring":
        return springs(df, **params)
    if swings is None:
        swings = zigzag(df, k_atr=k_atr)
    func = PATTERNS[family] or _shapes()[family]
    return func(df, swings, **params)


# Every pattern name any detector can produce (pattern_signals' pattern_code indexes this list).
PATTERN_NAMES = [
    "cup and handle", "inverted cup and handle", "bull flag", "bear flag", "bull pennant", "bear pennant",
    "rectangle", "rectangle (after fake-out)", "rectangle (after failed break)",
    "ascending triangle", "descending triangle", "symmetrical triangle", "rising wedge", "falling wedge",
    "inverse head and shoulders", "head and shoulders", "double bottom", "double top", "spring", "upthrust",
]

# Families checked by family="all", in priority order (when two trigger on the same candle).
ALL_FAMILIES = ["cup_handle", "flag", "rectangle", "converging", "head_shoulders", "double", "spring"]
