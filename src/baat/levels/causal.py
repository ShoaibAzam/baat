"""Support/resistance levels without look-ahead.

``build_sr_levels`` looks at a whole window at once, including candles after
each pivot. The functions here only use what was knowable at a given candle,
so they are safe to drive a backtest.

Timing convention: candles are indexed by open time. "As of candle ``t``"
means after candle ``t`` has closed, using candles up to and including
``t``. A decision based on levels as of ``t`` can act at the open of the
next candle.

- A pivot at position ``i`` is *confirmed* at ``i + order``: that is the
  first candle at which all ``order`` candles after it exist.
- Only pivots with a full window on both sides count (none in the first or
  last ``order`` candles).
- Levels as of ``t`` use pivots confirmed by ``t`` whose pivot candle lies in
  the last ``lookback`` candles, and a band width from the median ATR over
  those same ``lookback`` candles.
- Scoring is the same as ``build_sr_levels`` (see ``score_levels``), with
  swing ranks computed among the pivots in the window.
"""

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from ..indicators import atr
from scipy.stats import rankdata

from .score import LEVEL_COLUMNS, score_level_arrays, score_levels

PIVOT_COLUMNS = ["index", "timestamp", "type", "price", "swing", "confirmed_index", "confirmed_at"]


def confirmed_pivots(df: pd.DataFrame, order: int = 8) -> pd.DataFrame:
    """Swing highs and lows with the candle at which each becomes known.

    A swing high is a candle whose high equals the maximum high of the
    ``2 * order + 1`` candles centred on it (swing lows likewise), the same
    rule as ``detect_pivots`` but requiring a full window on both sides.

    Columns:
      index            position of the pivot candle
      timestamp        its open time
      type             'high' or 'low'
      price            the high (or low) of the pivot candle
      swing            how far price moved away from the pivot within its
                       window (high minus lowest low, or highest high minus low)
      confirmed_index  position of the candle that confirms it (index + order)
      confirmed_at     that candle's open time; the pivot is usable after it closes

    Sorted by confirmation, highs before lows on the same candle.
    """
    n, win = len(df), 2 * order + 1
    if n < win:
        return pd.DataFrame(columns=PIVOT_COLUMNS)
    high, low = df["high"].to_numpy(float), df["low"].to_numpy(float)
    win_max_high = sliding_window_view(high, win).max(axis=1)  # one per centre
    win_min_low = sliding_window_view(low, win).min(axis=1)
    centre = np.arange(order, n - order)

    frames = []
    for kind, values, extreme, opposite in [
        ("high", high, win_max_high, win_min_low),
        ("low", low, win_min_low, win_max_high),
    ]:
        hit = values[centre] == extreme
        idx = centre[hit]
        price = values[idx]
        swing = price - opposite[hit] if kind == "high" else opposite[hit] - price
        frames.append(pd.DataFrame({
            "index": idx, "timestamp": df.index[idx], "type": kind, "price": price,
            "swing": swing, "confirmed_index": idx + order,
            "confirmed_at": df.index[idx + order],
        }))
    out = pd.concat(frames, ignore_index=True)
    out["_k"] = (out["type"] == "low").astype(int)
    out = out.sort_values(["confirmed_index", "_k"], kind="stable").drop(columns="_k")
    return out.reset_index(drop=True)


def _window_levels(pivots: pd.DataFrame, tol: float) -> pd.DataFrame:
    """Score the pivots of one window (highs before lows, as build_sr_levels does)."""
    pivots = pivots.sort_values(["type", "index"], kind="stable")  # 'high' < 'low'
    ranks = rankdata(-pivots["swing"].to_numpy(float), method="min")
    return score_levels(pivots["price"].to_numpy(float), ranks, tol)


def _utc(t) -> pd.Timestamp:
    t = pd.Timestamp(t)
    return t.tz_localize("UTC") if t.tz is None else t.tz_convert("UTC")


def _position(df: pd.DataFrame, t) -> int:
    """Position of the last candle opening at or before ``t``."""
    pos = int(df.index.searchsorted(_utc(t), side="right")) - 1
    if pos < 0:
        raise ValueError(f"{t} is before the first candle")
    return pos


def levels_as_of(
    df: pd.DataFrame,
    t,
    lookback: int = 720,
    pivot_order: int = 8,
    atr_mult: float = 0.15,
    atr_period: int = 14,
) -> tuple[pd.DataFrame, float]:
    """S/R levels known after candle ``t`` closed (``t`` = an open time).

    Uses only candles up to and including ``t``. ``lookback`` is the number
    of candles (ending at ``t``) whose pivots and ATR are considered; 720 is
    30 days on 1h candles.

    Returns ``(levels, tolerance)`` in the same format as ``build_sr_levels``.
    """
    pos = _position(df, t)
    known = df.iloc[: pos + 1]
    start = max(0, pos + 1 - lookback)

    tol = float(np.nanmedian(atr(known, atr_period, method="sma").iloc[start:]) * atr_mult)
    piv = confirmed_pivots(known, order=pivot_order)
    piv = piv[piv["index"] >= start]
    return _window_levels(piv, tol), tol


def rolling_levels(
    df: pd.DataFrame,
    lookback: int = 720,
    pivot_order: int = 8,
    atr_mult: float = 0.15,
    atr_period: int = 14,
    top: int | None = 10,
    every: int = 1,
    start=None,
) -> pd.DataFrame:
    """``levels_as_of`` for every candle (or every ``every`` candles), in one frame.

    Gives the same levels as calling ``levels_as_of`` at each candle (tests
    check this) but computes pivots and ATR once. Rows give, for each
    ``asof`` candle, its ``top`` levels (all levels if ``top`` is None) with
    columns asof, rank, price, band_low, band_high, touches,
    composite_score, avg_pivot_rank, tolerance.

    Candles before ``start`` (an open time) are skipped as ``asof`` values
    but still provide history.
    """
    pivots = confirmed_pivots(df, order=pivot_order)
    pivots = pivots.sort_values(["type", "index"], kind="stable")  # same order as levels_as_of
    conf = pivots["confirmed_index"].to_numpy()
    pidx = pivots["index"].to_numpy()
    pprice = pivots["price"].to_numpy(float)
    pswing = pivots["swing"].to_numpy(float)
    atr_vals = atr(df, atr_period, method="sma").to_numpy()

    first = 0 if start is None else int(df.index.searchsorted(_utc(start), side="left"))
    parts: dict[str, list] = {c: [] for c in ["asof_pos", *LEVEL_COLUMNS, "tolerance"]}
    for pos in range(first, len(df), every):
        lo = max(0, pos + 1 - lookback)
        window = atr_vals[lo: pos + 1]
        if np.isnan(window).all():
            continue
        sel = (conf <= pos) & (pidx >= lo)
        if not sel.any():
            continue
        tol = float(np.nanmedian(window) * atr_mult)
        lv = score_level_arrays(pprice[sel], rankdata(-pswing[sel], method="min"), tol)
        keep = slice(None) if top is None else lv["rank"] <= top
        n = len(lv["rank"][keep])
        for c in LEVEL_COLUMNS:
            parts[c].append(lv[c][keep])
        parts["asof_pos"].append(np.full(n, pos))
        parts["tolerance"].append(np.full(n, tol))

    cols = ["asof", "rank", "price", "band_low", "band_high", "touches",
            "composite_score", "avg_pivot_rank", "tolerance"]
    if not parts["asof_pos"]:
        return pd.DataFrame(columns=cols)
    data = {c: np.concatenate(v) for c, v in parts.items()}
    data["asof"] = df.index[data.pop("asof_pos")]
    return pd.DataFrame(data)[cols]
