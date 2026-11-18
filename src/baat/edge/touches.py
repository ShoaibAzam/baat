import numpy as np
import pandas as pd

from ..indicators import atr

CANDIDATE_COLUMNS = [
    "touch_pos", "touch_time", "level", "rank", "side", "direction", "atr", "zone", "prev_close",
]


def find_touches(
    df: pd.DataFrame,
    levels: pd.DataFrame,
    touch_atr: float = 0.0,
    atr_period: int = 14,
) -> pd.DataFrame:
    """Candles that reach a level known as of the previous candle.

    With the default ``touch_atr=0`` price must actually trade at the level,
    so a resting order there would have been filled. A positive value counts
    near-misses too, but outcomes are still measured from the level, which
    flatters results (the fill is assumed, not guaranteed).

    ``levels`` is ``rolling_levels`` output. A level known as of candle
    ``t-1`` is tested on candle ``t``:

    - **support touch**: candle ``t-1`` closed above ``level + zone`` and
      candle ``t``'s low reaches ``level + zone``;
    - **resistance touch**: candle ``t-1`` closed below ``level - zone`` and
      candle ``t``'s high reaches ``level - zone``;
    - in both cases candle ``t`` must open on the approach side of the level
      (a candle that gaps past the level isn't a fair touch);

    where ``zone = touch_atr x ATR(t-1)``. Everything used is known before
    candle ``t`` opens, except candle ``t``'s own high/low, which is what
    defines the touch.

    Returns one row per (candle, level) candidate; ``resolve_touches`` removes
    repeats and works out what happened next.
    """
    atr_vals = atr(df, atr_period).to_numpy()
    open_, close, high, low = (df[c].to_numpy(float) for c in ("open", "close", "high", "low"))

    pos = df.index.get_indexer(levels["asof"])
    keep = (pos >= 0) & (pos + 1 < len(df))
    lv = levels[keep]
    pos = pos[keep]
    t = pos + 1
    level = lv["price"].to_numpy(float)
    a = atr_vals[pos]
    zone = touch_atr * a
    prev = close[pos]

    # The touch candle must open on the approach side; if it opened past the
    # level (a gap), an order at the level would not have filled there.
    support = (prev > level + zone) & (open_[t] > level) & (low[t] <= level + zone)
    resist = (prev < level - zone) & (open_[t] < level) & (high[t] >= level - zone)
    hit = (support | resist) & ~np.isnan(a)

    out = pd.DataFrame({
        "touch_pos": t[hit],
        "touch_time": df.index[t[hit]],
        "level": level[hit],
        "rank": lv["rank"].to_numpy()[hit],
        "side": np.where(support[hit], "support", "resistance"),
        "direction": np.where(support[hit], 1, -1),
        "atr": a[hit],
        "zone": zone[hit],
        "prev_close": prev[hit],
    }, columns=CANDIDATE_COLUMNS)
    return out.sort_values(["touch_pos", "rank"], kind="stable").reset_index(drop=True)


def resolve_touches(
    df: pd.DataFrame,
    candidates: pd.DataFrame,
    target_atr: float = 2.0,
    stop_atr: float = 1.0,
    horizon: int = 48,
    merge_atr: float = 0.25,
) -> pd.DataFrame:
    """Turn touch candidates into events with an outcome.

    Repeats are dropped: while an event is still running, touches of levels
    within ``max(zone, merge_atr x ATR)`` of it are ignored (this also merges
    several ranked levels at almost the same price).

    From the touch candle onward (up to ``horizon`` candles, touch candle
    included), with the level as the reference price:

    - **hit**: price reaches ``level + direction x target_atr x ATR``;
    - **miss**: price reaches ``level - direction x stop_atr x ATR``;
    - if one candle reaches both, it counts as a **miss** (we can't know
      which came first, so assume the worse);
    - on the touch candle only the stop is checked, since its high (or low)
      typically happened before price came down (or up) to the level;
    - **timeout**: neither within ``horizon`` candles;
    - **open**: the data ends before the event is decided (left out of stats).

    ``r`` is the result in units of the stop distance: ``target/stop`` for a
    hit, ``-1`` for a miss, and the close-to-level move for a timeout.

    If the candidates carry ``entry_pos`` and ``entry_price`` (events entered
    at the next candle's open, see ``find_events``), those are the reference
    instead: scanning starts at the entry candle and both target and stop
    count there (the open comes first; if both are reached, it's a miss).
    """
    high, low, close = (df[c].to_numpy(float) for c in ("high", "low", "close"))
    next_open = "entry_pos" in candidates.columns
    n = len(df)
    rows = []
    active: list[tuple[float, int]] = []  # (level, last candle of the event)

    for c in candidates.itertuples(index=False):
        t = c.touch_pos
        active = [(lv, end) for lv, end in active if end >= t]
        merge = max(c.zone, merge_atr * c.atr)
        if any(abs(c.level - lv) <= merge for lv, _ in active):
            continue

        d = c.direction
        start, ref = (int(c.entry_pos), float(c.entry_price)) if next_open else (t, c.level)
        target = ref + d * target_atr * c.atr
        stop = ref - d * stop_atr * c.atr
        last = min(start + horizon - 1, n - 1)
        outcome, end, exit_price = None, last, np.nan
        for k in range(start, last + 1):
            hit_stop = low[k] <= stop if d > 0 else high[k] >= stop
            # At-the-level mode: on the touch candle the move toward the level
            # usually came first, so a target reached on that candle doesn't count.
            hit_target = (next_open or k > t) and (high[k] >= target if d > 0 else low[k] <= target)
            if hit_stop:
                outcome, end, exit_price = "miss", k, stop
                break
            if hit_target:
                outcome, end, exit_price = "hit", k, target
                break
        if outcome is None:
            if start + horizon - 1 <= n - 1:
                outcome, exit_price = "timeout", close[last]
            else:
                outcome, exit_price = "open", close[last]

        if outcome == "hit":
            r = target_atr / stop_atr
        elif outcome == "miss":
            r = -1.0
        else:
            r = float(np.clip(d * (exit_price - ref) / (stop_atr * c.atr), -1.0, target_atr / stop_atr))

        rows.append({
            **c._asdict(),
            "entry_time": df.index[start], "entry_ref": ref,
            "target": target, "stop": stop, "outcome": outcome,
            "end_pos": end, "end_time": df.index[end], "exit_price": exit_price,
            "candles": end - start + 1, "r": r,
        })
        active.append((c.level, end))

    base = list(candidates.columns) if len(candidates.columns) else CANDIDATE_COLUMNS
    cols = base + ["entry_time", "entry_ref", "target", "stop", "outcome", "end_pos", "end_time",
                   "exit_price", "candles", "r"]
    return pd.DataFrame(rows, columns=cols)
