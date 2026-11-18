"""Price events at levels: bounce, sweep-and-reclaim, break-and-hold.

Each is detected on candle ``t`` against levels known as of ``t-1`` and
entered at the open of ``t+1`` (the first moment a strategy could act on
the close of ``t``). ``resolve_touches`` then follows the outcome.

At a **support** level (previous close above it):

    bounce  low reaches the level but not more than ``sweep_atr`` ATR below
            it, close back above  -> expect up
    sweep   low pierces more than ``sweep_atr`` ATR below the level, close
            back above (stops taken, then reclaimed)  -> expect up
    break   close more than ``break_atr`` ATR below the level  -> expect down

Resistance mirrors all three. In every case the candle must open on the
approach side (no gaps through the level).
"""

import numpy as np
import pandas as pd

from ..indicators import atr

EVENTS = ("bounce", "sweep", "break")


def find_events(
    df: pd.DataFrame,
    levels: pd.DataFrame,
    event: str,
    sweep_atr: float = 0.1,
    break_atr: float = 0.1,
    atr_period: int = 14,
) -> pd.DataFrame:
    """Candidates for one event type; columns compatible with ``resolve_touches``."""
    if event not in EVENTS:
        raise ValueError(f"event must be one of {EVENTS}")
    atr_vals = atr(df, atr_period).to_numpy()
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    n = len(df)

    pos = df.index.get_indexer(levels["asof"])
    keep = (pos >= 0) & (pos + 2 < n)          # need the touch candle and the entry candle
    lv = levels[keep]
    pos = pos[keep]
    t = pos + 1
    L = lv["price"].to_numpy(float)
    a = atr_vals[pos]
    prev = c[pos]
    above, below = prev > L, prev < L

    if event == "bounce":
        up = above & (o[t] > L) & (l[t] <= L) & (l[t] >= L - sweep_atr * a) & (c[t] > L)
        down = below & (o[t] < L) & (h[t] >= L) & (h[t] <= L + sweep_atr * a) & (c[t] < L)
        labels = ("support bounce", "resistance bounce")
    elif event == "sweep":
        up = above & (o[t] > L) & (l[t] < L - sweep_atr * a) & (c[t] > L)
        down = below & (o[t] < L) & (h[t] > L + sweep_atr * a) & (c[t] < L)
        labels = ("support sweep", "resistance sweep")
    else:  # break: through resistance -> up, through support -> down
        up = below & (o[t] < L) & (c[t] > L + break_atr * a)
        down = above & (o[t] > L) & (c[t] < L - break_atr * a)
        labels = ("resistance break", "support break")

    hit = (up | down) & ~np.isnan(a)
    out = pd.DataFrame({
        "touch_pos": t[hit],
        "touch_time": df.index[t[hit]],
        "level": L[hit],
        "rank": lv["rank"].to_numpy()[hit],
        "side": np.where(up[hit], labels[0], labels[1]),
        "direction": np.where(up[hit], 1, -1),
        "atr": a[hit],
        "zone": 0.0,
        "prev_close": prev[hit],
        "entry_pos": t[hit] + 1,
        "entry_price": o[t[hit] + 1],
    })
    return out.sort_values(["touch_pos", "rank"], kind="stable").reset_index(drop=True)
