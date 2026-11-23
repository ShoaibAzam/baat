from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..indicators import atr
from ..levels import rolling_levels, round_levels
from .events import EVENTS, find_events
from .touches import find_touches, resolve_touches


@dataclass
class EdgeStudy:
    """Result of ``run_edge_study``."""

    events: pd.DataFrame          # one row per touch, with outcome
    summary: dict                 # stats for the real levels
    placebo: pd.DataFrame         # one row of stats per placebo run
    params: dict = field(default_factory=dict)

    def verdict(self) -> str:
        """One plain sentence comparing real levels with placebo levels."""
        s, p = self.summary, self.placebo
        if s["decided"] == 0 or p.empty:
            return "Not enough touches to judge."
        better = float((p["avg_r"] >= s["avg_r"]).mean())
        return (
            f"Real levels: hit rate {s['hit_rate']:.0%}, average {s['avg_r']:+.2f}R per touch "
            f"over {s['decided']} touches. Placebo levels: hit rate {p['hit_rate'].median():.0%}, "
            f"average {p['avg_r'].median():+.2f}R (median of {len(p)} runs). "
            f"{better:.0%} of placebo runs did as well or better -> "
            + ("real levels look better than chance." if better <= 0.05 else
               "real levels look WORSE than chance: price broke through them more often "
               "than through random lines." if better >= 0.95 else
               "not clearly different from chance.")
        )


def summarize(events: pd.DataFrame, target_atr: float, stop_atr: float) -> dict:
    """Counts, hit rate and average result (in R) over decided events."""
    decided = events[events["outcome"] != "open"] if len(events) else events
    n = len(decided)
    counts = decided["outcome"].value_counts() if n else pd.Series(dtype=int)
    return {
        "touches": int(len(events)),
        "decided": n,
        "hits": int(counts.get("hit", 0)),
        "misses": int(counts.get("miss", 0)),
        "timeouts": int(counts.get("timeout", 0)),
        "hit_rate": float(counts.get("hit", 0) / n) if n else np.nan,
        "avg_r": float(decided["r"].mean()) if n else np.nan,
        "breakeven_hit_rate": stop_atr / (stop_atr + target_atr),
    }


def _known_since(df: pd.DataFrame, levels: pd.DataFrame, events: pd.DataFrame) -> pd.Series:
    """For each event, when its level first appeared (continuously up to the touch)."""
    if events.empty:
        return pd.Series([], dtype="datetime64[ns, UTC]")
    pos = df.index.get_indexer(levels["asof"])
    price = levels["price"].to_numpy(float)
    tol = levels["tolerance"].to_numpy(float)
    order = np.argsort(pos, kind="stable")
    pos, price, tol = pos[order], price[order], tol[order]
    starts = np.searchsorted(pos, np.arange(len(df)), side="left")
    ends = np.searchsorted(pos, np.arange(len(df)), side="right")

    out = []
    for e in events.itertuples(index=False):
        k = e.touch_pos - 1
        first = k
        while k >= 0:
            sl = slice(starts[k], ends[k])
            if np.any(np.abs(price[sl] - e.level) <= np.maximum(tol[sl], max(e.zone, 0.25 * e.atr))):
                first = k
                k -= 1
            else:
                break
        out.append(df.index[first])
    return pd.Series(out, index=events.index)


def _events(df, levels, touch_atr, target_atr, stop_atr, horizon, from_pos):
    cands = find_touches(df, levels, touch_atr=touch_atr)
    cands = cands[cands["touch_pos"] >= from_pos]
    return resolve_touches(df, cands, target_atr=target_atr, stop_atr=stop_atr, horizon=horizon)


def run_edge_study(
    df: pd.DataFrame,
    start=None,
    lookback: int = 720,
    top: int = 5,
    pivot_order: int = 8,
    atr_mult: float = 0.15,
    touch_atr: float = 0.0,
    target_atr: float = 2.0,
    stop_atr: float = 1.0,
    horizon: int = 48,
    placebo_runs: int = 100,
    placebo_shift: tuple[float, float] = (1.0, 4.0),
    seed: int = 0,
    levels: pd.DataFrame | None = None,
) -> EdgeStudy:
    """Measure how price behaves when it touches causal S/R levels.

    ``df`` should include history before ``start`` so the first levels have
    a full lookback; only touches from ``start`` on are counted.

    Placebo runs move every level by the same random distance of
    ``placebo_shift`` ATR (up or down, drawn per run) and repeat the exact
    same measurement. If real levels are no better than these, the edge is
    not in the levels.
    """
    params = dict(lookback=lookback, top=top, pivot_order=pivot_order, atr_mult=atr_mult,
                  touch_atr=touch_atr, target_atr=target_atr, stop_atr=stop_atr,
                  horizon=horizon, placebo_runs=placebo_runs, placebo_shift=placebo_shift, seed=seed)
    if levels is None:
        levels = rolling_levels(df, lookback=lookback, pivot_order=pivot_order,
                                atr_mult=atr_mult, top=top)
    from_pos = 0 if start is None else int(df.index.searchsorted(pd.Timestamp(start, tz="UTC")
                                                                 if pd.Timestamp(start).tz is None
                                                                 else pd.Timestamp(start)))

    events = _events(df, levels, touch_atr, target_atr, stop_atr, horizon, from_pos)
    events["known_since"] = _known_since(df, levels, events)
    summary = summarize(events, target_atr, stop_atr)

    rng = np.random.default_rng(seed)
    atr_at = atr(df).reindex(levels["asof"]).to_numpy()
    rows = []
    for i in range(placebo_runs):
        shift = rng.uniform(*placebo_shift) * rng.choice([-1, 1])
        fake = levels.assign(price=levels["price"].to_numpy() + shift * atr_at)
        fake = fake[~np.isnan(fake["price"])]
        ev = _events(df, fake, touch_atr, target_atr, stop_atr, horizon, from_pos)
        rows.append({"run": i, "shift_atr": shift, **summarize(ev, target_atr, stop_atr)})
    return EdgeStudy(events=events, summary=summary, placebo=pd.DataFrame(rows), params=params)


def run_event_study(
    df: pd.DataFrame,
    event: str,
    levels: str | pd.DataFrame = "pivots",
    start=None,
    lookback: int = 720,
    top: int = 5,
    round_step: float | str = "auto",
    sweep_atr: float = 0.1,
    break_atr: float = 0.1,
    target_atr: float = 2.0,
    stop_atr: float = 1.0,
    horizon: int = 48,
    placebo_runs: int = 200,
    placebo_shift: tuple[float, float] = (1.0, 4.0),
    seed: int = 0,
) -> EdgeStudy:
    """Measure one event type (bounce, sweep or break) at pivot or round-number levels.

    Entries are at the open after the event candle, so the result is what a
    strategy acting on the close could have got. Placebo runs shift every
    level by the same random 1-4 ATR and repeat the measurement.
    """
    if event not in EVENTS:
        raise ValueError(f"event must be one of {EVENTS}")
    if isinstance(levels, str):
        if levels == "pivots":
            lv = rolling_levels(df, lookback=lookback, top=top)
        elif levels == "round":
            lv = round_levels(df, step=round_step)
        else:
            raise ValueError("levels must be 'pivots', 'round' or a DataFrame")
        kind = levels
    else:
        lv, kind = levels, "custom"
    from_pos = 0 if start is None else int(df.index.searchsorted(
        pd.Timestamp(start).tz_localize("UTC") if pd.Timestamp(start).tz is None else pd.Timestamp(start)))

    def measure(level_table):
        cands = find_events(df, level_table, event, sweep_atr=sweep_atr, break_atr=break_atr)
        cands = cands[cands["touch_pos"] >= from_pos]
        return resolve_touches(df, cands, target_atr=target_atr, stop_atr=stop_atr, horizon=horizon)

    events = measure(lv)
    events["known_since"] = _known_since(df, lv, events)
    summary = summarize(events, target_atr, stop_atr)

    rng = np.random.default_rng(seed)
    atr_at = atr(df).reindex(lv["asof"]).to_numpy()
    rows = []
    for i in range(placebo_runs):
        shift = rng.uniform(*placebo_shift) * rng.choice([-1, 1])
        fake = lv.assign(price=lv["price"].to_numpy() + shift * atr_at)
        fake = fake[~np.isnan(fake["price"])]
        rows.append({"run": i, "shift_atr": shift, **summarize(measure(fake), target_atr, stop_atr)})
    params = dict(event=event, levels=kind, lookback=lookback, top=top, round_step=round_step,
                  sweep_atr=sweep_atr, break_atr=break_atr, target_atr=target_atr, stop_atr=stop_atr,
                  horizon=horizon, placebo_runs=placebo_runs, seed=seed)
    return EdgeStudy(events=events, summary=summary, placebo=pd.DataFrame(rows), params=params)
