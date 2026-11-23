"""Does a strategy's ENTRY have an edge, before any stop, target or trailing?

For every entry signal the study measures the price move from the next
candle's open to the open a fixed time later (several horizons), signed by
direction, after round-trip costs. It compares that with random entries
drawn from the same coin and period, with the same direction, and (in the
trend groups) in the same daily-trend state. So:

- "all / long / short": does the timing beat random entries in the same
  direction? (random longs in a bull market also make money; this nets
  that out)
- "with trend / against trend": split by whether the trade agrees with the
  daily trend (close above / below its N-day average). The random entries
  are drawn from the same trend state, so this asks whether the TIMING adds
  anything beyond the trend filter. The "random" column on its own shows
  what the trend filter alone is worth.

Results are pooled across coins (every event counts once) and shown per coin.
No look-ahead: signals are the strategy's own causal signals; the trend
state uses closed daily candles only.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..backtest import PROFILES
from ..signals import FeatureCache, RuleStrategy, ind, price

GROUPS = ["all", "long", "short", "long with trend", "long against trend",
          "short with trend", "short against trend"]


def parse_horizon(text: str, timeframe: str) -> int:
    """'1d' on 15m candles -> 96 candles. Plain numbers are candles."""
    if text.isdigit():
        return int(text)
    units = {"m": "min", "h": "h", "d": "D", "w": "W"}
    step = pd.Timedelta(int(timeframe[:-1]), unit=units[timeframe[-1]])
    span = pd.Timedelta(int(text[:-1]), unit=units[text[-1]]) if text[-1] != "w" else pd.Timedelta(weeks=int(text[:-1]))
    n = int(span / step)
    if n < 1:
        raise ValueError(f"horizon {text} is shorter than one {timeframe} candle")
    return n


def _candles_in(span: str, timeframe: str) -> int:
    units = {"m": "min", "h": "h", "d": "D", "w": "W"}
    step = pd.Timedelta(int(timeframe[:-1]), unit=units[timeframe[-1]])
    return int(pd.Timedelta(int(span[:-1]), unit=units[span[-1]]) / step)


def entry_positions(signal: pd.Series, cooldown: int) -> np.ndarray:
    """Candles where a signal starts (was off the candle before), at least ``cooldown`` candles apart."""
    s = signal.fillna(False).to_numpy(bool)
    starts = np.flatnonzero(s & ~np.r_[False, s[:-1]])
    out, last = [], -10**9
    for p in starts:
        if p - last >= cooldown:
            out.append(p)
            last = p
    return np.asarray(out, dtype=int)


def forward_moves(df: pd.DataFrame, pos: np.ndarray, direction: np.ndarray, horizons: list[int],
                  cost: float, atr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Net % return and ATR-move from open[pos+1] to open[pos+1+h], per horizon (NaN past the end)."""
    o = df["open"].to_numpy(float)
    n = len(o)
    ret = np.full((len(pos), len(horizons)), np.nan)
    mv = np.full_like(ret, np.nan)
    if not len(pos):
        return ret, mv
    e = pos + 1
    for j, h in enumerate(horizons):
        ok = e + h < n
        x = e[ok] + h
        raw = direction[ok] * (o[x] - o[e[ok]])
        ret[ok, j] = raw / o[e[ok]] - cost
        mv[ok, j] = raw / atr[pos[ok]]
    return ret, mv


STOP_RULES = ["no stop", "pattern stop", "1x 4h ATR", "2x 4h ATR", "1x 1d ATR", "2x 1d ATR", "3x 1d ATR"]


def stop_outcomes(df: pd.DataFrame, pos: np.ndarray, direction: np.ndarray, dist: np.ndarray,
                  horizons: list[int], cost: float) -> tuple[np.ndarray, np.ndarray]:
    """Returns with a protective stop ``dist`` (price units) below/above the entry, else exit at the horizon.

    Entry at open[pos+1]; the stop is checked on every candle from the entry
    candle on (a gap through the stop fills at that candle's open). Returns
    (net return [n, H], stopped [n, H] as bool); NaN where ``dist`` is not a
    positive number.
    """
    from numpy.lib.stride_tricks import sliding_window_view
    o, h, l = (df[k].to_numpy(float) for k in ("open", "high", "low"))
    n, H = len(pos), len(horizons)
    ret = np.full((n, H), np.nan)
    stopped = np.zeros((n, H), bool)
    hmax = max(horizons)
    e = pos + 1
    ok = np.isfinite(dist) & (dist > 0) & (e + hmax < len(o))
    if not ok.any():
        return ret, stopped
    idx, d, ds = e[ok], direction[ok], dist[ok]
    entry = o[idx]
    stop = entry - d * ds
    wl = sliding_window_view(l, hmax)[idx]
    wh = sliding_window_view(h, hmax)[idx]
    wo = sliding_window_view(o, hmax)[idx]
    hit = np.where(d[:, None] > 0, wl <= stop[:, None], wh >= stop[:, None])
    first = np.where(hit.any(1), hit.argmax(1), hmax)
    fo = wo[np.arange(len(idx)), np.minimum(first, hmax - 1)]
    fill = np.where(d > 0, np.minimum(fo, stop), np.maximum(fo, stop))   # gap through the stop: the open
    stop_ret = d * (fill - entry) / entry - cost
    for j, hz in enumerate(horizons):
        s = first < hz
        end_ret = d * (o[idx + hz] - entry) / entry - cost
        ret[ok, j] = np.where(s, stop_ret, end_ret)
        stopped[ok, j] = s
    return ret, stopped


def adverse_excursion(df: pd.DataFrame, pos: np.ndarray, direction: np.ndarray, horizons: list[int],
                      unit: np.ndarray) -> np.ndarray:
    """How far price went against each entry before each horizon, in ``unit`` (e.g. daily ATR)."""
    from numpy.lib.stride_tricks import sliding_window_view
    o, h, l = (df[k].to_numpy(float) for k in ("open", "high", "low"))
    out = np.full((len(pos), len(horizons)), np.nan)
    hmax = max(horizons)
    e = pos + 1
    ok = (e + hmax < len(o)) & np.isfinite(unit) & (unit > 0)
    if not ok.any():
        return out
    idx, d = e[ok], direction[ok]
    entry = o[idx]
    wl = sliding_window_view(l, hmax)[idx]
    wh = sliding_window_view(h, hmax)[idx]
    for j, hz in enumerate(horizons):
        worst = np.where(d > 0, entry - wl[:, :hz].min(1), wh[:, :hz].max(1) - entry)
        out[ok, j] = np.maximum(worst, 0) / unit[ok]
    return out


@dataclass
class EntryEdgeResult:
    horizons: list            # labels, e.g. ["4h", "1d", "3d", "1w"]
    pooled: pd.DataFrame      # one row per group
    per_symbol: pd.DataFrame  # one row per symbol and group
    events: pd.DataFrame      # every entry with its forward returns
    notes: list = field(default_factory=list)
    stops: pd.DataFrame = field(default_factory=pd.DataFrame)    # stop rule x group x horizon
    adverse: pd.DataFrame = field(default_factory=pd.DataFrame)  # how far entries went against you first


def _group_masks(direction: np.ndarray, trend_up: np.ndarray) -> dict:
    lo, sh = direction > 0, direction < 0
    return {"all": lo | sh, "long": lo, "short": sh,
            "long with trend": lo & trend_up, "long against trend": lo & ~trend_up,
            "short with trend": sh & ~trend_up, "short against trend": sh & trend_up}


def run_entry_edge(frames: dict, strategy_factory, horizons: list[str], timeframe: str,
                   trend_ma: int = 200, trend_tf: str = "1d", warmup: int = 500, runs: int = 200,
                   cooldown: str | None = None, costs: str = "binance_usdm", seed: int = 7,
                   windows: dict | None = None, progress=print) -> EntryEdgeResult:
    """``frames``: {symbol: candles at ``timeframe``}; ``strategy_factory()`` -> RuleStrategy.

    ``windows``: optional {symbol: (start, end)}. Indicators use all of the
    frame (so long averages are ready), but only entries whose whole forward
    window lies inside (start, end) are counted, and random entries are drawn
    from the same range.
    """
    say = progress or (lambda *_: None)
    hz = [parse_horizon(h, timeframe) for h in horizons]
    # default gap between two entries in the same direction: 4 hours (or one candle on 4h and above)
    cool = parse_horizon(cooldown, timeframe) if cooldown else max(1, _candles_in("4h", timeframe))
    c = PROFILES[costs]
    cost = 2 * (c.taker_fee + c.slippage)
    rng = np.random.default_rng(seed)
    G, H = len(GROUPS), len(hz)
    events, per_rows = [], []
    stop_acc, adv_acc = {}, []
    # pooled accumulators: event sums/counts and random sums per run
    ev_sum = np.zeros((G, H)); ev_n = np.zeros((G, H)); ev_win = np.zeros((G, H)); ev_mv = np.zeros((G, H))
    rnd_sum = np.zeros((G, H, runs)); rnd_n = np.zeros((G, H))
    notes = []
    for sym, df in frames.items():
        strat = strategy_factory()
        if not isinstance(strat, RuleStrategy):
            raise TypeError("entry study needs a rule-based strategy")
        cache = FeatureCache(df, symbol=sym)
        sig = strat.signals(df, cache)
        trend_up = (price("close", tf=trend_tf) > ind("sma", length=trend_ma, tf=trend_tf)).evaluate(cache)
        trend_known = ind("sma", length=trend_ma, tf=trend_tf).evaluate(cache).notna().to_numpy()
        trend_up = trend_up.fillna(False).to_numpy(bool)
        atr = ind("atr", length=14).evaluate(cache).to_numpy(float)
        n = len(df)
        inside = np.ones(n, bool)
        if windows and sym in windows:
            a, b = windows[sym]
            t = df.index
            inside = (t >= a) & (t < b)
            last_ok = np.flatnonzero(inside)
            # the forward window must end inside the range too: open[pos+1+h] at or before the last candle
            end_pos = last_ok[-1] if len(last_ok) else -1
            inside &= np.arange(n) + 1 + hz[-1] <= end_pos
        lo_pos = entry_positions(sig["long_entry"] & ~sig["short_entry"], cool)
        sh_pos = entry_positions(sig["short_entry"] & ~sig["long_entry"], cool)
        pos = np.r_[lo_pos, sh_pos]
        d = np.r_[np.ones(len(lo_pos), int), -np.ones(len(sh_pos), int)]
        keep = (pos >= warmup) & inside[pos] & trend_known[pos] & np.isfinite(atr[pos]) & (atr[pos] > 0) & (pos + 1 + hz[-1] < n)
        pos, d = pos[keep], d[keep]
        order = np.argsort(pos)
        pos, d = pos[order], d[order]
        ret, mv = forward_moves(df, pos, d, hz, cost, atr)
        masks = _group_masks(d, trend_up[pos])
        # random entries are drawn from candles where the trend state is known and every horizon fits
        elig = np.flatnonzero((np.arange(n) >= warmup) & inside & trend_known & np.isfinite(atr) & (atr > 0)
                              & (np.arange(n) + 1 + hz[-1] < n))
        pools = {"up": elig[trend_up[elig]], "down": elig[~trend_up[elig]], "any": elig}
        for gi, g in enumerate(GROUPS):
            m = masks[g]
            k = int(m.sum())
            row = {"symbol": sym, "group": g, "events": k}
            if k:
                # random draws: same count, same direction; trend groups keep the trend state
                dirs = d[m]
                state = (None if "trend" not in g else ("up" if ("long with" in g or "short against" in g)
                                                        else "down"))
                pool = pools[state] if state else pools["any"]
                if len(pool) < 2:
                    continue
                draws = rng.choice(pool, size=(runs, k))
                rr = np.empty((runs, H))
                o = df["open"].to_numpy(float)
                for j, h in enumerate(hz):
                    e = draws + 1
                    rr[:, j] = (dirs[None, :] * (o[e + h] - o[e]) / o[e] - cost).sum(1)
                for j in range(H):
                    r = ret[m, j]
                    ev_sum[gi, j] += r.sum(); ev_n[gi, j] += k; ev_win[gi, j] += (r > 0).sum()
                    ev_mv[gi, j] += mv[m, j].sum()
                    rnd_sum[gi, j] += rr[:, j]; rnd_n[gi, j] += k
                    row[f"mean_{horizons[j]}"] = r.mean()
                    row[f"random_{horizons[j]}"] = rr[:, j].mean() / k
                    row[f"random_ge_{horizons[j]}"] = float((rr[:, j] / k >= r.mean()).mean())
                    row[f"hit_{horizons[j]}"] = float((r > 0).mean())
            per_rows.append(row)
        ev = pd.DataFrame({"symbol": sym, "signal_time": df.index[pos], "direction": d,
                           "with_trend": (d > 0) == trend_up[pos]})
        for j, h in enumerate(horizons):
            ev[f"ret_{h}"] = ret[:, j]
            ev[f"atr_move_{h}"] = mv[:, j]
        # --- stop study: what each stop rule does to these entries ---
        e1 = np.minimum(pos + 1, n - 1)
        entry_px = df["open"].to_numpy(float)[e1]
        a4 = ind("atr", length=14, tf="4h").evaluate(cache).to_numpy(float)[pos]
        a1d = ind("atr", length=14, tf="1d").evaluate(cache).to_numpy(float)[pos]
        dist = {"no stop": np.full(len(pos), np.inf),
                "1x 4h ATR": a4, "2x 4h ATR": 2 * a4, "1x 1d ATR": a1d, "2x 1d ATR": 2 * a1d, "3x 1d ATR": 3 * a1d}
        if {"long_stop_level", "short_stop_level"} <= set(sig.columns):
            lvl = np.where(d > 0, sig["long_stop_level"].to_numpy(float)[pos],
                           sig["short_stop_level"].to_numpy(float)[pos])
            stop_px = lvl - d * 0.1 * atr[pos]               # the backtests' LevelStop(0.1)
            dist["pattern stop"] = d * (entry_px - stop_px)
        with_trend = (d > 0) == trend_up[pos]
        for rule, ds in dist.items():
            if rule == "no stop":
                r_, s_ = ret, np.zeros_like(ret, bool)
            else:
                r_, s_ = stop_outcomes(df, pos, d, ds, hz, cost)
            stop_acc.setdefault(rule, []).append((r_, s_, ret, np.where(np.isfinite(ds), ds / entry_px, np.nan),
                                                  with_trend))
        adv_acc.append((adverse_excursion(df, pos, d, hz, a1d), ret, with_trend))
        ev["with_trend"] = with_trend
        ev["adverse_1d_atr_" + horizons[-1]] = adv_acc[-1][0][:, -1]
        events.append(ev)
        say(f"  {sym}: {len(lo_pos)} long and {len(sh_pos)} short signals, {len(pos)} used")
    rows = []
    for gi, g in enumerate(GROUPS):
        row = {"group": g, "events": int(ev_n[gi, 0])}
        for j, h in enumerate(horizons):
            if ev_n[gi, j]:
                mean = ev_sum[gi, j] / ev_n[gi, j]
                rmeans = rnd_sum[gi, j] / rnd_n[gi, j]
                row[f"mean_{h}"] = mean
                row[f"random_{h}"] = float(rmeans.mean())
                row[f"random_ge_{h}"] = float((rmeans >= mean).mean())
                row[f"hit_{h}"] = ev_win[gi, j] / ev_n[gi, j]
                row[f"atr_move_{h}"] = ev_mv[gi, j] / ev_n[gi, j]
        rows.append(row)
    notes.append(f"costs: {cost:.2%} round trip ({costs} taker fees + slippage, no funding)")
    stop_rows, adv_rows = [], []
    for rule in [r for r in STOP_RULES if r in stop_acc]:
        parts = stop_acc[rule]
        r_all = np.vstack([p[0] for p in parts]); s_all = np.vstack([p[1] for p in parts])
        free = np.vstack([p[2] for p in parts]); dpct = np.concatenate([p[3] for p in parts])
        wt = np.concatenate([p[4] for p in parts])
        for group, m in (("all", np.ones(len(wt), bool)), ("with trend", wt)):
            for j, h in enumerate(horizons):
                ok = m & np.isfinite(r_all[:, j])
                if not ok.any():
                    continue
                rs, ss, fr = r_all[ok, j], s_all[ok, j], free[ok, j]
                dp = dpct[ok]
                stop_rows.append({
                    "rule": rule, "group": group, "horizon": h, "entries": int(ok.sum()),
                    "mean": float(rs.mean()), "stopped": float(ss.mean()),
                    # stopped out, although without a stop the trade was in profit at the horizon
                    "stopped_then_recovered": float((ss & (fr > 0)).mean()),
                    "median_stop_pct": float(np.nanmedian(dp)) if np.isfinite(dp).any() else np.nan,
                    "mean_r": float(np.nanmean(rs / dp)) if np.isfinite(dp).any() else np.nan,
                })
    if adv_acc:
        adv = np.vstack([a[0] for a in adv_acc]); fr = np.vstack([a[1] for a in adv_acc])
        wt = np.concatenate([a[2] for a in adv_acc])
        for group, m in (("all", np.ones(len(wt), bool)), ("with trend", wt)):
            for j, h in enumerate(horizons):
                for who, sel in (("winners", fr[:, j] > 0), ("all entries", np.isfinite(fr[:, j]))):
                    x = adv[m & sel, j]
                    x = x[np.isfinite(x)]
                    if len(x):
                        adv_rows.append({"group": group, "horizon": h, "entries": who, "n": len(x),
                                         "p50": float(np.percentile(x, 50)), "p75": float(np.percentile(x, 75)),
                                         "p90": float(np.percentile(x, 90))})
    return EntryEdgeResult(horizons, pd.DataFrame(rows), pd.DataFrame(per_rows),
                           pd.concat(events, ignore_index=True) if events else pd.DataFrame(), notes,
                           pd.DataFrame(stop_rows), pd.DataFrame(adv_rows))
