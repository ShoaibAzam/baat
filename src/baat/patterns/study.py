"""How accurate are chart patterns? Compare their outcomes with random entries.

Each pattern instance enters at the open after its signal candle and is
followed for ``horizon`` candles: **hit** if price reaches ``target_atr``
ATR in the expected direction first, **miss** if it reaches ``stop_atr``
ATR against first (both on one candle = miss), **timeout** otherwise. ATR
is taken at the signal candle.

The baseline enters at random candles (same number, same long/short mix,
same rules). The study also reports what trading costs would take out of
each trade, in R (one R = the stop distance): on low timeframes a typical
move is small, so even an accurate pattern can lose money after costs.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from ..indicators import atr


@dataclass
class PatternStudy:
    events: pd.DataFrame
    summary: dict
    baseline: pd.DataFrame


def outcomes(df: pd.DataFrame, entry_pos, direction, atr_ref, target_atr: float = 2.0,
             stop_atr: float = 1.0, horizon: int = 48) -> pd.DataFrame:
    """Vectorised hit/miss/timeout for many entries at once.

    Same rules as ``resolve_touches`` in next-open mode (tests check they agree).
    """
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    n = len(df)
    e = np.asarray(entry_pos, dtype=int)
    d = np.asarray(direction, dtype=int)
    a = np.asarray(atr_ref, dtype=float)
    entry = o[e]
    target = entry + d * target_atr * a
    stop = entry - d * stop_atr * a
    out = pd.DataFrame({"entry_pos": e, "direction": d, "entry": entry, "target": target, "stop": stop,
                        "outcome": "open", "end_pos": np.minimum(e + horizon - 1, n - 1), "r": np.nan})
    ok = (e + horizon <= n) & np.isfinite(a)
    if ok.any():
        idx = e[ok]
        wh = sliding_window_view(h, horizon)[idx]
        wl = sliding_window_view(l, horizon)[idx]
        dd = d[ok][:, None]
        tg, st = target[ok][:, None], stop[ok][:, None]
        hit_t = np.where(dd > 0, wh >= tg, wl <= tg)
        hit_s = np.where(dd > 0, wl <= st, wh >= st)
        ft = np.where(hit_t.any(1), hit_t.argmax(1), horizon)
        fs = np.where(hit_s.any(1), hit_s.argmax(1), horizon)
        miss = (fs < horizon) & (fs <= ft)
        hit = ~miss & (ft < horizon)
        res = np.where(miss, "miss", np.where(hit, "hit", "timeout"))
        end = idx + np.where(miss, fs, np.where(hit, ft, horizon - 1))
        last_close = c[idx + horizon - 1]
        r_to = np.clip(d[ok] * (last_close - entry[ok]) / (stop_atr * a[ok]), -1.0, target_atr / stop_atr)
        r = np.where(miss, -1.0, np.where(hit, target_atr / stop_atr, r_to))
        out.loc[ok, "outcome"] = res
        out.loc[ok, "end_pos"] = end
        out.loc[ok, "r"] = r
    return out


def _summary(o: pd.DataFrame, cost_r: np.ndarray, target_atr: float, stop_atr: float) -> dict:
    dec = o[o["outcome"] != "open"]
    n = len(dec)
    cnt = dec["outcome"].value_counts()
    return {
        "events": n, "hits": int(cnt.get("hit", 0)), "misses": int(cnt.get("miss", 0)),
        "timeouts": int(cnt.get("timeout", 0)),
        "hit_rate": float(cnt.get("hit", 0) / n) if n else np.nan,
        "avg_r": float(dec["r"].mean()) if n else np.nan,
        "cost_r": float(np.nanmedian(cost_r[o["outcome"].to_numpy() != "open"])) if n else np.nan,
        "breakeven": stop_atr / (stop_atr + target_atr),
    }


def pattern_study(df: pd.DataFrame, patterns: pd.DataFrame, target_atr: float = 2.0, stop_atr: float = 1.0,
                  horizon: int = 48, start_pos: int = 200, runs: int = 300, seed: int = 0,
                  round_trip_cost: float = 0.0014) -> PatternStudy:
    """Accuracy of ``patterns`` (from ``detect``) vs random entries.

    ``round_trip_cost`` is the fraction of price lost to fees and slippage
    per trade, both ways (default: Binance futures taker 0.05% + slippage
    0.02%, twice).
    """
    a = atr(df).to_numpy()
    p = patterns[(patterns["signal_pos"] >= start_pos) & (patterns["signal_pos"] + 1 < len(df))]
    sig = p["signal_pos"].to_numpy(int)
    ev = outcomes(df, sig + 1, p["direction"].to_numpy(), a[sig], target_atr, stop_atr, horizon)
    ev.insert(0, "pattern", p["pattern"].to_numpy())
    ev.insert(1, "signal_pos", sig)
    ev.insert(2, "signal_time", df.index[sig])
    ev["neckline"] = p["neckline"].to_numpy()
    ev["points"] = p["points"].to_numpy()
    ev["entry_time"] = df.index[ev["entry_pos"]]
    ev["end_time"] = df.index[ev["end_pos"]]
    ev["exit_price"] = np.where(ev["outcome"] == "hit", ev["target"],
                                np.where(ev["outcome"] == "miss", ev["stop"], df["close"].to_numpy()[ev["end_pos"]]))
    cost_r = round_trip_cost * ev["entry"].to_numpy() / (stop_atr * a[sig])
    ev["cost_r"] = cost_r
    summary = _summary(ev, cost_r, target_atr, stop_atr)
    summary["net_r"] = summary["avg_r"] - summary["cost_r"] if summary["events"] else np.nan

    rng = np.random.default_rng(seed)
    pool = np.arange(max(start_pos, 1), len(df) - horizon - 1)
    pool = pool[np.isfinite(a[pool])]
    dirs = ev["direction"].to_numpy()
    rows = []
    for i in range(runs if len(ev) else 0):
        s = rng.choice(pool, size=len(ev), replace=False)
        ro = outcomes(df, s + 1, rng.permutation(dirs), a[s], target_atr, stop_atr, horizon)
        rows.append({"run": i, **_summary(ro, np.zeros(len(ro)), target_atr, stop_atr)})
    base = pd.DataFrame(rows)
    if len(base):
        summary["random_hit_rate"] = float(base["hit_rate"].median())
        summary["random_avg_r"] = float(base["avg_r"].median())
        summary["random_ge"] = float((base["avg_r"] >= summary["avg_r"]).mean())
    return PatternStudy(ev, summary, base)
