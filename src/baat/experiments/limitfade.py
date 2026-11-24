"""Fading extreme moves with limit orders, simulated on 1-minute candles.

The intraday scan found that fading extreme moves (flush candles, sharp reversals, VWAP
stretch) earns 15-28 bps per trade before costs, about what market orders cost. Limit
orders cost less (maker fee) and get a better price, but they fill mostly when the move
keeps going (adverse selection). This simulates that honestly:

- a signal on a 5m / 15m candle (from ``baat.experiments.intraday.signal``, fade direction)
  places a limit order at the candle's close minus ``offset`` x its average range (20
  candles) for a long, plus for a short;
- the order lives for one candle of that timeframe; it fills only if a later 1-minute
  candle trades THROUGH the price by at least 1 bp (a touch isn't enough: queue position
  is unknown), at the limit price;
- exit: ``time`` - at the market at the close of the 1-minute candle ``hold`` minutes after
  the fill; ``target`` - a resting take-profit at the fill +/- ``target_frac`` of the signal
  candle's range, filled when a later 1-minute candle trades through it, else the time exit;
- costs: maker 2 bps on limit fills; taker 5 bps + slippage (1 bp BTC/ETH, 3 bps others)
  on market exits;
- one position per coin at a time; signals during an open order or position are ignored.

Unfilled orders are counted (fill rate) but cost nothing.
"""

import numpy as np
import pandas as pd

from .intraday import MAKER_FEE_BPS, TAKER_FEE_BPS, resample_ohlcv, signal, slippage_bps

TF_MIN = {"1m": 1, "5m": 5, "15m": 15}


def default_grid():
    sigs = [("flush", dict(atr=4, vol=4)), ("flush", dict(atr=3, vol=3)), ("reversal", dict(k=3, z=4)),
            ("reversal", dict(k=1, z=4)), ("vwap", dict(z=2))]
    out = []
    for fam, prm in sigs:
        for tf in ("5m", "15m"):
            for off in (0.0, 0.25, 0.5):
                for hold_bars in (3, 6, 12):
                    for exit_mode in ("time", "target"):
                        out.append(dict(family=fam, params=prm, tf=tf, offset=off, hold_bars=hold_bars,
                                        exit=exit_mode, target_frac=0.5))
    return out


def label(c: dict) -> str:
    p = " ".join(f"{k}={v:g}" for k, v in sorted(c["params"].items()))
    return f"{c['family']} {p} | {c['tf']} off {c['offset']:g} hold {c['hold_bars']} {c['exit']}"


def simulate(sym: str, m1: pd.DataFrame, cfgs: list[dict], btc_m1=None) -> pd.DataFrame:
    """All trades (and unfilled orders) of every configuration on one coin."""
    o1, h1, l1, c1 = (m1[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    t1 = m1.index
    slip = slippage_bps(sym)
    rows = []
    cache = {}
    for cfg in cfgs:
        tf = cfg["tf"]
        if tf not in cache:
            df = resample_ohlcv(m1, tf)
            rng = (df["high"] - df["low"])
            cache[tf] = (df, rng.to_numpy(float), rng.rolling(20).mean().to_numpy(float))
        df, rng, avg_rng = cache[tf]
        key = (cfg["family"], tuple(sorted(cfg["params"].items())), tf)
        if key not in cache:
            cache[key] = signal(cfg["family"], cfg["params"], df, tf).to_numpy()
        sig = cache[key]
        step = TF_MIN[tf]
        hold = cfg["hold_bars"] * step                       # minutes
        close_tf = df["close"].to_numpy(float)
        start_pos = t1.searchsorted(df.index + pd.Timedelta(minutes=step))   # first 1m candle after the signal candle
        busy_until = -1
        lab = label(cfg)
        for i in np.flatnonzero(sig != 0):
            j0 = start_pos[i]
            if j0 <= busy_until or j0 >= len(t1) or not np.isfinite(avg_rng[i]):
                continue
            side = sig[i]
            limit = close_tf[i] - side * cfg["offset"] * avg_rng[i]
            through = limit * (1 - side * 1e-4)
            j_end = min(len(t1), j0 + step)
            win = l1[j0:j_end] < through if side > 0 else h1[j0:j_end] > through
            if not win.any():
                rows.append((t1[j0], lab, side, False, np.nan, np.nan, np.nan))
                busy_until = j_end - 1
                continue
            jf = j0 + int(np.argmax(win))
            jx = min(len(t1) - 1, jf + hold)
            exit_px, exit_cost = c1[jx], TAKER_FEE_BPS + slip
            if cfg["exit"] == "target":
                tgt = limit + side * cfg["target_frac"] * rng[i]
                t_thr = tgt * (1 + side * 1e-4)
                seg = h1[jf + 1:jx + 1] > t_thr if side > 0 else l1[jf + 1:jx + 1] < t_thr
                if seg.any():
                    jx = jf + 1 + int(np.argmax(seg))
                    exit_px, exit_cost = tgt, MAKER_FEE_BPS
            gross = side * (exit_px / limit - 1) * 1e4
            rows.append((t1[jf], lab, side, True, gross, MAKER_FEE_BPS + exit_cost, (jx - jf)))
            busy_until = jx
    out = pd.DataFrame(rows, columns=["time", "config", "side", "filled", "gross_bps", "cost_bps", "minutes"])
    out["symbol"] = sym
    return out


def summarize(tr: pd.DataFrame, days: float) -> pd.DataFrame:
    from scipy.stats import norm

    n_cfg = tr["config"].nunique()
    t_req = float(norm.ppf(1 - 0.05 / (2 * max(1, n_cfg))))
    rows = []
    for cfg, g in tr.groupby("config"):
        f = g[g["filled"]]
        if len(f) < 2:
            continue
        net = f["gross_bps"] - f["cost_bps"]
        se = net.std(ddof=1) / np.sqrt(len(f))
        month = net.groupby(f["time"].dt.tz_localize(None).dt.to_period("M")).mean()
        coin = net.groupby(f["symbol"]).mean()
        rows.append({"config": cfg, "orders_per_day": len(g) / days, "fill_rate": len(f) / len(g),
                     "trades_per_day": len(f) / days, "gross_bps": f["gross_bps"].mean(),
                     "cost_bps": f["cost_bps"].mean(), "net_bps": net.mean(), "t_net": net.mean() / se,
                     "hit_rate": float((net > 0).mean()), "avg_minutes": f["minutes"].mean(),
                     "months_pos": float((month > 0).mean()), "coins_pos": float((coin > 0).mean()),
                     "net_bps_per_day": net.sum() / days})
    s = pd.DataFrame(rows).sort_values("net_bps", ascending=False)
    s.attrs["t_required"] = t_req
    return s
