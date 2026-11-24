"""Intraday signal scanner: which short-term effects on 1m / 5m / 15m candles beat trading costs?

Every signal is evaluated the same way, on many coins at once:
- a signal is decided at a candle's close (+1 long, -1 short, 0 nothing), using only data up
  to that close;
- entry at the next candle's open, exit at the close ``h`` candles later; one position per
  coin at a time (later signals during a trade are ignored);
- per trade: gross return in basis points (1 bp = 0.01%), net of taker costs
  (2 x 0.05% fee + slippage per side: 1 bp on BTC/ETH, 3 bps on other coins) and of maker
  costs (2 x 0.02%, no slippage; optimistic, fills assumed).

Families (each with a named payer):
  reversal  after a move of more than ``z`` standard deviations over the last ``k`` candles,
            bet on the opposite direction (impatient traders pay for immediacy)
  vwap      price stretched more than ``z`` standard deviations from the day's volume-weighted
            average price (UTC day): bet on a return towards it
  flush     a candle with a range of at least ``atr`` x the average range on ``vol`` x the
            average volume: bet against its direction (forced sellers / buyers)
  leadlag   BTC moved more than ``z`` standard deviations over ``k`` candles while the coin
            hasn't (|z| < 1): bet that the coin follows BTC (slower traders)
  hour      (separate) average return by hour of the day, UTC

Each family is also scored in the opposite direction ("follow" instead of "fade"), since a
fade that loses before costs means the move continues; the direction counts as a choice
made on the design data (it doubles the number of configurations).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

TAKER_FEE_BPS = 5.0
MAKER_FEE_BPS = 2.0
MAJORS = ("BTCUSDT", "ETHUSDT")
TF_BARS_PER_DAY = {"1m": 1440, "5m": 288, "15m": 96}


def slippage_bps(sym: str) -> float:
    return 1.0 if sym in MAJORS else 3.0


@dataclass(frozen=True)
class Config:
    family: str
    params: tuple          # sorted (name, value) pairs
    tf: str
    hold: int              # candles

    @property
    def label(self) -> str:
        p = " ".join(f"{k}={v:g}" if isinstance(v, (int, float)) else f"{k}={v}" for k, v in self.params)
        return f"{self.family} {p} | {self.tf} hold {self.hold}"


def _z_move(close: pd.Series, k: int, day_bars: int) -> pd.Series:
    r1 = np.log(close).diff()
    sd = r1.rolling(day_bars, min_periods=day_bars // 2).std()
    return np.log(close / close.shift(k)) / (sd * np.sqrt(k))


def signal(family: str, params: dict, df: pd.DataFrame, tf: str, btc: pd.DataFrame | None = None) -> pd.Series:
    """+1 / -1 / 0 at each candle's close ("fade" or "lead-follow" direction)."""
    day = TF_BARS_PER_DAY[tf]
    c = df["close"]
    if family == "reversal":
        z = _z_move(c, params["k"], day)
        return (-np.sign(z)).where(z.abs() > params["z"], 0.0).fillna(0.0)
    if family == "vwap":
        tp = (df["high"] + df["low"] + c) / 3
        d = df.index.floor("D")
        vw = (tp * df["volume"]).groupby(d).cumsum() / df["volume"].groupby(d).cumsum()
        n = df.groupby(d).cumcount() + 1
        sd = np.log(c).diff().rolling(day, min_periods=day // 2).std()
        z = np.log(c / vw) / (sd * np.sqrt(n))
        return (-np.sign(z)).where(z.abs() > params["z"], 0.0).fillna(0.0)
    if family == "flush":
        rng = df["high"] - df["low"]
        avg_rng = rng.rolling(20).mean().shift(1)
        avg_vol = df["volume"].rolling(20).mean().shift(1)
        hit = (rng >= params["atr"] * avg_rng) & (df["volume"] >= params["vol"] * avg_vol)
        return (-np.sign(c - df["open"])).where(hit, 0.0).fillna(0.0)
    if family == "leadlag":
        if btc is None:
            return pd.Series(0.0, index=df.index)
        bz = _z_move(btc["close"].reindex(df.index), params["k"], day)
        az = _z_move(c, params["k"], day)
        return np.sign(bz).where((bz.abs() > params["z"]) & (az.abs() < 1), 0.0).fillna(0.0)
    raise ValueError(f"unknown family {family!r}")


def trades(sig: pd.Series, df: pd.DataFrame, hold: int) -> pd.DataFrame:
    """Non-overlapping trades: entry next open, exit close ``hold`` candles later."""
    s = sig.to_numpy()
    o, c = df["open"].to_numpy(float), df["close"].to_numpy(float)
    idx = np.flatnonzero(s != 0)
    out_i, out_side = [], []
    nxt = -1
    n = len(s)
    for i in idx:
        if i <= nxt or i + hold >= n:
            continue
        out_i.append(i)
        out_side.append(s[i])
        nxt = i + hold
    if not out_i:
        return pd.DataFrame(columns=["time", "side", "gross_bps"])
    ii = np.array(out_i)
    side = np.array(out_side)
    entry, exit_ = o[ii + 1], c[ii + hold]
    ok = (entry > 0) & np.isfinite(entry) & np.isfinite(exit_)
    g = side * (exit_ / entry - 1) * 1e4
    return pd.DataFrame({"time": df.index[ii + 1][ok], "side": side[ok], "gross_bps": g[ok]})


def default_grid() -> list[tuple[str, dict]]:
    return ([("reversal", dict(k=k, z=z)) for k in (1, 3) for z in (3, 4)]
            + [("vwap", dict(z=z)) for z in (2, 3)]
            + [("flush", dict(atr=a, vol=v)) for a, v in ((3, 3), (4, 4))]
            + [("leadlag", dict(k=k, z=3)) for k in (1, 3)])


def resample_ohlcv(m1: pd.DataFrame, tf: str) -> pd.DataFrame:
    if tf == "1m":
        return m1
    rule = {"5m": "5min", "15m": "15min"}[tf]
    agg = m1.resample(rule, label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
    return agg.dropna(subset=["open", "close"])


def scan_coin(sym: str, m1: pd.DataFrame, btc_m1: pd.DataFrame | None, grid, tfs=("1m", "5m", "15m"),
              holds=(1, 3, 6, 12)) -> pd.DataFrame:
    """All trades of every configuration on one coin (gross, plus costs per trade)."""
    rows = []
    slip = slippage_bps(sym)
    for tf in tfs:
        df = resample_ohlcv(m1, tf)
        btc = resample_ohlcv(btc_m1, tf) if (btc_m1 is not None and sym != "BTCUSDT") else None
        for fam, prm in grid:
            if fam == "leadlag" and btc is None:
                continue
            sig = signal(fam, prm, df, tf, btc)
            for h in holds:
                t = trades(sig, df, h)
                if len(t):
                    t["config"] = Config(fam, tuple(sorted(prm.items())), tf, h).label
                    t["symbol"] = sym
                    rows.append(t)
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    out["taker_cost_bps"] = 2 * (TAKER_FEE_BPS + slip)
    return out


def summarize(tr: pd.DataFrame, n_configs: int, days: float) -> pd.DataFrame:
    """Per configuration and direction (fade / follow): gross and net per trade, t-statistics,
    consistency by month and coin. ``n_configs`` sets the luck-adjusted t threshold."""
    from scipy.stats import norm

    t_req = float(norm.ppf(1 - 0.05 / (2 * max(1, n_configs))))
    rows = []
    for cfg, g in tr.groupby("config"):
        for direction, sgn in (("fade/lead", 1.0), ("follow/opposite", -1.0)):
            gross = sgn * g["gross_bps"]
            net_t = gross - g["taker_cost_bps"]
            net_m = gross - 2 * MAKER_FEE_BPS
            n = len(g)
            se = gross.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
            month = net_t.groupby(g["time"].dt.tz_localize(None).dt.to_period("M")).mean()
            coin = net_t.groupby(g["symbol"]).mean()
            rows.append({"config": cfg, "direction": direction, "trades": n, "trades_per_day": n / days,
                         "gross_bps": gross.mean(), "t_gross": gross.mean() / se if se else np.nan,
                         "net_taker_bps": net_t.mean(),
                         "t_net_taker": net_t.mean() / se if se else np.nan,
                         "net_maker_bps": net_m.mean(), "hit_rate": float((gross > 0).mean()),
                         "months_net_taker_pos": float((month > 0).mean()),
                         "coins_net_taker_pos": float((coin > 0).mean())})
    s = pd.DataFrame(rows).sort_values("net_taker_bps", ascending=False)
    s.attrs["t_required"] = t_req
    return s


def hour_profile(m1: dict) -> pd.DataFrame:
    """Average return during each UTC hour (its first open to its last close), pooled across coins (bps)."""
    rows = []
    for sym, df in m1.items():
        r = (df["close"].resample("1h").last() / df["open"].resample("1h").first() - 1) * 1e4
        rows.append(pd.DataFrame({"hour": r.index.hour, "ret_bps": r.to_numpy()}))
    d = pd.concat(rows).dropna()
    g = d.groupby("hour")["ret_bps"]
    return pd.DataFrame({"mean_bps": g.mean(), "t": g.mean() / (g.std(ddof=1) / np.sqrt(g.count())),
                         "n": g.count()})
