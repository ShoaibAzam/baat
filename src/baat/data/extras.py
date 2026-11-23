"""Market data beyond crypto candles: CME bitcoin futures and the options expiry calendar.

- CME bitcoin futures (front month, Yahoo Finance symbol ``BTC=F``): daily
  history since 2017 and hourly for about the last two years. CME closes on
  weekends, so gaps between Friday's close and the next open are what the
  "CME gap" idea is about (``cme_gaps``).
- Deribit options expire at 08:00 UTC: every Friday (weekly), the last Friday
  of the month (monthly) and of March/June/September/December (quarterly).
  ``options_expiries`` builds that calendar from the rule (no download).

Stored in ``data/extras/``.
"""

import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

UA = "baat-data/1.0"


def extras_dir() -> Path:
    from .load import data_dir
    return data_dir() / "extras"


def parse_yahoo_chart(payload: dict) -> pd.DataFrame:
    """Yahoo Finance chart JSON -> candle frame with a UTC index."""
    res = payload["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    idx = pd.DatetimeIndex(pd.to_datetime(res["timestamp"], unit="s", utc=True), name="open_time")
    df = pd.DataFrame({k: pd.to_numeric(pd.Series(q.get(k)), errors="coerce").to_numpy()
                       for k in ("open", "high", "low", "close", "volume")}, index=idx)
    df = df.dropna(subset=["open", "high", "low", "close"])
    return df[~df.index.duplicated(keep="last")].sort_index()


EXPECTED_SPACING = {"1d": pd.Timedelta(days=1), "1h": pd.Timedelta(hours=1)}


def check_spacing(df: pd.DataFrame, interval: str) -> None:
    """Raise if the candles aren't at the requested spacing (Yahoo silently returns weekly
    candles for long daily requests made with range=max)."""
    want = EXPECTED_SPACING.get(interval)
    if want is None or len(df) < 3:
        return
    got = df.index.to_series().diff().median()
    if got != want:
        raise ValueError(f"asked for {interval} candles but got a median spacing of {got}")


def fetch_yahoo(symbol: str = "BTC=F", interval: str = "1d", start: str | None = None, rng: str | None = None,
                timeout: float = 30) -> pd.DataFrame:
    """Candles from Yahoo Finance. Give ``start`` (YYYY-MM-DD; up to now) or ``rng`` (e.g. "730d")."""
    if start is not None:
        p1 = int(pd.Timestamp(start, tz="UTC").timestamp())
        p2 = int(pd.Timestamp.now(tz="UTC").timestamp())
        span = f"period1={p1}&period2={p2}"
    else:
        span = f"range={rng or '1y'}"
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
           f"?{span}&interval={interval}&includePrePost=false")
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        df = parse_yahoo_chart(json.loads(r.read().decode("utf-8")))
    check_spacing(df, interval)
    return df


def cme_gaps(daily: pd.DataFrame, min_pct: float = 0.0) -> pd.DataFrame:
    """Weekend gaps: each session that opens after 2+ days without trading, vs the previous close.

    Columns: prev_close, open, gap (fraction), filled_on (first later date whose
    range reached the previous close, else NaT). ``filled_on`` uses later data
    and is for studies only, never as a signal.
    """
    d = daily.sort_index()
    gap_days = d.index.to_series().diff().dt.days
    rows = []
    for i in np.flatnonzero(gap_days.to_numpy() >= 2):
        prev_close, o = d["close"].iloc[i - 1], d["open"].iloc[i]
        g = o / prev_close - 1
        if abs(g) < min_pct:
            continue
        later = d.iloc[i:]
        hit = later[(later["low"] <= prev_close) & (later["high"] >= prev_close)]
        rows.append({"time": d.index[i], "prev_close": prev_close, "open": o, "gap": g,
                     "filled_on": hit.index[0] if len(hit) else pd.NaT})
    return pd.DataFrame(rows).set_index("time") if rows else pd.DataFrame(
        columns=["prev_close", "open", "gap", "filled_on"])


def options_expiries(start: str = "2019-01-01", end: str = "2027-12-31") -> pd.DataFrame:
    """Deribit expiry times (08:00 UTC Fridays) labelled weekly / monthly / quarterly."""
    fridays = pd.date_range(start, end, freq="W-FRI", tz="UTC") + pd.Timedelta(hours=8)
    s = pd.Series(fridays, index=fridays)
    last_of_month = s.groupby([s.index.year, s.index.month]).transform("max") == s
    kind = np.where(last_of_month & s.index.month.isin([3, 6, 9, 12]), "quarterly",
                    np.where(last_of_month, "monthly", "weekly"))
    return pd.DataFrame({"kind": kind}, index=pd.DatetimeIndex(fridays, name="time"))
