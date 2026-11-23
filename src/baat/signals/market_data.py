"""Features from data beyond the coin's own candles: derivatives positioning, order flow,
the options expiry calendar and CME bitcoin futures gaps.

Derivatives (``baat.data.derivs``, scripts/import_derivs.py; per coin):

    funding_rate(days)          average funding over the last ``days``, per year (longs pay when
                                positive). High = crowded longs.
    open_interest_change(days)  change in open interest (USD value) over ``days``, as a fraction.
    long_short_ratio(kind)      Binance's long/short account or position ratio.
    taker_buy_share(hours)      share of traded volume bought by market orders over ``hours``
                                (0.5 = balanced), from the derivatives klines.

Calendar and CME (no per-coin data):

    days_to_expiry(kind)        days until the next Deribit options expiry (weekly / monthly /
                                quarterly); a fixed calendar, so known in advance.
    cme_gap(min_pct)            the most recent unfilled CME weekend gap as a distance from the
                                current close (gap price / close - 1), NaN when none is open.
                                From CME daily candles (scripts/import_market_extras.py).

Timing: a value is used only once it was published. Funding at its payment
time, open interest at its snapshot time, flow at the close of its 15-minute
candle; each base candle sees what was known at its close. CME candles count
from the day after their date.

Missing data: the derivatives mirror only covers coins still trading (no
delisted coins) and starts at different dates (open interest from about
2021-12). Where a coin has no data the feature is NaN. A comparison with NaN
is False, so write filters as vetoes, e.g. ``~(funding_rate() > 0.5)``
("unless longs are crowded"): no data means no veto, and the base strategy
trades as before. Per-coin data files that don't exist count as missing.
"""

import numpy as np
import pandas as pd

from .core import Condition, Feature

YEAR_HOURS = 365 * 24


def known_asof(values: pd.Series, known_at: pd.DatetimeIndex, base_index: pd.DatetimeIndex,
               base_step: pd.Timedelta) -> pd.Series:
    """Put irregular values on base candles: each candle gets the latest value known at its close."""
    s = pd.Series(np.asarray(values, float), index=known_at).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    out = s.reindex(base_index + base_step, method="ffill")
    return pd.Series(out.to_numpy(), index=base_index)


def _missing(c) -> pd.Series:
    return pd.Series(np.nan, index=c.df.index)


def _derivs(c, kind: str):
    """The coin's derivatives data of ``kind``, or None when there is none."""
    from ..data import derivs
    if not c.symbol:
        return None
    try:
        return {"funding": derivs.load_funding, "metrics": derivs.load_metrics,
                "flow": derivs.load_flow}[kind](c.symbol)
    except FileNotFoundError:
        return None


def funding_rate(days: float = 3) -> Feature:
    """Average funding rate over the previous ``days``, per year (e.g. 0.3 = longs paying 30%/yr)."""
    def f(c):
        d = _derivs(c, "funding")
        if d is None or d.empty:
            return _missing(c)
        hours = d["interval_hours"].fillna(8) if "interval_hours" in d else pd.Series(8.0, index=d.index)
        yearly = (d["funding_rate"] * YEAR_HOURS / hours).rolling(f"{days}D").mean()
        return known_asof(yearly, yearly.index, c.df.index, c.base_step)
    return Feature(f, f"funding_rate({days:g}d, per year)")


def open_interest_change(days: float = 7) -> Feature:
    """Fractional change of open interest (USD value) over the previous ``days``."""
    def f(c):
        d = _derivs(c, "metrics")
        if d is None or "open_interest_value" not in d or d["open_interest_value"].dropna().empty:
            return _missing(c)
        oi = d["open_interest_value"].dropna().resample("1h").last().dropna()
        past = oi.reindex(oi.index - pd.Timedelta(days=days), method="ffill").to_numpy()
        chg = oi / past - 1
        # an hourly bucket's last snapshot is known by the end of that hour
        return known_asof(chg, chg.index + pd.Timedelta(hours=1), c.df.index, c.base_step)
    return Feature(f, f"open_interest_change({days:g}d)")


def long_short_ratio(kind: str = "account") -> Feature:
    """Binance long/short ratio: ``account`` (all accounts), ``top_account`` or ``top_position``."""
    col = {"account": "account_ratio", "top_account": "top_account_ratio",
           "top_position": "top_position_ratio"}[kind]

    def f(c):
        d = _derivs(c, "metrics")
        if d is None or col not in d or d[col].dropna().empty:
            return _missing(c)
        s = d[col].dropna()
        return known_asof(s, s.index, c.df.index, c.base_step)
    return Feature(f, f"long_short_ratio({kind})")


def taker_buy_share(hours: float = 24) -> Feature:
    """Share of volume bought by market orders over the previous ``hours`` (from 15m flow klines)."""
    def f(c):
        d = _derivs(c, "flow")
        if d is None or "taker_buy_quote" not in d or "quote_volume" not in d:
            return _missing(c)
        w = f"{hours}h"
        share = d["taker_buy_quote"].rolling(w).sum() / d["quote_volume"].rolling(w).sum()
        return known_asof(share, share.index + pd.Timedelta(minutes=15), c.df.index, c.base_step)
    return Feature(f, f"taker_buy_share({hours:g}h)")


def days_to_expiry(kind: str = "monthly") -> Feature:
    """Days from each candle's close to the next options expiry of ``kind`` (weekly, monthly, quarterly)."""
    from ..data.extras import options_expiries

    if kind not in ("weekly", "monthly", "quarterly"):
        raise ValueError("kind must be weekly, monthly or quarterly")

    def f(c):
        idx = c.df.index
        cal = options_expiries(f"{idx[0].year - 1}-01-01", f"{idx[-1].year + 1}-12-31")
        keep = {"weekly": ("weekly", "monthly", "quarterly"), "monthly": ("monthly", "quarterly"),
                "quarterly": ("quarterly",)}[kind]
        exp = cal.index[cal["kind"].isin(keep)]
        closes = idx + c.base_step
        pos = exp.searchsorted(closes, side="left")
        nxt = exp[np.minimum(pos, len(exp) - 1)]
        days = np.asarray((nxt - closes) / pd.Timedelta(days=1), float)
        return pd.Series(np.where(pos < len(exp), days, np.nan), index=idx)
    return Feature(f, f"days_to_expiry({kind})")


def cme_gap_levels(daily: pd.DataFrame, min_pct: float = 0.0) -> pd.Series:
    """Price of the most recent unfilled weekend gap after each CME day (NaN when none), causally.

    A gap opens when a session starts after 2+ days without trading and its open differs from
    the previous close by at least ``min_pct``; it is filled once a later day's range (or the
    opening day's own range) reaches that previous close. Indexed by CME day; the value of day D
    uses days up to D only.
    """
    d = daily.sort_index()
    gap_days = d.index.to_series().diff().dt.days.to_numpy()
    o, h, l, cl = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    open_gaps, out = [], np.full(len(d), np.nan)
    for i in range(len(d)):
        if i and gap_days[i] >= 2 and abs(o[i] / cl[i - 1] - 1) >= min_pct:
            open_gaps.append(cl[i - 1])
        open_gaps = [g for g in open_gaps if not (l[i] <= g <= h[i])]
        if open_gaps:
            out[i] = open_gaps[-1]
    return pd.Series(out, index=d.index)


_CME: dict = {}


def cme_gap(min_pct: float = 0.005) -> Feature:
    """Distance from the close to the most recent unfilled CME gap (gap price / close - 1)."""
    def f(c):
        from ..data.extras import extras_dir
        key = (min_pct,)
        if key not in _CME:
            path = extras_dir() / "cme_btc_1d.parquet"
            if not path.exists():
                raise FileNotFoundError(f"No CME candles at {path}: run scripts/import_market_extras.py")
            _CME[key] = cme_gap_levels(pd.read_parquet(path), min_pct)
        lv = _CME[key]
        days = lv.index.tz_convert("UTC") if lv.index.tz is not None else lv.index.tz_localize("UTC")
        level = known_asof(lv, days.normalize() + pd.Timedelta(days=1), c.df.index, c.base_step)
        return level / c.df["close"] - 1
    return Feature(f, f"cme_gap(>= {min_pct:.1%})")


def crowded_longs(max_funding: float = 0.5, days: float = 3) -> Condition:
    """Longs look crowded: average funding over ``days`` above ``max_funding`` per year."""
    fr = funding_rate(days)
    return Condition(lambda c: fr.evaluate(c) > max_funding, f"crowded_longs(funding > {max_funding:.0%}/yr)")
