"""Combine strategies' daily returns into one account.

``risk_parity``: each strategy's share of capital is proportional to 1 / its volatility over
the previous ``lookback`` days (known before the period starts), re-set on the first day of each
month; until there is enough history, equal shares. Rebalancing between the strategies costs
``cost`` on the change of shares. ``equal``: fixed equal shares, re-set monthly.

The strategies are separate sub-accounts (e.g. a long-only trend system and a market-neutral
ML long-short book), so the account's daily return is the share-weighted sum.
"""

import numpy as np
import pandas as pd


def combine(daily: pd.DataFrame, method: str = "risk_parity", lookback: int = 90, cost: float = 0.0007) -> tuple[pd.Series, pd.DataFrame]:
    """Returns (account daily returns, shares per day). ``daily``: one column per strategy (NaN = not running)."""
    d = daily.sort_index()
    active = d.notna()
    r = d.fillna(0.0)
    vol = r.rolling(lookback, min_periods=lookback // 2).std().shift(1)
    month_start = np.r_[True, d.index.month[1:] != d.index.month[:-1]]
    shares = pd.DataFrame(np.nan, index=d.index, columns=d.columns)
    for i in np.flatnonzero(month_start):
        act = active.iloc[i]
        if not act.any():
            continue
        if method == "risk_parity" and vol.iloc[i][act].notna().all() and (vol.iloc[i][act] > 0).all():
            inv = 1.0 / vol.iloc[i][act]
            w = inv / inv.sum()
        else:
            w = pd.Series(1.0 / act.sum(), index=act.index[act])
        shares.iloc[i] = w.reindex(d.columns).fillna(0.0).to_numpy()
    shares = shares.ffill().fillna(0.0)
    turnover = shares.diff().abs().sum(axis=1).fillna(0.0)
    acct = (shares * r).sum(axis=1) - turnover * cost / 2
    return acct, shares


def to_daily(per_rebalance: pd.Series) -> pd.Series:
    """Per-rebalance returns (e.g. every 24h or 48h) -> daily returns (compounded within a day; a multi-day
    period's return is booked on its first day, which is fine for Sharpe/drawdown at daily resolution)."""
    s = per_rebalance.copy()
    s.index = pd.DatetimeIndex(s.index).floor("D")
    return (1 + s).groupby(level=0).prod() - 1
