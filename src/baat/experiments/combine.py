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


def filtered(coin_daily: pd.DataFrame, preds: pd.DataFrame, keep: float = 0.5, cost: float = 0.0004) -> pd.Series:
    """A per-coin strategy (e.g. the EMA trend system) traded only in coins the ML model ranks in its top
    ``keep`` share that day; the other coins' shares sit in cash (no reallocation, so exposure falls).

    ``coin_daily``: daily strategy returns per coin (NaN when the coin isn't in the portfolio).
    ``preds``: ML predictions with columns time, symbol, pred (one row per coin per rebalance; a day uses
    the latest prediction made on an earlier day). Switching a coin off or on costs ``cost`` on its
    share (taker fee + slippage times a typical position size of about 60%).
    """
    p = preds.pivot_table(index="time", columns="symbol", values="pred")
    p.index = pd.DatetimeIndex(p.index).floor("D")
    p = p.groupby(level=0).last()
    rank = p.rank(axis=1, pct=True)
    # a prediction stamped at hour T uses that hour's close (T + 1h): apply it from the next day on
    ok = (rank >= 1 - keep).astype(float).shift(1, freq="D").reindex(coin_daily.index, method="ffill")
    ok = ok.reindex(columns=coin_daily.columns).fillna(0.0).astype(bool)
    active = coin_daily.notna()
    n = active.sum(axis=1).replace(0, np.nan)
    share = active.div(n, axis=0)
    use = share.where(ok & active, 0.0)
    ret = (use * coin_daily.fillna(0.0)).sum(axis=1)
    switches = (ok.astype(float).diff().abs() * share).sum(axis=1).fillna(0.0)
    return ret - switches * cost
