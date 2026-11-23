"""Trade one strategy on many coins at once, from one account.

Each coin gets an equal share of the capital among the coins trading that
day, rebalanced daily, and runs the strategy with its usual sizing inside
that share. So the account's daily return is the average of the coins'
daily strategy returns. A coin joins when its evaluation window starts
(listing + warm-up) and leaves when its data ends (delisting): its losses up
to the last day count, then its share goes to the others. No survivor bias,
no look-ahead (each coin's backtest is the ordinary causal one).

Benchmarks on the same days: an equal-weight buy-and-hold of the same coins
(also rebalanced daily) and BTC alone.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..backtest import PROFILES, Risk, run_backtest
from ..data import load_ohlcv
from ..signals import FeatureCache, RuleStrategy

DAYS = 365


def _window(sym: str, tf: str, version: str | None, split: str, warmup: int, warmup_days: float,
            start: str | None, end: str | None):
    if split == "all":
        df = load_ohlcv(sym, tf, version=version)
        first = 0
    else:
        part = load_ohlcv(sym, tf, version=version, split=split)
        df = load_ohlcv(sym, tf, version=version)
        df = df[df.index <= part.index[-1]]
        first = int(df.index.searchsorted(part.index[0]))
    if end:
        df = df[df.index < pd.Timestamp(end, tz="UTC")]
    begin = max(first, warmup)
    if start:
        begin = max(begin, int(df.index.searchsorted(pd.Timestamp(start, tz="UTC"))))
    if warmup_days and len(df):
        begin = max(begin, int(df.index.searchsorted(df.index[0] + pd.Timedelta(days=warmup_days))))
    return df, begin


def coin_returns(sym: str, factory, params: dict, tf: str, version: str | None, split: str, risk: Risk | None,
                 costs: str, warmup: int, warmup_days: float, start: str | None, end: str | None) -> dict:
    """One coin: daily strategy returns and daily buy-and-hold returns over its evaluation window."""
    try:
        df, begin = _window(sym, tf, version, split, warmup, warmup_days, start, end)
    except (FileNotFoundError, KeyError, ValueError) as e:
        return {"symbol": sym, "skip": str(e)}
    if len(df) - begin < 10:
        return {"symbol": sym, "skip": "not enough data in the window"}
    strat = factory(**params)
    sig = strat.signals(df, FeatureCache(df)) if isinstance(strat, RuleStrategy) else strat.signals(df)

    class Pre:                       # signals computed once, reused by the engine
        name = strat.name

        def signals(self, d):
            return sig.loc[d.index]

    r = risk or getattr(strat, "default_risk", None) or Risk()
    res = run_backtest(df, Pre(), risk=r, costs=PROFILES[costs], initial_cash=10_000.0,
                       start=df.index[begin])
    eq = res.equity.resample("1D").last().dropna()
    px = df["close"][df.index >= df.index[begin]].resample("1D").last().dropna()
    return {"symbol": sym, "strategy": eq.pct_change().dropna(), "hold": px.pct_change().dropna(),
            "trades": res.metrics["trades"], "total_return": res.metrics["total_return"],
            "start": df.index[begin], "end": df.index[-1]}


def _stats(daily: pd.Series) -> dict:
    daily = daily.dropna()
    if len(daily) < 2:
        return {}
    eq = (1 + daily).cumprod()
    years = len(daily) / DAYS
    vol = daily.std() * np.sqrt(DAYS)
    dd = eq / eq.cummax() - 1
    cagr = eq.iloc[-1] ** (1 / years) - 1 if eq.iloc[-1] > 0 else -1.0
    monthly = (1 + daily).resample("ME").prod() - 1
    return {"total_return": eq.iloc[-1] - 1, "cagr": cagr, "vol": vol,
            "sharpe": daily.mean() / daily.std() * np.sqrt(DAYS) if daily.std() > 0 else np.nan,
            "max_dd": dd.min(), "calmar": cagr / abs(dd.min()) if dd.min() < 0 else np.nan,
            "positive_months": float((monthly > 0).mean()), "worst_month": float(monthly.min()),
            "best_month": float(monthly.max()), "years": years}


@dataclass
class PortfolioResult:
    daily: pd.DataFrame          # one column per coin: daily strategy returns (NaN when not trading)
    portfolio: pd.Series         # the account's daily return
    hold: pd.Series              # equal-weight buy-and-hold, same coins and days
    btc: pd.Series               # BTC buy-and-hold on the same days (empty if BTC not in the set)
    coins: pd.DataFrame          # per-coin summary
    stats: dict                  # name -> statistics (strategy, hold, btc)
    yearly: pd.DataFrame         # calendar-year returns
    regime: pd.DataFrame         # returns in BTC bull vs bear markets
    correlation: float           # average pairwise correlation of the coins' strategy returns
    active: pd.Series            # coins trading each day
    skipped: list


def run_portfolio(symbols, factory, params: dict | None = None, tf: str = "4h", version: str | None = None,
                  split: str = "train", risk: Risk | None = None, costs: str = "binance_usdm", warmup: int = 200,
                  warmup_days: float = 210, start: str | None = None, end: str | None = None, jobs: int = 1,
                  progress=print) -> PortfolioResult:
    say = progress or (lambda *_: None)
    params = params or {}
    args = (factory, params, tf, version, split, risk, costs, warmup, warmup_days, start, end)
    if jobs > 1 and len(symbols) > 1:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=min(jobs, len(symbols)),
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            outs = list(pool.map(coin_returns, symbols, *[[a] * len(symbols) for a in args]))
    else:
        outs = [coin_returns(s, *args) for s in symbols]
    skipped = [(o["symbol"], o["skip"]) for o in outs if "skip" in o]
    outs = [o for o in outs if "skip" not in o]
    for s, why in skipped:
        say(f"  {s}: skipped ({why})")
    if not outs:
        raise ValueError("No coin has data in the window")
    daily = pd.DataFrame({o["symbol"]: o["strategy"] for o in outs}).sort_index()
    hold_d = pd.DataFrame({o["symbol"]: o["hold"] for o in outs}).reindex(daily.index)
    port = daily.mean(axis=1, skipna=True)
    hold = hold_d.mean(axis=1, skipna=True)
    btc = hold_d["BTCUSDT"].dropna() if "BTCUSDT" in hold_d else pd.Series(dtype=float)
    if btc.empty:
        try:
            b = load_ohlcv("BTCUSDT", "1d", version=version)["close"]
            btc = b.pct_change().reindex(daily.index).dropna()
        except (FileNotFoundError, KeyError, ValueError):
            pass
    stats = {"strategy": _stats(port), "hold": _stats(hold), "btc": _stats(btc)}

    yearly = pd.DataFrame({
        "strategy": (1 + port).groupby(port.index.year).prod() - 1,
        "equal-weight hold": (1 + hold).groupby(hold.index.year).prod() - 1,
        "BTC hold": ((1 + btc).groupby(btc.index.year).prod() - 1) if len(btc) else np.nan,
        "coins": daily.notna().groupby(daily.index.year).max().sum(axis=1),
    })
    yearly.index.name = "year"

    regime = pd.DataFrame()
    try:
        b = load_ohlcv("BTCUSDT", "1d", version=version)["close"]
        bull = (b > b.rolling(200).mean()).where(b.rolling(200).count() == 200).shift(1)
        state = bull.reindex(port.index)
        rows = []
        for name, flag in (("bull (BTC above its 200-day average)", True), ("bear (below)", False)):
            m = state == flag
            sub_p, sub_h = port[m], hold[m]
            if m.sum() > 1:
                rows.append({"market": name, "days": int(m.sum()),
                             "strategy, per year": (1 + sub_p).prod() ** (DAYS / m.sum()) - 1,
                             "strategy Sharpe": sub_p.mean() / sub_p.std() * np.sqrt(DAYS) if sub_p.std() > 0 else np.nan,
                             "hold, per year": (1 + sub_h).prod() ** (DAYS / m.sum()) - 1})
        regime = pd.DataFrame(rows)
    except (FileNotFoundError, KeyError, ValueError):
        pass

    corr = daily.corr(min_periods=60).to_numpy()
    iu = np.triu_indices_from(corr, k=1)
    pair = corr[iu]
    correlation = float(np.nanmean(pair)) if np.isfinite(pair).any() else np.nan
    coins = pd.DataFrame([{
        "symbol": o["symbol"], "start": o["start"], "end": o["end"], "trades": o["trades"],
        "return": o["total_return"], "sharpe": _stats(o["strategy"]).get("sharpe", np.nan),
        "max_dd": _stats(o["strategy"]).get("max_dd", np.nan),
    } for o in outs]).sort_values("sharpe", ascending=False)
    return PortfolioResult(daily, port, hold, btc, coins, stats, yearly, regime, correlation,
                           daily.notna().sum(axis=1), skipped)


def scaled(daily: pd.Series, target_vol: float) -> dict:
    """The same portfolio at another risk level (positions scaled so yearly volatility is ``target_vol``).

    Illustrative: the scale comes from the whole period's volatility, which a
    live trader wouldn't know in advance.
    """
    k = target_vol / (daily.std() * np.sqrt(DAYS))
    return {"scale": k, **_stats(daily * k)}
