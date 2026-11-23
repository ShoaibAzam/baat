"""Trade one strategy on many coins at once, from one account.

Each coin gets an equal share of the capital among the coins trading that
day, rebalanced daily, and runs the strategy with its usual sizing inside
that share. So the account's daily return is the average of the coins'
daily strategy returns. A coin joins when its evaluation window starts
(listing + warm-up) and leaves when its data ends (delisting): its losses up
to the last day count, then its share goes to the others. No survivor bias,
no look-ahead (each coin's backtest is the ordinary causal one).

Rebalancing: the coins' shares are reset to equal on the rebalancing days
(``daily``, ``weekly`` on Mondays, or ``monthly``); in between each share
drifts with its coin's results, and coins that joined since the last
rebalance get capital at the next one. Resetting a share means resizing the
coin's open position, so it costs ``rebalance_cost`` (taker fee + slippage)
on the part of the change that is in a position (cash moves for free).

Benchmarks on the same days: an equal-weight buy-and-hold of the same coins
(rebalanced daily, no costs) and BTC alone.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..backtest import PROFILES, Risk, run_backtest
from ..backtest.costs import CostModel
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


def daily_exposure(trades: pd.DataFrame, equity: pd.Series, days: pd.DatetimeIndex) -> pd.Series:
    """Position size as a fraction of the coin's equity on each day (0 when flat), from the trades."""
    out = pd.Series(0.0, index=days)
    if not len(trades):
        return out
    eq = equity.resample("1D").last().ffill().reindex(days).ffill()
    for t in trades.itertuples():
        a, b = pd.Timestamp(t.entry_time).floor("D"), pd.Timestamp(t.exit_time).floor("D")
        e = eq.asof(a) if a >= days[0] else eq.iloc[0]
        if e and e > 0:
            out.loc[(out.index >= a) & (out.index <= b)] += abs(t.notional) / e
    return out


def _accepts(fn, name: str) -> bool:
    import inspect
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def coin_returns(sym: str, factory, params: dict, tf: str, version: str | None, split: str, risk: Risk | None,
                 costs, warmup: int, warmup_days: float, start: str | None, end: str | None,
                 real_funding: bool = False, permute_seed: int | None = None) -> dict:
    """One coin: daily strategy returns and daily buy-and-hold returns over its evaluation window.

    ``factory`` may also be a list of ``(factory, params)`` components (e.g. a bull and a bear
    system gated by the BTC regime): each runs on the coin's full capital share and their daily
    returns add up (they are meant to be active at different times).
    With ``real_funding``, positions pay/receive the coin's actual funding where
    ``baat.data.derivs`` has it (flat rate elsewhere).
    With ``permute_seed``, the coin's candles are shuffled first (``baat.validation.permutation``):
    the same strategy on a path with nothing to find, for the permutation test.
    """
    try:
        df, begin = _window(sym, tf, version, split, warmup, warmup_days, start, end)
    except (FileNotFoundError, KeyError, ValueError) as e:
        return {"symbol": sym, "skip": str(e)}
    if len(df) - begin < 10:
        return {"symbol": sym, "skip": "not enough data in the window"}
    if permute_seed is not None:
        from ..validation.permutation import permute_candles, symbol_seed
        attrs = dict(df.attrs)
        df = permute_candles(df, symbol_seed(permute_seed, sym))
        df.attrs.update(attrs)
    comps = factory if isinstance(factory, (list, tuple)) else [(factory, params)]
    fund = None
    if real_funding:
        from ..validation.ledger import SealedDataError
        try:
            from ..data.derivs import load_funding
            fund = load_funding(sym)["funding_rate"]
        except (FileNotFoundError, SealedDataError):
            # SealedDataError: the coin's funding belongs to another, closed test set (e.g. a
            # vault A coin that is also a v4 coin); use the flat rate instead of opening it
            fund = None
    cm = costs if isinstance(costs, CostModel) else PROFILES[costs]
    cache = FeatureCache(df, symbol=sym)
    daily, expo, trades, fees, funding = None, None, 0, 0.0, 0.0
    for fac, prm in comps:
        prm = dict(prm or {})
        if "version" not in prm and _accepts(fac, "version"):
            prm["version"] = version          # e.g. the BTC regime reads BTC from the same reference set
        strat = fac(**prm)
        sig = strat.signals(df, cache) if isinstance(strat, RuleStrategy) else strat.signals(df)

        class Pre:                       # signals computed once, reused by the engine
            name = strat.name

            def signals(self, d, _sig=sig):
                return _sig.loc[d.index]

        r = risk or getattr(strat, "default_risk", None) or Risk()
        res = run_backtest(df, Pre(), risk=r, costs=cm, initial_cash=10_000.0, start=df.index[begin],
                           funding=fund)
        eq = res.equity.resample("1D").last().dropna()
        d = eq.pct_change(fill_method=None).dropna()
        e = daily_exposure(res.trades, res.equity, d.index)
        daily = d if daily is None else daily.add(d, fill_value=0.0)
        expo = e if expo is None else expo.add(e, fill_value=0.0)
        m = res.metrics
        trades, fees, funding = trades + m["trades"], fees + m["fees"], funding + m["funding"]
    px = df["close"][df.index >= df.index[begin]].resample("1D").last().dropna()
    dollar_volume = (df["close"] * df["volume"]).resample("1D").sum()
    return {"symbol": sym, "strategy": daily, "hold": px.pct_change(fill_method=None).dropna(),
            "dollar_volume": dollar_volume,
            "exposure": expo, "trades": trades, "total_return": float((1 + daily).prod() - 1),
            "fees": fees, "funding": funding, "real_funding": fund is not None,
            "start": df.index[begin], "end": df.index[-1]}


def vol_overlay(daily: pd.Series, target_vol: float, lookback: int = 60, max_scale: float = 2.0,
                exposure: pd.Series | None = None, cost: float = 0.0) -> tuple[pd.Series, pd.Series]:
    """Scale the whole account to a target volatility, using only past returns.

    Each day's scale = target / (realised volatility over the previous ``lookback`` days),
    capped at ``max_scale`` (1 until enough history). Changing the scale resizes open
    positions, costing ``cost`` on the change times the account's position size
    (``exposure``, as a fraction of capital). Returns (scaled daily returns, scale).
    """
    realised = daily.rolling(lookback, min_periods=lookback).std().shift(1) * np.sqrt(DAYS)
    scale = (target_vol / realised).clip(upper=max_scale).fillna(1.0)
    out = daily * scale
    if cost and exposure is not None:
        out = out - scale.diff().abs().fillna(0.0) * exposure.reindex(daily.index).fillna(0.0) * cost
    return out, scale


def combine(daily: pd.DataFrame, exposure: pd.DataFrame | None = None, rebalance: str = "daily",
            cost: float = 0.0) -> tuple[pd.Series, float]:
    """Account returns from per-coin daily returns, with periodic rebalancing to equal shares.

    Returns (daily account returns, total rebalancing cost as a sum of daily fractions of the account).
    """
    if rebalance not in ("daily", "weekly", "monthly"):
        raise ValueError("rebalance must be daily, weekly or monthly")
    act = daily.notna().to_numpy()
    r = daily.fillna(0.0).to_numpy()
    e = (exposure.reindex(index=daily.index, columns=daily.columns).fillna(0.0).to_numpy()
         if exposure is not None else np.zeros_like(r))
    idx = daily.index
    if rebalance == "daily":
        reb = np.ones(len(idx), bool)
    elif rebalance == "weekly":
        reb = np.r_[True, idx.isocalendar().week.to_numpy()[1:] != idx.isocalendar().week.to_numpy()[:-1]]
    else:
        reb = np.r_[True, idx.month[1:] != idx.month[:-1]]
    v = np.zeros(r.shape[1])
    total, out, cost_sum = 1.0, np.empty(len(idx)), 0.0
    for t in range(len(idx)):
        start_total = total
        if reb[t] and act[t].any():
            target = np.where(act[t], total / act[t].sum(), 0.0)
            prev_e = e[t - 1] if t else np.zeros(r.shape[1])
            c = float((np.abs(target - v) * prev_e).sum() * cost)
            v = target * (1 - c / total)
            cost_sum += c / total
        v = v * (1 + np.where(act[t], r[t], 0.0))
        total = v.sum()
        out[t] = total / start_total - 1
    return pd.Series(out, index=idx), cost_sum


def liquidity_mask(dollar_volume: pd.DataFrame, active: pd.DataFrame, top: int, lookback_days: int = 30,
                   every: str = "monthly") -> pd.DataFrame:
    """Which coins are in the universe each day: the ``top`` coins by average daily dollar volume
    over the previous ``lookback_days`` days, among those trading, re-chosen on the first day of
    each month (or week). Uses only volume up to the day before (no look-ahead).
    """
    days = active.index
    dv = dollar_volume.reindex(columns=active.columns)
    trailing = dv.rolling(lookback_days, min_periods=max(5, lookback_days // 3)).mean().shift(1).reindex(days)
    if every == "monthly":
        new = np.r_[True, days.month[1:] != days.month[:-1]]
    elif every == "weekly":
        wk = days.isocalendar().week.to_numpy()
        new = np.r_[True, wk[1:] != wk[:-1]]
    else:
        raise ValueError("every must be monthly or weekly")
    mask = pd.DataFrame(np.nan, index=days, columns=active.columns)
    for i in np.flatnonzero(new):
        d = days[i]
        cand = trailing.loc[d].where(active.loc[d]).dropna()
        chosen = set(cand.nlargest(top).index)
        mask.iloc[i] = [1.0 if c in chosen else 0.0 for c in active.columns]
    return mask.ffill().fillna(0.0).astype(bool)


def yearly_table(port: pd.Series, hold: pd.Series, btc: pd.Series, active: pd.DataFrame) -> pd.DataFrame:
    """Calendar-year returns of the strategy and its benchmarks, and coins trading per year."""
    y = pd.DataFrame({
        "strategy": (1 + port).groupby(port.index.year).prod() - 1,
        "equal-weight hold": (1 + hold).groupby(hold.index.year).prod() - 1,
        "BTC hold": ((1 + btc).groupby(btc.index.year).prod() - 1) if len(btc) else np.nan,
        "coins": active.groupby(active.index.year).max().sum(axis=1),
    })
    y.index.name = "year"
    return y


def regime_table(port: pd.Series, hold: pd.Series, version: str | None) -> pd.DataFrame:
    """Returns while BTC was above / below its 200-day average (as known the day before)."""
    try:
        from ..data.load import btc_daily_close
        b = btc_daily_close(version)
    except (FileNotFoundError, KeyError, ValueError):
        return pd.DataFrame()
    bull = (b > b.rolling(200).mean()).where(b.rolling(200).count() == 200).shift(1)
    state = bull.reindex(port.index)
    rows = []
    for name, flag in (("bull (BTC above its 200-day average)", True), ("bear (below)", False)):
        m = state == flag
        sub_p, sub_h = port[m], hold.reindex(port.index)[m]
        if m.sum() > 1:
            rows.append({"market": name, "days": int(m.sum()),
                         "strategy, per year": (1 + sub_p).prod() ** (DAYS / m.sum()) - 1,
                         "strategy Sharpe": sub_p.mean() / sub_p.std() * np.sqrt(DAYS) if sub_p.std() > 0 else np.nan,
                         "hold, per year": (1 + sub_h.fillna(0)).prod() ** (DAYS / m.sum()) - 1})
    return pd.DataFrame(rows)


def drawdown_risk(daily: pd.Series, years: float = 10, sims: int = 1000, block: int = 30, seed: int = 0) -> dict:
    """Worst loss to expect over ``years`` of trading like this: the strategy's own daily returns
    resampled in blocks of ``block`` days (keeps calm and wild stretches together), ``sims`` times.

    Returns the typical (median) worst drawdown and a bad-luck one (the worst 1 in 10).
    """
    r = daily.dropna().to_numpy(float)
    if len(r) < block * 3:
        return {"typical": np.nan, "bad": np.nan}
    rng = np.random.default_rng(seed)
    n = int(years * DAYS)
    nb = -(-n // block)
    starts = rng.integers(0, len(r) - block + 1, size=(sims, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(sims, -1)[:, :n]
    eq = np.cumprod(1 + r[idx], axis=1)
    dd = (eq / np.maximum.accumulate(eq, axis=1) - 1).min(axis=1)
    return {"typical": float(np.median(dd)), "bad": float(np.percentile(dd, 10))}


def goal_size(daily: pd.Series, bad_loss: float = -0.25, max_scale: float = 3.0, years: float = 10) -> dict:
    """Size the strategy so its bad-luck worst loss over ``years`` (``drawdown_risk``) is ``bad_loss``.

    Returns the scale (1 = as tested; capped at ``max_scale``), the yearly return the history gives
    at that size, and the typical / bad-luck worst losses there. For GOALS.md's goal 1
    (+20%/yr with a worst loss no worse than -25%).
    """
    d = daily.dropna()
    if len(d) < 90 or d.std() == 0:
        return {"scale": np.nan, "cagr": np.nan, "typical": np.nan, "bad": np.nan, "capped": False}
    lo, hi = 0.0, max_scale
    if drawdown_risk(d * hi, years, sims=400)["bad"] >= bad_loss:
        k, capped = hi, True
    else:
        for _ in range(14):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if drawdown_risk(d * mid, years, sims=400)["bad"] >= bad_loss else (lo, mid)
        k, capped = lo, False
    risk = drawdown_risk(d * k, years)
    eq = float((1 + d * k).prod())
    cagr = eq ** (DAYS / len(d)) - 1 if eq > 0 else -1.0
    return {"scale": k, "cagr": cagr, "typical": risk["typical"], "bad": risk["bad"], "capped": capped}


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
    scale: pd.Series | None = None   # account scale from the volatility overlay, if used
    universe: pd.DataFrame | None = None   # True where a coin was in the liquidity-ranked universe


def run_portfolio(symbols, factory, params: dict | None = None, tf: str = "4h", version: str | None = None,
                  split: str = "train", risk: Risk | None = None, costs="binance_usdm", warmup: int = 200,
                  warmup_days: float = 210, start: str | None = None, end: str | None = None, jobs: int = 1,
                  rebalance: str = "daily", rebalance_cost: float | None = None,
                  real_funding: bool = False, overlay: dict | None = None, universe: dict | None = None,
                  permute_seed: int | None = None, progress=print) -> PortfolioResult:
    """One account across ``symbols`` (see the module notes).

    universe : e.g. ``dict(top=20, lookback_days=30, every="monthly")``: trade only the ``top``
        coins by trailing dollar volume, re-chosen each month (``liquidity_mask``), instead of
        every coin in ``symbols``. A rule that picks coins as they were then, not with hindsight.
    permute_seed : run on shuffled candles (permutation test; see ``coin_returns``).
    """
    say = progress or (lambda *_: None)
    params = params or {}
    args = (factory, params, tf, version, split, risk, costs, warmup, warmup_days, start, end, real_funding,
            permute_seed)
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
    expo = pd.DataFrame({o["symbol"]: o["exposure"] for o in outs}).reindex(daily.index).fillna(0.0)
    hold_d = pd.DataFrame({o["symbol"]: o["hold"] for o in outs}).reindex(daily.index)
    umask = None
    if universe:
        dv = pd.DataFrame({o["symbol"]: o["dollar_volume"] for o in outs})
        dv.index = dv.index.tz_convert(daily.index.tz) if dv.index.tz is not None else dv.index
        umask = liquidity_mask(dv, daily.notna(), **universe)
        daily, hold_d = daily.where(umask), hold_d.where(umask)
        expo = expo.where(umask, 0.0)
        keep = [c for c in daily.columns if daily[c].notna().any()]
        daily, hold_d, expo = daily[keep], hold_d[keep], expo[keep]
        outs = [o for o in outs if o["symbol"] in keep]
        for o in outs:
            d = daily[o["symbol"]].dropna()
            o["strategy"], o["total_return"] = d, float((1 + d).prod() - 1)
    cm = costs if isinstance(costs, CostModel) else PROFILES[costs]
    rc = (cm.taker_fee + cm.slippage) if rebalance_cost is None else rebalance_cost
    port, reb_cost = combine(daily, expo, rebalance, rc)
    gross, _ = combine(daily, None, rebalance, 0.0)
    scale = None
    if overlay:
        acct_expo = expo.where(daily.notna()).mean(axis=1)
        port, scale = vol_overlay(port, exposure=acct_expo, cost=rc, **overlay)
    hold = hold_d.mean(axis=1, skipna=True)
    btc = hold_d["BTCUSDT"].dropna() if "BTCUSDT" in hold_d else pd.Series(dtype=float)
    if btc.empty:
        try:
            from ..data.load import btc_daily_close
            b = btc_daily_close(version)
            btc = b.ffill().pct_change(fill_method=None).reindex(daily.index).dropna()
        except (FileNotFoundError, KeyError, ValueError):
            pass
    stats = {"strategy": _stats(port), "hold": _stats(hold), "btc": _stats(btc),
             "strategy_no_rebalance_cost": _stats(gross)}
    years = stats["strategy"].get("years", np.nan)
    # trading costs inside the coins' own backtests, per year, as a share of each coin's starting capital
    coin_years = np.array([(o["end"] - o["start"]).days / DAYS for o in outs])
    stats["costs"] = {
        "rebalance": rebalance, "rebalance_cost_rate": rc,
        "rebalancing_per_year": reb_cost / years if years else np.nan,
        "fees_per_year": float(np.nanmedian([o["fees"] / 10_000 / max(y, 1e-9) for o, y in zip(outs, coin_years)])),
        "funding_per_year": float(np.nanmedian([o["funding"] / 10_000 / max(y, 1e-9) for o, y in zip(outs, coin_years)])),
        "average_exposure": float(expo.where(daily.notna()).stack().mean()),
        "taker_fee": cm.taker_fee, "slippage": cm.slippage, "funding_rate": cm.funding_rate,
    }

    yearly = yearly_table(port, hold, btc, daily.notna())
    regime = regime_table(port, hold, version)

    corr = daily.corr(min_periods=60).to_numpy()
    iu = np.triu_indices_from(corr, k=1)
    pair = corr[iu]
    correlation = float(np.nanmean(pair)) if np.isfinite(pair).any() else np.nan
    coins = pd.DataFrame([{
        "symbol": o["symbol"], "start": o["start"], "end": o["end"], "trades": o["trades"],
        "return": o["total_return"], "sharpe": _stats(o["strategy"]).get("sharpe", np.nan),
        "max_dd": _stats(o["strategy"]).get("max_dd", np.nan),
    } for o in outs]).sort_values("sharpe", ascending=False)
    stats["costs"]["real_funding_coins"] = int(sum(o.get("real_funding", False) for o in outs))
    if scale is not None:
        stats["overlay"] = {**overlay, "average_scale": float(scale.mean()), "max_scale_used": float(scale.max())}
    if umask is not None:
        stats["universe"] = {**universe, "coins_ever_in": len(daily.columns),
                             "average_in": float(daily.notna().sum(axis=1).mean())}
    return PortfolioResult(daily, port, hold, btc, coins, stats, yearly, regime, correlation,
                           daily.notna().sum(axis=1), skipped, scale, umask)


def scaled(daily: pd.Series, target_vol: float) -> dict:
    """The same portfolio at another risk level (positions scaled so yearly volatility is ``target_vol``).

    Illustrative: the scale comes from the whole period's volatility, which a
    live trader wouldn't know in advance.
    """
    k = target_vol / (daily.std() * np.sqrt(DAYS))
    return {"scale": k, **_stats(daily * k)}


# --- trial log for portfolio candidates -------------------------------------------------
# Every portfolio run on a given design set (same coins, data version and split) is one
# trial; the deflated Sharpe of a chosen candidate counts them all (scripts/gate.py).

PORTFOLIO_LOG = __import__("pathlib").Path(__file__).resolve().parents[3] / "experiments" / "portfolio_trials.jsonl"


def universe_key(symbols) -> str:
    """Short fingerprint of a coin list (order doesn't matter)."""
    import hashlib
    return hashlib.sha1(",".join(sorted(s.upper() for s in symbols)).encode()).hexdigest()[:12]


def trial_engine(rec: dict) -> str:
    """The kind of strategy a logged trial was (records before 2026-11-24 don't say: inferred from the name)."""
    if rec.get("engine"):
        return rec["engine"]
    name = str(rec.get("name", ""))
    if name.startswith("Carry"):
        return "carry"
    if name.startswith("XS mom"):
        return "xsmom"
    return "portfolio"


def log_portfolio_trial(name: str, symbols, version: str | None, split: str, daily: pd.Series,
                        settings: dict | None = None, path=None, engine: str = "portfolio") -> dict:
    import json
    import os
    from datetime import datetime, timezone

    from ..data.reference import default_version
    from .runner import _git_commit

    d = daily.dropna()
    sr = float(d.mean() / d.std()) if len(d) > 1 and d.std() > 0 else float("nan")
    rec = {"time": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "name": name,
           "version": version or default_version(), "split": split, "universe": universe_key(symbols),
           "coins": len(list(symbols)), "sr_daily": sr, "sharpe": sr * np.sqrt(DAYS) if sr == sr else sr,
           "days": len(d), "engine": engine, "settings": settings or {}, "commit": _git_commit()}
    p = __import__("pathlib").Path(path or os.environ.get("BAAT_PORTFOLIO_LOG", PORTFOLIO_LOG))
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def portfolio_trials(symbols, version: str | None, split: str, path=None,
                     engine: str | None = None) -> tuple[int, list[float]]:
    """(number of trials logged on this design set, their per-day Sharpe ratios where known).

    The count covers every trial. With ``engine``, the Sharpe ratios are only those of trials of
    that kind ("portfolio", "xsmom", "carry"): the deflated Sharpe's luck benchmark depends on how
    spread out the trials' Sharpes are, and mixing a smooth carry strategy (Sharpe 6-7) with trend
    systems (about 1) would set a benchmark no trend system could pass (fixed 2026-11-24, before
    H6's gate run).
    """
    import json
    import os

    from ..data.reference import default_version

    p = __import__("pathlib").Path(path or os.environ.get("BAAT_PORTFOLIO_LOG", PORTFOLIO_LOG))
    if not p.exists():
        return 0, []
    key, v = universe_key(symbols), version or default_version()
    n, srs = 0, []
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("universe") == key and r.get("version") == v and r.get("split") == split:
            n += int(r.get("count", 1))
            sr = r.get("sr_daily")
            if sr is not None and sr == sr and "count" not in r and (engine is None or trial_engine(r) == engine):
                srs.append(float(sr))
    return n, srs
