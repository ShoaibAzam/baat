"""Cross-sectional momentum: long the coins that rose most recently, short the ones that fell most.

Who pays: investors under-react and then chase, so recent winners keep outperforming
losers for weeks; in crypto the losers are often coins in slow decline (unlocks,
fading projects), which the short side profits from. Documented in e.g. Liu,
Tsyvinski & Wu, "Common Risk Factors in Cryptocurrency" (Journal of Finance, 2022).

Rules, on daily closes of the perpetuals:
- on each rebalancing day (weekly on Mondays by default), rank the coins that have
  at least ``lookback + skip`` days of history (and, with ``top_liquid``, are among
  the most traded over the previous 30 days) by their return over ``lookback`` days,
  ending ``skip`` days before (``skip`` avoids the short-term reversal);
- long the top ``quantile`` and short the bottom ``quantile`` with equal weights,
  half the capital each side (``long_only``: the top side only, all the capital);
- weights stay fixed until the next rebalance (an approximation of daily
  rebalancing within the week, whose costs are not charged);
- costs: taker fee + slippage on every change of weight; funding paid by longs and
  received by shorts (real where available, else 0.01% per 8 hours);
- ``vol_target``: optional account volatility target from past returns
  (``portfolio.vol_overlay``), since an unscaled long-short crypto basket swings a lot.

Permutation test (``permute_seed``): the coins are ranked at random instead of by
momentum, everything else unchanged: does the ranking pick better coins than chance?

A coin that is delisted while held counts its returns up to its last day, then sits
at zero until the next rebalance drops it.
"""

import numpy as np
import pandas as pd

from ..backtest import PROFILES
from ..data import load_ohlcv
from .carry import funding_by_day, load_funding_any
from .portfolio import DAYS, PortfolioResult, _stats, regime_table, vol_overlay, yearly_table


def _load(sym: str, version: str | None) -> dict:
    try:
        d = load_ohlcv(sym, "1d", version=version)
    except (FileNotFoundError, ValueError) as e:
        return {"symbol": sym, "skip": f"{type(e).__name__}: {e}"}
    f = load_funding_any(sym, version)
    return {"symbol": sym, "close": d["close"], "dollar_volume": d["close"] * d["volume"],
            "funding": funding_by_day(f) if f is not None and len(f) else None}


def run_xsmom(symbols, version: str | None, lookback: int = 30, skip: int = 0, every: str = "weekly",
              quantile: float = 0.2, long_only: bool = False, top_liquid: int | None = None,
              min_coins: int = 6, vol_target: float | None = None, max_scale: float = 2.0,
              warmup_days: float = 0, costs=None, start: str | None = None, end: str | None = None,
              permute_seed: int | None = None, jobs: int = 1, progress=print) -> PortfolioResult:
    say = progress or (lambda *_: None)
    cm = costs or PROFILES["binance_usdm"]
    outs = [_load(s, version) for s in symbols]
    skipped = [(o["symbol"], o["skip"]) for o in outs if "skip" in o]
    outs = [o for o in outs if "skip" not in o]
    for s, why in skipped:
        say(f"  {s}: skipped ({why})")
    if len(outs) < 2:
        raise ValueError("needs at least two coins with data")
    C = pd.DataFrame({o["symbol"]: o["close"] for o in outs}).sort_index()
    R = C.pct_change(fill_method=None)
    DV = pd.DataFrame({o["symbol"]: o["dollar_volume"] for o in outs}).reindex(C.index)
    flat = cm.funding_rate * 24 / cm.funding_hours
    F = pd.DataFrame({o["symbol"]: (o["funding"] if o["funding"] is not None else pd.Series(dtype=float))
                      for o in outs}).reindex(C.index)
    real_funding_coins = int(sum(o["funding"] is not None for o in outs))
    listed = C.notna()
    F = F.where(F.notna() | ~listed, flat)
    age = listed.cumsum()
    mom = C.shift(1 + skip) / C.shift(1 + skip + lookback) - 1           # known before the day starts
    if permute_seed is not None:
        # the null for a ranking strategy: same rules, random rankings (shuffling each coin's returns
        # would keep each coin's average drift, which momentum would still pick up)
        noise = np.random.default_rng(permute_seed).random(mom.shape)
        mom = pd.DataFrame(noise, index=mom.index, columns=mom.columns).where(mom.notna())
    liquid = None
    if top_liquid:
        trailing = DV.rolling(30, min_periods=10).mean().shift(1)
        liquid = trailing.rank(axis=1, ascending=False) <= top_liquid
    days = C.index
    if every == "weekly":
        wk = days.isocalendar().week.to_numpy()
        reb = np.r_[True, wk[1:] != wk[:-1]]
    elif every == "monthly":
        reb = np.r_[True, days.month[1:] != days.month[:-1]]
    elif every == "daily":
        reb = np.ones(len(days), bool)
    else:
        raise ValueError("every must be daily, weekly or monthly")
    need = max(lookback + skip + 1, warmup_days)     # days of history before a coin can be ranked
    W = pd.DataFrame(0.0, index=days, columns=C.columns)
    w = pd.Series(0.0, index=C.columns)
    turnover = pd.Series(0.0, index=days)
    for i, d in enumerate(days):
        if reb[i]:
            ok = (age.loc[d] > need) & listed.loc[d] & mom.loc[d].notna()
            if liquid is not None:
                ok &= liquid.loc[d].fillna(False)
            elig = mom.loc[d][ok]
            new = pd.Series(0.0, index=C.columns)
            if len(elig) >= min_coins:
                n = max(1, int(np.floor(len(elig) * quantile)))
                ranked = elig.sort_values()
                winners, losers = ranked.index[-n:], ranked.index[:n]
                if long_only:
                    new[winners] = 1.0 / n
                else:
                    new[winners] = 0.5 / n
                    new[losers] = -0.5 / n
            turnover.iloc[i] = float((new - w).abs().sum())
            w = new
        W.iloc[i] = w
    contrib = W * R.fillna(0.0) - W * F.fillna(0.0)
    port = contrib.sum(axis=1) - turnover * (cm.taker_fee + cm.slippage)
    active = W.ne(0).any(axis=1)
    if not active.any():
        raise ValueError("never enough eligible coins to trade (min_coins)")
    port = port[active.cummax()]
    if start:
        port = port[port.index >= pd.Timestamp(start, tz="UTC")]
    if end:
        port = port[port.index < pd.Timestamp(end, tz="UTC")]
    scale = None
    if vol_target:
        gross = W.abs().sum(axis=1).reindex(port.index)
        port, scale = vol_overlay(port, vol_target, max_scale=max_scale, exposure=gross,
                                  cost=cm.taker_fee + cm.slippage)
    held = W.ne(0).reindex(port.index)
    daily = R.where(held).reindex(port.index)
    hold = R.where(listed & (age > need)).mean(axis=1).reindex(port.index).fillna(0.0)
    btc = pd.Series(dtype=float)
    try:
        from ..data.load import btc_daily_close
        btc = btc_daily_close(version).pct_change(fill_method=None).reindex(port.index).dropna()
    except (FileNotFoundError, KeyError, ValueError):
        pass
    years = len(port) / DAYS
    stats = {"strategy": _stats(port), "hold": _stats(hold), "btc": _stats(btc),
             "strategy_no_rebalance_cost": _stats(port)}
    stats["costs"] = {"trading_per_year": float(turnover.reindex(port.index).sum() * (cm.taker_fee + cm.slippage)
                                                / years) if years else np.nan,
                      "funding_per_year": float(-(W * F.fillna(0)).sum(axis=1).reindex(port.index).sum() / years)
                      if years else np.nan,
                      "real_funding_coins": real_funding_coins,
                      "average_exposure": float(W.abs().sum(axis=1).reindex(port.index).mean())}
    stats["xsmom"] = {"lookback": lookback, "skip": skip, "every": every, "quantile": quantile,
                      "long_only": long_only, "top_liquid": top_liquid,
                      "average_long": float((W > 0).sum(axis=1).reindex(port.index).mean()),
                      "average_short": float((W < 0).sum(axis=1).reindex(port.index).mean())}
    if scale is not None:
        stats["overlay"] = {"target_vol": vol_target, "max_scale": max_scale,
                            "average_scale": float(scale.mean()), "max_scale_used": float(scale.max())}
    cs = contrib.reindex(port.index)
    coins = pd.DataFrame([{
        "symbol": c, "start": C[c].first_valid_index(), "end": C[c].last_valid_index(),
        "trades": int((W[c].diff().fillna(W[c]) != 0).sum()), "return": float(cs[c].sum()),
        "sharpe": np.nan, "max_dd": np.nan,
        "days_long": int((W[c] > 0).sum()), "days_short": int((W[c] < 0).sum())} for c in C.columns
        if (W[c] != 0).any()]).sort_values("return", ascending=False)
    yearly = yearly_table(port, hold, btc, listed.reindex(port.index).fillna(False))
    return PortfolioResult(daily, port, hold, btc, coins, stats, yearly, regime_table(port, hold, version),
                           float("nan"), held.sum(axis=1), skipped, scale)
