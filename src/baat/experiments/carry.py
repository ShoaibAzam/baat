"""Funding carry: hold coins on spot and short the same amount of their perpetual, collecting
the funding that leveraged longs pay.

Who pays: when perpetuals trade above spot, longs pay shorts every 8 hours (Binance
USD-M; positive funding). A spot-long / perp-short pair has almost no price exposure,
so its return is the funding received plus small changes in the spot-perp gap,
minus trading costs.

Rules (decided at the start of each UTC day from data known before it):
- a coin's signal is its average funding over the previous ``lookback_days``, per year;
- enter when the signal is above ``entry`` (e.g. 0.10 = 10%/yr), keep it while above
  ``exit``; at most ``slots`` coins at once (the highest signals first);
- each held coin gets 1/slots of the capital. Per coin, capital covers the spot
  purchase plus the perpetual's margin at ``leverage`` (2 = half the notional as
  margin), so notional = capital x leverage / (leverage + 1); unused slots sit in cash
  (earning nothing here, which understates idle returns).
- Costs: entering or leaving a coin pays the spot fee + the perpetual taker fee +
  slippage on both legs. Rebalancing the hedge daily is not charged (small).

Risks a Sharpe ratio won't show, reported separately:
- ``squeeze_days``: days a held coin's perpetual rose more than its margin can absorb
  intraday (about 1/leverage minus a maintenance buffer). Without topping up the
  margin in time the short would have been liquidated, leaving the spot leg unhedged.
- funding turning negative while held (then the position pays), exchange failure,
  withdrawal freezes, and a coin delisted from one market but not the other.

Data: perpetual candles from reference ``perp_version`` (e.g. v3), spot candles from
``spot_version`` (e.g. v3spot, imported from 2020 on so the vault period stays closed),
funding from data/derivs (``import_derivs.py``) or the reference set's funding files.
"""

import numpy as np
import pandas as pd

from ..backtest import PROFILES
from ..data import load_ohlcv
from .portfolio import DAYS, PortfolioResult, _stats, regime_table, yearly_table

SPOT_FEE = 0.001        # Binance spot taker (0.075% with a BNB discount)


def load_funding_any(symbol: str, version: str | None) -> pd.Series | None:
    """Funding per payment (fraction of notional, longs pay when positive), indexed by payment time,
    with the payment interval in hours as ``.attrs["hours"]``. From data/derivs, else the reference
    set's ``{symbol}-funding.parquet``; None if neither has it."""
    from ..data import derivs
    from ..validation.ledger import SealedDataError
    try:
        f = derivs.load_funding(symbol)
        s = f["funding_rate"].astype(float)
        s.attrs["hours"] = f["interval_hours"].fillna(8) if "interval_hours" in f else pd.Series(8.0, index=f.index)
        return s
    except (FileNotFoundError, SealedDataError):
        pass
    from ..data.reference import reference_dir
    from ..validation.ledger import check_version_open
    check_version_open(version or "")
    path = reference_dir(version) / f"{symbol}-funding.parquet"
    if not path.exists():
        return None
    f = pd.read_parquet(path)
    s = f["funding_rate"].astype(float)
    s.index = pd.DatetimeIndex(s.index).tz_convert("UTC") if s.index.tz is not None else pd.DatetimeIndex(s.index).tz_localize("UTC")
    s = s[~s.index.duplicated()].sort_index()
    gaps = s.index.to_series().diff().dt.total_seconds().div(3600)
    s.attrs["hours"] = gaps.fillna(8).clip(lower=1, upper=8)
    return s


def funding_by_day(f: pd.Series) -> pd.Series:
    """Funding received by a position held over each UTC day: payments in (day start, next day start]."""
    day = (f.index - pd.Timedelta(microseconds=1)).floor("D")
    return f.groupby(day).sum()


def funding_signal(f: pd.Series, lookback_days: float, days: pd.DatetimeIndex) -> pd.Series:
    """Average funding per year over the ``lookback_days`` before each day's start."""
    hours = f.attrs.get("hours", 8)
    yearly = (f * (365 * 24 / hours)).rolling(f"{lookback_days}D").mean()
    known = yearly.copy()
    known.index = known.index + pd.Timedelta(seconds=1)          # strictly before the day starts
    return known.reindex(days, method="ffill")


def coin_carry(sym: str, perp_version: str | None, spot_version: str, lookback_days: float,
               tf: str = "1h") -> dict:
    try:
        perp = load_ohlcv(sym, tf, version=perp_version)
        spot = load_ohlcv(sym, tf, version=spot_version)
    except (FileNotFoundError, ValueError) as e:
        return {"symbol": sym, "skip": f"{type(e).__name__}: {e}"}
    f = load_funding_any(sym, perp_version)
    if f is None or f.empty:
        return {"symbol": sym, "skip": "no funding data"}
    pc = perp["close"].resample("1D").last()
    sc = spot["close"].resample("1D").last()
    both = pd.concat({"perp": pc, "spot": sc}, axis=1).dropna()
    if len(both) < 30:
        return {"symbol": sym, "skip": "too little overlap of spot and perpetual data"}
    days = both.index
    fd = funding_by_day(f).reindex(days)
    covered = (days >= f.index[0].floor("D")) & (days <= f.index[-1].floor("D"))
    hedged = both["spot"].pct_change(fill_method=None) - both["perp"].pct_change(fill_method=None) + fd.fillna(0.0)
    hedged[~covered] = np.nan
    prev = both["perp"].shift(1)
    rise = perp["high"].resample("1D").max().reindex(days) / prev - 1
    return {"symbol": sym, "hedged": hedged, "funding": fd.where(covered), "rise": rise,
            "signal": funding_signal(f, lookback_days, days).where(covered),
            "spot_ret": both["spot"].pct_change(fill_method=None)}


def run_carry(symbols, perp_version: str | None, spot_version: str, entry: float = 0.10, exit: float = 0.03,
              lookback_days: float = 3, slots: int | None = None, leverage: float = 2.0, costs=None,
              spot_fee: float = SPOT_FEE, start: str | None = None, end: str | None = None,
              warmup_days: float = 0, jobs: int = 1, progress=print) -> PortfolioResult:
    say = progress or (lambda *_: None)
    cm = costs or PROFILES["binance_usdm"]
    if jobs > 1 and len(symbols) > 1:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=min(jobs, len(symbols)),
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            outs = list(pool.map(coin_carry, symbols, [perp_version] * len(symbols),
                                 [spot_version] * len(symbols), [lookback_days] * len(symbols)))
    else:
        outs = [coin_carry(s, perp_version, spot_version, lookback_days) for s in symbols]
    skipped = [(o["symbol"], o["skip"]) for o in outs if "skip" in o]
    outs = [o for o in outs if "skip" not in o]
    for s, why in skipped:
        say(f"  {s}: skipped ({why})")
    if not outs:
        raise ValueError("No coin has spot, perpetual and funding data")
    H = pd.DataFrame({o["symbol"]: o["hedged"] for o in outs}).sort_index()
    S = pd.DataFrame({o["symbol"]: o["signal"] for o in outs}).reindex(H.index)
    R = pd.DataFrame({o["symbol"]: o["rise"] for o in outs}).reindex(H.index)
    spot_r = pd.DataFrame({o["symbol"]: o["spot_ret"] for o in outs}).reindex(H.index)
    if warmup_days:
        first = H.apply(lambda c: c.first_valid_index())
        for c in H.columns:
            if first[c] is not None:
                H.loc[H.index < first[c] + pd.Timedelta(days=warmup_days), c] = np.nan
    if start:
        H = H[H.index >= pd.Timestamp(start, tz="UTC")]
    if end:
        H = H[H.index < pd.Timestamp(end, tz="UTC")]
    S, R, spot_r = S.reindex(H.index), R.reindex(H.index), spot_r.reindex(H.index)
    K = slots or len(H.columns)
    scale = leverage / (leverage + 1)
    trade_cost = spot_fee + cm.taker_fee + 2 * cm.slippage
    squeeze_at = 1 / leverage - 0.05
    cols = list(H.columns)
    h, sg, rz = H.to_numpy(float), S.to_numpy(float), R.to_numpy(float)
    held: set = set()
    port = np.zeros(len(H))
    contrib = np.full(h.shape, np.nan)
    in_pos = np.zeros(h.shape, bool)
    entries = np.zeros(len(cols), int)
    squeezes, cost_total = 0, 0.0
    for t in range(len(H)):
        avail = ~np.isnan(h[t]) & ~np.isnan(sg[t])
        keep = {j for j in held if avail[j] and sg[t, j] > exit}
        changes = len(held - keep)
        cand = [j for j in np.argsort(-np.nan_to_num(sg[t], nan=-np.inf))
                if avail[j] and j not in keep and sg[t, j] > entry]
        for j in cand:
            if len(keep) >= K:
                break
            keep.add(j)
            entries[j] += 1
            changes += 1
        held = keep
        w = scale / K
        c = changes * w * trade_cost
        cost_total += c
        r = 0.0
        for j in held:
            r += w * h[t, j]
            contrib[t, j] = h[t, j]
            in_pos[t, j] = True
            if rz[t, j] > squeeze_at:
                squeezes += 1
        port[t] = r - c
    idx = H.index
    port = pd.Series(port, index=idx)
    first_any = H.notna().any(axis=1)
    port = port[first_any.cummax()]
    daily = pd.DataFrame(contrib, index=idx, columns=cols).reindex(port.index)
    funding_held = pd.DataFrame({o["symbol"]: o["funding"] for o in outs}).reindex(idx).where(in_pos)
    neg_funding_days = int((funding_held < 0).sum().sum())
    hold = spot_r.where(H.notna()).mean(axis=1).reindex(port.index).fillna(0.0)
    always = (H.mean(axis=1) * scale).reindex(port.index).fillna(0.0)
    btc = pd.Series(dtype=float)
    try:
        from ..data.load import btc_daily_close
        btc = btc_daily_close(perp_version).pct_change(fill_method=None).reindex(port.index).dropna()
    except (FileNotFoundError, KeyError, ValueError):
        pass
    years = len(port) / DAYS
    stats = {"strategy": _stats(port), "hold": _stats(hold), "btc": _stats(btc), "always_hedged": _stats(always),
             "strategy_no_rebalance_cost": _stats(port)}
    pos = pd.DataFrame(in_pos, index=idx, columns=cols).reindex(port.index)
    stats["costs"] = {"trading_per_year": cost_total / years if years else np.nan,
                      "real_funding_coins": len(cols), "average_exposure": float(pos.sum(axis=1).mean() / K * scale)}
    stats["carry"] = {"entry": entry, "exit": exit, "lookback_days": lookback_days, "slots": K,
                      "leverage": leverage, "squeeze_days": squeezes, "negative_funding_days": neg_funding_days,
                      "held_coin_days": int(pos.sum().sum()),
                      "average_coins_held": float(pos.sum(axis=1).mean())}
    coins = pd.DataFrame([{
        "symbol": c, "start": H[c].first_valid_index(), "end": H[c].last_valid_index(), "trades": int(entries[j]),
        "return": float((1 + daily[c].fillna(0) * scale / K).prod() - 1),
        "sharpe": _stats(daily[c].dropna()).get("sharpe", np.nan),
        "max_dd": _stats(daily[c].dropna()).get("max_dd", np.nan)} for j, c in enumerate(cols)
    ]).sort_values("return", ascending=False)
    coins = coins[coins["trades"] > 0]
    yearly = yearly_table(port, hold, btc, H.notna().reindex(port.index))
    return PortfolioResult(daily, port, hold, btc, coins, stats, yearly, regime_table(port, hold, perp_version),
                           float("nan"), pos.sum(axis=1), skipped)
