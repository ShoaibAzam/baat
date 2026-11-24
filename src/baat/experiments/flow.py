"""Short-term order flow: does the imbalance between aggressive buyers and sellers predict the
next seconds to minutes, by more than trading costs?

Data: Binance futures aggregated trades (every trade with its taker side), e.g. the
Hugging Face copy ``Obliviongt/binance-futures-aggtrades`` (monthly parquet per coin).
Trades are reduced to 1-second bars: taker-buy and taker-sell volume (in USDT), the last
trade price and the trade count (``seconds_from_trades``).

Signal: order-flow imbalance over the last ``w`` seconds,
    OFI = (taker buy volume - taker sell volume) / (taker buy + taker sell volume),
from -1 (all aggressive selling) to +1. Known at the end of each second.

Outcome: the return from the last trade price at that second to the last trade price
``h`` seconds later. Trade prices bounce between bid and ask, which adds noise of about
half a spread (tiny for BTC, about 0.1 bps).

Statistics use non-overlapping samples (one every ``h`` seconds) so the t-statistics
aren't inflated. The trading rule: when |OFI| is in the top ``q`` of the design data,
trade in its direction for ``h`` seconds (one position at a time); gross edge per trade in
basis points (1 bp = 0.01%) vs round-trip costs: taker 2 x 0.05% = 10 bps, maker
2 x 0.02% = 4 bps (maker fills are assumed, which is optimistic: resting orders tend to
fill just before the price moves against them, and that needs order-book data to model).
"""

import numpy as np
import pandas as pd

TAKER_RT_BPS = 10.0
MAKER_RT_BPS = 4.0

ALIASES = {
    "price": ("price", "p"),
    "qty": ("quantity", "qty", "q", "amount"),
    "time": ("transact_time", "time", "timestamp", "T", "trade_time"),
    "buyer_maker": ("is_buyer_maker", "isBuyerMaker", "m", "buyer_maker"),
}


def _pick(cols, names):
    low = {c.lower(): c for c in cols}
    for n in names:
        if n.lower() in low:
            return low[n.lower()]
    raise KeyError(f"none of {names} in columns {list(cols)}")


def seconds_from_trades(path, batch_rows: int = 5_000_000) -> pd.DataFrame:
    """1-second bars from an aggTrades parquet file, read in batches (a month of BTC is ~60M trades).

    Columns: buy, sell (taker volume in quote currency), price (last trade), trades.
    Seconds without trades are absent.
    """
    import pyarrow.parquet as pq

    f = pq.ParquetFile(path)
    names = f.schema_arrow.names
    col = {k: _pick(names, v) for k, v in ALIASES.items()}
    parts = []
    for batch in f.iter_batches(batch_size=batch_rows, columns=list(col.values())):
        d = batch.to_pandas()
        t = d[col["time"]]
        if not np.issubdtype(t.dtype, np.datetime64):
            t = pd.to_datetime(t, unit="ms" if t.max() < 1e14 else "us", utc=True)
        sec = t.dt.floor("s") if hasattr(t, "dt") else t.floor("s")
        quote = d[col["price"]].astype(float) * d[col["qty"]].astype(float)
        taker_sell = d[col["buyer_maker"]].astype(bool)          # buyer was the maker -> seller took
        g = pd.DataFrame({"sec": sec.to_numpy(), "buy": np.where(taker_sell, 0.0, quote),
                          "sell": np.where(taker_sell, quote, 0.0), "price": d[col["price"]].astype(float),
                          "trades": 1})
        parts.append(g.groupby("sec").agg(buy=("buy", "sum"), sell=("sell", "sum"), price=("price", "last"),
                                          trades=("trades", "sum")))
    out = pd.concat(parts)
    out = out.groupby(level=0).agg(buy=("buy", "sum"), sell=("sell", "sum"), price=("price", "last"),
                                   trades=("trades", "sum"))
    out.index = pd.DatetimeIndex(out.index).tz_convert("UTC") if out.index.tz is not None else \
        pd.DatetimeIndex(out.index).tz_localize("UTC")
    out.index.name = "time"
    return out.sort_index()


def regular(sec: pd.DataFrame) -> pd.DataFrame:
    """Every second present: volume 0 and the price carried forward when nothing traded."""
    idx = pd.date_range(sec.index[0], sec.index[-1], freq="1s", tz="UTC")
    r = sec.reindex(idx)
    r[["buy", "sell", "trades"]] = r[["buy", "sell", "trades"]].fillna(0)
    r["price"] = r["price"].ffill()
    return r


def ofi(r: pd.DataFrame, w: int) -> pd.Series:
    b, s = r["buy"].rolling(w).sum(), r["sell"].rolling(w).sum()
    tot = b + s
    return ((b - s) / tot).where(tot > 0)


def forward_return(r: pd.DataFrame, h: int) -> pd.Series:
    return r["price"].shift(-h) / r["price"] - 1


def study(r: pd.DataFrame, windows=(10, 30, 60), horizons=(10, 30, 60, 300), q: float = 0.05,
          thresholds: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Predictive power and the trading rule for each (window, horizon).

    ``thresholds``: {window: |OFI| cut-off} fixed on design data; computed here (top ``q``)
    when not given. Returns (table, thresholds used).
    """
    rows, used = [], dict(thresholds or {})
    for w in windows:
        sig = ofi(r, w)
        if w not in used:
            used[w] = float(sig.abs().quantile(1 - q))
        for h in horizons:
            fr = forward_return(r, h) * 1e4                       # bps
            samp = pd.DataFrame({"s": sig, "f": fr}).iloc[::h].dropna()
            corr = float(samp["s"].corr(samp["f"]))
            n = len(samp)
            tstat = corr * np.sqrt((n - 2) / max(1e-12, 1 - corr ** 2)) if n > 2 else np.nan
            dec = pd.qcut(samp["s"], 10, labels=False, duplicates="drop")
            by = samp.groupby(dec)["f"].mean()
            # rule: trade in the signal's direction when |OFI| >= cut-off, hold h seconds, one at a time
            s_all, f_all = sig.to_numpy(), fr.to_numpy()
            pnl, i, nT = [], 0, len(s_all)
            cut = used[w]
            while i < nT - h:
                v = s_all[i]
                if v == v and abs(v) >= cut and f_all[i] == f_all[i]:
                    pnl.append(np.sign(v) * f_all[i])
                    i += h
                else:
                    i += 1
            pnl = np.array(pnl)
            days = (r.index[-1] - r.index[0]).total_seconds() / 86400
            gross = float(pnl.mean()) if len(pnl) else np.nan
            se = float(pnl.std(ddof=1) / np.sqrt(len(pnl))) if len(pnl) > 1 else np.nan
            rows.append({"window_s": w, "horizon_s": h, "corr": corr, "t": tstat,
                         "top_decile_bps": float(by.iloc[-1]), "bottom_decile_bps": float(by.iloc[0]),
                         "trades": len(pnl), "trades_per_day": len(pnl) / days if days else np.nan,
                         "gross_bps": gross, "gross_se_bps": se, "hit_rate": float((pnl > 0).mean()) if len(pnl) else np.nan,
                         "net_taker_bps": gross - TAKER_RT_BPS, "net_maker_bps": gross - MAKER_RT_BPS})
    return pd.DataFrame(rows), used


def compare_with_candles(sec: pd.DataFrame, candles: pd.DataFrame) -> dict:
    """Check the trades against 1-minute candles: closes and volume where both exist."""
    m = sec.resample("1min").agg({"price": "last", "buy": "sum", "sell": "sum"}).dropna()
    common = m.index.intersection(candles.index)
    if not len(common):
        return {"common": 0}
    a = m.loc[common, "price"].to_numpy()
    c = candles.loc[common]
    b = c["close"].to_numpy(float)
    qv = c["quote_volume"].to_numpy(float) if "quote_volume" in c else c["volume"].to_numpy(float) * b
    tv = (m.loc[common, "buy"] + m.loc[common, "sell"]).to_numpy()
    return {"common": len(common), "close_identical": float(np.mean(np.isclose(a, b, rtol=1e-9))),
            "close_diff_max": float(np.max(np.abs(a / b - 1))),
            "volume_ratio_median": float(np.median(tv[qv > 0] / qv[qv > 0]))}
