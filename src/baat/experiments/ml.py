"""A machine-learning model that ranks coins every few hours (cross-sectional, walk-forward).

Pipeline:
1. ``hourly_panel``: 1-minute candles of many coins -> hourly candles in one long table.
2. ``build_features``: per coin and hour, using only data up to that hour's close:
   returns over 1/4/12/24/72/168 hours, volatility over 24/168 hours, average range,
   volume relative to its weekly normal, distance from 24h / 168h averages (in volatility
   units), distance from the 72h high and low; BTC's 1h / 24h return and volatility;
   hour of day and weekday; and the cross-sectional rank (0-1) of the main ones among the
   coins trading that hour.
3. Target: the coin's return over the next ``horizon`` hours minus the average of all
   coins (so the model learns which coins will do better than the rest, not where the
   market goes), clipped at the 1st / 99th percentile of the training data.
4. ``walk_forward``: models are re-trained every ``retrain_months`` on all data before
   that point (minus a gap of ``horizon`` hours so no training label overlaps the
   predictions), and predict the following months only.
5. ``portfolio``: every ``horizon`` hours, long the top ``quantile`` of coins by prediction
   and short the bottom (half the capital each side; or long only), held until the next
   rebalance. Costs: taker 0.05% + slippage (1 bp BTC/ETH, 3 bps others) on every change of
   weight; funding 0.01% per 8 hours charged on the long side (shorts not credited:
   conservative). Optional account volatility target.

Models: ``lgbm`` (LightGBM gradient-boosted trees), ``ridge`` (linear, same features),
``momentum`` (rank by 24h return: no learning), ``random`` (random rankings: the null).
The model is judged mainly by its information coefficient (IC: the rank correlation
between predictions and what happened, per rebalance) and by the portfolio after costs.
"""

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

MAJORS = ("BTCUSDT", "ETHUSDT")
DAYS = 365


def hourly_panel(m1: dict) -> pd.DataFrame:
    """{symbol: 1-minute candles} -> long table (time, symbol, open, high, low, close, volume)."""
    parts = []
    for sym, df in m1.items():
        h = df.resample("1h", label="left", closed="left").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
        parts.append(h.assign(symbol=sym))
    p = pd.concat(parts).reset_index().rename(columns={"index": "time", "open_time": "time"})
    return p.sort_values(["time", "symbol"]).reset_index(drop=True)


RANKED = ["r_1", "r_4", "r_24", "r_168", "vol_24", "volz", "dist_168"]


def build_features(panel: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Features and targets (``fwd``: raw forward return, ``y``: relative to the cross-section)."""
    out = []
    for sym, g in panel.groupby("symbol", sort=False):
        g = g.set_index("time").sort_index()
        c = g["close"]
        lr = np.log(c).diff()
        f = pd.DataFrame(index=g.index)
        for n in (1, 4, 12, 24, 72, 168):
            f[f"r_{n}"] = np.log(c / c.shift(n))
        f["vol_24"] = lr.rolling(24).std()
        f["vol_168"] = lr.rolling(168).std()
        f["range_24"] = ((g["high"] - g["low"]) / c).rolling(24).mean()
        lv = np.log(g["volume"].replace(0, np.nan))
        f["volz"] = (lv - lv.rolling(168).mean()) / lv.rolling(168).std()
        for n in (24, 168):
            ema = c.ewm(span=n, adjust=False).mean()
            f[f"dist_{n}"] = np.log(c / ema) / (f["vol_168"] * np.sqrt(n))
        f["from_high_72"] = np.log(c / g["high"].rolling(72).max())
        f["from_low_72"] = np.log(c / g["low"].rolling(72).min())
        f["fwd"] = c.shift(-horizon) / c - 1
        f["symbol"] = sym
        out.append(f)
    d = pd.concat(out).reset_index().rename(columns={"index": "time"})
    btc = d[d["symbol"] == "BTCUSDT"].set_index("time")
    for col, src in (("btc_r_1", "r_1"), ("btc_r_24", "r_24"), ("btc_vol_24", "vol_24")):
        d[col] = d["time"].map(btc[src]) if len(btc) else np.nan
    d["hour"] = d["time"].dt.hour
    d["weekday"] = d["time"].dt.weekday
    grp = d.groupby("time")
    for col in RANKED:
        d[f"rank_{col}"] = grp[col].rank(pct=True)
    d["n_coins"] = grp["symbol"].transform("count")
    d["y"] = d["fwd"] - grp["fwd"].transform("mean")
    return d


FEATURES = (["r_1", "r_4", "r_12", "r_24", "r_72", "r_168", "vol_24", "vol_168", "range_24", "volz", "dist_24",
             "dist_168", "from_high_72", "from_low_72", "btc_r_1", "btc_r_24", "btc_vol_24", "hour", "weekday"]
            + [f"rank_{c}" for c in RANKED])


@dataclass
class Version:
    name: str
    model: str = "lgbm"                 # lgbm | ridge | momentum | random
    horizon: int = 4                    # hours ahead the target looks, and the rebalancing interval
    quantile: float = 0.2
    long_only: bool = False
    retrain_months: int = 3
    features: list = field(default_factory=lambda: list(FEATURES))
    params: dict = field(default_factory=dict)
    vol_target: float | None = None
    smooth: int = 1                     # average each coin's predictions over this many rebalances
    band: float | None = None           # keep a holding while it stays within this top/bottom share
    min_coins: int = 8
    seed: int = 0


LGBM_DEFAULTS = dict(objective="huber", alpha=1.0, learning_rate=0.03, num_leaves=31, min_child_samples=2000,
                     feature_fraction=0.7, bagging_fraction=0.7, bagging_freq=1, lambda_l2=10.0,
                     n_estimators=300, verbose=-1)


def _fit_predict(v: Version, train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    X, Xt = train[v.features], test[v.features]
    y = train["y"]
    lo, hi = y.quantile([0.01, 0.99])
    y = y.clip(lo, hi)
    if v.model == "lgbm":
        import lightgbm as lgb
        prm = {**LGBM_DEFAULTS, **v.params, "seed": v.seed}
        rounds = prm.pop("n_estimators")
        booster = lgb.train(prm, lgb.Dataset(X, label=y), num_boost_round=rounds)
        return booster.predict(Xt)
    if v.model == "ridge":
        mu, sd = X.mean(), X.std().replace(0, 1)
        A = ((X - mu) / sd).fillna(0).to_numpy()
        B = ((Xt - mu) / sd).fillna(0).to_numpy()
        lam = v.params.get("lambda", 100.0)
        w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ (y - y.mean()).to_numpy())
        return B @ w
    if v.model == "momentum":
        return test["r_24"].to_numpy()
    if v.model == "random":
        return np.random.default_rng(v.seed).random(len(test))
    raise ValueError(f"unknown model {v.model!r}")


def walk_forward(d: pd.DataFrame, v: Version, start: str, end: str) -> pd.DataFrame:
    """Out-of-sample predictions for [start, end) at rebalancing times (every ``horizon`` hours)."""
    d = d[d["n_coins"] >= v.min_coins]
    usable = d.dropna(subset=["r_168", "vol_168"])
    t0, t1 = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
    edges = list(pd.date_range(t0, t1, freq=f"{v.retrain_months}MS", tz="UTC"))
    if edges[-1] < t1:
        edges.append(t1)
    preds = []
    for a, b in zip(edges[:-1], edges[1:]):
        train = usable[(usable["time"] < a - pd.Timedelta(hours=v.horizon)) & usable["y"].notna()]
        test = usable[(usable["time"] >= a) & (usable["time"] < b)]
        test = test[(test["time"].dt.hour % v.horizon == 0)]
        if test.empty or (v.model in ("lgbm", "ridge") and len(train) < 10_000):
            continue
        test = test.assign(pred=_fit_predict(v, train, test))
        preds.append(test[["time", "symbol", "pred", "fwd", "y"]])
    return pd.concat(preds, ignore_index=True) if preds else pd.DataFrame()


def information_coefficient(p: pd.DataFrame) -> pd.Series:
    """Rank correlation between predictions and realised relative returns, per rebalance."""
    ok = p.dropna(subset=["fwd"])
    return ok.groupby("time").apply(lambda g: g["pred"].rank().corr(g["y"].rank()) if len(g) > 4 else np.nan,
                                    include_groups=False).dropna()


def portfolio(p: pd.DataFrame, v: Version) -> pd.DataFrame:
    """Returns per rebalance (gross, costs, net) from the predictions."""
    rows, prev = [], pd.Series(dtype=float)
    fund_per_period = 0.0001 * v.horizon / 8
    p = p.sort_values(["symbol", "time"]).copy()
    if v.smooth > 1:
        p["pred"] = p.groupby("symbol")["pred"].transform(lambda x: x.ewm(span=v.smooth, adjust=False).mean())
    held_long, held_short = set(), set()
    for t, g in p.dropna(subset=["fwd"]).groupby("time"):
        g = g.sort_values("pred")
        syms = list(g["symbol"])
        n = max(1, int(np.floor(len(g) * v.quantile)))
        top, bottom = syms[-n:], syms[:n]
        if v.band:
            nb = max(n, int(np.floor(len(g) * v.band)))
            keep_l = [s for s in syms[-nb:] if s in held_long]
            keep_s = [s for s in syms[:nb] if s in held_short]
            top = keep_l + [s for s in reversed(syms) if s not in keep_l][: max(0, n - len(keep_l))]
            bottom = keep_s + [s for s in syms if s not in keep_s and s not in top][: max(0, n - len(keep_s))]
        held_long, held_short = set(top), set(bottom)
        w = pd.Series(0.0, index=g["symbol"].to_numpy())
        if v.long_only:
            w[top] = 1.0 / len(top)
        else:
            w[top] = 0.5 / len(top)
            w[bottom] = -0.5 / len(bottom)
        fwd = pd.Series(g["fwd"].to_numpy(), index=w.index)
        gross = float((w * fwd).sum())
        allsym = w.index.union(prev.index)
        dw = (w.reindex(allsym, fill_value=0) - prev.reindex(allsym, fill_value=0)).abs()
        slip = pd.Series([1.0 if s in MAJORS else 3.0 for s in allsym], index=allsym)
        cost = float((dw * (5.0 + slip)).sum() / 1e4) + float(w.clip(lower=0).sum()) * fund_per_period
        rows.append({"time": t, "gross": gross, "cost": cost, "net": gross - cost, "turnover": float(dw.sum())})
        prev = w * (1 + fwd)                                     # drifted weights before the next rebalance
        prev = prev / max(1e-12, prev.abs().sum()) * w.abs().sum()
    r = pd.DataFrame(rows).set_index("time")
    if v.vol_target and len(r):
        per_year = DAYS * 24 / v.horizon
        daily = r["net"]
        realised = daily.rolling(int(per_year / 12), min_periods=20).std().shift(1) * np.sqrt(per_year)
        scale = (v.vol_target / realised).clip(upper=2.0).fillna(1.0)
        r["net"] = r["net"] * scale
        r["scale"] = scale
    return r


def evaluate(r: pd.DataFrame, ic: pd.Series, horizon: int) -> dict:
    from .portfolio import _stats, drawdown_risk

    daily = (1 + r["net"]).groupby(r.index.floor("D")).prod() - 1
    s = _stats(daily)
    dr = drawdown_risk(daily)
    return {"cagr": s.get("cagr", np.nan), "sharpe": s.get("sharpe", np.nan), "max_dd": s.get("max_dd", np.nan),
            "bad_dd": dr["bad"], "gross_bps": float(r["gross"].mean() * 1e4), "cost_bps": float(r["cost"].mean() * 1e4),
            "net_bps": float(r["net"].mean() * 1e4), "turnover": float(r["turnover"].mean()),
            "ic": float(ic.mean()), "ic_t": float(ic.mean() / ic.std(ddof=1) * np.sqrt(len(ic))) if len(ic) > 2 else np.nan,
            "ic_positive": float((ic > 0).mean()), "rebalances": len(r),
            "months_positive": float(((1 + r["net"]).groupby(r.index.tz_localize(None).to_period("M")).prod() > 1).mean())}


def version_dict(v: Version) -> dict:
    d = asdict(v)
    d["features"] = len(v.features)
    return d
