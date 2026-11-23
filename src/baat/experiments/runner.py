"""Run many strategy/risk combinations and judge them honestly.

    from baat.experiments import Experiment, run_experiment
    exp = Experiment(
        name="trend_baseline",
        strategy="donchian_breakout",
        grid={"entry": [20, 40, 55], "exit": [10, 20]},
        risks={"vol25": None},              # None = the strategy's own default risk
        timeframes=["4h", "6h"],
        directions=["long", "both"],
    )
    result = run_experiment(exp)

For every combination it reports:

- the full-period backtest on the chosen split (``train`` by default);
- results in each of ``folds`` consecutive time windows, and how many were
  profitable (does it work throughout, or only in one stretch?);
- the share of random-entry runs (same risk and costs) that did as well;
- the Deflated Sharpe Ratio, using the number of trials ever logged for this
  symbol/split (all listed symbols together), not just this run;
- with several symbols, a summary of each combination across coins
  (share of coins profitable, median return), since an edge that only
  shows up on one coin is probably luck;
- how its parameter neighbours did (one grid step away): a real effect
  shouldn't vanish when a parameter moves a little.

It also runs a walk-forward selection: in each fold, pick the combination
that did best in the earlier folds and record how it does in this one. That
measures the whole "tune, then trade" process out of sample.

Every combination is appended to the trial log (``experiments/trials.jsonl``)
so the number of attempts is never forgotten.
"""

import itertools
import json
import math
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from ..backtest import PROFILES, Risk, buy_and_hold, random_entry_benchmark, run_backtest
from ..data import load_ohlcv
from ..data.reference import default_version
from ..signals import LIBRARY, FeatureCache, RuleStrategy
from .stats import deflated_sharpe, sharpe

DEFAULT_LOG = Path(__file__).resolve().parents[3] / "experiments" / "trials.jsonl"


@dataclass
class Experiment:
    name: str
    strategy: str | Callable          # library name or a factory returning a strategy
    grid: dict = field(default_factory=dict)        # strategy parameters -> list of values
    risks: dict = field(default_factory=lambda: {"default": None})  # name -> Risk (None = strategy default)
    timeframes: list = field(default_factory=lambda: ["4h"])
    directions: list = field(default_factory=lambda: ["both"])
    split: str = "train"
    symbol: str = "BTCUSDT"
    symbols: list = field(default_factory=list)   # several coins; overrides `symbol` when set
    version: str | None = None        # reference set (None = BAAT_REFERENCE_VERSION or the default)
    folds: int = 4
    warmup: int = 200                 # minimum candles of history before the evaluation starts; for a
                                      # split that isn't the first, earlier data provides it
    warmup_days: float = 0            # also skip this many days after each coin's first candle, so
                                      # strategies on different timeframes get the same window
    start: str | None = None          # evaluate only from this date (within the split)
    end: str | None = None            # ... and before this date
    random_runs: int = 30
    costs: str = "binance_usdm"
    budget: float = 10_000.0
    notes: str = ""

    def symbol_list(self) -> list[str]:
        return list(self.symbols) or [self.symbol]


@dataclass
class ExperimentResult:
    experiment: Experiment
    table: pd.DataFrame               # one row per combination, ranked
    folds: pd.DataFrame               # one row per combination per fold
    walk_forward: pd.DataFrame        # one row per (symbol and) timeframe
    equity: dict                      # label -> equity Series (full period)
    buy_hold: dict                    # timeframe (or "SYMBOL tf") -> buy-and-hold equity Series
    n_trials_total: int
    by_combination: pd.DataFrame = field(default_factory=pd.DataFrame)  # across symbols


class Precomputed:
    """Wraps signals computed once on the full data; any slice reuses them."""

    def __init__(self, name: str, signals: pd.DataFrame):
        self.name = name
        self._signals = signals

    def signals(self, df: pd.DataFrame) -> pd.DataFrame:
        return self._signals.loc[df.index]


def expand_grid(grid: dict) -> list[dict]:
    if not grid:
        return [{}]
    keys = list(grid)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]


def _factory(strategy):
    if callable(strategy):
        return strategy
    if strategy not in LIBRARY:
        raise KeyError(f"Unknown strategy {strategy!r}; library: {sorted(LIBRARY)}")
    return LIBRARY[strategy]


def _daily_returns(equity: pd.Series) -> pd.Series:
    return equity.resample("1D").last().ffill().pct_change(fill_method=None).dropna()


def _read_log(log_path: Path | None) -> list[dict]:
    """Logged trials, each with a ``version`` (the reference data set it ran on).

    Records written before versions were logged ran on v1, except those of a
    run that included any coin other than BTCUSDT (v1 only has BTCUSDT):
    those ran on a multi-coin set, taken to be v2.
    """
    if log_path is None or not Path(log_path).exists():
        return []
    recs = []
    with open(log_path, encoding="utf-8") as f:
        for line in f:
            try:
                recs.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    multi_coin_runs = {r["time"] for r in recs
                       if "version" not in r and r.get("time") and r.get("symbol") not in (None, "BTCUSDT")}
    for r in recs:
        if "version" not in r:
            r["version"] = "v2" if r.get("time") in multi_coin_runs else "v1"
    return recs


def _matching(recs: list[dict], symbol: str, split: str, version: str):
    return (r for r in recs if r.get("symbol") == symbol and r.get("split") == split
            and r.get("version") == version)


def _count_logged(log_path: Path | None, symbol: str, split: str, version: str = "v1") -> int:
    # a record may stand for several earlier trials ("count")
    return sum(int(r.get("count", 1)) for r in _matching(_read_log(log_path), symbol, split, version))


def _logged_sharpes(log_path: Path | None, symbol: str, split: str, version: str = "v1") -> list[float]:
    """Per-period Sharpe ratios of earlier logged trials (records that have one)."""
    out = []
    for r in _matching(_read_log(log_path), symbol, split, version):
        sr = r.get("sr_daily")
        if sr is not None and math.isfinite(sr):
            out.append(float(sr))
    return out


def trade_detail(trades: pd.DataFrame) -> dict:
    """Longs vs shorts and how far trades ran (MFE), from a backtest's trades."""
    out = {}
    for name in ("long", "short"):
        t = trades[trades["side"] == name] if len(trades) else trades
        out[f"{name}_trades"] = int(len(t))
        out[f"{name}_avg_r"] = float(t["r"].mean()) if len(t) else math.nan
        out[f"{name}_win_rate"] = float((t["r"] > 0).mean()) if len(t) else math.nan
    mfe = trades["mfe_r"] if len(trades) and "mfe_r" in trades else pd.Series(dtype=float)
    out["mfe_median"] = float(mfe.median()) if len(mfe) else math.nan
    out["reach_2r"] = float((mfe >= 2).mean()) if len(mfe) else math.nan
    out["reach_3r"] = float((mfe >= 3).mean()) if len(mfe) else math.nan
    wins = trades[trades["r"] > 0] if len(trades) else trades
    out["avg_win_r"] = float(wins["r"].mean()) if len(wins) else math.nan
    out["avg_loss_r"] = float(trades.loc[trades["r"] <= 0, "r"].mean()) if len(trades) and (trades["r"] <= 0).any() else math.nan
    # how much of the best open profit winners gave back before exiting
    out["winners_gave_back_r"] = float((wins["mfe_r"] - wins["r"]).median()) if len(wins) and "mfe_r" in wins else math.nan
    return out


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, timeout=5).stdout.strip()
    except Exception:
        return ""


def neighbour_stats(table: pd.DataFrame, grid: dict) -> pd.DataFrame:
    """Median return and share profitable among each row's grid neighbours.

    Neighbours share timeframe, risk and direction, and differ in exactly
    one parameter by one step of its grid values.
    """
    keys = [k for k, v in grid.items() if len(v) > 1]
    same = [c for c in ("symbol", "tf", "risk", "direction") if c in table]
    med, pos, cnt = [], [], []
    for _, row in table.iterrows():
        rets = []
        for k in keys:
            vals = list(grid[k])
            i = vals.index(row[f"p_{k}"])
            for j in (i - 1, i + 1):
                if 0 <= j < len(vals):
                    mask = table[f"p_{k}"] == vals[j]
                    for c in same:
                        mask &= table[c] == row[c]
                    for other in keys:
                        if other != k:
                            mask &= table[f"p_{other}"] == row[f"p_{other}"]
                    rets += table.loc[mask, "return"].tolist()
        cnt.append(len(rets))
        med.append(float(np.median(rets)) if rets else math.nan)
        pos.append(float(np.mean([r > 0 for r in rets])) if rets else math.nan)
    return pd.DataFrame({"neighbours": cnt, "neighbour_median_return": med,
                         "neighbours_profitable": pos}, index=table.index)


def symbol_summary(table: pd.DataFrame) -> pd.DataFrame:
    """One row per combination across symbols: does it work on most coins?

    A setting that only works on one coin is far more likely to be luck
    than one that is profitable on most of them.
    """
    if "symbol" not in table or table["symbol"].nunique() < 2:
        return pd.DataFrame()
    t = table.assign(_win=table["return"] > 0, _beat=table["return"] > table["buy_hold"],
                     _ret_dd=table["return"] / table["max_dd"].abs().replace(0, np.nan))
    g = t.groupby("combination", sort=False)
    out = pd.DataFrame({
        "symbols": g["symbol"].nunique(),
        "symbols_profitable": g["_win"].mean(),
        "median_return": g["return"].median(),
        "worst_return": g["return"].min(),
        "best_return": g["return"].max(),
        "median_max_dd": g["max_dd"].median(),
        "median_sharpe": g["sharpe_ann"].median() if "sharpe_ann" in t else np.nan,
        "worst_sharpe": g["sharpe_ann"].min() if "sharpe_ann" in t else np.nan,
        "median_ret_dd": g["_ret_dd"].median(),
        "trades": g["trades"].sum(),
        "median_random_better": g["random_better"].median(),
        "beat_buy_hold": g["_beat"].mean(),
    })
    return (out.sort_values(["symbols_profitable", "median_return"], ascending=False)
               .reset_index())


def btc_regime(version: str | None, trend_days: int = 200) -> pd.Series | None:
    """True on days when BTC's daily close (of the previous, closed day) was above its N-day average.

    Indexed by UTC day; ``None`` when BTCUSDT isn't in the reference set.
    Used to split results into bull (BTC above) and bear (below) markets.
    """
    from ..data.load import btc_daily_close
    try:
        c = btc_daily_close(version)
    except (FileNotFoundError, KeyError, ValueError):
        return None
    up = (c > c.rolling(trend_days).mean()).where(c.rolling(trend_days).count() == trend_days)
    # the regime on day D is known at its start only from day D-1's close
    return up.shift(1).rename("btc_bull")


def regime_detail(trades: pd.DataFrame, regime: pd.Series | None) -> dict:
    """Trades split by BTC regime at entry: count and average R for longs/shorts in bull/bear markets."""
    out = {}
    if regime is None or not len(trades):
        return out
    days = pd.DatetimeIndex(trades["entry_time"]).floor("D")
    state = regime.reindex(days).to_numpy()
    for side in ("long", "short"):
        for name, flag in (("bull", True), ("bear", False)):
            m = (trades["side"].to_numpy() == side) & (state == flag)
            r = trades["r"].to_numpy()[m]
            out[f"{side}_{name}_trades"] = int(m.sum())
            out[f"{side}_{name}_avg_r"] = float(r.mean()) if len(r) else math.nan
            out[f"{side}_{name}_sum_r"] = float(r.sum()) if len(r) else 0.0
    return out


def _run_unit(exp: Experiment, sym: str, tf: str, multi: bool, version: str, regime) -> dict:
    """Every combination on one symbol and timeframe. Returns rows etc., or {"skip": message}."""
    factory = _factory(exp.strategy)
    costs = PROFILES[exp.costs]
    combos = expand_grid(exp.grid)
    key = f"{sym} {tf}" if multi else tf
    try:
        if exp.split == "all":
            df = load_ohlcv(sym, tf, version=version)
            first = 0
        else:
            # indicators see earlier history; the evaluation covers only the split
            part = load_ohlcv(sym, tf, version=version, split=exp.split)
            df = load_ohlcv(sym, tf, version=version)
            df = df[df.index <= part.index[-1]]
            first = int(df.index.searchsorted(part.index[0]))
    except (FileNotFoundError, KeyError, ValueError) as e:
        if not multi:
            raise
        return {"skip": f"  {key}: skipped ({e})"}
    if exp.end:
        df = df[df.index < pd.Timestamp(exp.end, tz="UTC")]
    begin = max(first, exp.warmup)
    if exp.start:
        begin = max(begin, int(df.index.searchsorted(pd.Timestamp(exp.start, tz="UTC"))))
    if exp.warmup_days and len(df):
        begin = max(begin, int(df.index.searchsorted(df.index[0] + pd.Timedelta(days=exp.warmup_days))))
    if len(df) - begin <= exp.folds * 10:
        msg = f"Not enough {key} candles for warm-up and {exp.folds} folds ({max(len(df) - begin, 0)} to evaluate)"
        if not multi:
            raise ValueError(msg)
        return {"skip": f"  {msg}: skipped"}
    bounds = np.linspace(begin, len(df), exp.folds + 1).astype(int)
    start = df.index[bounds[0]]
    cache = FeatureCache(df, symbol=sym)
    bh = buy_and_hold(df, exp.budget, costs, start=start)
    bh_folds = [float(bh.iloc[bounds[k + 1] - 1 - bounds[0]] / bh.iloc[bounds[k] - bounds[0]] - 1)
                if k else float(bh.iloc[bounds[1] - 1 - bounds[0]] / exp.budget - 1)
                for k in range(exp.folds)]
    rows, fold_rows, equity, msgs = [], [], {}, []
    for params in combos:
        strat = factory(**params)
        sig = strat.signals(df, cache) if isinstance(strat, RuleStrategy) else strat.signals(df)
        pre = Precomputed(strat.name, sig)
        for risk_name, risk in exp.risks.items():
            risk = risk or getattr(strat, "default_risk", None) or Risk()
            for direction in exp.directions:
                base = exp.strategy if isinstance(exp.strategy, str) else strat.name
                args = ", ".join(f"{k}={v}" for k, v in params.items())
                combination = f"{tf} | {base}({args}) | {risk_name} | {direction}"
                label = f"{sym} | {combination}" if multi else combination
                full = run_backtest(df, pre, risk=risk, costs=costs, initial_cash=exp.budget,
                                    direction=direction, start=start)
                m = full.metrics
                daily = _daily_returns(full.equity)
                fr = []
                for k in range(exp.folds):
                    sub = df.iloc[: bounds[k + 1]]
                    fres = run_backtest(sub, pre, risk=risk, costs=costs, initial_cash=exp.budget,
                                        direction=direction, start=df.index[bounds[k]])
                    fm = fres.metrics
                    fr.append(fm["total_return"])
                    fold_rows.append({"label": label, "symbol": sym, "tf": tf, "fold": k + 1,
                                      "start": df.index[bounds[k]], "end": df.index[bounds[k + 1] - 1],
                                      "return": fm["total_return"], "trades": fm["trades"],
                                      "buy_hold": bh_folds[k]})
                rnd = (random_entry_benchmark(df, full, runs=exp.random_runs)
                       if exp.random_runs and m["trades"] else pd.DataFrame())
                rows.append({
                    "label": label, "combination": combination, "symbol": sym, "tf": tf,
                    "strategy": strat.name, "risk": risk_name,
                    "risk_detail": risk.describe(), "direction": direction,
                    **{f"p_{k}": v for k, v in params.items()},
                    "eval_start": start, "eval_end": df.index[-1],
                    "trades": m["trades"], "return": m["total_return"], "max_dd": m["max_drawdown"],
                    "win_rate": m["win_rate"], "avg_r": m["avg_r"], "profit_factor": m["profit_factor"],
                    "fees": m["fees"] + m["funding"], "exposure": m["exposure"],
                    "sharpe_ann": m["sharpe"], "sr_daily": sharpe(daily), "_daily": daily,
                    "random_better": (float((rnd["total_return"] >= m["total_return"]).mean())
                                      if len(rnd) else math.nan),
                    "random_median": float(rnd["total_return"].median()) if len(rnd) else math.nan,
                    "folds_profitable": int(sum(r > 0 for r in fr)), "fold_returns": fr,
                    "buy_hold": float(bh.iloc[-1] / exp.budget - 1),
                    **trade_detail(full.trades),
                    **regime_detail(full.trades, regime),
                })
                # daily points are plenty for the chart, and keep results small across processes
                equity[label] = full.equity.resample("1D").last().dropna()
        msgs.append(f"  {key} {strat.name} {params or ''}: done")
    # walk-forward selection: pick the best on earlier folds, trade it in the next
    chain, picks = 1.0, []
    for k in range(1, exp.folds):
        best = max(rows, key=lambda r: np.mean(r["fold_returns"][:k]))
        chain *= 1 + best["fold_returns"][k]
        picks.append(best["label"])
    bh_chain = float(np.prod([1 + x for x in bh_folds[1:]]) - 1)
    med_chain = float(np.median([np.prod([1 + x for x in r["fold_returns"][1:]]) - 1 for r in rows]))
    wf = {"symbol": sym, "tf": tf, "walk_forward_return": chain - 1, "buy_hold_same_folds": bh_chain,
          "median_combo_same_folds": med_chain, "picks": picks}
    return {"key": key, "rows": rows, "folds": fold_rows, "equity": equity,
            "buy_hold": bh.resample("1D").last().dropna(), "walk_forward": wf, "msgs": msgs}


def _unit_worker(source, sym, tf, multi, version, regime):
    """Process-pool entry point: rebuild the experiment from its file, then run one unit."""
    import runpy

    path, overrides = source
    exp = runpy.run_path(str(path))["EXPERIMENT"]
    for k, v in overrides.items():
        setattr(exp, k, v)
    return _run_unit(exp, sym, tf, multi, version, regime)


def run_experiment(exp: Experiment, log_path: Path | None = DEFAULT_LOG,
                   progress: Callable[[str], None] | None = print, jobs: int = 1,
                   source: tuple | None = None) -> ExperimentResult:
    """Run every combination of ``exp``.

    ``jobs`` > 1 runs symbols/timeframes in parallel processes. A strategy
    given by library name runs as is; one defined in an experiment file needs
    ``source=(path to the file, {field: override})`` so each process can
    rebuild it (``scripts/run_experiment.py`` does this).
    """
    say = progress or (lambda *_: None)
    from ..data import timeframe_delta
    for tf in exp.timeframes:
        try:
            timeframe_delta(tf)
        except (ValueError, KeyError) as e:
            raise ValueError(f"Unknown timeframe {tf!r} ({e}). In PowerShell an unquoted 1d turns into the "
                             f"number 1: quote the list, e.g. --timeframes \"4h,1d\"") from e
    symbols = exp.symbol_list()
    multi = len(symbols) > 1
    version = exp.version or default_version()
    regime = btc_regime(version)
    units = list(itertools.product(symbols, exp.timeframes))

    results = []
    if jobs > 1 and len(units) > 1:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor, as_completed
        if source is None and not isinstance(exp.strategy, str):
            raise ValueError("Parallel runs need the experiment file (source=...) for a strategy defined there")
        src = source or None
        # "spawn" everywhere: what Windows always uses, and safe on Linux/macOS too
        with ProcessPoolExecutor(max_workers=min(jobs, len(units)),
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            futs = {}
            for sym, tf in units:
                if src:
                    f = pool.submit(_unit_worker, src, sym, tf, multi, version, regime)
                else:
                    f = pool.submit(_run_unit, exp, sym, tf, multi, version, regime)
                futs[f] = (sym, tf)
            done = {}
            for f in as_completed(futs):
                res = f.result()
                for m in ([res["skip"]] if "skip" in res else res["msgs"]):
                    say(m)
                done[futs[f]] = res
        results = [done[u] for u in units]          # keep a fixed order, whatever finished first
    else:
        for sym, tf in units:
            res = _run_unit(exp, sym, tf, multi, version, regime)
            for m in ([res["skip"]] if "skip" in res else res["msgs"]):
                say(m)
            results.append(res)

    rows, fold_rows, equity, buy_hold, wf_rows = [], [], {}, {}, []
    for res in results:
        if "skip" in res:
            continue
        rows += res["rows"]
        fold_rows += res["folds"]
        equity.update(res["equity"])
        buy_hold[res["key"]] = res["buy_hold"]
        wf_rows.append(res["walk_forward"])

    if not rows:
        raise ValueError(f"No data to test: {symbols} {exp.timeframes} ({exp.split})")
    table = pd.DataFrame(rows)
    prior = sum(_count_logged(log_path, s, exp.split, version) for s in symbols)
    n_total = prior + len(table)
    # Variance of Sharpe across ALL trials (earlier logged ones and this run), so the
    # deflation doesn't depend on how similar this run's combinations happen to be.
    srs = ([x for s in symbols for x in _logged_sharpes(log_path, s, exp.split, version)]
           + table["sr_daily"].dropna().tolist())
    sr_var = float(np.var(srs, ddof=1)) if len(srs) > 1 else 0.0
    defl = [deflated_sharpe(d, n_trials=n_total, sr_variance=sr_var) for d in table["_daily"]]
    table["psr"] = [d["psr"] for d in defl]
    table["dsr"] = [d["dsr"] for d in defl]
    table = pd.concat([table, neighbour_stats(table, exp.grid)], axis=1)
    table = table.sort_values(["dsr", "return"], ascending=False, na_position="last").reset_index(drop=True)

    if log_path is not None:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        commit = _git_commit()
        with open(log_path, "a", encoding="utf-8") as f:
            for r in table.to_dict("records"):
                rec = {"time": now, "commit": commit, "experiment": exp.name, "symbol": r["symbol"], "version": version,
                       "split": exp.split, "label": r["label"], "tf": r["tf"], "strategy": r["strategy"],
                       "params": {k[2:]: v for k, v in r.items() if k.startswith("p_")},
                       "risk": r["risk_detail"], "direction": r["direction"], "trades": r["trades"],
                       "return": r["return"], "max_dd": r["max_dd"], "sr_daily": r["sr_daily"],
                       "dsr": r["dsr"], "random_better": r["random_better"],
                       "folds_profitable": r["folds_profitable"], "n_trials_total": n_total}
                f.write(json.dumps(rec, default=float) + "\n")

    return ExperimentResult(exp, table.drop(columns=["_daily"]), pd.DataFrame(fold_rows),
                            pd.DataFrame(wf_rows), equity, buy_hold, n_total, symbol_summary(table))
