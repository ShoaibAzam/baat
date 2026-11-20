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
  symbol/split, not just this run;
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
    folds: int = 4
    warmup: int = 200                 # candles before the evaluation starts (indicator warm-up)
    random_runs: int = 30
    costs: str = "binance_usdm"
    budget: float = 10_000.0
    notes: str = ""


@dataclass
class ExperimentResult:
    experiment: Experiment
    table: pd.DataFrame               # one row per combination, ranked
    folds: pd.DataFrame               # one row per combination per fold
    walk_forward: pd.DataFrame        # one row per timeframe
    equity: dict                      # label -> equity Series (full period)
    buy_hold: dict                    # timeframe -> buy-and-hold equity Series
    n_trials_total: int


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
    return equity.resample("1D").last().pct_change().dropna()


def _count_logged(log_path: Path | None, symbol: str, split: str) -> int:
    if log_path is None or not Path(log_path).exists():
        return 0
    n = 0
    with open(log_path, encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("symbol") == symbol and rec.get("split") == split:
                n += int(rec.get("count", 1))   # a record may stand for several earlier trials
    return n


def _logged_sharpes(log_path: Path | None, symbol: str, split: str) -> list[float]:
    """Per-period Sharpe ratios of earlier logged trials (records that have one)."""
    if log_path is None or not Path(log_path).exists():
        return []
    out = []
    with open(log_path, encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            sr = rec.get("sr_daily")
            if rec.get("symbol") == symbol and rec.get("split") == split and sr is not None \
                    and math.isfinite(sr):
                out.append(float(sr))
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
    med, pos, cnt = [], [], []
    for _, row in table.iterrows():
        rets = []
        for k in keys:
            vals = list(grid[k])
            i = vals.index(row[f"p_{k}"])
            for j in (i - 1, i + 1):
                if 0 <= j < len(vals):
                    mask = ((table["tf"] == row["tf"]) & (table["risk"] == row["risk"])
                            & (table["direction"] == row["direction"]) & (table[f"p_{k}"] == vals[j]))
                    for other in keys:
                        if other != k:
                            mask &= table[f"p_{other}"] == row[f"p_{other}"]
                    rets += table.loc[mask, "return"].tolist()
        cnt.append(len(rets))
        med.append(float(np.median(rets)) if rets else math.nan)
        pos.append(float(np.mean([r > 0 for r in rets])) if rets else math.nan)
    return pd.DataFrame({"neighbours": cnt, "neighbour_median_return": med,
                         "neighbours_profitable": pos}, index=table.index)


def run_experiment(exp: Experiment, log_path: Path | None = DEFAULT_LOG,
                   progress: Callable[[str], None] | None = print) -> ExperimentResult:
    say = progress or (lambda *_: None)
    factory = _factory(exp.strategy)
    costs = PROFILES[exp.costs]
    combos = expand_grid(exp.grid)
    rows, fold_rows, equity, buy_hold, wf_rows = [], [], {}, {}, []

    for tf in exp.timeframes:
        df = load_ohlcv(exp.symbol, tf, split=None if exp.split == "all" else exp.split)
        if len(df) <= exp.warmup + exp.folds * 10:
            raise ValueError(f"Not enough {tf} candles for warm-up and {exp.folds} folds")
        bounds = np.linspace(exp.warmup, len(df), exp.folds + 1).astype(int)
        start = df.index[bounds[0]]
        cache = FeatureCache(df)
        bh = buy_and_hold(df, exp.budget, costs, start=start)
        buy_hold[tf] = bh
        bh_folds = [float(bh.iloc[bounds[k + 1] - 1 - bounds[0]] / bh.iloc[bounds[k] - bounds[0]] - 1)
                    if k else float(bh.iloc[bounds[1] - 1 - bounds[0]] / exp.budget - 1)
                    for k in range(exp.folds)]
        tf_rows = []

        for params in combos:
            strat = factory(**params)
            sig = strat.signals(df, cache) if isinstance(strat, RuleStrategy) else strat.signals(df)
            pre = Precomputed(strat.name, sig)
            for risk_name, risk in exp.risks.items():
                risk = risk or getattr(strat, "default_risk", None) or Risk()
                for direction in exp.directions:
                    base = exp.strategy if isinstance(exp.strategy, str) else strat.name
                    args = ", ".join(f"{k}={v}" for k, v in params.items())
                    label = f"{tf} | {base}({args}) | {risk_name} | {direction}"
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
                        fold_rows.append({"label": label, "tf": tf, "fold": k + 1,
                                          "start": df.index[bounds[k]], "end": df.index[bounds[k + 1] - 1],
                                          "return": fm["total_return"], "trades": fm["trades"],
                                          "buy_hold": bh_folds[k]})
                    rnd = (random_entry_benchmark(df, full, runs=exp.random_runs)
                           if exp.random_runs and m["trades"] else pd.DataFrame())
                    row = {
                        "label": label, "tf": tf, "strategy": strat.name, "risk": risk_name,
                        "risk_detail": risk.describe(), "direction": direction,
                        **{f"p_{k}": v for k, v in params.items()},
                        "trades": m["trades"], "return": m["total_return"], "max_dd": m["max_drawdown"],
                        "win_rate": m["win_rate"], "avg_r": m["avg_r"], "profit_factor": m["profit_factor"],
                        "fees": m["fees"] + m["funding"], "exposure": m["exposure"],
                        "sharpe_ann": m["sharpe"], "sr_daily": sharpe(daily), "_daily": daily,
                        "random_better": (float((rnd["total_return"] >= m["total_return"]).mean())
                                          if len(rnd) else math.nan),
                        "random_median": float(rnd["total_return"].median()) if len(rnd) else math.nan,
                        "folds_profitable": int(sum(r > 0 for r in fr)), "fold_returns": fr,
                        "buy_hold": float(bh.iloc[-1] / exp.budget - 1),
                    }
                    rows.append(row)
                    tf_rows.append(row)
                    equity[label] = full.equity
            say(f"  {tf} {strat.name} {params or ''}: done")

        # walk-forward selection: pick the best on earlier folds, trade it in the next
        chain, picks = 1.0, []
        for k in range(1, exp.folds):
            best = max(tf_rows, key=lambda r: np.mean(r["fold_returns"][:k]))
            chain *= 1 + best["fold_returns"][k]
            picks.append(best["label"])
        bh_chain = float(np.prod([1 + x for x in bh_folds[1:]]) - 1)
        med_chain = float(np.median([np.prod([1 + x for x in r["fold_returns"][1:]]) - 1 for r in tf_rows]))
        wf_rows.append({"tf": tf, "walk_forward_return": chain - 1, "buy_hold_same_folds": bh_chain,
                        "median_combo_same_folds": med_chain, "picks": picks})

    table = pd.DataFrame(rows)
    prior = _count_logged(log_path, exp.symbol, exp.split)
    n_total = prior + len(table)
    # Variance of Sharpe across ALL trials (earlier logged ones and this run), so the
    # deflation doesn't depend on how similar this run's combinations happen to be.
    srs = _logged_sharpes(log_path, exp.symbol, exp.split) + table["sr_daily"].dropna().tolist()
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
                rec = {"time": now, "commit": commit, "experiment": exp.name, "symbol": exp.symbol,
                       "split": exp.split, "label": r["label"], "tf": r["tf"], "strategy": r["strategy"],
                       "params": {k[2:]: v for k, v in r.items() if k.startswith("p_")},
                       "risk": r["risk_detail"], "direction": r["direction"], "trades": r["trades"],
                       "return": r["return"], "max_dd": r["max_dd"], "sr_daily": r["sr_daily"],
                       "dsr": r["dsr"], "random_better": r["random_better"],
                       "folds_profitable": r["folds_profitable"], "n_trials_total": n_total}
                f.write(json.dumps(rec, default=float) + "\n")

    return ExperimentResult(exp, table.drop(columns=["_daily"]), pd.DataFrame(fold_rows),
                            pd.DataFrame(wf_rows), equity, buy_hold, n_total)
