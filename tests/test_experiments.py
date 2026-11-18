import json

import numpy as np
import pandas as pd
import pytest

from baat.backtest import Risk
from baat.experiments import Experiment, expand_grid, run_experiment
from baat.experiments.runner import Precomputed, neighbour_stats
from tests.test_reference import pytestmark  # noqa: F401  (uses the reference data)


def test_expand_grid():
    assert expand_grid({}) == [{}]
    g = expand_grid({"a": [1, 2], "b": ["x"]})
    assert g == [{"a": 1, "b": "x"}, {"a": 2, "b": "x"}]


def test_neighbour_stats():
    t = pd.DataFrame({"tf": "4h", "risk": "r", "direction": "long", "p_n": [10, 20, 30],
                      "return": [0.1, -0.2, 0.3]})
    ns = neighbour_stats(t, {"n": [10, 20, 30]})
    assert list(ns["neighbours"]) == [1, 2, 1]
    assert ns["neighbour_median_return"].iloc[1] == pytest.approx(0.2)
    assert ns["neighbours_profitable"].iloc[0] == 0.0


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    log = tmp_path_factory.mktemp("log") / "trials.jsonl"
    log.write_text(json.dumps({"symbol": "BTCUSDT", "split": "train"}) + "\n" * 1)
    exp = Experiment(name="t", strategy="donchian_breakout", grid={"entry": [20, 40], "exit": [10]},
                     timeframes=["4h"], directions=["long", "both"], folds=3, random_runs=3)
    return run_experiment(exp, log_path=log, progress=None), log


def test_runner_table(result):
    res, _ = result
    t = res.table
    assert len(t) == 4
    assert set(t["direction"]) == {"long", "both"}
    assert t["dsr"].is_monotonic_decreasing or t["dsr"].isna().any()
    assert (t["folds_profitable"] <= 3).all()
    assert t["fold_returns"].map(len).eq(3).all()
    assert res.n_trials_total == 1 + 4          # one prior logged trial + this run


def test_fold_windows_cover_evaluation_period(result):
    res, _ = result
    f = res.folds[res.folds["label"] == res.table["label"].iloc[0]].sort_values("fold")
    assert list(f["fold"]) == [1, 2, 3]
    assert (f["start"].iloc[1:].to_numpy() > f["end"].iloc[:-1].to_numpy()).all()


def test_full_run_matches_backtest(result):
    from baat.backtest import run_backtest
    from baat.data import load_ohlcv
    from baat.signals import LIBRARY
    res, _ = result
    row = res.table[res.table["label"] == "4h | donchian_breakout(entry=20, exit=10) | default | long"].iloc[0]
    df = load_ohlcv("BTCUSDT", "4h", split="train")
    s = LIBRARY["donchian_breakout"](entry=20, exit=10)
    direct = run_backtest(df, s, risk=s.default_risk, start=df.index[200], direction="long")
    assert row["return"] == pytest.approx(direct.metrics["total_return"])


def test_trials_are_logged(result):
    res, log = result
    lines = [json.loads(l) for l in log.read_text().splitlines() if l.strip()]
    assert len(lines) == 1 + 4
    assert lines[-1]["n_trials_total"] == 5 and lines[-1]["experiment"] == "t"


def test_walk_forward_summary(result):
    res, _ = result
    w = res.walk_forward.iloc[0]
    assert len(w["picks"]) == 2 and np.isfinite(w["walk_forward_return"])


def test_precomputed_slices():
    idx = pd.date_range("2025-01-01", periods=5, freq="1h", tz="UTC")
    sig = pd.DataFrame({"x": range(5)}, index=idx)
    df = pd.DataFrame(index=idx[:3])
    assert list(Precomputed("p", sig).signals(df)["x"]) == [0, 1, 2]


def test_seed_record_counts_as_many_trials(tmp_path):
    from baat.experiments.runner import _count_logged
    log = tmp_path / "t.jsonl"
    log.write_text(json.dumps({"symbol": "BTCUSDT", "split": "train", "count": 74}) + "\n"
                   + json.dumps({"symbol": "BTCUSDT", "split": "train"}) + "\n"
                   + json.dumps({"symbol": "BTCUSDT", "split": "holdout"}) + "\n")
    assert _count_logged(log, "BTCUSDT", "train") == 75


def test_sharpe_variance_pools_logged_trials(tmp_path):
    from baat.experiments.runner import _logged_sharpes
    log = tmp_path / "t.jsonl"
    log.write_text(json.dumps({"symbol": "BTCUSDT", "split": "train", "count": 74}) + "\n"
                   + json.dumps({"symbol": "BTCUSDT", "split": "train", "sr_daily": 0.05}) + "\n"
                   + json.dumps({"symbol": "BTCUSDT", "split": "train", "sr_daily": float("nan")}) + "\n"
                   + json.dumps({"symbol": "ETHUSDT", "split": "train", "sr_daily": 0.9}) + "\n")
    assert _logged_sharpes(log, "BTCUSDT", "train") == [0.05]
