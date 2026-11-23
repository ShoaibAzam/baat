import json

import numpy as np
import pandas as pd
import pytest

from baat.experiments.entry_edge import entry_positions, forward_moves, parse_horizon, run_entry_edge
from baat.experiments.runner import _count_logged, trade_detail
from baat.signals import Feature, RuleStrategy
from tests.conftest import make_candles


def test_parse_horizon():
    assert parse_horizon("1d", "15m") == 96 and parse_horizon("1w", "4h") == 42 and parse_horizon("12", "1h") == 12
    with pytest.raises(ValueError):
        parse_horizon("5m", "1h")


def test_entry_positions_rising_edges_and_cooldown():
    s = pd.Series([0, 1, 1, 0, 1, 0, 0, 0, 1, 1], dtype=bool)
    assert list(entry_positions(s, 1)) == [1, 4, 8]
    assert list(entry_positions(s, 5)) == [1, 8]


def test_forward_moves():
    df = pd.DataFrame({"open": [100.0, 101, 102, 110, 90, 95]})
    ret, mv = forward_moves(df, np.array([0, 1]), np.array([1, -1]), [2], 0.001, np.array([2.0, 2.0]))
    # long from open[1]=101 to open[3]=110; short from open[2]=102 to open[4]=90
    assert ret[0, 0] == pytest.approx(9 / 101 - 0.001) and mv[0, 0] == pytest.approx(4.5)
    assert ret[1, 0] == pytest.approx(12 / 102 - 0.001) and mv[1, 0] == pytest.approx(6.0)


def frames(n=6000, seeds=(1, 2)):
    return {f"S{s}USDT": make_candles(n=n, freq="1h", seed=s) for s in seeds}


def test_cheating_strategy_shows_an_edge_and_random_does_not():
    future_up = Feature(lambda c: c.column("open").shift(-25) > c.column("open").shift(-1) * 1.01, "peek")
    cheat = lambda: RuleStrategy(long_entry=future_up > 0.5, name="cheat")
    res = run_entry_edge(frames(), cheat, ["1d"], "1h", trend_ma=20, runs=100, progress=None)
    row = res.pooled.set_index("group").loc["long"]
    assert row["mean_1d"] > 0.01 and row["random_ge_1d"] == 0
    rng = np.random.default_rng(3)
    coin = Feature(lambda c: pd.Series(rng.random(len(c.df)), index=c.df.index), "coin")
    rand = lambda: RuleStrategy(long_entry=coin > 0.97, short_entry=coin < 0.03, name="rand")
    res = run_entry_edge(frames(), rand, ["1d"], "1h", trend_ma=20, runs=200, progress=None)
    assert 0.02 < res.pooled.set_index("group").loc["all", "random_ge_1d"] < 0.98
    assert set(res.per_symbol["symbol"]) == {"S1USDT", "S2USDT"}


def test_windows_keep_whole_forward_window_inside():
    fr = frames(seeds=(4,))
    sym, df = next(iter(fr.items()))
    a, b = df.index[2000], df.index[4000]
    rng = np.random.default_rng(5)
    coin = Feature(lambda c: pd.Series(rng.random(len(c.df)), index=c.df.index), "coin")
    res = run_entry_edge(fr, lambda: RuleStrategy(long_entry=coin > 0.95, name="r"), ["1d"], "1h", trend_ma=20,
                         runs=10, windows={sym: (a, b)}, progress=None)
    t = res.events["signal_time"]
    assert t.min() >= a and t.max() + pd.Timedelta(hours=26) <= b


def test_trials_are_counted_per_data_version(tmp_path):
    log = tmp_path / "t.jsonl"
    recs = [{"time": "A", "symbol": "BTCUSDT", "split": "train"}] * 3                 # old v1 run
    recs += [{"time": "B", "symbol": s, "split": "train"} for s in ("BTCUSDT", "ETHUSDT")]  # old v2 run
    recs += [{"time": "C", "symbol": "BTCUSDT", "split": "train", "version": "v2"}]
    log.write_text("".join(json.dumps(r) + "\n" for r in recs))
    assert _count_logged(log, "BTCUSDT", "train", "v1") == 3
    assert _count_logged(log, "BTCUSDT", "train", "v2") == 2
    assert _count_logged(log, "ETHUSDT", "train", "v2") == 1


def test_trade_detail():
    t = pd.DataFrame({"side": ["long", "long", "short"], "r": [2.0, -1.0, 0.5], "mfe_r": [3.5, 0.2, 1.0]})
    d = trade_detail(t)
    assert d["long_trades"] == 2 and d["long_avg_r"] == pytest.approx(0.5) and d["short_avg_r"] == 0.5
    assert d["reach_3r"] == pytest.approx(1 / 3) and d["winners_gave_back_r"] == pytest.approx(1.0)
    assert d["avg_loss_r"] == -1.0


def test_default_cooldown_is_four_hours():
    from baat.experiments.entry_edge import _candles_in
    assert _candles_in("4h", "15m") == 16 and _candles_in("4h", "4h") == 1 and _candles_in("4h", "1d") == 0


def test_runner_rejects_unit_less_timeframes():
    from baat.experiments import Experiment, run_experiment
    with pytest.raises(ValueError, match="quote the list"):
        run_experiment(Experiment(name="x", strategy="donchian_breakout", timeframes=["4h", "1"]), log_path=None,
                       progress=None)
