import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from baat.data.reference import write_reference
from baat.experiments import Experiment, run_experiment
from baat.experiments.runner import regime_detail
from baat.signals import LIBRARY
from baat.signals.library import FINALIST_SYSTEMS
from tests.conftest import make_candles


@pytest.fixture(scope="module")
def refset(tmp_path_factory):
    """A small reference set: BTC (for the regime) and two more coins, 1h base, about 15 months."""
    root = tmp_path_factory.mktemp("data")
    frames = {s: make_candles(n=24 * 460, freq="1h", seed=i + 20, start="2021-01-01")
              for i, s in enumerate(["BTCUSDT", "AAAUSDT", "BBBUSDT"])}
    write_reference(frames, "vt", {"train": ("2021-01-01", "2022-04-06")}, timeframes=("1h", "4h", "1d"),
                    base_timeframe="1h", local_only=True, root=root, log=lambda *_: None)
    return root


def test_regime_detail():
    idx = pd.date_range("2022-01-01", periods=4, freq="D", tz="UTC")
    regime = pd.Series([True, True, False, np.nan], index=idx)
    trades = pd.DataFrame({"entry_time": idx[[0, 1, 2, 3]] + pd.Timedelta(hours=5),
                           "side": ["long", "short", "long", "long"], "r": [2.0, -1.0, -0.5, 9.0]})
    d = regime_detail(trades, regime)
    assert d["long_bull_trades"] == 1 and d["long_bull_avg_r"] == 2.0
    assert d["short_bull_trades"] == 1 and d["long_bear_trades"] == 1 and d["long_bear_avg_r"] == -0.5
    assert d["short_bear_trades"] == 0                               # the unknown-regime trade is left out


def test_windows_parallel_and_regime(refset, monkeypatch):
    monkeypatch.setenv("BAAT_DATA_DIR", str(refset))
    base = dict(name="w", strategy="trend_finalist", grid={"system": ["ema100", "donchian"]}, version="vt",
                symbols=["AAAUSDT", "BBBUSDT"], timeframes=["4h"], directions=["both"], folds=2, warmup=50,
                random_runs=0)
    seq = run_experiment(Experiment(**base, warmup_days=60), log_path=None, progress=None)
    par = run_experiment(Experiment(**base, warmup_days=60), log_path=None, progress=None, jobs=2)
    cols = ["label", "return", "trades", "sharpe_ann"]
    pd.testing.assert_frame_equal(seq.table[cols].sort_values("label").reset_index(drop=True),
                                  par.table[cols].sort_values("label").reset_index(drop=True))
    first = pd.Timestamp("2021-01-01", tz="UTC")
    assert (seq.table["eval_start"] >= first + pd.Timedelta(days=60)).all()
    assert "long_bull_trades" in seq.table           # BTC is in the set, so the regime split is there
    win = run_experiment(Experiment(**base, start="2021-09-01", end="2022-01-01"), log_path=None, progress=None)
    assert (win.table["eval_start"] >= pd.Timestamp("2021-09-01", tz="UTC")).all()
    assert (win.table["eval_end"] < pd.Timestamp("2022-01-01", tz="UTC")).all()


def test_parallel_needs_a_source_for_file_strategies():
    exp = Experiment(name="x", strategy=lambda: None, symbols=["A", "B"])
    with pytest.raises(ValueError, match="source"):
        run_experiment(exp, log_path=None, progress=None, jobs=2)


@pytest.mark.parametrize("system", FINALIST_SYSTEMS)
def test_trend_finalist_systems(system):
    df = make_candles(n=6 * 400, freq="4h", seed=3)
    s = LIBRARY["trend_finalist"](system=system, trend_ma=50, k_atr=2.0)
    sig = s.signals(df)
    assert sig["short_entry"].any() == (system == "ema100_pshort") or not sig["short_entry"].any()
    if system != "ema100_pshort":
        assert not sig["short_entry"].any()
    if system in ("ema100_conf", "ema100_ma200"):
        plain = LIBRARY["trend_finalist"](system="ema100").signals(df)
        assert (sig["long_entry"] <= plain["long_entry"]).all()     # filters only remove entries
    pos = len(df) - 300
    scrambled = df.copy()
    scrambled.iloc[pos + 1:, :4] = scrambled.iloc[pos + 1:, :4].to_numpy()[::-1]
    pd.testing.assert_frame_equal(sig.iloc[: pos + 1], s.signals(scrambled).iloc[: pos + 1])


def test_hybrid_longs_are_channel_longs_and_shorts_are_pattern_shorts():
    df = make_candles(n=24 * 4 * 120, freq="15min", seed=8)
    kw = dict(trend_ma=20, min_categories=2, k_atr=2.0)
    hyb = LIBRARY["pattern_trend"](entry="hybrid", **kw).signals(df)
    ch = LIBRARY["pattern_trend"](entry="channel", **kw).signals(df)
    pt = LIBRARY["pattern_trend"](entry="pattern", **kw).signals(df)
    pd.testing.assert_series_equal(hyb["long_entry"], ch["long_entry"])
    pd.testing.assert_series_equal(hyb["short_entry"], pt["short_entry"])


def test_summarize_combines_files(tmp_path):
    rows = lambda combo, rets: pd.DataFrame({"label": [f"{s} | {combo}" for s in "XY"], "combination": combo,
                                              "symbol": list("XY"), "return": rets, "max_dd": [-0.1, -0.2],
                                              "trades": [3, 4], "random_better": 0.0, "buy_hold": 0.0,
                                              "sharpe_ann": [1.0, 2.0]})
    rows("4h | a", [0.1, 0.2]).to_csv(tmp_path / "one-20260101-000000.csv", index=False)
    rows("15m | b", [0.3, -0.1]).to_csv(tmp_path / "two-20260101-000000.csv", index=False)
    out = subprocess.run([sys.executable, "scripts/summarize_experiment.py", "one", "two", "--dir", str(tmp_path)],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "4h | a" in out.stdout and "15m | b" in out.stdout


def test_summarize_regime_table(tmp_path):
    t = pd.DataFrame({"label": ["X | a", "Y | a"], "combination": "4h | a", "symbol": ["X", "Y"],
                      "return": [0.1, 0.2], "max_dd": [-0.1, -0.2], "trades": [5, 6], "random_better": 0.0,
                      "buy_hold": 0.0, "sharpe_ann": [1.0, 2.0]})
    for side in ("long", "short"):
        for reg in ("bull", "bear"):
            t[f"{side}_{reg}_trades"] = [2, 0] if side == "short" else [3, 1]
            t[f"{side}_{reg}_sum_r"] = [1.0, 0.0] if side == "short" else [1.5, -0.5]
    t.to_csv(tmp_path / "one-20260101-000000.csv", index=False)
    out = subprocess.run([sys.executable, "scripts/summarize_experiment.py", "one", "--dir", str(tmp_path), "--regime"],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "4, +0.25R, 1/2 coins +" in out.stdout and "2, +0.50R, 1/1 coins +" in out.stdout


def test_summarize_last_n(tmp_path):
    base = dict(combination="4h | a", max_dd=-0.1, trades=3, random_better=0.0, buy_hold=0.0, sharpe_ann=1.0)
    pd.DataFrame([{**base, "label": "X | 4h | a", "symbol": "X", "return": 0.1}]).to_csv(
        tmp_path / "exp-20260101-000000.csv", index=False)
    pd.DataFrame([{**base, "label": "Y | 4h | a", "symbol": "Y", "return": 0.2}]).to_csv(
        tmp_path / "exp-20260102-000000.csv", index=False)
    run = lambda *a: subprocess.run([sys.executable, "scripts/summarize_experiment.py", "exp", "--dir", str(tmp_path),
                                     *a], capture_output=True, text=True)
    assert "Only one coin" in run().stderr                     # newest file alone has one coin
    out = run("--last", "2")
    assert out.returncode == 0 and "2/2" in out.stdout
