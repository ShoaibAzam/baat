"""Hugging Face klines dataset: reading, missing order-flow columns, multi-symbol reference sets."""

import json

import numpy as np
import pandas as pd
import pytest

from baat.data import load_ohlcv, verify_reference
from baat.data.hf import hf_file, hf_pair, read_hf_parquet
from baat.data.reference import read_manifest, write_reference
from tests.conftest import make_candles

OHLCV_ONLY = ["open", "high", "low", "close", "volume"]


def hf_style(n=3000, freq="1min", seed=1, start="2024-01-01"):
    """A frame shaped like the dataset's files: a 'date' column and OHLCV only."""
    m = make_candles(n=n, freq=freq, seed=seed, start=start)[OHLCV_ONLY]
    return m.reset_index().rename(columns={"open_time": "date"})


def test_pair_names_and_paths():
    assert hf_pair("BTCUSDT", "spot") == "BTC_USDT" and hf_pair("BTCUSDT", "futures") == "BTC_USDT_USDT"
    assert hf_file("ETHUSDT", "futures", "1m") == "futures/1m/ETH_USDT_USDT.parquet"
    assert hf_file("BTCUSDT", "futures", "8h", "funding_rate") == "futures/8h/BTC_USDT_USDT-funding_rate.parquet"
    with pytest.raises(ValueError):
        hf_pair("ETHBTC", "spot")


def test_read_hf_parquet(tmp_path):
    raw = hf_style(n=50)
    raw = pd.concat([raw.iloc[30:], raw.iloc[:30], raw.iloc[:2]])          # unsorted, with duplicates
    raw["date"] = raw["date"].dt.tz_localize(None)                          # naive timestamps (UTC)
    p = tmp_path / "x.parquet"
    raw.to_parquet(p)
    df = read_hf_parquet(p)
    assert len(df) == 50 and df.index.is_monotonic_increasing and str(df.index.tz) == "UTC"
    assert list(df.columns) == OHLCV_ONLY and df.index.name == "open_time"


def test_everything_runs_without_taker_columns():
    """The dataset has no taker volume: order-flow indicators give NaN, nothing crashes."""
    from baat.indicators import available, compute
    from baat.signals import LIBRARY
    df = make_candles(n=1500, freq="1h", seed=4)[OHLCV_ONLY]
    small = {"sr_nearest": {"lookback": 200}, "sr_events": {"lookback": 200},
             "confluence_zones": {"lookback": 200, "round_step": 5.0}}
    for name in available():
        compute(df, name, **small.get(name, {}))                              # must not raise
    assert compute(df, "taker_buy_ratio").iloc[:, 0].isna().all()
    assert compute(df, "cvd")["cvd"].isna().all()
    for name, factory in LIBRARY.items():
        kw = {"lookback": 200} if name.startswith("sr_") else {}
        sig = factory(**kw).signals(df)
        assert sig.index.equals(df.index)


def test_write_reference_multi_symbol_and_custom_splits(tmp_path, monkeypatch):
    monkeypatch.setenv("BAAT_DATA_DIR", str(tmp_path))
    frames = {"AAAUSDT": read_hf_frame(tmp_path, 1), "BBBUSDT": read_hf_frame(tmp_path, 2)}
    gap = frames["BBBUSDT"].drop(frames["BBBUSDT"].index[1000:1100])
    frames["BBBUSDT"] = gap
    splits = {"train": ("2024-01-01", "2024-01-02 12:00"), "holdout": ("2024-01-02 12:00", "2024-01-03 02:00")}
    m = write_reference(frames, "v9", splits, timeframes=("1m", "1h", "4h"), local_only=True, allow_gaps=True,
                        source="test", log=lambda *_: None)
    assert m["symbols"] == ["AAAUSDT", "BBBUSDT"] and m["gaps"]["BBBUSDT"]["missing_candles"] == 100
    assert (tmp_path / "reference" / "v9" / ".gitignore").exists()
    verify_reference("v9")
    monkeypatch.setenv("BAAT_REFERENCE_VERSION", "v9")
    a = load_ohlcv("AAAUSDT", "1h", split="train")
    b = load_ohlcv("BBBUSDT", "15m")                         # not stored: resampled from 1m
    assert a.index.max() < pd.Timestamp("2024-01-02 12:00", tz="UTC") and len(b) > 0
    with pytest.raises(FileExistsError):
        write_reference(frames, "v9", splits, log=lambda *_: None)


def read_hf_frame(tmp_path, seed):
    p = tmp_path / f"f{seed}.parquet"
    hf_style(n=3000, seed=seed).to_parquet(p)
    return read_hf_parquet(p)


def test_multi_symbol_experiment(tmp_path, monkeypatch):
    from baat.experiments import Experiment, run_experiment
    monkeypatch.setenv("BAAT_DATA_DIR", str(tmp_path))
    frames = {}
    for i, sym in enumerate(["AAAUSDT", "BBBUSDT", "CCCUSDT"]):
        p = tmp_path / f"{sym}.parquet"
        hf_style(n=1500 if sym != "CCCUSDT" else 60, freq="1h", seed=i + 3).to_parquet(p)
        frames[sym] = read_hf_parquet(p)
    write_reference(frames, "v8", {"train": ("2024-01-01", "2024-04-01")}, timeframes=("1h", "4h"),
                    base_timeframe="1h", local_only=True, log=lambda *_: None)
    log = tmp_path / "trials.jsonl"
    exp = Experiment(name="m", strategy="donchian_breakout", grid={"entry": [20, 40], "exit": [10]},
                     symbols=["AAAUSDT", "BBBUSDT", "CCCUSDT"], version="v8", timeframes=["1h"],
                     directions=["both"], folds=3, warmup=50, random_runs=2)
    said = []
    res = run_experiment(exp, log_path=log, progress=said.append)
    t = res.table
    assert set(t["symbol"]) == {"AAAUSDT", "BBBUSDT"}          # CCC is too short: skipped, not fatal
    assert any("CCCUSDT" in s and "skipped" in s for s in said)
    assert t["label"].str.startswith(("AAAUSDT |", "BBBUSDT |")).all() and len(t) == 4
    assert set(res.buy_hold) == {"AAAUSDT 1h", "BBBUSDT 1h"} and len(res.walk_forward) == 2
    s = res.by_combination
    assert len(s) == 2 and (s["symbols"] == 2).all()
    row = s.iloc[0]
    rets = t.loc[t["combination"] == row["combination"], "return"]
    assert row["median_return"] == pytest.approx(rets.median())
    assert row["symbols_profitable"] == pytest.approx((rets > 0).mean())
    logged = [json.loads(x) for x in log.read_text().splitlines()]
    assert {r["symbol"] for r in logged} == {"AAAUSDT", "BBBUSDT"}
    # the neighbour check compares settings on the same coin only
    assert (t["neighbours"] == 1).all()
    # a second run counts the first run's trials on both coins
    assert run_experiment(exp, log_path=log, progress=None).n_trials_total == 8


def test_clean_and_compare(tmp_path):
    from baat.data.hf import clean_candles, compare_frames
    p = tmp_path / "a.parquet"
    hf_style(n=500, seed=4).to_parquet(p)
    df = read_hf_parquet(p)
    bad = df.copy()
    bad.iloc[3, bad.columns.get_loc("low")] = bad["high"].iloc[3] * 2
    bad.iloc[7, bad.columns.get_loc("close")] = np.nan
    clean, report = clean_candles(bad)
    assert len(clean) == 498 and report["ohlc_inconsistent"] == 1 and report["nan"] == 1
    same = compare_frames(df, df)
    assert same["identical_close_share"] == 1 and same["close_diff_max"] == 0
    shifted = df.drop(df.index[:10]).assign(close=lambda d: d["close"] * 1.001)
    c = compare_frames(shifted, df)
    assert c["common_rows"] == 490 and c["close_diff_median"] == pytest.approx(0.001)


def test_import_script_from_dir(tmp_path, monkeypatch):
    import subprocess
    import sys
    src = tmp_path / "src" / "futures" / "1h"
    src.mkdir(parents=True)
    hf_style(n=3000, freq="1h", seed=5, start="2023-10-01").to_parquet(src / "AAA_USDT_USDT.parquet")
    hf_style(n=500, freq="1h", seed=6, start="2023-10-01").to_parquet(src / "BBB_USDT_USDT.parquet")
    env = {**__import__("os").environ, "BAAT_DATA_DIR": str(tmp_path / "data")}
    run = subprocess.run([sys.executable, "scripts/import_hf_klines.py", "--symbols", "AAAUSDT,BBBUSDT,CCCUSDT",
                          "--from-dir", str(tmp_path / "src"), "--timeframe", "1h", "--version", "v7"],
                         capture_output=True, text=True, env=env)
    assert run.returncode == 0, run.stderr
    assert "CCCUSDT" in run.stdout and "not found" in run.stdout
    m = json.loads((tmp_path / "data" / "reference" / "v7" / "MANIFEST.json").read_text())
    assert m["symbols"] == ["AAAUSDT", "BBBUSDT"] and m["base_timeframe"] == "1h"
    assert list(m["splits"]) == ["train", "validation"]          # data ends 2024-02: later splits left out
    assert m["splits"]["train"]["start"].startswith("2023-10-01")  # clipped to the data
    monkeypatch.setenv("BAAT_DATA_DIR", str(tmp_path / "data"))
    assert len(load_ohlcv("AAAUSDT", "4h", version="v7", split="validation")) > 0
    with pytest.raises(ValueError, match="no 4h candles in split 'validation'"):
        load_ohlcv("BBBUSDT", "4h", version="v7", split="validation")   # BBB ends in 2023


def test_later_split_uses_earlier_history_for_warmup(tmp_path, monkeypatch):
    from baat.experiments import Experiment, run_experiment
    monkeypatch.setenv("BAAT_DATA_DIR", str(tmp_path))
    p = tmp_path / "a.parquet"
    hf_style(n=2000, freq="1h", seed=9).to_parquet(p)
    write_reference({"AAAUSDT": read_hf_parquet(p)}, "v6",
                    {"train": ("2024-01-01", "2024-02-01"), "validation": ("2024-02-01", "2024-04-01")},
                    timeframes=("1h",), base_timeframe="1h", local_only=True, log=lambda *_: None)
    exp = Experiment(name="w", strategy="donchian_breakout", grid={"entry": [20]}, symbol="AAAUSDT",
                     version="v6", split="validation", timeframes=["1h"], warmup=200, folds=2, random_runs=0)
    res = run_experiment(exp, log_path=None, progress=None)
    eq = res.equity[res.table["label"].iloc[0]]
    assert eq.index[0] == pd.Timestamp("2024-02-01", tz="UTC")     # no candles lost to warm-up
    assert res.folds["start"].min() == pd.Timestamp("2024-02-01", tz="UTC")


def test_symbol_summary_has_sharpe_columns():
    from baat.experiments import symbol_summary
    t = pd.DataFrame({"combination": ["a", "a", "b", "b"], "symbol": ["X", "Y", "X", "Y"],
                      "return": [0.1, 0.2, -0.1, 0.3], "max_dd": [-0.05, -0.1, -0.2, -0.1], "trades": [5] * 4,
                      "random_better": [0.0] * 4, "buy_hold": [0.0] * 4, "sharpe_ann": [1.0, 2.0, -0.5, 1.5]})
    s = symbol_summary(t).set_index("combination")
    assert s.loc["a", "median_sharpe"] == 1.5 and s.loc["b", "worst_sharpe"] == -0.5
    assert s.loc["a", "median_ret_dd"] == pytest.approx(2.0)
