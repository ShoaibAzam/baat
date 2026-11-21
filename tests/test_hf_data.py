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
