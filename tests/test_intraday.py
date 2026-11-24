import numpy as np
import pandas as pd
import pytest

from baat.experiments.intraday import default_grid, scan_coin, signal, summarize, trades
from tests.conftest import make_candles


def test_trades_enter_next_open_and_do_not_overlap():
    df = make_candles(n=50, freq="1min")
    sig = pd.Series(0.0, index=df.index)
    sig.iloc[[5, 6, 7, 20]] = [1, 1, -1, -1]
    t = trades(sig, df, hold=3)
    assert len(t) == 2                                  # 6 and 7 fall inside the first trade
    assert t["time"].iloc[0] == df.index[6]
    exp = (df["close"].iloc[8] / df["open"].iloc[6] - 1) * 1e4
    assert t["gross_bps"].iloc[0] == pytest.approx(exp)


def test_signals_are_causal():
    df = make_candles(n=3000, freq="1min", seed=3)
    for fam, prm in default_grid():
        if fam == "leadlag":
            continue
        full = signal(fam, prm, df, "1m")
        part = signal(fam, prm, df.iloc[:2000], "1m")
        pd.testing.assert_series_equal(full.iloc[:2000], part, check_names=False)


def test_scan_and_summary_find_a_planted_reversal():
    rng = np.random.default_rng(1)
    n = 1440 * 20
    idx = pd.date_range("2022-01-01", periods=n, freq="1min", tz="UTC")
    r = rng.normal(0, 0.001, n)
    spikes = rng.choice(np.arange(1500, n - 5), 400, replace=False)
    r[spikes] = rng.choice([-1, 1], 400) * 0.01
    r[spikes + 2] -= r[spikes] * 0.8                     # most of each spike reverses two minutes later
    c = 100 * np.exp(np.cumsum(r))
    o = np.r_[100, c[:-1]]
    df = pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.0002, "low": np.minimum(o, c) * 0.9998,
                       "close": c, "volume": 1.0}, index=idx)
    tr = scan_coin("XUSDT", df, None, [("reversal", dict(k=1, z=4))], tfs=("1m",), holds=(3,))
    s = summarize(tr, 2, 20)
    fade = s[s["direction"] == "fade/lead"].iloc[0]
    assert fade["gross_bps"] > 30 and fade["net_taker_bps"] > 0
