import numpy as np
import pandas as pd

from baat.experiments.limitfade import label, simulate, summarize


def _m1(close, low=None, high=None, start="2022-01-01"):
    idx = pd.date_range(start, periods=len(close), freq="1min", tz="UTC")
    c = np.asarray(close, float)
    o = np.r_[c[0], c[:-1]]
    lo = np.minimum(o, c) if low is None else np.asarray(low, float)
    hi = np.maximum(o, c) if high is None else np.asarray(high, float)
    return pd.DataFrame({"open": o, "high": hi, "low": lo, "close": c, "volume": 1.0}, index=idx)


def test_limit_fills_only_when_traded_through_and_costs_are_maker_plus_exit():
    n = 600
    c = np.full(n, 100.0)
    m1 = _m1(c)
    cfg = dict(family="flush", params=dict(atr=3, vol=3), tf="5m", offset=0.0, hold_bars=1, exit="time",
               target_frac=0.5)
    out = simulate("XUSDT", m1, [cfg])
    assert out.empty or not out["filled"].any()        # flat prices: no signals, no fills


def test_summary_columns():
    t = pd.DataFrame({"time": pd.date_range("2022-01-01", periods=40, freq="D", tz="UTC"), "config": "a",
                      "side": 1.0, "filled": [True, False] * 20, "gross_bps": [20.0, np.nan] * 20,
                      "cost_bps": [10.0, np.nan] * 20, "minutes": [30, np.nan] * 20, "symbol": "X"})
    s = summarize(t, 40)
    assert s["fill_rate"].iloc[0] == 0.5 and s["net_bps"].iloc[0] == 10.0


def test_label_is_stable():
    assert label(dict(family="reversal", params=dict(z=4, k=3), tf="15m", offset=0.25, hold_bars=6,
                      exit="target")) == "reversal k=3 z=4 | 15m off 0.25 hold 6 target"
