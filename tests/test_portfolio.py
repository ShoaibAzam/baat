import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from baat.data.reference import write_reference
from baat.experiments.portfolio import _stats, run_portfolio, scaled
from baat.signals import LIBRARY
from tests.conftest import make_candles


@pytest.fixture(scope="module")
def refset(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    frames = {s: make_candles(n=24 * 500, freq="1h", seed=i + 40, start="2021-01-01")
              for i, s in enumerate(["BTCUSDT", "AAAUSDT", "BBBUSDT"])}
    frames["CCCUSDT"] = make_candles(n=24 * 250, freq="1h", seed=60, start="2021-01-01")   # "delisted" halfway
    write_reference(frames, "vp", {"train": ("2021-01-01", "2022-05-16")}, timeframes=("1h", "4h", "1d"),
                    base_timeframe="1h", local_only=True, root=root, log=lambda *_: None)
    return root


def test_portfolio_is_the_average_of_active_coins(refset, monkeypatch):
    monkeypatch.setenv("BAAT_DATA_DIR", str(refset))
    syms = ["BTCUSDT", "AAAUSDT", "BBBUSDT", "CCCUSDT"]
    res = run_portfolio(syms, LIBRARY["trend_finalist"], {"system": "ema100"}, tf="4h", version="vp",
                        warmup_days=40, progress=None, rebalance_cost=0.0)
    day = res.daily.index[len(res.daily) // 3]
    assert res.portfolio[day] == pytest.approx(res.daily.loc[day].dropna().mean())
    # the short-lived coin leaves the portfolio when its data ends; the others carry on
    last_c = res.daily["CCCUSDT"].last_valid_index()
    assert last_c < res.daily.index[-1] and res.active.iloc[-1] == 3 and res.active.max() == 4
    assert {"strategy", "hold", "btc"} <= set(res.stats) and len(res.yearly) >= 1
    assert -1 <= res.correlation <= 1
    par = run_portfolio(syms, LIBRARY["trend_finalist"], {"system": "ema100"}, tf="4h", version="vp",
                        warmup_days=40, progress=None, jobs=2, rebalance_cost=0.0)
    pd.testing.assert_series_equal(res.portfolio, par.portfolio)


def test_stats_and_scaling():
    idx = pd.date_range("2022-01-01", periods=730, freq="D", tz="UTC")
    d = pd.Series(np.random.default_rng(1).normal(0.001, 0.02, len(idx)), index=idx)
    s = _stats(d)
    assert s["max_dd"] < 0 and 0 <= s["positive_months"] <= 1
    half = scaled(d, s["vol"] / 2)
    assert half["vol"] == pytest.approx(s["vol"] / 2) and half["sharpe"] == pytest.approx(s["sharpe"])


def test_portfolio_script_runs(refset):
    env = {**__import__("os").environ, "BAAT_DATA_DIR": str(refset)}
    out = subprocess.run([sys.executable, "scripts/portfolio.py", "--strategy", "trend_finalist", "--param",
                          "system=ema150", "--version", "vp", "--warmup-days", "40", "--symbols",
                          "BTCUSDT,AAAUSDT,BBBUSDT,CCCUSDT", "--out", str(refset / "out")],
                         capture_output=True, text=True, env=env)
    assert out.returncode == 0, out.stderr
    assert "Strategy (all coins)" in out.stdout and "By calendar year" in out.stdout


def test_combine_rebalancing_and_costs():
    from baat.experiments.portfolio import combine
    idx = pd.date_range("2024-01-01", periods=14, freq="D", tz="UTC")          # a Monday
    daily = pd.DataFrame({"A": [0.10] + [0.0] * 13, "B": [0.0] * 14}, index=idx)
    # daily rebalancing, no costs: the plain average every day
    d, c = combine(daily, None, "daily", 0.0)
    assert d.iloc[0] == pytest.approx(0.05) and c == 0
    # weekly: after A's +10%, shares drift (A 0.55, B 0.5 of 1.05) until next Monday
    w, _ = combine(daily, None, "weekly", 0.0)
    assert (1 + w).prod() - 1 == pytest.approx(0.05)
    # costs only on the part of a change that is in a position
    flat = pd.DataFrame(0.0, index=idx, columns=["A", "B"])
    _, c0 = combine(daily, flat, "weekly", 0.001)
    full = pd.DataFrame(1.0, index=idx, columns=["A", "B"])
    w_cost, c1 = combine(daily, full, "weekly", 0.001)
    assert c0 == 0 and c1 > 0
    # next Monday: A's share 0.55 -> 0.525 and B's 0.5 -> 0.525: 0.05 of capital resized at 0.1%
    assert c1 == pytest.approx(0.05 * 0.001 / 1.05)
    # a coin that joins mid-week gets capital at the next rebalance only
    late = daily.copy()
    late["C"] = [np.nan] * 3 + [0.5] + [0.0] * 10
    lw, _ = combine(late, None, "weekly", 0.0)
    assert lw.iloc[3] == pytest.approx(0.0)


def test_regime_components_and_real_funding(refset, monkeypatch):
    monkeypatch.setenv("BAAT_DATA_DIR", str(refset))
    monkeypatch.delenv("BAAT_REFERENCE_VERSION", raising=False)
    from baat.signals import conditions
    conditions._BTC_CACHE.clear()
    comps = [(LIBRARY["regime_component"], {"component": "bull_ema150", "regime_ema": 30}),
             (LIBRARY["regime_component"], {"component": "bear_shorts", "regime_ema": 30})]
    res = run_portfolio(["AAAUSDT", "BBBUSDT"], comps, tf="4h", version="vp", warmup_days=40, progress=None)
    assert len(res.coins) == 2 and res.coins["trades"].sum() > 0       # the regime came from "vp", not v1
    one = run_portfolio(["AAAUSDT", "BBBUSDT"], comps[:1], tf="4h", version="vp", warmup_days=40, progress=None)
    assert res.coins["trades"].sum() >= one.coins["trades"].sum()
    ov = run_portfolio(["AAAUSDT", "BBBUSDT"], comps[:1], tf="4h", version="vp", warmup_days=40, progress=None,
                       overlay={"target_vol": 0.10, "lookback": 20})
    assert ov.scale is not None and ov.stats["overlay"]["max_scale_used"] <= 2.0


def test_btc_regime_has_no_look_ahead(monkeypatch):
    from baat.signals import FeatureCache, conditions
    days = pd.date_range("2024-01-01", periods=60, freq="D", tz="UTC")
    btc = pd.Series(np.r_[np.linspace(100, 200, 30), np.linspace(200, 50, 30)], index=days)
    monkeypatch.setitem(conditions._BTC_CACHE, "fake", btc)
    df = make_candles(n=24 * 60, freq="1h", seed=2, start="2024-01-01")
    r = conditions.btc_regime(5, version="fake").evaluate(FeatureCache(df))
    # the value on any hour of day D may only depend on daily closes up to day D-1:
    # on the last hour of day D it reflects day D's close (that candle closes then)
    day31 = r[(r.index >= days[31]) & (r.index < days[32])]
    up_after_30 = float(btc.iloc[30] > btc.ewm(span=5, adjust=False).mean().iloc[30])
    assert day31.iloc[0] == up_after_30
