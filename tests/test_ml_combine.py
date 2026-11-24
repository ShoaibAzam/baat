import numpy as np
import pandas as pd
import pytest

from baat.experiments.combine import combine, filtered, to_daily
from baat.experiments.ml import Version, build_features, hourly_panel, portfolio, walk_forward
from tests.test_new_engines import gbm


def test_combine_risk_parity_weights_by_inverse_volatility():
    idx = pd.date_range("2022-01-01", periods=400, freq="D", tz="UTC")
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"calm": rng.normal(0, 0.01, 400), "wild": rng.normal(0, 0.03, 400)}, index=idx)
    acct, shares = combine(d, cost=0.0)
    late = shares.iloc[-1]
    assert late["calm"] > 2 * late["wild"] and late.sum() == pytest.approx(1.0)
    assert acct.index.equals(idx)


def test_to_daily_compounds_within_a_day():
    s = pd.Series([0.01, 0.02], index=pd.to_datetime(["2022-01-01 00:00", "2022-01-01 12:00"], utc=True))
    assert to_daily(s).iloc[0] == pytest.approx(1.01 * 1.02 - 1)


def test_filtered_uses_only_earlier_predictions():
    idx = pd.date_range("2022-01-01", periods=5, freq="D", tz="UTC")
    coin = pd.DataFrame({"A": [0.1] * 5, "B": [-0.1] * 5}, index=idx)
    preds = pd.DataFrame({"time": list(idx) * 2, "symbol": ["A"] * 5 + ["B"] * 5,
                          "pred": [1.0] * 5 + [0.0] * 5})
    r = filtered(coin, preds, keep=0.5, cost=0.0)
    assert r.iloc[0] == 0.0                       # day 1: no earlier prediction yet -> cash
    assert r.iloc[1:].round(6).eq(0.05).all()     # then only A (half the capital)


def test_rebalance_interval_and_seed_average():
    m1 = {f"C{i}USDT": gbm(60 * 24 * 150, i, vol=0.002, freq="1min") for i in range(9)}
    m1["BTCUSDT"] = gbm(60 * 24 * 150, 99, vol=0.002, freq="1min")
    d = build_features(hourly_panel(m1), 24, [48])
    v = Version("t", model="lgbm", horizon=24, rebalance=48, seeds=(0, 1),
                params=dict(n_estimators=10, min_child_samples=50))
    pr = walk_forward(d, v, "2021-04-01", "2021-05-01")
    assert pr["time"].diff().dropna().dt.total_seconds().max() <= 48 * 3600
    assert set(pr["time"].dt.hour) == {0} and pr["pred"].between(0, 1).all()
    r = portfolio(pr, v)
    assert len(r) == pr["time"].nunique() and np.isfinite(r["net"]).all()
