import numpy as np
import pandas as pd
import pytest

from baat.data.reference import write_reference
from baat.data.schema import conform
from baat.experiments.candidates import run_candidate
from baat.experiments.carry import funding_by_day, funding_signal, run_carry
from baat.experiments.portfolio import drawdown_risk, goal_size
from baat.experiments.xsmom import run_xsmom


def gbm(n, seed, drift=0.0, vol=0.01, freq="1h", start="2021-01-01"):
    r = np.random.default_rng(seed)
    lr = r.normal(drift, vol, n)
    c = 100 * np.exp(np.cumsum(lr))
    o = np.r_[100, c[:-1]]
    sp = np.abs(r.normal(0, vol / 3, n))
    idx = pd.date_range(start, periods=n, freq=freq, tz="UTC", name="open_time")
    return conform(pd.DataFrame({"open": o, "high": np.maximum(o, c) * (1 + sp), "low": np.minimum(o, c) * (1 - sp),
                                 "close": c, "volume": r.uniform(1, 10, n)}, index=idx))


@pytest.fixture
def carry_data(tmp_path, monkeypatch):
    monkeypatch.setenv("BAAT_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("BAAT_TEST_SETS", str(tmp_path / "none.json"))
    frames = {s: gbm(24 * 400, i) for i, s in enumerate(["AAAUSDT", "BBBUSDT", "CCCUSDT"])}
    for v in ("cp", "cpspot"):
        write_reference(frames, v, {"all": ("2021-01-01", "2022-02-05")}, timeframes=("1h", "1d"),
                        base_timeframe="1h", local_only=True, root=tmp_path, log=lambda *_: None)
    (tmp_path / "derivs").mkdir()
    t = pd.date_range("2021-01-01", "2022-02-05", freq="8h", tz="UTC")
    for i, s in enumerate(frames):
        rate = np.full(len(t), 0.0003)
        if s == "CCCUSDT":
            rate[t >= pd.Timestamp("2021-07-01", tz="UTC")] = -0.0003     # turns negative halfway
        pd.DataFrame({"funding_rate": rate, "interval_hours": 8.0}, index=t.rename("time")).to_parquet(
            tmp_path / "derivs" / f"{s}_funding.parquet")
    return list(frames)


def test_funding_timing():
    t = pd.date_range("2024-01-01", periods=9, freq="8h", tz="UTC")
    f = pd.Series(0.0001, index=t)
    d = funding_by_day(f)
    # payments at 08:00, 16:00 and the next 00:00 belong to the day held
    assert d[pd.Timestamp("2024-01-01", tz="UTC")] == pytest.approx(0.0003)
    days = pd.date_range("2024-01-01", periods=3, freq="D", tz="UTC")
    s = funding_signal(f, 1, days)
    assert np.isnan(s.iloc[0]) and s.iloc[1] == pytest.approx(0.0001 * 3 * 365)


def test_carry_earns_funding_and_leaves_negative_funding(carry_data):
    res = run_carry(carry_data, "cp", "cpspot", entry=0.10, exit=0.03, slots=3, leverage=2.0, progress=None)
    # identical spot and perp prices: the hedged return is the funding (32.85%/yr gross) x 2/3 per held slot
    s = res.stats["strategy"]
    assert 0.05 < s["cagr"] < 0.25 and s["max_dd"] > -0.02
    held_c = res.daily["CCCUSDT"].dropna()
    assert held_c.index.max() < pd.Timestamp("2021-07-06", tz="UTC")     # dropped once funding turned negative
    assert res.stats["carry"]["squeeze_days"] == 0 and res.stats["carry"]["negative_funding_days"] <= 6
    always = run_carry(carry_data, "cp", "cpspot", entry=-10, exit=-20, slots=None, progress=None)
    assert always.stats["strategy"]["cagr"] < s["cagr"]                 # holding through negative funding costs
    c = run_candidate({"name": "c", "engine": "carry", "params": {"slots": 3}}, carry_data, "cp", warmup_days=0)
    assert len(c.portfolio) > 300
    with pytest.raises(NotImplementedError):
        run_candidate({"name": "c", "engine": "carry"}, carry_data, "cp", permute_seed=1)


@pytest.fixture
def xs_data(tmp_path, monkeypatch):
    monkeypatch.setenv("BAAT_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("BAAT_TEST_SETS", str(tmp_path / "none.json"))
    # persistent winners and losers: drift from -0.9% to +0.9% a day
    frames = {f"C{i}USDT": gbm(900, 10 + i, drift=(i - 4.5) * 0.002, vol=0.03, freq="1D") for i in range(10)}
    write_reference(frames, "xs", {"all": ("2021-01-01", "2023-07-01")}, timeframes=("1d",), base_timeframe="1d",
                    local_only=True, root=tmp_path, log=lambda *_: None)
    return list(frames)


def test_xsmom_finds_persistent_winners_and_random_rankings_dont(xs_data):
    res = run_xsmom(xs_data, "xs", lookback=60, quantile=0.2, progress=None)
    assert res.stats["strategy"]["sharpe"] > 1.0
    assert res.stats["xsmom"]["average_long"] == pytest.approx(2, abs=0.1)
    winners = res.coins.set_index("symbol")
    assert winners.loc["C9USDT", "days_long"] > winners.loc["C9USDT", "days_short"]
    assert winners.loc["C0USDT", "days_short"] > winners.loc["C0USDT", "days_long"]
    perm = [run_xsmom(xs_data, "xs", lookback=60, permute_seed=k, progress=None).stats["strategy"]["sharpe"]
            for k in range(1, 4)]
    assert abs(np.mean(perm)) < 2 and np.mean(perm) < res.stats["strategy"]["sharpe"] - 3
    lo = run_xsmom(xs_data, "xs", lookback=60, long_only=True, vol_target=0.2, progress=None)
    assert lo.scale is not None and lo.stats["xsmom"]["average_short"] == 0
    c = run_candidate({"name": "x", "engine": "xsmom", "params": {"lookback": 60}}, xs_data, "xs", warmup_days=0)
    assert len(c.portfolio) > 500


def test_drawdown_risk_and_goal_size():
    idx = pd.date_range("2020-01-01", periods=2000, freq="D", tz="UTC")
    d = pd.Series(np.random.default_rng(0).normal(0.0015, 0.01, len(idx)), index=idx)
    r = drawdown_risk(d)
    assert r["bad"] < r["typical"] < 0
    assert drawdown_risk(d * 2)["bad"] < r["bad"]
    g = goal_size(d)
    assert abs(g["bad"] - (-0.25)) < 0.03 or g["capped"]
    assert g["cagr"] > 0.2
