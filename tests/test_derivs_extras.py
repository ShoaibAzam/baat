import numpy as np
import pandas as pd
import pytest

from baat.data import derivs
from baat.data.extras import cme_gaps, options_expiries, parse_yahoo_chart


def write_mirror(root, sym="BTCUSDT", n=200):
    d = root / sym
    d.mkdir(parents=True)
    t0 = pd.Timestamp("2024-01-01", tz="UTC")
    ms = lambda ts: int(ts.value // 10**6)
    pd.DataFrame({"calc_time": [ms(t0 + pd.Timedelta(hours=8 * i)) for i in range(n)],
                  "funding_interval_hours": 8,
                  "last_funding_rate": np.r_[[0.0001] * (n - 10), [-0.0002] * 10]}).to_parquet(
        d / f"{sym}_fundingRate.parquet")
    pd.DataFrame({"create_time": [str((t0 + pd.Timedelta(minutes=5 * i)).tz_localize(None)) for i in range(n)],
                  "symbol": sym, "sum_open_interest": np.linspace(100, 200, n),
                  "sum_open_interest_value": np.linspace(1e6, 2e6, n),
                  "count_toptrader_long_short_ratio": 1.2, "sum_toptrader_long_short_ratio": 1.1,
                  "count_long_short_ratio": 1.5, "sum_taker_long_short_vol_ratio": 0.9}).to_parquet(
        d / f"{sym}_metrics.parquet")
    c = 100 + np.cumsum(np.random.default_rng(1).normal(0, 1, n))
    pd.DataFrame({"open_time": [ms(t0 + pd.Timedelta(minutes=15 * i)) for i in range(n)],
                  "open": c, "high": c + 1, "low": c - 1, "close": c, "volume": 10.0,
                  "close_time": 0, "quote_volume": c * 10, "count": 50, "taker_buy_volume": 6.0,
                  "taker_buy_quote_volume": c * 6, "ignore": 0}).to_parquet(d / f"{sym}_15m.parquet")
    return d


def test_readers(tmp_path):
    d = write_mirror(tmp_path)
    f = derivs.read_funding(d / "BTCUSDT_fundingRate.parquet")
    assert f.index.tz is not None and f["funding_rate"].iloc[0] == 0.0001 and len(f) == 200
    s = derivs.funding_summary(f)
    assert s["negative_share"] == pytest.approx(0.05) and s["mean_per_year"] == pytest.approx(
        (0.0001 * 190 - 0.0002 * 10) / 200 * 3 * 365)
    m = derivs.read_metrics(d / "BTCUSDT_metrics.parquet")
    assert {"open_interest", "taker_buy_sell_ratio"} <= set(m.columns) and m.index.tz is not None
    k = derivs.read_flow(d / "BTCUSDT_15m.parquet")
    assert {"taker_buy_base", "taker_buy_quote", "trades"} <= set(k.columns) and k.index.name == "open_time"
    c = derivs.compare_candles(k, k)
    assert c["identical_close_share"] == 1 and c["volume_ratio_median"] == 1


def test_download_and_load(tmp_path, monkeypatch):
    import huggingface_hub
    src = tmp_path / "mirror"
    write_mirror(src)
    monkeypatch.setenv("BAAT_DATA_DIR", str(tmp_path / "data"))

    def fake_download(repo, filename, repo_type=None, local_dir=None):
        p = src / filename
        if not p.exists():
            from huggingface_hub.errors import EntryNotFoundError
            raise EntryNotFoundError(f"no {filename}")
        return str(p)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    got = derivs.download_derivs(["BTCUSDT", "LUNAUSDT"], ["funding", "metrics", "flow"], log=lambda *_: None)
    assert got["BTCUSDT"] == {"funding": 200, "metrics": 200, "flow": 200} and got["LUNAUSDT"] == {}
    assert len(derivs.load_funding("BTCUSDT")) == 200 and "open_interest" in derivs.load_metrics("BTCUSDT")
    with pytest.raises(FileNotFoundError):
        derivs.load_funding("LUNAUSDT")


def test_yahoo_parser_and_gaps():
    ts = [int(pd.Timestamp(d, tz="UTC").timestamp()) for d in
          ("2024-01-04", "2024-01-05", "2024-01-08", "2024-01-09")]     # Thu, Fri, Mon, Tue
    payload = {"chart": {"result": [{"timestamp": ts, "indicators": {"quote": [{
        "open": [100, 101, 105, 104], "high": [102, 102, 106, 105], "low": [99, 100, 104, 100.5],
        "close": [101, 101, 105, 103], "volume": [1, 1, 1, 1]}]}}]}}
    df = parse_yahoo_chart(payload)
    assert len(df) == 4 and df.index.tz is not None
    g = cme_gaps(df)
    assert len(g) == 1 and g["gap"].iloc[0] == pytest.approx(105 / 101 - 1)
    assert g["filled_on"].iloc[0] == pd.Timestamp("2024-01-09", tz="UTC")     # Tuesday's low 100.5 reaches 101


def test_options_expiries():
    cal = options_expiries("2024-01-01", "2024-12-31")
    k = cal["kind"]
    assert k[pd.Timestamp("2024-01-05 08:00", tz="UTC")] == "weekly"
    assert k[pd.Timestamp("2024-01-26 08:00", tz="UTC")] == "monthly"
    assert k[pd.Timestamp("2024-03-29 08:00", tz="UTC")] == "quarterly"
    assert (cal.index.dayofweek == 4).all() and (k == "quarterly").sum() == 4 and (k == "monthly").sum() == 8


def test_yahoo_spacing_check():
    from baat.data.extras import check_spacing
    daily = pd.DataFrame({"close": 1.0}, index=pd.bdate_range("2024-01-01", periods=30, tz="UTC"))
    check_spacing(daily, "1d")                           # weekdays only: median spacing is one day
    weekly = pd.DataFrame({"close": 1.0}, index=pd.date_range("2024-01-01", periods=30, freq="W", tz="UTC"))
    with pytest.raises(ValueError, match="median spacing"):
        check_spacing(weekly, "1d")
