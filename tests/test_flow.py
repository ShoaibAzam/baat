import numpy as np
import pandas as pd
import pytest

from baat.experiments.flow import forward_return, ofi, regular, seconds_from_trades, study


def test_seconds_ofi_and_study(tmp_path):
    n = 20000
    rng = np.random.default_rng(0)
    t0 = 1735689600000
    times = t0 + np.sort(rng.integers(0, 3600 * 1000, n))
    side = rng.random(n) < 0.5                  # is_buyer_maker
    price = 100 + np.cumsum(np.where(side, -0.001, 0.001))   # taker buys push up: flow predicts
    pd.DataFrame({"agg_trade_id": np.arange(n), "price": price, "quantity": 1.0, "first_trade_id": 0,
                  "last_trade_id": 0, "transact_time": times, "is_buyer_maker": side}).to_parquet(tmp_path / "t.parquet")
    sec = seconds_from_trades(tmp_path / "t.parquet", batch_rows=7000)
    assert sec["trades"].sum() == n and sec.index.tz is not None
    assert (sec["buy"] + sec["sell"]).sum() == pytest.approx((price * 1.0).sum())
    r = regular(sec)
    assert r.index.freq is not None or len(r) == (r.index[-1] - r.index[0]).total_seconds() + 1
    o = ofi(r, 10)
    assert o.dropna().between(-1, 1).all()
    assert np.isnan(forward_return(r, 10).iloc[-1])
    t, thr = study(r, windows=(10,), horizons=(10,))
    assert set(thr) == {10} and len(t) == 1 and np.isfinite(t["corr"].iloc[0])
