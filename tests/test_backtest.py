"""Simulator tests with hand-computed prices, fees and P&L."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from baat.backtest import (
    BINANCE_SPOT, BINANCE_USDM, CostModel, EmaCross, Risk, buy_and_hold, random_entry_benchmark,
    run_backtest,
)
from baat.backtest.engine import _funding_counts
from baat.backtest.metrics import max_drawdown
from baat.backtest.strategy import SIGNAL_COLUMNS
from baat.data.schema import conform
from tests.conftest import make_candles

# Simple costs so the arithmetic is easy to follow.
COSTS = CostModel(name="test", taker_fee=0.001, maker_fee=0.0005, slippage=0.001,
                  allows_short=True, max_leverage=10)
RISK = Risk(risk_per_trade=0.01, stop_atr=1.5, target_atr=3.0, max_leverage=3.0)
FLAT = (100.0, 101.0, 99.0, 100.0)  # range 2 => ATR 2


def candles(rows, n_flat=20):
    data = [FLAT] * n_flat + list(rows)
    idx = pd.date_range("2025-03-01", periods=len(data), freq="1h", tz="UTC", name="open_time")
    df = pd.DataFrame(data, columns=["open", "high", "low", "close"], index=idx)
    df["volume"] = 1.0
    return conform(df)


@dataclass
class Scripted:
    """Emits given signals at given row positions."""
    events: dict
    name: str = "scripted"

    def signals(self, df):
        out = pd.DataFrame(False, index=df.index, columns=SIGNAL_COLUMNS)
        for pos, col in self.events.items():
            out.iloc[pos, out.columns.get_loc(col)] = True
        return out


def run(rows, events, **kw):
    df = candles(rows)
    return df, run_backtest(df, Scripted(events), risk=kw.pop("risk", RISK),
                            costs=kw.pop("costs", COSTS), **kw)


# Long signal on row 19 => entry at row 20's open (100) + 0.1% slippage.
ENTRY = 100.0 * 1.001
STOP = ENTRY - 1.5 * 2
TARGET = ENTRY + 3.0 * 2
QTY = 10_000 * 0.01 / (ENTRY - STOP)  # 33.33...


def test_long_stopped_out():
    df, r = run([FLAT, (100, 100.5, 97.0, 97.5)], {19: "long_entry"})
    t = r.trades.iloc[0]
    assert t.entry_price == pytest.approx(ENTRY)
    assert t.stop == pytest.approx(STOP) and t.target == pytest.approx(TARGET)
    assert t.qty == pytest.approx(QTY)
    exit_px = STOP * (1 - 0.001)
    assert t.exit_price == pytest.approx(exit_px) and t.exit_reason == "stop"
    fees = QTY * ENTRY * 0.001 + QTY * exit_px * 0.001
    assert t.fees == pytest.approx(fees)
    assert t.pnl == pytest.approx(QTY * (exit_px - ENTRY) - fees)
    assert t.r == pytest.approx(t.pnl / 100.0)  # risk amount = 1% of 10,000
    assert r.equity.iloc[-1] == pytest.approx(10_000 + t.pnl)


def test_long_hits_target_with_maker_fee_no_slippage():
    _, r = run([FLAT, (100, 106.5, 99.5, 106.0)], {19: "long_entry"})
    t = r.trades.iloc[0]
    assert t.exit_reason == "target" and t.exit_price == pytest.approx(TARGET)
    fees = QTY * ENTRY * 0.001 + QTY * TARGET * 0.0005
    assert t.pnl == pytest.approx(QTY * (TARGET - ENTRY) - fees)


def test_candle_hitting_both_assumes_stop():
    _, r = run([FLAT, (100, 107.0, 97.0, 100.0)], {19: "long_entry"})
    assert r.trades.iloc[0].exit_reason == "stop"


def test_gap_through_stop_fills_at_open():
    _, r = run([FLAT, (96.0, 96.5, 95.0, 95.5)], {19: "long_entry"})
    assert r.trades.iloc[0].exit_price == pytest.approx(96.0 * (1 - 0.001))


def test_short_mirror():
    _, r = run([FLAT, (100, 103.5, 99.5, 103.0)], {19: "short_entry"})
    t = r.trades.iloc[0]
    entry = 100.0 * (1 - 0.001)
    assert t.side == "short" and t.entry_price == pytest.approx(entry)
    assert t.stop == pytest.approx(entry + 3.0)
    assert t.exit_reason == "stop" and t.exit_price == pytest.approx((entry + 3.0) * 1.001)
    assert t.gross_pnl == pytest.approx(-t.qty * (t.exit_price - entry))


def test_exit_signal_closes_at_next_open():
    rows = [FLAT, FLAT, FLAT, (101.0, 101.5, 100.5, 101.0)]
    _, r = run(rows, {19: "long_entry", 22: "long_exit"})
    t = r.trades.iloc[0]
    assert t.exit_reason == "signal"
    assert t.exit_time == pd.Timestamp("2025-03-01 23:00", tz="UTC")
    assert t.exit_price == pytest.approx(101.0 * (1 - 0.001))


def test_reversal_on_the_same_candle():
    # long_exit and short_entry on the same row => close the long and open a
    # short at the next open
    df = candles([FLAT, FLAT, FLAT, FLAT])
    sig = Scripted({19: "long_entry", 21: "long_exit"}).signals(df)
    sig.iloc[21, sig.columns.get_loc("short_entry")] = True

    class Fixed:
        name = "fixed"

        def signals(self, d):
            return sig

    res = run_backtest(df, Fixed(), risk=RISK, costs=COSTS)
    assert list(res.trades["side"]) == ["long", "short"]
    assert res.trades.iloc[1].entry_time == res.trades.iloc[0].exit_time


def test_leverage_cap_limits_size():
    _, r = run([FLAT, FLAT], {19: "long_entry"}, risk=Risk(risk_per_trade=0.5, max_leverage=2.0))
    t = r.trades.iloc[0]
    assert t.notional == pytest.approx(2.0 * (10_000 - 0))  # capped at 2x equity
    assert t.exit_reason == "end_of_data"


def test_direction_long_ignores_shorts_and_spot_rejects_shorts():
    _, r = run([FLAT, FLAT], {19: "short_entry"}, direction="long")
    assert r.trades.empty
    with pytest.raises(ValueError, match="doesn't allow shorting"):
        run([FLAT], {}, costs=BINANCE_SPOT, direction="both")
    _, r = run([FLAT, FLAT], {19: "long_entry"}, costs=BINANCE_SPOT.with_(min_notional=0, qty_step=0),
               direction="long")
    assert r.trades.iloc[0].notional <= 10_000  # spot: no leverage


def test_funding_counts_and_charges():
    h1 = pd.date_range("2025-03-01", periods=24, freq="1h", tz="UTC")
    assert _funding_counts(h1, 8).sum() == 3
    assert list(np.flatnonzero(_funding_counts(h1, 8))) == [0, 8, 16]
    d1 = pd.date_range("2025-03-01", periods=3, freq="1D", tz="UTC")
    assert list(_funding_counts(d1, 8)) == [3, 3, 3]
    costs = COSTS.with_(funding_rate=0.0001)
    # entry at 20:00, held to the end (row 27 = 03:00 next day): one funding at 00:00
    _, r = run([FLAT] * 8, {19: "long_entry"}, costs=costs)
    t = r.trades.iloc[0]
    assert t.funding == pytest.approx(t.qty * 100.0 * 0.0001)


def test_equity_adds_up():
    df = make_candles(n=2000, freq="1h", seed=4)
    r = run_backtest(df, EmaCross(5, 20), risk=RISK, costs=BINANCE_USDM.with_(min_notional=0))
    assert len(r.trades) > 20
    assert r.equity.iloc[-1] == pytest.approx(10_000 + r.trades["pnl"].sum())
    assert r.metrics["fees"] == pytest.approx(r.trades["fees"].sum())


def test_no_look_ahead_in_simulation():
    df = make_candles(n=1500, freq="1h", seed=8)
    pos = 900
    scrambled = df.copy()
    scrambled.iloc[pos + 1:, :4] = scrambled.iloc[pos + 1:, :4].to_numpy()[::-1]
    a = run_backtest(df, EmaCross(5, 20), risk=RISK, costs=COSTS)
    b = run_backtest(scrambled, EmaCross(5, 20), risk=RISK, costs=COSTS)
    cut = df.index[pos]
    pd.testing.assert_series_equal(a.equity[:cut], b.equity[:cut])
    done_a = a.trades[a.trades["exit_time"] <= cut].reset_index(drop=True)
    done_b = b.trades[b.trades["exit_time"] <= cut].reset_index(drop=True)
    pd.testing.assert_frame_equal(done_a, done_b)


def test_max_drawdown_and_benchmarks():
    eq = pd.Series([100, 120, 90, 130, 104.0])
    assert max_drawdown(eq) == pytest.approx(90 / 120 - 1)
    df = make_candles(n=600, freq="1h", seed=2)
    bh = buy_and_hold(df, 10_000, COSTS)
    assert bh.iloc[0] == pytest.approx(10_000 * 0.999 / (df["open"].iloc[0] * 1.001) * df["close"].iloc[0])
    r = run_backtest(df, EmaCross(5, 20), risk=RISK, costs=COSTS)
    bench = random_entry_benchmark(df, r, runs=5)
    assert len(bench) == 5 and bench["trades"].gt(0).all()
