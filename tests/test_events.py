import numpy as np
import pandas as pd
import pytest

from baat.edge import find_events, resolve_touches, run_event_study
from baat.levels import round_levels
from baat.viz import touch_chart
from tests.conftest import make_candles
from tests.test_edge import flat_then, levels_for

L = 108.8   # flat candles at 110 with ATR 1; level below


def ev(rows, event, prices=(L,)):
    df = flat_then(rows)
    return df, find_events(df, levels_for(df, list(prices)), event)


AFTER = [(109.5, 110.0, 109.2, 109.5)] * 3


def test_bounce_vs_sweep_by_depth():
    shallow = (110.0, 110.2, 108.75, 109.3)    # 0.05 ATR below the level, closes above
    deep = (110.0, 110.2, 108.5, 109.3)        # 0.3 ATR below
    _, b = ev([shallow] + AFTER, "bounce")
    _, s = ev([shallow] + AFTER, "sweep")
    assert len(b) == 1 and s.empty and b.iloc[0].side == "support bounce" and b.iloc[0].direction == 1
    _, b = ev([deep] + AFTER, "bounce")
    _, s = ev([deep] + AFTER, "sweep")
    assert b.empty and len(s) == 1 and s.iloc[0].side == "support sweep"


def test_break_direction_and_threshold():
    _, br = ev([(110.0, 110.1, 108.0, 108.5)] + AFTER, "break")        # close 0.3 ATR below
    assert len(br) == 1 and br.iloc[0].side == "support break" and br.iloc[0].direction == -1
    _, br = ev([(110.0, 110.1, 108.0, 108.75)] + AFTER, "break")       # only 0.05 ATR below
    assert br.empty


def test_entry_is_next_open():
    df, b = ev([(110.0, 110.2, 108.75, 109.3), (109.4, 110.0, 109.2, 109.5)] + AFTER, "bounce")
    e = b.iloc[0]
    assert e.entry_pos == e.touch_pos + 1 and e.entry_price == pytest.approx(109.4)


def test_next_open_resolution_counts_entry_candle():
    rows = [(110.0, 110.2, 108.75, 109.3), (109.4, 111.6, 109.3, 111.5)] + AFTER
    df, b = ev(rows, "bounce")
    out = resolve_touches(df, b, target_atr=2, stop_atr=1, horizon=10)
    r = out.iloc[0]
    assert r.entry_ref == pytest.approx(109.4)
    assert r.target == pytest.approx(109.4 + 2 * r.atr)
    assert r.outcome == "hit" and r.candles == 1


def test_round_levels():
    idx = pd.date_range("2025-01-01", periods=30, freq="1h", tz="UTC")
    close = np.full(30, 101_234.0)
    df = pd.DataFrame({"open": close, "high": close + 50, "low": close - 50, "close": close,
                       "volume": 1.0}, index=idx)
    lv = round_levels(df, step=1000, per_side=2)
    last = lv[lv["asof"] == idx[-1]].sort_values("price")
    assert list(last["price"]) == [100_000, 101_000, 102_000, 103_000]
    assert list(last["rank"]) == [1, 2, 2, 2]


def test_find_events_has_no_look_ahead():
    df = make_candles(n=800, freq="1h", seed=9)
    lv = round_levels(df, step=5.0)
    pos = 500
    scrambled = df.copy()
    scrambled.iloc[pos + 1:, :4] = scrambled.iloc[pos + 1:, :4].to_numpy()[::-1]
    lv2 = round_levels(scrambled, step=5.0)
    cols = ["touch_pos", "level", "side", "direction"]
    for event in ("bounce", "sweep", "break"):
        a = find_events(df, lv, event)
        b = find_events(scrambled, lv2, event)
        pd.testing.assert_frame_equal(a.loc[a.touch_pos <= pos, cols].reset_index(drop=True),
                                      b.loc[b.touch_pos <= pos, cols].reset_index(drop=True))


def test_run_event_study_and_chart():
    df = make_candles(n=1500, freq="1h", seed=13)
    st = run_event_study(df, "break", "round", start=df.index[100], round_step=5.0, placebo_runs=5)
    assert st.summary["decided"] > 0 and len(st.placebo) == 5
    assert (st.events["known_since"] <= st.events["touch_time"]).all()
    fig = touch_chart(df.iloc[-300:], st.events[st.events["touch_time"] >= df.index[-300]])
    assert any(t.name == "Price" for t in fig.data)
    with pytest.raises(ValueError):
        run_event_study(df, "fade", "round")


def test_round_levels_auto_step_fits_the_price():
    from baat.levels.round import auto_step
    assert list(auto_step([30000, 2000, 300, 25, 0.5])) == pytest.approx([1000, 100, 10, 1, 0.01])
    for scale in (1.0, 1e-4):                       # same shape at BTC-like and XRP-like prices
        df = make_candles(n=300, seed=3)
        df[["open", "high", "low", "close"]] *= scale
        lv = round_levels(df, step="auto", per_side=2)
        last = lv[lv["asof"] == df.index[-1]]
        c = df["close"].iloc[-1]
        step = auto_step([c])[0]
        assert len(last) == 4 and (last["price"] - c).abs().max() <= 2 * step + 1e-12
        assert set(last["rank"]) <= {1, 2}
