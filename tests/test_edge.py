import numpy as np
import pandas as pd
import pytest

from baat.data.schema import conform
from baat.edge import find_touches, resolve_touches, run_edge_study, summarize
from baat.indicators import atr
from baat.viz import touch_chart
from tests.conftest import make_candles

LEVEL = 108.8


def flat_then(rows, n_flat=40):
    """40 flat candles (close 110, range 1 => ATR 1), then the given (o, h, l, c) rows."""
    data = [(110.0, 110.5, 109.5, 110.0)] * n_flat + list(rows)
    idx = pd.date_range("2025-03-01", periods=len(data), freq="1h", tz="UTC", name="open_time")
    df = pd.DataFrame(data, columns=["open", "high", "low", "close"], index=idx)
    df["volume"] = 1.0
    return conform(df)


def levels_for(df, prices, ranks=None):
    """A rolling_levels-style table holding the same levels at every candle."""
    ranks = ranks or list(range(1, len(prices) + 1))
    rows = [{"asof": t, "rank": r, "price": p, "tolerance": 0.1}
            for t in df.index for p, r in zip(prices, ranks)]
    return pd.DataFrame(rows)


def run(rows, prices=(LEVEL,), horizon=10, **kw):
    df = flat_then(rows)
    cands = find_touches(df, levels_for(df, list(prices)), **{k: v for k, v in kw.items() if k == "touch_atr"})
    return df, resolve_touches(df, cands, target_atr=2, stop_atr=1, horizon=horizon)


TOUCH = (110.0, 110.2, 108.7, 109.0)   # dips to the level from above: support touch
FLAT = (109.5, 110.0, 109.2, 109.5)


def test_atr_is_one_in_the_fixture():
    df = flat_then([])
    assert atr(df).iloc[-1] == pytest.approx(1.0)


def test_support_touch_then_hit():
    df, ev = run([TOUCH, (109.0, 111.0, 108.9, 110.9)])
    assert len(ev) == 1
    e = ev.iloc[0]
    assert e.side == "support" and e.direction == 1
    assert e.target == pytest.approx(LEVEL + 2) and e.stop == pytest.approx(LEVEL - 1)
    assert e.outcome == "hit" and e.r == 2.0 and e.candles == 2


def test_support_touch_then_miss():
    _, ev = run([TOUCH, (109.0, 109.2, 107.5, 107.6)])
    assert ev.iloc[0].outcome == "miss" and ev.iloc[0].r == -1.0


def test_candle_reaching_both_counts_as_miss():
    _, ev = run([TOUCH, (109.0, 111.0, 107.5, 109.0)])
    assert ev.iloc[0].outcome == "miss"


def test_target_on_touch_candle_does_not_count():
    _, ev = run([(110.0, 111.5, 108.7, 109.5)] + [FLAT] * 12, horizon=5)
    assert ev.iloc[0].outcome == "timeout"


def test_stop_on_touch_candle_counts():
    _, ev = run([(110.0, 110.2, 107.0, 107.5)])
    assert ev.iloc[0].outcome == "miss" and ev.iloc[0].candles == 1


def test_open_when_data_ends_first():
    _, ev = run([TOUCH, FLAT], horizon=10)
    assert ev.iloc[0].outcome == "open"
    assert summarize(ev, 2, 1)["decided"] == 0


def test_resistance_touch():
    # gap below the level first (not a touch), then rally up into it
    rows = [(107.0, 107.3, 106.8, 107.0)] * 3 + [(107.0, 108.9, 106.9, 108.5), (108.5, 108.6, 105.0, 105.2)]
    _, ev = run(rows)
    e = ev.iloc[0]
    assert e.side == "resistance" and e.outcome == "hit"


def test_gap_through_level_is_not_a_touch():
    # opens below the level (gap), then stays below without reaching it again
    rows = [(108.0, 108.3, 107.9, 108.0), (108.0, 108.5, 107.5, 108.0)]
    _, ev = run(rows)
    assert ev.empty


def test_nearby_levels_and_repeats_are_merged():
    rows = [TOUCH, (109.0, 109.4, 108.7, 109.0), (109.0, 109.4, 108.6, 109.0)] + [FLAT] * 12
    _, ev = run(rows, prices=(LEVEL, LEVEL + 0.05), horizon=10)
    assert len(ev) == 1


def test_find_touches_has_no_look_ahead():
    df = make_candles(n=500, freq="1h", seed=3)
    lv = levels_for(df, [df["close"].iloc[100], df["close"].iloc[300]])
    pos = 250
    scrambled = df.copy()
    scrambled.iloc[pos + 1:, :4] = scrambled.iloc[pos + 1:, :4].to_numpy()[::-1] * 1.5
    a = find_touches(df, lv)
    b = find_touches(scrambled, lv)
    pd.testing.assert_frame_equal(
        a[a["touch_pos"] <= pos].reset_index(drop=True),
        b[b["touch_pos"] <= pos].reset_index(drop=True),
    )


def test_run_edge_study_end_to_end():
    df = make_candles(n=1500, freq="1h", seed=11)
    st = run_edge_study(df, start=df.index[300], lookback=300, placebo_runs=5, horizon=24)
    assert len(st.placebo) == 5
    ev = st.events
    assert (ev["touch_time"] >= df.index[300]).all()
    assert (ev["known_since"] <= ev["touch_time"]).all()
    assert set(ev["outcome"]) <= {"hit", "miss", "timeout", "open"}
    assert st.summary["decided"] == (ev["outcome"] != "open").sum()
    assert isinstance(st.verdict(), str)
    fig = touch_chart(df.iloc[-300:], ev[ev["touch_time"] >= df.index[-300]], title="t")
    assert any(t.name == "Price" for t in fig.data)
