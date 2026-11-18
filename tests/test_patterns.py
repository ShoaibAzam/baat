import numpy as np
import pandas as pd
import pytest

from baat.data.schema import conform
from baat.edge import resolve_touches
from baat.indicators import atr
from baat.levels import zigzag
from baat.patterns import detect, double_patterns, head_shoulders, outcomes, pattern_study, springs
from baat.viz import pattern_chart
from tests.conftest import make_candles


def from_closes(closes, spread=0.2, volume=None):
    """Candles following a path of closes, each with a small fixed range."""
    c = np.asarray(closes, float)
    o = np.r_[c[0], c[:-1]]
    idx = pd.date_range("2025-03-01", periods=len(c), freq="5min", tz="UTC", name="open_time")
    df = pd.DataFrame({"open": o, "high": np.maximum(o, c) + spread, "low": np.minimum(o, c) - spread,
                       "close": c, "volume": volume if volume is not None else np.ones(len(c))}, index=idx)
    return conform(df)


def path(*legs, start=100.0, step=0.5):
    """Piecewise-linear closes through the given turning points."""
    pts, cur = [start], start
    for target in legs:
        n = max(int(abs(target - cur) / step), 1)
        pts += list(np.linspace(cur, target, n + 1)[1:])
        cur = target
    return pts


# --- zigzag ---------------------------------------------------------------------------

def test_zigzag_finds_turns_with_confirmation_lag():
    df = from_closes([100.0] * 20 + path(110, 100, 112, start=100.0))
    z = zigzag(df, k_atr=3.0)
    # flat start, then up to 110, down to 100, up to 112: low, high, low (the last high is unconfirmed)
    assert list(z["type"]) == ["low", "high", "low"]
    hi = z.iloc[1]
    assert hi.price == pytest.approx(110.2)           # high of the 110 candle (close + spread)
    assert z.iloc[2].price == pytest.approx(99.8)
    assert (z["confirmed_index"] > z["index"]).all()
    a = atr(df).to_numpy()
    k = int(hi.confirmed_index)
    assert hi.price - df["low"].iloc[k] >= 3.0 * a[k] - 1e-9          # confirmed by a 3-ATR drop
    assert hi.price - df["low"].iloc[k - 1] < 3.0 * a[k - 1]          # ...and not one candle earlier


def test_zigzag_has_no_look_ahead():
    df = make_candles(n=2000, freq="5min", seed=3)
    pos = 1200
    scrambled = df.copy()
    scrambled.iloc[pos + 1:, :4] = scrambled.iloc[pos + 1:, :4].to_numpy()[::-1]
    a, b = zigzag(df), zigzag(scrambled)
    ka = a[a["confirmed_index"] <= pos].reset_index(drop=True)
    kb = b[b["confirmed_index"] <= pos].reset_index(drop=True)
    pd.testing.assert_frame_equal(ka, kb)


# --- detectors ------------------------------------------------------------------------

def test_double_bottom_detected_and_triggered_on_neckline_close():
    closes = [100.0] * 20 + path(90, 100, 90.2, 104, start=100.0)
    df = from_closes(closes)
    z = zigzag(df, k_atr=3.0)
    pats = double_patterns(df, z, tol_atr=1.0, depth_atr=2.0)
    db = pats[pats["pattern"] == "double bottom"]
    assert len(db) == 1
    k = int(db.iloc[0].signal_pos)
    neck = db.iloc[0].neckline
    assert df["close"].iloc[k] > neck and df["close"].iloc[k - 1] <= neck
    swing_low2 = z[z["type"] == "low"].iloc[-1]
    assert k >= swing_low2.confirmed_index                      # not before the 2nd low is known


def test_inverse_head_and_shoulders():
    closes = [100.0] * 20 + path(92, 98, 88, 98.5, 92.3, 103, start=100.0)
    df = from_closes(closes)
    pats = head_shoulders(df, zigzag(df, k_atr=2.5), tol_atr=1.5, head_atr=0.5)
    ihs = pats[pats["pattern"] == "inverse head and shoulders"]
    assert len(ihs) == 1
    assert ihs.iloc[0].neckline == pytest.approx(max(p for _, p in ihs.iloc[0].points[1:4:2]))


def test_spring_requires_quiet_range_sweep_reclaim_and_volume():
    rng = np.random.default_rng(0)
    closes = list(100 + rng.uniform(-0.3, 0.3, 80))
    vol = np.ones(81)
    df = from_closes(closes + [100.0], spread=0.2, volume=vol)
    df.iloc[-1, df.columns.get_loc("low")] = 98.5        # sweep below the range
    df["volume"] = 1.0
    df.iloc[-1, df.columns.get_loc("volume")] = 5.0      # heavy volume
    df["taker_buy_base"] = df["volume"] * 0.6
    sp = springs(df, range_len=48, max_range_atr=10)
    assert list(sp["pattern"]) == ["spring"] and sp.iloc[0].signal_pos == len(df) - 1
    df.iloc[-1, df.columns.get_loc("volume")] = 1.0      # no volume -> no spring
    assert springs(df, range_len=48, max_range_atr=10).empty


def test_detectors_have_no_look_ahead():
    df = make_candles(n=3000, freq="5min", seed=21)
    df["taker_buy_base"] = df["volume"] * np.random.default_rng(1).uniform(0.3, 0.7, len(df))
    pos = 2000
    scrambled = df.copy()
    scrambled.iloc[pos + 1:, :5] = scrambled.iloc[pos + 1:, :5].to_numpy()[::-1]
    for fam in ("double", "head_shoulders", "spring"):
        a = detect(df, fam, k_atr=2.0)
        b = detect(scrambled, fam, k_atr=2.0)
        cols = ["pattern", "signal_pos", "direction", "neckline"]
        pd.testing.assert_frame_equal(a.loc[a.signal_pos <= pos, cols].reset_index(drop=True),
                                      b.loc[b.signal_pos <= pos, cols].reset_index(drop=True))


# --- outcomes and study ---------------------------------------------------------------

def test_vectorised_outcomes_match_resolve_touches():
    df = make_candles(n=3000, freq="5min", seed=5)
    a = atr(df).to_numpy()
    rng = np.random.default_rng(2)
    sig = np.sort(rng.choice(np.arange(100, 2900), size=150, replace=False))
    d = rng.choice([-1, 1], size=150)
    fast = outcomes(df, sig + 1, d, a[sig], 2.0, 1.0, 30)
    cands = pd.DataFrame({"touch_pos": sig, "touch_time": df.index[sig], "level": df["close"].to_numpy()[sig],
                          "rank": 1, "side": "x", "direction": d, "atr": a[sig], "zone": 0.0,
                          "prev_close": 0.0, "entry_pos": sig + 1, "entry_price": df["open"].to_numpy()[sig + 1]})
    slow = resolve_touches(df, cands, target_atr=2.0, stop_atr=1.0, horizon=30, merge_atr=-1)
    assert list(fast["outcome"]) == list(slow["outcome"])
    np.testing.assert_allclose(fast["r"].to_numpy(), slow["r"].to_numpy())


def test_pattern_study_and_chart():
    df = make_candles(n=4000, freq="5min", seed=8)
    z = zigzag(df, k_atr=2.0)
    pats = detect(df, "double", swings=z)
    st = pattern_study(df, pats, runs=10)
    assert st.summary["events"] > 0 and len(st.baseline) == 10
    assert st.summary["cost_r"] > 0
    assert st.summary["net_r"] == pytest.approx(st.summary["avg_r"] - st.summary["cost_r"])
    fig = pattern_chart(df.iloc[-800:], z, st.events[st.events["signal_pos"] >= len(df) - 800])
    assert any(t.name == "Swings (ZigZag)" for t in fig.data)
