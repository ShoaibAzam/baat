"""Constructed examples and look-ahead checks for cup and handle, flags, wedges and triangles."""

import numpy as np
import pandas as pd
import pytest

from baat.levels import zigzag
from baat.patterns import converging, cup_and_handle, detect, flags
from baat.patterns.detectors import mirror_df
from tests.conftest import make_candles
from tests.test_patterns import from_closes, path


def test_cup_and_handle():
    up = list(np.linspace(100, 110, 21))[1:]
    t = np.linspace(0, 1, 81)
    cup = list(110 - 15 * np.sin(np.pi * t))[1:]
    handle = list(np.linspace(110, 106, 9))[1:]
    breakout = list(np.linspace(106, 114, 17))[1:]
    df = from_closes([100.0] * 20 + up + cup + handle + breakout)
    out = cup_and_handle(df, zigzag(df, k_atr=3.0))
    ch = out[out["pattern"] == "cup and handle"]
    assert len(ch) == 1
    e = ch.iloc[0]
    assert e.direction == 1 and df["close"].iloc[e.signal_pos] > e.neckline
    assert e.stop_level < e.neckline < e.target_level
    assert e.target_level - e.neckline == pytest.approx(e.neckline - df["low"].iloc[40:121].min(), rel=0.05)
    assert len(e.curve) == 25


def test_v_shape_is_not_a_cup():
    up = list(np.linspace(100, 110, 21))[1:]
    v = list(np.linspace(110, 95, 41))[1:] + list(np.linspace(95, 110, 41))[1:]
    handle = list(np.linspace(110, 106, 9))[1:]
    breakout = list(np.linspace(106, 114, 17))[1:]
    df = from_closes([100.0] * 20 + up + v + handle + breakout)
    out = cup_and_handle(df, zigzag(df, k_atr=3.0))
    assert out[out["pattern"] == "cup and handle"].empty


def test_bull_flag_and_bear_mirror():
    pole = list(np.linspace(100, 110, 7))[1:]
    zig = [110 - 0.25 * i + (0.3 if i % 2 else -0.3) for i in range(1, 13)]
    breakout = list(np.linspace(zig[-1], 113, 6))[1:]
    closes = [100.0] * 30 + pole + zig + breakout
    df = from_closes(closes)
    out = flags(df, zigzag(df, k_atr=2.0))
    bull = out[out["pattern"].isin(["bull flag", "bull pennant"])]
    assert len(bull) >= 1
    e = bull.iloc[0]
    assert e.direction == 1 and e.stop_level < e.neckline
    # the exact mirror image is a bear flag at the same candle
    mdf = mirror_df(df)
    mout = flags(mdf, zigzag(mdf, k_atr=2.0))
    bear = mout[mout["pattern"].isin(["bear flag", "bear pennant"])]
    assert e.signal_pos in set(bear["signal_pos"])


def test_ascending_triangle():
    df = from_closes([100.0] * 20 + path(110, 100, 110.1, 103, 109.9, 106, 113, start=100.0))
    out = converging(df, zigzag(df, k_atr=3.0))
    asc = out[out["pattern"] == "ascending triangle"]
    assert len(asc) == 1 and asc.iloc[0].direction == 1
    e = asc.iloc[0]
    assert df["close"].iloc[e.signal_pos] > e.neckline and e.target_level > e.neckline


def test_falling_wedge():
    df = from_closes([105.0] * 20 + path(112, 100, 108, 98, 104, 96.5, 110, start=105.0))
    out = converging(df, zigzag(df, k_atr=3.0))
    fw = out[out["pattern"] == "falling wedge"]
    assert len(fw) >= 1 and (fw["direction"] == 1).all()


@pytest.mark.parametrize("family", ["cup_handle", "flag", "converging"])
def test_shapes_have_no_look_ahead(family):
    df = make_candles(n=4000, freq="15min", seed=33)
    pos = 2600
    scrambled = df.copy()
    scrambled.iloc[pos + 1:, :5] = scrambled.iloc[pos + 1:, :5].to_numpy()[::-1]
    a = detect(df, family, k_atr=2.0)
    b = detect(scrambled, family, k_atr=2.0)
    cols = ["pattern", "signal_pos", "direction", "neckline", "stop_level", "target_level"]
    pd.testing.assert_frame_equal(a.loc[a.signal_pos <= pos, cols].reset_index(drop=True),
                                  b.loc[b.signal_pos <= pos, cols].reset_index(drop=True))


@pytest.mark.parametrize("family", ["double", "head_shoulders", "spring", "cup_handle", "flag", "converging"])
def test_standard_columns(family):
    df = make_candles(n=3000, freq="15min", seed=4)
    df["taker_buy_base"] = df["volume"] * 0.55
    out = detect(df, family, k_atr=2.0)
    for col in ["stop_level", "target_level", "start_pos", "lines", "curve"]:
        assert col in out.columns
    if len(out):
        d = out["direction"]
        assert ((out["target_level"] - out["neckline"]) * d > 0).all() or family == "spring"
        assert (out["start_pos"] <= out["signal_pos"]).all()


def test_signal_time_keeps_utc():
    df = make_candles(n=3000, freq="15min", seed=4)
    for fam in ("flag", "converging", "cup_handle"):
        out = detect(df, fam, k_atr=2.0)
        assert str(out["signal_time"].dt.tz) == "UTC"


def test_rectangle_and_failed_break():
    from baat.patterns import rectangles
    rng_path = path(110, 100, 110.2, 100.3, 109.8, 100.1, 105, start=100.0)
    breakdown = list(np.linspace(105, 97.5, 12))[1:]          # closes below the range...
    back_in = list(np.linspace(97.5, 106, 12))[1:]            # ...then back inside
    breakout = list(np.linspace(106, 114, 12))[1:]            # and out the top
    df = from_closes([100.0] * 20 + rng_path + breakdown + back_in + breakout)
    z = zigzag(df, k_atr=3.0)
    plain = rectangles(df, z, max_wait=100)
    assert len(plain) >= 1 and plain.iloc[0].direction == -1     # first break is down
    with_failed = rectangles(df, z, max_wait=100, failed_break_bars=20)
    names = list(with_failed["pattern"])
    assert "rectangle (after failed break)" in names
    later = with_failed[with_failed["pattern"] == "rectangle (after failed break)"].iloc[0]
    assert later.direction == 1 and later.signal_pos > plain.iloc[0].signal_pos


@pytest.mark.parametrize("family", ["double", "head_shoulders", "spring", "cup_handle", "flag", "converging",
                                    "rectangle"])
def test_detectors_raise_no_warnings(family):
    """Pandas FutureWarnings (e.g. concatenating empty tables) must not leak to users."""
    import warnings
    df = make_candles(n=2000, freq="15min", seed=12)
    df["taker_buy_base"] = df["volume"] * 0.55
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        detect(df, family, k_atr=2.0)
        detect(df.iloc[:300], family, k_atr=5.0)        # few or no detections: empty sides


def test_combine_handles_empty_tables():
    from baat.patterns import combine
    df = make_candles(n=300, freq="15min", seed=1)
    empty = detect(df, "cup_handle", k_atr=8.0)
    assert combine([empty, empty]).empty
    full = detect(make_candles(n=3000, freq="15min", seed=4), "converging", k_atr=2.0)
    assert len(combine([empty, full])) == len(full)


def test_flag_stop_ignores_the_pole_top_candles_wick():
    """Owner's example: the 4h bull flag of 2025-07-13. Its pole-top candle (Jul 10 20:00) had a
    wick to 113,271, which used to become the stop; the consolidation's own low is 115,222."""
    from baat.data import load_ohlcv, resample
    from baat.data.reference import reference_dir
    if not (reference_dir("v1") / "MANIFEST.json").exists():
        pytest.skip("reference data not present")
    h4 = resample(load_ohlcv("BTCUSDT", "15m", split="train", version="v1"), "4h")
    out = flags(h4, zigzag(h4, k_atr=3.0))
    ev = out[out["signal_time"] == pd.Timestamp("2025-07-13 04:00", tz="UTC")].iloc[0]
    assert ev.pattern == "bull flag"
    assert ev.stop_level == pytest.approx(115_222.0, abs=1.0)


def test_fib_levels_from_a_confirmed_leg():
    from baat.levels import fib_levels
    df = from_closes([100.0] * 20 + path(110, 104, 106, start=100.0))
    z = zigzag(df, k_atr=3.0)
    f = fib_levels(df, k_atr=3.0, swings=z)
    hi = z[z["type"] == "high"].iloc[0]                         # the 110 swing high (leg A=99.8 -> B=110.2)
    k = int(hi.confirmed_index)
    row = f.iloc[k]
    a, b = 99.8, 110.2
    assert row.fib_dir == 1 and row.fib_a == pytest.approx(a) and row.fib_b == pytest.approx(b)
    assert row.fib_618 == pytest.approx(b - 0.618 * (b - a))
    assert row.ext_1618 == pytest.approx(a + 1.618 * (b - a))
    c_low = df["low"].iloc[int(hi["index"]) + 1: k + 1].min()
    assert row.fib_c == pytest.approx(c_low) and row.proj_1000 == pytest.approx(c_low + (b - a))
    assert f.iloc[: int(z.iloc[1].confirmed_index)]["fib_dir"].isna().all()   # nothing before the leg is known
