from baat.levels import build_sr_levels, detect_pivots, rank_pivots
from baat.indicators import ema, rsi
from baat.viz import add_levels, add_lines, add_pivots, price_chart
from tests.conftest import make_candles


def test_full_chart_builds():
    df = make_candles(n=400, freq="1h")
    levels, _ = build_sr_levels(df)
    hi, lo = detect_pivots(df, 8)
    fig = price_chart(df, "t", rsi=rsi(df["close"]))
    add_lines(fig, {"EMA 9": ema(df["close"], 9)})
    add_pivots(fig, df, hi, lo, rank_pivots(df, 8))
    add_levels(fig, levels, top=3)
    names = {t.name for t in fig.data}
    assert {"Price", "Volume", "EMA 9", "Pivot highs", "Pivot lows"} <= names
    labels = [a.text for a in fig.layout.annotations if a.text and a.text.startswith("#")]
    assert len(labels) == min(3, len(levels)) and ".0 touches" not in labels[0]


def test_plain_chart_builds():
    fig = price_chart(make_candles(n=50), volume=False)
    assert len(fig.data) == 1


def test_level_history_builds():
    from baat.levels import rolling_levels
    from baat.viz import add_level_history

    df = make_candles(n=400, freq="1h")
    roll = rolling_levels(df, lookback=200, top=3)
    fig = add_level_history(price_chart(df), roll, top=2)
    assert {"Level #1 over time", "Level #2 over time"} <= {t.name for t in fig.data}
