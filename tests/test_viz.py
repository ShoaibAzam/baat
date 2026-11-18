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


def test_backtest_chart_builds():
    from baat.backtest import BINANCE_USDM, EmaCross, Risk, buy_and_hold, run_backtest
    from baat.viz import backtest_chart

    df = make_candles(n=800, freq="1h", seed=6)
    costs = BINANCE_USDM.with_(min_notional=0)
    res = run_backtest(df, EmaCross(5, 20), risk=Risk(), costs=costs)
    fig = backtest_chart(df, res, buy_hold=buy_and_hold(df, 10_000, costs), title="t")
    names = {t.name for t in fig.data}
    assert {"Strategy", "Buy and hold", "Entry (▲ long, ▼ short)"} <= names


def test_pattern_gallery_page():
    from baat.levels import zigzag
    from baat.patterns import detect
    from baat.viz import build_gallery, pattern_snapshot

    df = make_candles(n=3000, freq="15min", seed=4)
    found = detect(df, "converging", swings=zigzag(df, k_atr=2.0))
    assert len(found) > 0
    cards = [(f"id-{i}", pattern_snapshot(df, ev), "caption") for i, ev in enumerate(found.head(3).itertuples())]
    page = build_gallery("Test gallery", {"triangles": cards})
    assert page.count('class="card"') == len(cards)
    assert "Download labels" in page and "localStorage" in page
