"""Edge study: does price react to S/R levels more often than to random lines?

For every candle that touches a level the strategy already knew about,
follow price forward: did it move --target ATR away in the expected
direction (hit) before breaking --stop ATR through the level (miss)?
Then repeat the same measurement on placebo levels (the real levels moved
up or down by a random 1-4 ATR) to see what chance looks like.

Runs on the reference train split by default. Writes a CSV of every touch
and an HTML chart showing each prediction and its outcome.

Examples:
    python scripts/edge_study.py
    python scripts/edge_study.py --tf 4h
    python scripts/edge_study.py --chart-start 2025-09-01 --chart-end 2025-10-01 --show
"""

import argparse
from pathlib import Path

import pandas as pd

from baat.cli import setup_console
from baat.data import load_ohlcv
from baat.edge import run_edge_study, summarize
from baat.viz import touch_chart

DEFAULT_LOOKBACK = {"15m": 2880, "1h": 720, "4h": 180, "1d": 60}
DEFAULT_HORIZON = {"15m": 96, "1h": 48, "4h": 24, "1d": 10}


def main() -> None:
    setup_console()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--symbol", default="BTCUSDT")
    p.add_argument("--tf", default="1h")
    p.add_argument("--split", default="train", help="a split from the reference manifest (train, holdout, ...) or all")
    p.add_argument("--lookback", type=int, help="candles of history per level set (default: 30 days)")
    p.add_argument("--top", type=int, default=5, help="use the top N levels at each candle")
    p.add_argument("--touch-atr", type=float, default=0.0, help="how close counts as a touch (0 = must trade at the level)")
    p.add_argument("--target", type=float, default=2.0, help="target distance in ATR")
    p.add_argument("--stop", type=float, default=1.0, help="stop distance in ATR")
    p.add_argument("--horizon", type=int, help="candles to wait for a decision")
    p.add_argument("--placebo", type=int, default=200, help="number of placebo runs")
    p.add_argument("--chart-start", help="chart window start (default: last 30 days of the study)")
    p.add_argument("--chart-end", help="chart window end (exclusive)")
    p.add_argument("--out", type=Path, default=Path("output"))
    p.add_argument("--show", action="store_true")
    args = p.parse_args()

    lookback = args.lookback or DEFAULT_LOOKBACK.get(args.tf, 720)
    horizon = args.horizon or DEFAULT_HORIZON.get(args.tf, 48)
    df = load_ohlcv(args.symbol, args.tf, split=None if args.split == "all" else args.split)
    if len(df) <= lookback:
        raise SystemExit("Not enough candles for the lookback")
    start = df.index[lookback]  # first candle with a full lookback behind it

    print(f"{args.symbol} {args.tf}, {args.split} split: touches from {start:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d}")
    print(f"top {args.top} levels, lookback {lookback} candles, target {args.target} ATR, "
          f"stop {args.stop} ATR, horizon {horizon} candles, {args.placebo} placebo runs\n")
    st = run_edge_study(df, start=start, lookback=lookback, top=args.top, touch_atr=args.touch_atr,
                        target_atr=args.target, stop_atr=args.stop, horizon=horizon,
                        placebo_runs=args.placebo)
    s, pl = st.summary, st.placebo

    def row(name, d):
        return (f"{name:<22}{d['decided']:>7}{d['hits']:>6}{d['misses']:>7}{d['timeouts']:>9}"
                f"{d['hit_rate']:>9.0%}{d['avg_r']:>+9.2f}")

    print(f"{'':<22}{'touches':>7}{'hits':>6}{'misses':>7}{'timeouts':>9}{'hit rate':>9}{'avg R':>9}")
    print(row("Real levels", s))
    ev = st.events
    for side in ["support", "resistance"]:
        print(row(f"  {side}", summarize(ev[ev["side"] == side], args.target, args.stop)))
    for lo, hi, name in [(1, 1, "  rank #1"), (2, 3, "  rank #2-3"), (4, 99, "  rank #4+")]:
        print(row(name, summarize(ev[ev["rank"].between(lo, hi)], args.target, args.stop)))
    print(f"{'Placebo (median)':<22}{pl['decided'].median():>7.0f}{pl['hits'].median():>6.0f}"
          f"{pl['misses'].median():>7.0f}{pl['timeouts'].median():>9.0f}"
          f"{pl['hit_rate'].median():>9.0%}{pl['avg_r'].median():>+9.2f}")
    print(f"{'Placebo 5-95%':<22}{'':>29}{pl['hit_rate'].quantile(.05):>4.0%}-{pl['hit_rate'].quantile(.95):<4.0%}"
          f"{pl['avg_r'].quantile(.05):>+5.2f} to {pl['avg_r'].quantile(.95):+.2f}")
    print(f"\nBreak-even hit rate for {args.target}:{args.stop} (before fees): {s['breakeven_hit_rate']:.0%}")
    print(st.verdict())

    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"edge-{args.symbol}-{args.tf}-{args.split}"
    ev.to_csv(args.out / f"{stem}-touches.csv", index=False)

    c_end = pd.Timestamp(args.chart_end, tz="UTC") if args.chart_end else df.index[-1] + pd.Timedelta("1s")
    c_start = pd.Timestamp(args.chart_start, tz="UTC") if args.chart_start else c_end - pd.Timedelta(days=30)
    window = df[(df.index >= c_start) & (df.index < c_end)]
    in_win = ev[(ev["touch_time"] >= c_start) & (ev["touch_time"] < c_end)]
    w = summarize(in_win, args.target, args.stop)
    fig = touch_chart(
        window, in_win,
        title=(f"{args.symbol} {args.tf}: {w['decided']} level touches, {w['hits']} hit, "
               f"{w['misses']} missed, {w['timeouts']} timed out"),
        subtitle=(f"Target {args.target} ATR, stop {args.stop} ATR, top {args.top} levels. "
                  f"Whole {args.split} period: hit rate {s['hit_rate']:.0%} vs "
                  f"{pl['hit_rate'].median():.0%} for random levels (break-even {s['breakeven_hit_rate']:.0%})"),
    )
    html = args.out / f"{stem}-chart.html"
    fig.write_html(html, include_plotlyjs="cdn")
    print(f"\nTouches: {args.out / (stem + '-touches.csv')}\nChart:   {html}")
    if args.show:
        fig.show(renderer="browser")


if __name__ == "__main__":
    main()
