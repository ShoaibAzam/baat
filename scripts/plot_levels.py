"""Chart candles with support/resistance levels, pivots and indicators.

Replaces src/pandas-ta/v2_pdta.py and plot_all_timeframes.py. Writes an HTML
file (open it in a browser) and optionally opens it straight away.

Examples:
    python scripts/plot_levels.py --tf 1h --start 2025-09-01 --end 2025-10-01
    python scripts/plot_levels.py --tf 4h --split train --top 10 --show
    python scripts/plot_levels.py --tf 1d --no-levels          # plain candles
"""

import argparse
from pathlib import Path

from baat.data import load_ohlcv
from baat.indicators import ema, rsi, vwap
from baat.levels import build_sr_levels, detect_pivots, rank_pivots
from baat.viz import add_levels, add_lines, add_pivots, price_chart

MAX_CANDLES = 20_000


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--symbol", default="BTCUSDT")
    p.add_argument("--tf", default="1h", help="timeframe, e.g. 15m, 1h, 4h, 1d")
    p.add_argument("--start", help="YYYY-MM-DD (UTC)")
    p.add_argument("--end", help="YYYY-MM-DD (UTC, exclusive)")
    p.add_argument("--split", choices=["train", "holdout"], help="restrict to a reference split")
    p.add_argument("--source", default="reference", choices=["reference", "cache"])
    p.add_argument("--pivot-order", type=int, default=8)
    p.add_argument("--atr-mult", type=float, default=0.15)
    p.add_argument("--top", type=int, default=7, help="number of levels to draw")
    p.add_argument("--no-levels", action="store_true", help="candles and volume only")
    p.add_argument("--out", type=Path, help="HTML path (default: output/<symbol>-<tf>.html)")
    p.add_argument("--show", action="store_true", help="also open in a browser")
    args = p.parse_args()

    df = load_ohlcv(args.symbol, args.tf, source=args.source, split=args.split,
                    start=args.start, end=args.end)
    if df.empty:
        raise SystemExit("No candles in that range")
    if len(df) > MAX_CANDLES:
        print(f"{len(df):,} candles is too many to chart; showing the last {MAX_CANDLES:,}. "
              "Use --start/--end or a larger --tf.")
        df = df.iloc[-MAX_CANDLES:]

    span = f"{df.index[0]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d}"
    title = f"{args.symbol} | {args.tf} | {span}"

    if args.no_levels:
        fig = price_chart(df, title=title)
    else:
        levels, tol = build_sr_levels(df, pivot_order=args.pivot_order, atr_mult=args.atr_mult)
        hi, lo = detect_pivots(df, order=args.pivot_order)
        ranked = rank_pivots(df, order=args.pivot_order)
        fig = price_chart(df, title=title, rsi=rsi(df["close"], 14))
        add_lines(fig, {"EMA 9": ema(df["close"], 9), "EMA 21": ema(df["close"], 21), "VWAP": vwap(df)})
        add_pivots(fig, df, hi, lo, ranked)
        add_levels(fig, levels, top=args.top)
        print(f"Band half-width: {tol:,.2f}")
        print(levels.head(args.top).to_string(index=False, float_format=lambda x: f"{x:,.2f}"))

    out = args.out or Path("output") / f"{args.symbol}-{args.tf}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(out, include_plotlyjs="cdn")
    print(f"Chart written to {out}")
    if args.show:
        fig.show(renderer="browser")


if __name__ == "__main__":
    main()
