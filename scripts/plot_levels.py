"""Chart candles with support/resistance levels, pivots and indicators.

Replaces src/pandas-ta/v2_pdta.py and plot_all_timeframes.py. Writes an HTML
file (open it in a browser) and optionally opens it straight away.

Two modes:
  default   levels from the whole charted window at once (the original
            method; uses candles after each pivot, so for exploration only)
  --causal  levels as they were known at the last candle, from confirmed
            pivots in the preceding --lookback candles (what a strategy sees).
            Add --history N to also plot how the top N levels moved over time.

Examples:
    python scripts/plot_levels.py --tf 1h --start 2025-09-01 --end 2025-10-01
    python scripts/plot_levels.py --tf 1h --start 2025-09-01 --end 2025-10-01 --causal --history 3
    python scripts/plot_levels.py --tf 4h --split train --top 10 --show
    python scripts/plot_levels.py --tf 1d --no-levels          # plain candles
"""

import argparse
from pathlib import Path

import pandas as pd

from baat.cli import setup_console
from baat.data import load_ohlcv
from baat.indicators import ema, rsi, vwap
from baat.levels import build_sr_levels, confirmed_pivots, detect_pivots, rank_pivots, rolling_levels
from baat.viz import add_level_history, add_levels, add_lines, add_pivots, price_chart

MAX_CANDLES = 20_000


def main() -> None:
    setup_console()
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
    p.add_argument("--causal", action="store_true", help="levels as known at the last candle (no look-ahead)")
    p.add_argument("--lookback", type=int, default=720, help="--causal: candles of history per level set")
    p.add_argument("--history", type=int, default=0, metavar="N", help="--causal: plot how the top N levels moved")
    p.add_argument("--out", type=Path, help="HTML path (default: output/<symbol>-<tf>.html)")
    p.add_argument("--show", action="store_true", help="also open in a browser")
    args = p.parse_args()

    if args.history and not args.causal:
        raise SystemExit("--history needs --causal")
    # In causal mode, load history before --start so the lookback is filled.
    full = load_ohlcv(args.symbol, args.tf, source=args.source, split=args.split,
                      start=None if args.causal else args.start, end=args.end)
    df = full if args.start is None else full[full.index >= pd.Timestamp(args.start, tz="UTC")]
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
    elif args.causal:
        hist = full[full.index <= df.index[-1]]
        roll = rolling_levels(hist, lookback=args.lookback, pivot_order=args.pivot_order,
                              atr_mult=args.atr_mult, top=max(args.top, args.history),
                              start=df.index[0] if args.history else df.index[-1])
        levels = roll[roll["asof"] == df.index[-1]]
        tol = float(levels["tolerance"].iloc[0]) if len(levels) else float("nan")
        piv = confirmed_pivots(hist, order=args.pivot_order)
        piv = piv[piv["timestamp"] >= df.index[0]]
        pos = lambda kind: df.index.get_indexer(piv.loc[piv["type"] == kind, "timestamp"])
        ranked = piv.assign(rank=piv["swing"].rank(ascending=False, method="min").astype(int)).sort_values("rank")
        fig = price_chart(df, title=f"{title} | causal, lookback {args.lookback}", rsi=rsi(df["close"], 14))
        add_lines(fig, {"EMA 9": ema(df["close"], 9), "EMA 21": ema(df["close"], 21), "VWAP": vwap(df)})
        add_pivots(fig, df, pos("high"), pos("low"), ranked)
        if args.history:
            add_level_history(fig, roll, top=args.history)
        add_levels(fig, levels, top=args.top)
        print(f"Levels as of {df.index[-1]} (band half-width {tol:,.2f}):")
        print(levels.drop(columns=["asof", "tolerance"]).head(args.top)
              .to_string(index=False, float_format=lambda x: f"{x:,.2f}"))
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
