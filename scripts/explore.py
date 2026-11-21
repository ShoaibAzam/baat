"""Interactive TradingView-style explorer for a strategy's trades and the patterns behind them.

Opens as an HTML page (TradingView's open-source Lightweight Charts):
switch timeframes with the buttons (1d down to 5m, and 1m around each
trade), drag/zoom like TradingView, toggle patterns / trades / zones, and
click any trade or pattern in the side list to jump to it.

Examples:
    python scripts/explore.py --strategy multi_pattern --tf 15m
    python scripts/explore.py --strategy multi_pattern --symbol ETHUSDT --split train --start 2022-01-01 --end 2022-04-01
    python scripts/explore.py --file strategies/example_mtf_confluence.py --tf 15m --zones
    python scripts/explore.py --patterns-only --pattern-tf 4h --pattern all
    python scripts/explore.py --strategy multi_pattern --tf 15m --inline-js lightweight-charts.standalone.production.js

The chart library loads from a CDN (needs internet when you open the page).
For offline use, download lightweight-charts.standalone.production.js
(version 4.2.3) once and pass it with --inline-js.
"""

import argparse
import runpy
from pathlib import Path

import pandas as pd

from baat.backtest import RISK_PRESETS, STRATEGIES, risk_preset, run_backtest
from baat.cli import add_risk_args, risk_from_args, setup_console
from baat.data import load_ohlcv
from baat.indicators import compute
from baat.levels import zigzag
from baat.patterns import ALL_FAMILIES, combine, detect
from baat.signals import LIBRARY
from baat.viz import build_explorer

ALL = {**STRATEGIES, **LIBRARY}
VIEW_TFS = ["1d", "4h", "1h", "15m", "5m"]


def parse(items):
    from importlib.util import module_from_spec, spec_from_file_location
    spec = spec_from_file_location("bt", Path(__file__).with_name("backtest.py"))
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.parse_params(items)


def main() -> None:
    setup_console()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--strategy", default="multi_pattern", choices=sorted(ALL))
    p.add_argument("--param", action="append", metavar="NAME=VALUE")
    p.add_argument("--file", type=Path)
    p.add_argument("--filter", type=Path)
    p.add_argument("--symbol", default="BTCUSDT")
    p.add_argument("--tf", default="15m", help="the strategy's timeframe")
    p.add_argument("--split", default="train", help="a split from the reference manifest (train, holdout, ...) or all")
    p.add_argument("--direction", default="both", choices=["both", "long", "short"])
    p.add_argument("--patterns-only", action="store_true", help="just show detected patterns, no strategy")
    p.add_argument("--pattern", help="pattern families to draw, comma-separated or 'all' (default: the strategy's)")
    p.add_argument("--pattern-tf", help="timeframe to detect patterns on (default: the strategy's setup_tf, else 4h)")
    p.add_argument("--k-atr", type=float, default=3.0)
    p.add_argument("--zones", action="store_true", help="also draw confluence zones (on the pattern timeframe)")
    p.add_argument("--minute-hours", type=float, default=12, help="hours of 1m candles around each trade")
    p.add_argument("--inline-js", type=Path, help="embed this Lightweight Charts file (offline use)")
    p.add_argument("--start", help="show from this date (YYYY-MM-DD); the backtest still runs on the whole split")
    p.add_argument("--end", help="show up to this date (exclusive)")
    p.add_argument("--out", type=Path)
    add_risk_args(p)
    args = p.parse_args()

    split = None if args.split == "all" else args.split
    lo = pd.Timestamp(args.start, tz="UTC") if args.start else None
    hi = pd.Timestamp(args.end, tz="UTC") if args.end else None

    def window(d: pd.DataFrame) -> pd.DataFrame:
        return d[((d.index >= lo) if lo is not None else True) & ((d.index < hi) if hi is not None else True)]

    full = {tf: load_ohlcv(args.symbol, tf, split=split) for tf in VIEW_TFS}
    frames = {tf: window(d) for tf, d in full.items()}
    if any(d.empty for d in frames.values()):
        raise SystemExit(f"No candles between {args.start} and {args.end} in split {args.split!r}")
    if sum(len(d) for d in frames.values()) > 400_000:
        print("Note: a long window makes a large page; --start/--end (a few months) keeps it quick to open.")
    df = full[args.tf] if args.tf in full else load_ohlcv(args.symbol, args.tf, split=split)
    trades, params, name = None, {}, "patterns"
    if not args.patterns_only:
        strat = runpy.run_path(str(args.file))["strategy"] if args.file else ALL[args.strategy](**parse(args.param))
        if args.filter:
            f = runpy.run_path(str(args.filter))
            strat = strat.with_filters(long=f.get("long_filter"), short=f.get("short_filter"),
                                       name=f"{strat.name}+{args.filter.stem}")
        params, name = getattr(strat, "params", {}) or {}, strat.name
        risk = risk_from_args(args, strat)
        print(f"risk: {risk.describe()}")
        res = run_backtest(df, strat, risk=risk, direction=args.direction,
                           start=df.index[min(500, len(df) - 1)])
        trades = res.trades
        print(f"{name}: {res.metrics['trades']} trades, return {res.metrics['total_return']:+.1%} "
              f"over the whole split")
        if lo is not None or hi is not None:
            trades = trades[((trades["entry_time"] >= lo) if lo is not None else True)
                            & ((trades["entry_time"] < hi) if hi is not None else True)].reset_index(drop=True)
            print(f"{len(trades)} of them start in the window shown")
        # 1m candles only around trades (the full 1m history would make the page huge)
        if len(trades):
            m1 = window(load_ohlcv(args.symbol, "1m", split=split))
            pad = pd.Timedelta(hours=args.minute_hours)
            keep = pd.Series(False, index=m1.index)
            for t in trades.itertuples():
                end = min(t.exit_time, t.entry_time + pd.Timedelta(days=3)) + pad
                keep |= (m1.index >= t.entry_time - pad) & (m1.index <= end)
            frames["1m"] = m1[keep.to_numpy()]
    ptf = args.pattern_tf or params.get("setup_tf", "4h")
    fam = args.pattern or params.get("families") or params.get("setup_family", "all")
    fams = ALL_FAMILIES if fam == "all" else [f.strip() for f in fam.split(",")]
    pdf = frames.get(ptf) if ptf in frames else window(load_ohlcv(args.symbol, ptf, split=split))
    swings = zigzag(pdf, k_atr=args.k_atr)
    pats = combine([detect(pdf, f, swings=swings) for f in fams])
    zones = compute(pdf, "confluence_zones", lookback=180) if args.zones else None
    sub = (f"{len(pats)} patterns found on {ptf} ({', '.join(fams)})"
           + (f" · {len(trades)} trades on {args.tf}" if trades is not None else "")
           + " · buttons switch timeframe, scroll/drag to zoom, click a list item to jump")
    page = build_explorer(frames, title=f"{args.symbol} explorer: {name}", default_tf=args.tf if args.tf in frames else "15m",
                          patterns=pats, pattern_frame=pdf, pattern_tf=ptf, trades=trades, zones=zones,
                          zones_tf=ptf, subtitle=sub,
                          inline_js=args.inline_js.read_text(encoding="utf-8") if args.inline_js else None)
    stamp = f"-{args.start or 'start'}_{args.end or 'end'}" if (args.start or args.end) else ""
    out = args.out or (Path("output") / f"explore-{args.symbol}-{name.replace('@', '_').replace('+', '_')}"
                                        f"-{args.tf}-{args.split}{stamp}.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    print(f"Explorer: {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
