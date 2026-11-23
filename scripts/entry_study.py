"""Does a strategy's entry have an edge on its own (no stops, targets or trailing)?

Measures the move from each entry (next candle's open) to fixed times later,
after costs, and compares it with random entries in the same coin, period and
direction, and, for the trend rows, the same daily-trend state. Pooled over
all the coins given, plus a per-coin table.

Examples:
    python scripts/entry_study.py --strategy multi_pattern --param setup_tf=4h --param min_categories=3 --symbols BTCUSDT,ETHUSDT
    python scripts/entry_study.py --strategy multi_pattern --param min_categories=0 --symbols BTCUSDT,ETHUSDT,SOLUSDT
    python scripts/entry_study.py --strategy donchian_breakout --tf 4h --horizons 1d,3d,1w,2w

How to read the main table (one row per group of entries):
    mean        average return per entry after costs, at each horizon
    random      the same for random entries (same coin, direction, trend state)
    rnd>=       share of random draws that did at least as well (want under 5%)
"""

import argparse
import runpy
from datetime import datetime, timezone
from pathlib import Path

from baat.cli import setup_console
from baat.backtest import STRATEGIES
from baat.data import load_ohlcv
from baat.experiments.entry_edge import GROUPS, run_entry_edge
from baat.signals import LIBRARY

ALL = {**STRATEGIES, **LIBRARY}


def parse_value(v: str):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return v.lower() == "true" if v.lower() in ("true", "false") else v


def cell(row, h) -> str:
    if f"mean_{h}" not in row or row[f"mean_{h}"] != row[f"mean_{h}"]:
        return "-"
    return f"{row[f'mean_{h}']:+.2%} vs {row[f'random_{h}']:+.2%} [{row[f'random_ge_{h}']:.0%}]"


def main() -> None:
    setup_console()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--strategy", default="multi_pattern", choices=sorted(ALL))
    p.add_argument("--param", action="append", default=[], metavar="NAME=VALUE")
    p.add_argument("--file", type=Path, help="python file defining `strategy`")
    p.add_argument("--symbols", default="BTCUSDT", help="comma-separated coins")
    p.add_argument("--tf", default="15m", help="the strategy's timeframe")
    p.add_argument("--split", default="train")
    p.add_argument("--version", help="reference set (default: BAAT_REFERENCE_VERSION or v1)")
    p.add_argument("--horizons", default="4h,1d,3d,1w", help="how long after entry to measure, e.g. 4h,1d,3d,1w")
    p.add_argument("--trend-ma", type=int, default=200, help="daily moving average that defines the trend")
    p.add_argument("--cooldown", help="minimum time between two entries in the same direction (default: 4h)")
    p.add_argument("--runs", type=int, default=200, help="random draws")
    p.add_argument("--warmup", type=int, default=500, help="candles skipped at the start of the data")
    p.add_argument("--out", type=Path, default=Path("output") / "entry_study")
    args = p.parse_args()

    params = {}
    for item in args.param:
        k, _, v = item.partition("=")
        params[k.strip()] = parse_value(v.strip())
    if args.file:
        ns = runpy.run_path(str(args.file))
        factory = lambda: ns["strategy"]
        label = args.file.stem
    else:
        factory = lambda: ALL[args.strategy](**params)
        label = factory().name
    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    horizons = [h.strip() for h in args.horizons.split(",") if h.strip()]
    bare = [h for h in horizons if h.isdigit()]
    if bare:
        raise SystemExit(
            f"--horizons got {args.horizons!r}: {', '.join(bare)} has no unit (m, h, d or w). In PowerShell an "
            f"unquoted 1d turns into the number 1, so put the list in quotes: --horizons \"1d,3d,1w\"")

    # Indicators see all earlier history (a 200-day average is ready from the split's first day);
    # entries and their forward windows are counted only inside the split.
    frames, windows = {}, {}
    for sym in symbols:
        try:
            df = load_ohlcv(sym, args.tf, version=args.version)
            if args.split != "all":
                part = load_ohlcv(sym, args.tf, version=args.version, split=args.split)
                df = df[df.index <= part.index[-1]]
                windows[sym] = (part.index[0], part.index[-1] + (part.index[-1] - part.index[-2]))
            frames[sym] = df
        except (FileNotFoundError, KeyError, ValueError) as e:
            print(f"  {sym}: skipped ({e})")
    if not frames:
        raise SystemExit("No data")
    print(f"Entry study: {label} on {', '.join(frames)} {args.tf} ({args.split}); "
          f"trend = daily close vs {args.trend_ma}-day average; {args.runs} random draws")
    res = run_entry_edge(frames, factory, horizons, args.tf, trend_ma=args.trend_ma, warmup=args.warmup,
                         runs=args.runs, cooldown=args.cooldown, windows=windows)
    print("; ".join(res.notes))

    t = res.pooled
    print(f"\nAll coins pooled. Each cell: mean return per entry vs random entries [share of random draws as good]")
    head = f"{'group':<22}{'entries':>8}" + "".join(f"{'after ' + h:>30}" for h in horizons)
    print(head)
    for _, row in t.iterrows():
        print(f"{row['group']:<22}{row['events']:>8}" + "".join(f"{cell(row, h):>30}" for h in horizons))

    main_h = horizons[min(1, len(horizons) - 1)]
    print(f"\nHit rate (share of entries in profit after costs), pooled:")
    print(f"{'group':<22}" + "".join(f"{h:>10}" for h in horizons))
    for _, row in t.iterrows():
        if row["events"]:
            print(f"{row['group']:<22}" + "".join(f"{row.get(f'hit_{h}', float('nan')):>10.0%}" for h in horizons))

    ps = res.per_symbol
    if len(frames) > 1 and len(ps):
        print(f"\nPer coin, after {main_h}: mean vs random [share of random draws as good]")
        show = ["all", "long", "short", "long with trend", "short with trend"]
        print(f"{'coin':<10}" + "".join(f"{g:>30}" for g in show))
        for sym in frames:
            cells = []
            for g in show:
                r = ps[(ps["symbol"] == sym) & (ps["group"] == g)]
                cells.append(cell(r.iloc[0], main_h) + f" n={int(r.iloc[0]['events'])}" if len(r) and r.iloc[0]["events"] else "-")
            print(f"{sym:<10}" + "".join(f"{c:>30}" for c in cells))

    st = res.stops
    if len(st):
        show_h = horizons[1:] or horizons
        for group in ("all", "with trend"):
            g = st[st["group"] == group]
            if g.empty:
                continue
            print(f"\nStops ({group} entries): mean return / share stopped out / average R, if the trade is held "
                  f"to the horizon unless the stop is hit first")
            print(f"{'stop':<14}{'size':>8}" + "".join(f"{'after ' + h:>30}" for h in show_h))
            for rule in g["rule"].unique():
                r = g[g["rule"] == rule].set_index("horizon")
                size = r["median_stop_pct"].iloc[0]
                cells = []
                for h in show_h:
                    if h not in r.index:
                        cells.append("-")
                        continue
                    x = r.loc[h]
                    rr = "" if x["mean_r"] != x["mean_r"] else f" / {x['mean_r']:+.2f}R"
                    cells.append(f"{x['mean']:+.2%} / {x['stopped']:.0%}{rr}")
                print(f"{rule:<14}{'-' if size != size else f'{size:.1%}':>8}" + "".join(f"{c:>30}" for c in cells))
            rec = g[(g["horizon"] == show_h[-1]) & (g["rule"] == "pattern stop")]
            if len(rec):
                print(f"  pattern stop: {rec['stopped_then_recovered'].iloc[0]:.0%} of entries were stopped out "
                      f"but would have been in profit after {show_h[-1]} without the stop")
    adv = res.adverse
    if len(adv):
        print("\nHow far price went against the entry first, in daily ATRs (median / 75% / 90% of entries):")
        print(f"{'':<26}" + "".join(f"{'by ' + h:>22}" for h in horizons))
        for group in ("all", "with trend"):
            for who in ("winners", "all entries"):
                a = adv[(adv["group"] == group) & (adv["entries"] == who)].set_index("horizon")
                if a.empty:
                    continue
                cells = [f"{a.loc[h, 'p50']:.2f} / {a.loc[h, 'p75']:.2f} / {a.loc[h, 'p90']:.2f}" if h in a.index else "-"
                         for h in horizons]
                print(f"{group + ', ' + who:<26}" + "".join(f"{c:>22}" for c in cells))
        print("  A stop tighter than what most winners go through first will cut them out before the move.")

    print("\nHow to read: an entry edge shows as 'mean' above 'random' with rnd>= under 5%, in most coins. "
          "In the trend rows the random entries share the trend state, so a gap there is the timing's own "
          "value; compare 'random' in 'long with trend' vs 'long against trend' to see what the trend "
          "filter alone is worth.")
    args.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    base = args.out / f"{label.replace('@', '_')}-{args.tf}-{args.split}-{stamp}"
    t.to_csv(f"{base}-pooled.csv", index=False)
    ps.to_csv(f"{base}-per-coin.csv", index=False)
    res.events.to_csv(f"{base}-entries.csv", index=False)
    res.stops.to_csv(f"{base}-stops.csv", index=False)
    res.adverse.to_csv(f"{base}-adverse.csv", index=False)
    print(f"\nSaved: {base}-pooled.csv, -per-coin.csv, -entries.csv, -stops.csv, -adverse.csv")


if __name__ == "__main__":
    main()
