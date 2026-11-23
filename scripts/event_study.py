"""Edge study, round 2: bounce vs sweep-and-reclaim vs break-and-hold, at pivot or round-number levels.

For each event type, every occurrence is entered at the next candle's open
and followed until price moves --target ATR in the expected direction
(hit) or --stop ATR against it (miss). The same measurement on placebo
levels (real levels shifted by a random 1-4 ATR) shows what chance gives.

Every test is appended to experiments/event_tests.jsonl, and the output
says how many tests have been run, because with enough tests some pass by
luck (with 20 tests, about 1 passes the 5% bar by chance).

Examples:
    python scripts/event_study.py                                   # all events, pivots, 1h
    python scripts/event_study.py --levels round --tf 4h
    python scripts/event_study.py --event break --chart-start 2025-09-01 --chart-end 2025-10-01 --show
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from baat.cli import setup_console
from baat.data import load_ohlcv
from baat.edge import EVENTS, run_event_study, summarize
from baat.viz import touch_chart

LOG = Path(__file__).resolve().parents[1] / "experiments" / "event_tests.jsonl"
DEFAULT_LOOKBACK = {"15m": 2880, "1h": 720, "4h": 180, "6h": 120, "1d": 60}
DEFAULT_HORIZON = {"15m": 96, "1h": 48, "4h": 24, "6h": 16, "1d": 10}


def count_logged(symbol, split):
    if not LOG.exists():
        return 0
    return sum(1 for line in LOG.read_text(encoding="utf-8").splitlines()
               if line.strip() and json.loads(line).get("symbol") == symbol
               and json.loads(line).get("split") == split)


def main() -> None:
    setup_console()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--symbol", default="BTCUSDT")
    p.add_argument("--tf", default="1h")
    p.add_argument("--split", default="train", help="a split from the reference manifest (train, holdout, ...) or all")
    p.add_argument("--event", default="all", choices=["all", *EVENTS])
    p.add_argument("--levels", default="pivots", choices=["pivots", "round"])
    p.add_argument("--round-step", type=lambda v: v if v == "auto" else float(v), default="auto",
                   help="spacing of round numbers, or 'auto' to fit the coin's price (default)")
    p.add_argument("--top", type=int, default=5)
    p.add_argument("--sweep-atr", type=float, default=0.1, help="how far past the level counts as a sweep")
    p.add_argument("--break-atr", type=float, default=0.1, help="how far past the level a close must be for a break")
    p.add_argument("--target", type=float, default=2.0)
    p.add_argument("--stop", type=float, default=1.0)
    p.add_argument("--horizon", type=int)
    p.add_argument("--placebo", type=int, default=200)
    p.add_argument("--no-log", action="store_true", help="dry run: don't count these tests")
    p.add_argument("--chart-start")
    p.add_argument("--chart-end")
    p.add_argument("--out", type=Path, default=Path("output"))
    p.add_argument("--show", action="store_true")
    args = p.parse_args()

    lookback = DEFAULT_LOOKBACK.get(args.tf, 720)
    horizon = args.horizon or DEFAULT_HORIZON.get(args.tf, 48)
    df = load_ohlcv(args.symbol, args.tf, split=None if args.split == "all" else args.split)
    start = df.index[lookback]
    events = list(EVENTS) if args.event == "all" else [args.event]
    print(f"{args.symbol} {args.tf} {args.split}, {args.levels} levels, events from {start:%Y-%m-%d}; "
          f"target {args.target} ATR, stop {args.stop} ATR, horizon {horizon} candles, "
          f"entry at the next open, {args.placebo} placebo runs\n")
    print(f"{'event':<22}{'events':>7}{'hit rate':>10}{'avg R':>8}{'placebo hit':>13}{'placebo R':>11}"
          f"{'placebo ≥':>11}")

    results, records = {}, []
    for ev in events:
        st = run_event_study(df, ev, args.levels, start=start, lookback=lookback, top=args.top,
                             round_step=args.round_step, sweep_atr=args.sweep_atr, break_atr=args.break_atr,
                             target_atr=args.target, stop_atr=args.stop, horizon=horizon,
                             placebo_runs=args.placebo)
        s, pl = st.summary, st.placebo
        better = float((pl["avg_r"] >= s["avg_r"]).mean())
        results[ev] = st
        print(f"{ev:<22}{s['decided']:>7}{s['hit_rate']:>10.0%}{s['avg_r']:>+8.2f}"
              f"{pl['hit_rate'].median():>13.0%}{pl['avg_r'].median():>+11.2f}{better:>11.0%}")
        for side in sorted(st.events["side"].unique()):
            ss = summarize(st.events[st.events["side"] == side], args.target, args.stop)
            print(f"  {side:<20}{ss['decided']:>7}{ss['hit_rate']:>10.0%}{ss['avg_r']:>+8.2f}")
        records.append({"time": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "symbol": args.symbol, "split": args.split, "tf": args.tf, "event": ev,
                        "levels": args.levels, "target": args.target, "stop": args.stop,
                        "events": s["decided"], "hit_rate": s["hit_rate"], "avg_r": s["avg_r"],
                        "placebo_avg_r": float(pl["avg_r"].median()), "placebo_better": better})

    prior = count_logged(args.symbol, args.split)
    if not args.no_log:
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG, "a", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
    total = prior + (0 if args.no_log else len(records))
    print(f"\nBreak-even hit rate for {args.target}:{args.stop} before fees: {args.stop / (args.stop + args.target):.0%}")
    print(f"'placebo ≥' = share of placebo runs with an average result at least as good (want under 5%).")
    print(f"Event tests logged for {args.symbol}/{args.split}: {total}. By chance alone about "
          f"{0.05 * max(total, 1):.1f} would pass the 5% bar; a stricter bar for this many tests "
          f"(Bonferroni) is {0.05 / max(total, 1):.2%}.")

    args.out.mkdir(parents=True, exist_ok=True)
    for ev, st in results.items():
        stem = f"events-{args.symbol}-{args.tf}-{args.levels}-{ev}"
        st.events.to_csv(args.out / f"{stem}.csv", index=False)
    if len(events) == 1:
        st = results[events[0]]
        c_end = pd.Timestamp(args.chart_end, tz="UTC") if args.chart_end else df.index[-1] + pd.Timedelta("1s")
        c_start = pd.Timestamp(args.chart_start, tz="UTC") if args.chart_start else c_end - pd.Timedelta(days=30)
        win = df[(df.index >= c_start) & (df.index < c_end)]
        evw = st.events[(st.events["touch_time"] >= c_start) & (st.events["touch_time"] < c_end)]
        w = summarize(evw, args.target, args.stop)
        fig = touch_chart(win, evw,
                          title=(f"{args.symbol} {args.tf}: {events[0]} events at {args.levels} levels, "
                                 f"{w['hits']} hit, {w['misses']} missed, {w['timeouts']} timed out"),
                          subtitle=(f"Entered at the next open. Whole period: hit rate {st.summary['hit_rate']:.0%} "
                                    f"vs {st.placebo['hit_rate'].median():.0%} at placebo levels"))
        html = args.out / f"events-{args.symbol}-{args.tf}-{args.levels}-{events[0]}-chart.html"
        fig.write_html(html, include_plotlyjs="cdn")
        print(f"Chart: {html}")
        if args.show:
            fig.show(renderer="browser")
    print(f"Events CSV files in {args.out}/")


if __name__ == "__main__":
    main()
