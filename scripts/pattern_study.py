"""How accurate are chart patterns? Double tops/bottoms, head and shoulders, springs/upthrusts.

Patterns are detected from causal ZigZag swings (each swing used only after
it's confirmed). Each detection enters at the next open and is followed to
an ATR target or stop; random entries (same count, same long/short mix)
show what chance gives. A separate column shows what trading costs would
take out of each trade, so "accurate" and "profitable" are kept apart.

Every test is logged to experiments/event_tests.jsonl.

Examples:
    python scripts/pattern_study.py --tf 5m
    python scripts/pattern_study.py --tf 1m --target 1
    python scripts/pattern_study.py --tf 15m --pattern double --chart-start 2025-09-01 --chart-end 2025-09-08 --show
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from baat.cli import setup_console
from baat.data import load_ohlcv
from baat.levels import zigzag
from baat.patterns import PATTERNS, detect, pattern_study
from baat.viz import pattern_chart

LOG = Path(__file__).resolve().parents[1] / "experiments" / "event_tests.jsonl"


def main() -> None:
    setup_console()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--symbol", default="BTCUSDT")
    p.add_argument("--tf", default="5m")
    p.add_argument("--split", default="train", help="a split from the reference manifest (train, holdout, ...) or all")
    p.add_argument("--pattern", default="all", choices=["all", *PATTERNS])
    p.add_argument("--k-atr", type=float, default=3.0, help="ZigZag reversal size in ATR")
    p.add_argument("--target", type=float, default=2.0)
    p.add_argument("--stop", type=float, default=1.0)
    p.add_argument("--horizon", type=int, default=48, help="candles to wait for a decision")
    p.add_argument("--runs", type=int, default=300)
    p.add_argument("--no-log", action="store_true")
    p.add_argument("--chart-start")
    p.add_argument("--chart-end")
    p.add_argument("--out", type=Path, default=Path("output"))
    p.add_argument("--show", action="store_true")
    args = p.parse_args()

    df = load_ohlcv(args.symbol, args.tf, split=None if args.split == "all" else args.split)
    swings = zigzag(df, k_atr=args.k_atr)
    fams = list(PATTERNS) if args.pattern == "all" else [args.pattern]
    print(f"{args.symbol} {args.tf} {args.split}: ZigZag {args.k_atr} ATR ({len(swings)} swings), "
          f"target {args.target} ATR, stop {args.stop} ATR, horizon {args.horizon} candles, "
          f"{args.runs} random draws\n")
    print(f"{'pattern':<28}{'n':>6}{'hit rate':>10}{'random':>8}{'avg R':>8}{'random R':>10}{'random ≥':>10}"
          f"{'costs R':>9}{'net R':>8}")
    recs, studies = [], {}
    for fam in fams:
        pats = detect(df, fam, swings=swings)
        for name in sorted(pats["pattern"].unique()) + ["(both directions)"]:
            sub = pats if name == "(both directions)" else pats[pats["pattern"] == name]
            st = pattern_study(df, sub, target_atr=args.target, stop_atr=args.stop, horizon=args.horizon,
                               runs=args.runs)
            s = st.summary
            if not s["events"]:
                continue
            print(f"{name if name != '(both directions)' else '  ' + fam + ' combined':<28}{s['events']:>6}"
                  f"{s['hit_rate']:>10.0%}{s['random_hit_rate']:>8.0%}{s['avg_r']:>+8.2f}{s['random_avg_r']:>+10.2f}"
                  f"{s['random_ge']:>10.0%}{s['cost_r']:>9.2f}{s['net_r']:>+8.2f}")
            if name == "(both directions)":
                studies[fam] = st
            else:
                recs.append({"time": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "kind": "pattern",
                             "symbol": args.symbol, "split": args.split, "tf": args.tf, "pattern": name,
                             "k_atr": args.k_atr, "target": args.target, "stop": args.stop, **s})
    print(f"\nBreak-even hit rate for {args.target}:{args.stop} before costs: {args.stop / (args.stop + args.target):.0%}. "
          "'random ≥' = share of random draws with an average R at least as good (want under 5%). "
          "'costs R' = median round-trip fees + slippage as a share of the stop distance.")
    if not args.no_log:
        with open(LOG, "a", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, default=float) + "\n")
        total = sum(1 for line in LOG.read_text(encoding="utf-8").splitlines()
                    if line.strip() and json.loads(line).get("split") == args.split
                    and json.loads(line).get("symbol") == args.symbol)
        print(f"Tests logged for {args.symbol}/{args.split}: {total} (about {0.05 * total:.1f} would pass a "
              f"5% bar by chance; Bonferroni bar {0.05 / total:.2%}).")

    args.out.mkdir(parents=True, exist_ok=True)
    for fam, st in studies.items():
        st.events.drop(columns=["points"]).to_csv(args.out / f"patterns-{args.symbol}-{args.tf}-{fam}.csv", index=False)
    if len(fams) == 1 and fams[0] in studies:
        st = studies[fams[0]]
        c_end = pd.Timestamp(args.chart_end, tz="UTC") if args.chart_end else df.index[-1] + pd.Timedelta("1s")
        c_start = pd.Timestamp(args.chart_start, tz="UTC") if args.chart_start else c_end - pd.Timedelta(days=7)
        win = df[(df.index >= c_start) & (df.index < c_end)]
        ev = st.events[(st.events["signal_time"] >= c_start) & (st.events["signal_time"] < c_end)]
        fig = pattern_chart(win, swings, ev,
                            title=f"{args.symbol} {args.tf}: {fams[0]} patterns ({len(ev)} in view)",
                            subtitle=(f"Whole period: hit rate {st.summary['hit_rate']:.0%} vs "
                                      f"{st.summary['random_hit_rate']:.0%} for random entries; "
                                      f"costs ≈ {st.summary['cost_r']:.2f}R per trade"))
        html = args.out / f"patterns-{args.symbol}-{args.tf}-{fams[0]}-chart.html"
        fig.write_html(html, include_plotlyjs="cdn")
        print(f"Chart: {html}")
        if args.show:
            fig.show(renderer="browser")


if __name__ == "__main__":
    main()
