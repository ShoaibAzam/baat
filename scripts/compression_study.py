"""Does volatility compression predict a bigger move? (research summary, section 1.4)

For each compression measure, compares the range and size of the move over
the next --horizon candles after a compression onset with the same
statistics for random candles. Moves are in units of the typical ATR (median
of the last 100 candles), so quiet periods don't look "expanded" just
because their own ATR is small.

Every test is logged to experiments/event_tests.jsonl (multiple-testing count).

Examples:
    python scripts/compression_study.py --tf 1h
    python scripts/compression_study.py --tf 4h --horizon 6
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from baat.cli import setup_console
from baat.data import load_ohlcv
from baat.edge.compression import expansion_study
from baat.signals import COMPRESSION, compression

LOG = Path(__file__).resolve().parents[1] / "experiments" / "event_tests.jsonl"


def main() -> None:
    setup_console()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--symbol", default="BTCUSDT")
    p.add_argument("--tf", default="1h")
    p.add_argument("--split", default="train", help="a split from the reference manifest (train, holdout, ...) or all")
    p.add_argument("--horizon", type=int, default=12, help="candles to look ahead")
    p.add_argument("--runs", type=int, default=500)
    p.add_argument("--no-log", action="store_true")
    args = p.parse_args()

    df = load_ohlcv(args.symbol, args.tf, split=None if args.split == "all" else args.split)
    start = df.index[200]
    print(f"{args.symbol} {args.tf} {args.split}: next {args.horizon} candles after compression onsets "
          f"vs random candles ({args.runs} draws). Units: typical ATR.\n")
    print(f"{'measure':<10}{'onsets':>8}{'range':>8}{'random':>8}{'random ≥':>10}"
          f"{'move':>8}{'random':>8}{'random ≥':>10}{'drift':>8}")
    recs = []
    for kind in COMPRESSION:
        st = expansion_study(df, compression(kind), horizon=args.horizon, start=start, runs=args.runs)
        s = st.summary
        print(f"{kind:<10}{s['onsets']:>8}{s['range']:>8.2f}{s['random_range']:>8.2f}{s['random_range_ge']:>10.0%}"
              f"{s['move']:>8.2f}{s['random_move']:>8.2f}{s['random_move_ge']:>10.0%}{s['drift']:>+8.2f}")
        recs.append({"time": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "kind": "compression",
                     "symbol": args.symbol, "split": args.split, "tf": args.tf, "measure": kind,
                     "horizon": args.horizon, **s})
    print("\n'random ≥' = share of random draws with at least as large an average (low = compression "
          "is followed by bigger moves; high = by smaller ones).")
    if not args.no_log:
        with open(LOG, "a", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        total = sum(1 for line in LOG.read_text(encoding="utf-8").splitlines()
                    if line.strip() and json.loads(line).get("split") == args.split
                    and json.loads(line).get("symbol") == args.symbol)
        print(f"Tests logged for {args.symbol}/{args.split}: {total} "
              f"(about {0.05 * total:.1f} would pass a 5% bar by chance).")


if __name__ == "__main__":
    main()
