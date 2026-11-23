"""Re-read a saved experiment results CSV and print the across-coins summary.

Useful to look at a finished run again (sorted differently, or with columns
added later) without re-running it. With no file given, uses the newest CSV
for the experiment name in output/experiments/.

Examples:
    python scripts/summarize_experiment.py pattern_vs_channel
    python scripts/summarize_experiment.py output/experiments/pattern_vs_channel-20261123-101500.csv --sort median_sharpe
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from baat.cli import setup_console
from baat.experiments import symbol_summary


def main() -> None:
    setup_console()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("target", help="a results CSV, or an experiment name (newest CSV in --dir)")
    p.add_argument("--dir", type=Path, default=Path("output") / "experiments")
    p.add_argument("--sort", default="median_sharpe",
                   choices=["median_sharpe", "median_return", "symbols_profitable", "median_ret_dd", "worst_sharpe"])
    p.add_argument("--top", type=int, default=30)
    args = p.parse_args()

    path = Path(args.target)
    if not path.exists():
        found = sorted(f for f in args.dir.glob(f"{args.target}-*.csv")
                       if not f.stem.endswith(("-folds", "-by-coin")))
        if not found:
            raise SystemExit(f"No results CSV for {args.target!r} in {args.dir}")
        path = found[-1]
    t = pd.read_csv(path)
    if "combination" not in t:     # files saved before the combination column existed
        t["combination"] = t["label"].str.split(" | ", n=1, regex=False).str[-1]
    if "symbol" not in t:
        t["symbol"] = "?"
    s = symbol_summary(t)
    if s.empty:
        raise SystemExit("Only one coin in this file: nothing to summarise across coins")
    s = s.sort_values(args.sort, ascending=False).head(args.top)
    fmt = lambda f: (lambda x: "-" if pd.isna(x) else f.format(x))
    print(f"{path}\n")
    print(pd.DataFrame({
        "combination": s["combination"],
        "coins +": (s["symbols_profitable"] * s["symbols"]).round().astype(int).astype(str) + "/" + s["symbols"].astype(str),
        "med return": s["median_return"].map(fmt("{:+.1%}")),
        "worst": s["worst_return"].map(fmt("{:+.1%}")),
        "med Sharpe": s["median_sharpe"].map(fmt("{:.2f}")),
        "worst Sharpe": s["worst_sharpe"].map(fmt("{:.2f}")),
        "med ret/DD": s["median_ret_dd"].map(fmt("{:.1f}")),
        "med max DD": s["median_max_dd"].map(fmt("{:.0%}")),
        "trades": s["trades"],
    }).to_string(index=False))


if __name__ == "__main__":
    main()
