"""Fading extreme moves with limit orders (1-minute simulation); see baat.experiments.limitfade.

Pre-registered (fixed 2026-11-24, before any run):
  coins:   the 33 research coins (experiments/universes/research_v3.txt), USDT perpetuals
  design:  2022-01-01 to 2024-01-01;  test: 2025-01-01 to 2026-07-01 (once)
  grid:    limitfade.default_grid(): 5 signals x {5m, 15m} x offset {0, 0.25, 0.5} x hold
           {3, 6, 12} candles x exit {time, target} = 180 configurations
  passes design when: net of costs > 0 bps per trade with t above the luck-adjusted
           threshold (Bonferroni 5% over the configurations), net positive in at least 60% of
           months and 55% of coins, and at least 2 trades a day across all coins
  passes test when (each design pass, once): net > 0 with t > 2, 60% of months positive

Examples:
    python scripts/limit_fade_scan.py design --hf-dir DIR --symbols-file experiments/universes/research_v3.txt
    python scripts/limit_fade_scan.py test --hf-dir DIR --symbols-file experiments/universes/research_v3.txt --configs output/limitfade/design-passes.csv
"""

import argparse
from pathlib import Path

import pandas as pd

from baat.cli import setup_console
from baat.experiments.limitfade import default_grid, label, simulate, summarize

PERIODS = {"design": ("2022-01-01", "2024-01-01"), "test": ("2025-01-01", "2026-07-01")}


def read_symbols(path: Path) -> list[str]:
    return [line.split(",")[0].strip().upper() for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")]


def load_1m(sym, args, start, end):
    try:
        if args.hf_dir:
            from baat.data.hf import read_hf_parquet
            p = Path(args.hf_dir) / f"{sym[:-4]}_USDT_USDT.parquet"
            if not p.exists():
                return None
            df = read_hf_parquet(p)
        else:
            from baat.data import load_ohlcv
            df = load_ohlcv(sym, "1m", version=args.version)
    except (FileNotFoundError, ValueError):
        return None
    df = df[(df.index >= pd.Timestamp(start, tz="UTC")) & (df.index < pd.Timestamp(end, tz="UTC"))]
    return df if len(df) > 1440 * 30 else None


def main() -> None:
    setup_console()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["design", "test"])
    p.add_argument("--symbols-file", type=Path, required=True)
    p.add_argument("--version")
    p.add_argument("--hf-dir")
    p.add_argument("--configs", type=Path)
    p.add_argument("--out", type=Path, default=Path("output") / "limitfade")
    args = p.parse_args()
    if args.stage == "test" and not args.configs:
        raise SystemExit("test needs --configs from the design run")
    start, end = PERIODS[args.stage]
    cfgs = default_grid()
    if args.stage == "test":
        want = set(pd.read_csv(args.configs)["config"])
        cfgs = [c for c in cfgs if label(c) in want]
        if not cfgs:
            raise SystemExit("no design passes to test")
    parts = []
    for s in read_symbols(args.symbols_file):
        df = load_1m(s, args, start, end)
        if df is None:
            print(f"  {s}: no 1m data, skipped")
            continue
        t = simulate(s, df, cfgs)
        print(f"  {s}: {int(t['filled'].sum()):,} fills of {len(t):,} orders", flush=True)
        parts.append(t)
    tr = pd.concat(parts, ignore_index=True)
    days = (pd.Timestamp(end) - pd.Timestamp(start)).days
    summ = summarize(tr, days)
    t_req = summ.attrs["t_required"]
    args.out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 230)
    pd.set_option("display.max_colwidth", 60)
    cols = ["config", "trades_per_day", "fill_rate", "gross_bps", "cost_bps", "net_bps", "t_net", "hit_rate",
            "avg_minutes", "months_pos", "coins_pos"]
    if args.stage == "design":
        passes = summ[(summ["net_bps"] > 0) & (summ["t_net"] > t_req) & (summ["months_pos"] >= 0.6)
                      & (summ["coins_pos"] >= 0.55) & (summ["trades_per_day"] >= 2)]
        print(f"\nDesign {start} to {end}: {len(summ)} configurations; luck-adjusted t threshold {t_req:.2f}")
        print("\nTop 20 by net bps per trade (at least 2 trades a day):")
        print(summ[summ["trades_per_day"] >= 2][cols].head(20).round(2).to_string(index=False))
        print(f"\nDesign passes: {len(passes)}")
        if len(passes):
            print(passes[cols].round(2).to_string(index=False))
        passes[["config"]].to_csv(args.out / "design-passes.csv", index=False)
    else:
        summ["passed"] = (summ["net_bps"] > 0) & (summ["t_net"] > 2) & (summ["months_pos"] >= 0.6)
        print(f"\nTest {start} to {end} ({len(summ)} design passes, once):")
        print(summ[cols + ["passed"]].round(2).to_string(index=False))
    summ.to_csv(args.out / f"{args.stage}-summary.csv", index=False)
    tr.to_parquet(args.out / f"{args.stage}-trades.parquet")
    print(f"\nSaved: {args.out / (args.stage + '-summary.csv')}")


if __name__ == "__main__":
    main()
