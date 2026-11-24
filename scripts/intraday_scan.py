"""Intraday signal scan (1m / 5m / 15m) across many coins; see baat.experiments.intraday.

Pre-registered (fixed 2026-11-24, before any scan was run):
  coins:   the 33 research coins (experiments/universes/research_v3.txt), USDT perpetuals
  design:  2022-01-01 to 2024-01-01
  test:    2025-01-01 to 2026-07-01 (2024 is a gap, unused)
  grid:    baat.experiments.intraday.default_grid() x {1m, 5m, 15m} x hold {1, 3, 6, 12}
           candles x direction {fade, follow}
  passes design when: net of taker costs > 0 bps per trade AND its t-statistic above the
           luck-adjusted threshold for the number of configurations (Bonferroni, 5%)
           AND net positive in at least 60% of months and 55% of coins
  passes test when (each design pass, same direction, once): net of taker costs > 0 with
           t > 2, and net positive in at least 60% of months
  hour-of-day: reported on design only (information, not a trading rule here)

Data: 1-minute candles per coin, either from a reference set (--version, e.g. v3) or a folder
of Hugging Face futures 1m files (--hf-dir, files named like BTC_USDT_USDT.parquet).

Examples:
    python scripts/intraday_scan.py design --version v3 --symbols-file experiments/universes/research_v3.txt
    python scripts/intraday_scan.py test --version v3 --symbols-file experiments/universes/research_v3.txt --configs output/intraday/design-passes.csv
"""

import argparse
from pathlib import Path

import pandas as pd

from baat.cli import setup_console
from baat.experiments.intraday import default_grid, hour_profile, scan_coin, summarize

PERIODS = {"design": ("2022-01-01", "2024-01-01"), "test": ("2025-01-01", "2026-07-01")}


def read_symbols(path: Path) -> list[str]:
    return [line.split(",")[0].strip().upper() for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")]


def load_1m(sym: str, args, start, end) -> pd.DataFrame | None:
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
    p.add_argument("--version", help="reference set with 1m candles (e.g. v3)")
    p.add_argument("--hf-dir", help="folder of Hugging Face futures 1m parquet files instead")
    p.add_argument("--configs", type=Path, help="test: the design passes (design-passes.csv)")
    p.add_argument("--out", type=Path, default=Path("output") / "intraday")
    args = p.parse_args()
    if args.stage == "test" and not args.configs:
        raise SystemExit("test needs --configs from the design run")
    start, end = PERIODS[args.stage]
    syms = read_symbols(args.symbols_file)
    grid = default_grid()
    btc = load_1m("BTCUSDT", args, start, end)
    allt, m1s = [], {}
    for s in syms:
        df = btc if s == "BTCUSDT" else load_1m(s, args, start, end)
        if df is None:
            print(f"  {s}: no 1m data in {start} to {end}, skipped")
            continue
        t = scan_coin(s, df, btc, grid)
        print(f"  {s}: {len(df):,} candles, {len(t):,} trades over all configurations", flush=True)
        allt.append(t)
        if args.stage == "design":
            m1s[s] = df
    tr = pd.concat(allt, ignore_index=True)
    days = (pd.Timestamp(end) - pd.Timestamp(start)).days
    n_configs = tr["config"].nunique() * 2
    summ = summarize(tr, n_configs, days)
    t_req = summ.attrs["t_required"]
    args.out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 60)
    cols = ["config", "direction", "trades_per_day", "gross_bps", "net_taker_bps", "t_net_taker",
            "net_maker_bps", "hit_rate", "months_net_taker_pos", "coins_net_taker_pos"]
    if args.stage == "design":
        passes = summ[(summ["net_taker_bps"] > 0) & (summ["t_net_taker"] > t_req)
                      & (summ["months_net_taker_pos"] >= 0.6) & (summ["coins_net_taker_pos"] >= 0.55)]
        print(f"\nDesign {start} to {end}: {len(tr):,} trades, {n_configs} configurations x directions; "
              f"luck-adjusted t threshold {t_req:.2f}")
        print("\nTop 15 by net (taker) bps per trade:")
        print(summ[cols].head(15).round(2).to_string(index=False))
        print("\nTop 10 by gross bps (what the effect is worth before costs):")
        print(summ.sort_values("gross_bps", ascending=False)[cols].head(10).round(2).to_string(index=False))
        print(f"\nDesign passes: {len(passes)}")
        if len(passes):
            print(passes[cols].round(2).to_string(index=False))
        passes[["config", "direction"]].to_csv(args.out / "design-passes.csv", index=False)
        hp = hour_profile(m1s)
        print("\nAverage return in each UTC hour (pooled, bps; |t| > 3 marked):")
        print(" ".join(f"{h:02d}:{r.mean_bps:+.1f}{'*' if abs(r.t) > 3 else ''}" for h, r in hp.iterrows()))
        hp.to_csv(args.out / "design-hours.csv")
    else:
        want = pd.read_csv(args.configs)
        sel = summ.merge(want, on=["config", "direction"])
        sel["passed"] = (sel["net_taker_bps"] > 0) & (sel["t_net_taker"] > 2) & (sel["months_net_taker_pos"] >= 0.6)
        print(f"\nTest {start} to {end} ({len(sel)} design passes, once):")
        print(sel[cols + ["passed"]].round(2).to_string(index=False) if len(sel) else "nothing to test")
    summ.to_csv(args.out / f"{args.stage}-summary.csv", index=False)
    print(f"\nSaved: {args.out / (args.stage + '-summary.csv')}")


if __name__ == "__main__":
    main()
