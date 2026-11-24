"""Short-term order-flow study on Binance futures trades (goal 2 feasibility).

Does the imbalance between aggressive buyers and sellers over the last 10-60 seconds
predict the next 10 seconds to 5 minutes by more than trading costs? See
baat.experiments.flow for the method.

Pre-registered split (fixed 2026-11-24 before looking at any trade data):
    design: BTCUSDT 2025-01, 2025-02, 2025-03  (cut-offs and the choice of setting)
    test:   BTCUSDT 2026-04, 2026-05, 2026-06  (once, with the design cut-offs)

Data: monthly aggTrades parquet files, e.g. from the Hugging Face dataset
Obliviongt/binance-futures-aggtrades (aggTrades/BTCUSDT/BTCUSDT-aggTrades-YYYY-MM.parquet).
1-second bars are cached next to each file (.seconds.parquet).

Examples:
    python scripts/flow_study.py design FILE1.parquet FILE2.parquet FILE3.parquet --out output/flow
    python scripts/flow_study.py test FILE4.parquet ... --thresholds output/flow/design-thresholds.json
"""

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from baat.cli import setup_console
from baat.experiments.flow import MAKER_RT_BPS, TAKER_RT_BPS, regular, seconds_from_trades, study


def load_seconds(path: Path) -> pd.DataFrame:
    if path.name.endswith(".seconds.parquet"):          # already reduced to 1-second bars
        return pd.read_parquet(path)
    cache = path.with_suffix(".seconds.parquet")
    if cache.exists() and cache.stat().st_mtime >= path.stat().st_mtime:
        return pd.read_parquet(cache)
    sec = seconds_from_trades(path)
    sec.to_parquet(cache)
    return sec


def main() -> None:
    setup_console()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["design", "test"])
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--thresholds", type=Path, help="design cut-offs (required for test)")
    p.add_argument("--q", type=float, default=0.05, help="share of seconds with the strongest |OFI| to trade on")
    p.add_argument("--out", type=Path, default=Path("output") / "flow")
    args = p.parse_args()
    if args.stage == "test" and not args.thresholds:
        raise SystemExit("test needs --thresholds from the design run")
    thr = ({int(k): v for k, v in json.loads(args.thresholds.read_text(encoding="utf-8")).items()} if args.thresholds else None)

    tables = []
    for f in args.files:
        print(f"{f.name}: building 1-second bars ...", flush=True)
        r = regular(load_seconds(f))
        print(f"  {len(r):,} seconds, {int(r['trades'].sum()):,} trades, "
              f"{r.index[0]:%Y-%m-%d} to {r.index[-1]:%Y-%m-%d}", flush=True)
        t, used = study(r, q=args.q, thresholds=thr)
        if thr is None:
            thr = used                       # the first design month fixes the cut-offs for the others
        m = re.search(r"\d{4}-\d{2}", f.name)
        tables.append(t.assign(month=m.group(0) if m else f.name))
    allt = pd.concat(tables)
    keys = ["window_s", "horizon_s"]
    summ = allt.groupby(keys).apply(lambda g: pd.Series({
        "corr": g["corr"].mean(), "t (avg)": g["t"].mean(), "trades/day": g["trades_per_day"].mean(),
        "gross bps": (g["gross_bps"] * g["trades"]).sum() / g["trades"].sum(),
        "hit rate": (g["hit_rate"] * g["trades"]).sum() / g["trades"].sum(),
        "months gross > 0": int((g["gross_bps"] > 0).sum()),
    }), include_groups=False).reset_index()
    summ["net taker bps"] = summ["gross bps"] - TAKER_RT_BPS
    summ["net maker bps"] = summ["gross bps"] - MAKER_RT_BPS
    pd.set_option("display.width", 200)
    print(f"\n{args.stage}: order-flow imbalance over w seconds -> return over the next h seconds "
          f"({len(args.files)} months)")
    print("corr / t: predictive strength on non-overlapping samples. The rule trades the strongest "
          f"{args.q:.0%} of seconds in the signal's direction, holding h seconds.")
    print(f"Costs per round trip: taker {TAKER_RT_BPS:g} bps, maker {MAKER_RT_BPS:g} bps (maker assumes "
          f"fills, which is optimistic).\n")
    print(summ.round(3).to_string(index=False))
    best = summ.loc[summ["net maker bps"].idxmax()]
    print(f"\nBest after maker costs: w={int(best['window_s'])}s, h={int(best['horizon_s'])}s: gross "
          f"{best['gross bps']:.2f} bps per trade, net {best['net maker bps']:+.2f} (maker) / "
          f"{best['net taker bps']:+.2f} (taker), {best['trades/day']:.0f} trades a day")
    args.out.mkdir(parents=True, exist_ok=True)
    allt.to_csv(args.out / f"{args.stage}-by-month.csv", index=False)
    summ.to_csv(args.out / f"{args.stage}-summary.csv", index=False)
    if args.stage == "design":
        (args.out / "design-thresholds.json").write_text(json.dumps({str(k): v for k, v in thr.items()}), encoding="utf-8")
        print(f"Cut-offs saved: {args.out / 'design-thresholds.json'}")


if __name__ == "__main__":
    main()
