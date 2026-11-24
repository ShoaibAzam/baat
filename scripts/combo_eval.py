"""Combine the chosen ML version with the trend system (and carry), on the 2022-2024 windows.

Inputs (all produced earlier, out-of-sample per window):
  - ML: early-<name>.csv / compare-<name>.csv and their -predictions.parquet (scripts/ml_model.py)
  - trend daily returns per strategy (--trend-daily CSV, columns e.g. trend_top5) and per coin
    (--trend-coins CSV: the all-coins EMA 150 system's daily return per coin)
  - optional carry daily returns (--carry-daily CSV)

Combinations (fixed before running; see experiments/hypotheses/H7.md when written):
  combo_rp        risk parity of trend_top5 and the ML book (inverse 90-day volatility, monthly)
  combo_eq        equal shares of the two, monthly
  trend_filtered  the all-coins EMA 150 system traded only in coins the ML ranks in its top half
  combo_rp_carry  combo_rp with 20% of capital in carry (5-coin, 7-day signal, no leverage)

Prints yearly return, Sharpe, worst drawdown and bad-luck drawdown per window and overall, and
saves the daily returns of every combination for the gate.
"""

import argparse
from pathlib import Path

import pandas as pd

from baat.cli import setup_console
from baat.experiments.combine import combine, filtered, to_daily
from baat.experiments.portfolio import _stats, drawdown_risk

WINDOWS = {"early": ("2022-01-01", "2023-07-01"), "compare": ("2023-07-01", "2025-01-01")}


def stem(name: str) -> str:
    return name.replace(" ", "_").replace("/", "-")


def main() -> None:
    setup_console()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ml", required=True, help="ML version name")
    p.add_argument("--ml-dir", type=Path, required=True)
    p.add_argument("--trend-daily", type=Path, required=True)
    p.add_argument("--trend-coins", type=Path, required=True)
    p.add_argument("--carry-daily", type=Path)
    p.add_argument("--stages", default="early,compare")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    trend = pd.read_csv(args.trend_daily, index_col=0, parse_dates=True)
    coins = pd.read_csv(args.trend_coins, index_col=0, parse_dates=True)
    carry = pd.read_csv(args.carry_daily, index_col=0, parse_dates=True) if args.carry_daily else None
    series = {}
    for st in args.stages.split(","):
        a, b = WINDOWS.get(st, ("2025-01-01", "2026-07-01"))
        ml = to_daily(pd.read_csv(args.ml_dir / f"{st}-{stem(args.ml)}.csv", index_col=0, parse_dates=True)["net"])
        preds = pd.read_parquet(args.ml_dir / f"{st}-{stem(args.ml)}-predictions.parquet")
        idx = ml.index[(ml.index >= pd.Timestamp(a, tz="UTC")) & (ml.index < pd.Timestamp(b, tz="UTC"))]
        t5 = trend["trend_top5"].reindex(idx)
        both = pd.DataFrame({"trend": t5, "ml": ml.reindex(idx)})
        rp, _ = combine(both, "risk_parity")
        eq, _ = combine(both, "equal")
        cw = coins.loc[(coins.index >= idx[0]) & (coins.index <= idx[-1])]
        tf = filtered(cw, preds, keep=0.5).reindex(idx).fillna(0.0)
        d = {"trend_top5": t5, "ml": ml.reindex(idx), "combo_rp": rp, "combo_eq": eq, "trend_filtered": tf}
        if carry is not None:
            d["combo_rp_carry"] = 0.8 * rp + 0.2 * carry["carry_7d_nolev"].reindex(idx).fillna(0.0)
        for k, s in d.items():
            series.setdefault(k, []).append(s)
        print(f"\n{st} {a} to {b}: correlation trend/ML {both.corr().iloc[0, 1]:+.2f}")
        for k, s in d.items():
            x = _stats(s.dropna())
            print(f"  {k:<16}{x['cagr']:+8.1%}  Sharpe {x['sharpe']:5.2f}  worst {x['max_dd']:7.1%}")
    allp = pd.DataFrame({k: pd.concat(v) for k, v in series.items()}).sort_index()
    print("\nAll windows together:")
    for k in allp.columns:
        s = allp[k].dropna()
        x, dr = _stats(s), drawdown_risk(s)
        y = (1 + s).groupby(s.index.year).prod() - 1
        print(f"  {k:<16}{x['cagr']:+8.1%}  Sharpe {x['sharpe']:5.2f}  worst {x['max_dd']:7.1%}  bad-luck 10y "
              f"{dr['bad']:7.1%}   " + " ".join(f"{yy}:{v:+.0%}" for yy, v in y.items()))
    args.out.mkdir(parents=True, exist_ok=True)
    allp.to_csv(args.out / f"combos-{args.stages.replace(',', '-')}.csv")


if __name__ == "__main__":
    main()
