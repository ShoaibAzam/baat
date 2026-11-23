"""Run several portfolio candidates on the same coins and compare them side by side.

A candidates file defines CANDIDATES = [dict(name=..., components=[(factory, params), ...],
overlay=dict(target_vol=...) or absent, universe=dict(top=N) or absent)] (see
experiments/h3_candidates.py and baat.experiments.candidates). Each runs as one account
across all coins (scripts/portfolio.py's method: equal share per coin, weekly
rebalancing, costs), by default with real funding where data exists.

Every candidate run is logged in experiments/portfolio_trials.jsonl (the gate's
deflated Sharpe counts them), and the daily returns of all candidates are saved
as one CSV, which scripts/gate.py can reuse with --daily.

Example:
    python scripts/compare_portfolios.py experiments/h2_candidates.py --version v3 --symbols-file experiments/universes/research_v3.txt --jobs 8
"""

import argparse
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from baat.backtest import PROFILES
from baat.cli import setup_console
from baat.experiments.candidates import load_candidates, read_symbols_file, run_candidate
from baat.experiments.portfolio import drawdown_risk, goal_size, log_portfolio_trial


def pct(x):
    return "-" if x != x else f"{x:+.1%}"


def main() -> None:
    setup_console()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file", type=Path)
    p.add_argument("--symbols", help="comma-separated coins")
    p.add_argument("--symbols-file", type=Path)
    p.add_argument("--version")
    p.add_argument("--split", default="all", help="default all (2020 to the end of the data)")
    p.add_argument("--start")
    p.add_argument("--end")
    p.add_argument("--tf", default="4h")
    p.add_argument("--warmup-days", type=float, default=210)
    p.add_argument("--rebalance", default="weekly", choices=["daily", "weekly", "monthly"])
    p.add_argument("--flat-funding", action="store_true",
                   help="charge the flat 0.01%%/8h everywhere instead of real funding where available")
    p.add_argument("--slippage", type=float)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--only", help="run only candidates whose name contains this text")
    p.add_argument("--out", type=Path, default=Path("output") / "compare")
    args = p.parse_args()

    cands, _ = load_candidates(args.file)
    if args.only:
        cands = [c for c in cands if args.only.lower() in c["name"].lower()]
    symbols = [s.strip().upper() for s in (args.symbols or "").split(",") if s.strip()]
    if args.symbols_file:
        symbols += read_symbols_file(args.symbols_file)
    if not symbols:
        raise SystemExit("give --symbols or --symbols-file")
    costs = PROFILES["binance_usdm"]
    if args.slippage is not None:
        costs = costs.with_(slippage=args.slippage)
    print(f"{len(cands)} candidates on {len(symbols)} coins, {args.tf}, split {args.split}, "
          f"{'flat' if args.flat_funding else 'real (where available)'} funding, {args.rebalance} rebalancing\n")

    rows, yearly, regimes, dailies, goals = [], {}, {}, {}, []
    for c in cands:
        print(f"- {c['name']} ...", flush=True)
        res = run_candidate(c, symbols, args.version, split=args.split, jobs=args.jobs, costs=costs,
                            start=args.start, end=args.end, tf=args.tf, warmup_days=args.warmup_days,
                            rebalance=args.rebalance, real_funding=not args.flat_funding)
        dailies[c["name"]] = res.portfolio
        if not (args.start or args.end):
            log_portfolio_trial(c["name"], symbols, args.version, args.split, res.portfolio,
                                {"file": str(args.file), "tf": args.tf, "rebalance": args.rebalance},
                                engine=c.get("engine", "portfolio"))
        s = res.stats["strategy"]
        rows.append({"candidate": c["name"], "per year": s["cagr"], "volatility": s["vol"], "Sharpe": s["sharpe"],
                     "worst drawdown": s["max_dd"], "Calmar": s["calmar"], "months +": s["positive_months"],
                     "coins": len(res.coins), "real-funding coins": res.stats["costs"]["real_funding_coins"]})
        dr, g = drawdown_risk(res.portfolio), goal_size(res.portfolio)
        goals.append({"candidate": c["name"], "per year": s["cagr"], "worst loss (history)": s["max_dd"],
                      "typical worst loss (10y)": dr["typical"], "bad-luck worst loss (1 in 10)": dr["bad"],
                      "size for goal 1": g["scale"], "per year at that size": g["cagr"],
                      "goal 1 (+20%/yr)": "yes" if g["cagr"] >= 0.20 else "no", "capped": g["capped"]})
        if "carry" in res.stats:
            k = res.stats["carry"]
            print(f"    held {k['average_coins_held']:.1f} coins on average; squeeze days {k['squeeze_days']} "
                  f"(perp rose more than {1 / k['leverage'] - 0.05:.0%} in a day while held); negative-funding "
                  f"days {k['negative_funding_days']} of {k['held_coin_days']} held coin-days", flush=True)
        yearly[c["name"]] = res.yearly["strategy"]
        if len(res.regime):
            regimes[c["name"]] = res.regime.set_index("market")["strategy Sharpe"]
        hold = res.yearly["equal-weight hold"]
    t = pd.DataFrame(rows)
    print("\nAll years, one account across all coins:")
    f = t.copy()
    for col in ("per year", "worst drawdown"):
        f[col] = f[col].map(pct)
    f["volatility"] = f["volatility"].map(lambda v: f"{v:.1%}")
    f["months +"] = f["months +"].map(lambda v: f"{v:.0%}")
    for col in ("Sharpe", "Calmar"):
        f[col] = f[col].map(lambda v: "-" if v != v else f"{v:.2f}")
    print(f.to_string(index=False))

    gt = pd.DataFrame(goals)
    print("\nIn goal terms (GOALS.md): worst losses expected over 10 years of trading like this (history "
          "resampled in 30-day blocks), and the size at which the bad-luck worst loss is -25%:")
    gf = gt.drop(columns=["capped"]).copy()
    for col in ("per year", "worst loss (history)", "typical worst loss (10y)", "bad-luck worst loss (1 in 10)",
                "per year at that size"):
        gf[col] = gf[col].map(pct)
    gf["size for goal 1"] = [("-" if v != v else f"{v:.2f}x") + (" (cap)" if cap else "")
                             for v, cap in zip(gt["size for goal 1"], gt["capped"])]
    print(gf.to_string(index=False))
    print("  'size' scales every position (1.00x = as tested). Real crashes can be worse than any in the history.")

    y = pd.DataFrame(yearly)
    y["equal-weight hold"] = hold
    print("\nBy calendar year:")
    print(y.T.map(pct).to_string())
    if regimes:
        print("\nSharpe by market (BTC above / below its 200-day average):")
        print(pd.DataFrame(regimes).T.map(lambda v: "-" if v != v else f"{v:.2f}").to_string())

    args.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    t.to_csv(args.out / f"{args.file.stem}-{stamp}.csv", index=False)
    pd.DataFrame(dailies).to_csv(args.out / f"{args.file.stem}-{stamp}-daily.csv")
    y.to_csv(args.out / f"{args.file.stem}-{stamp}-yearly.csv")
    print(f"\nSaved: {args.out / (args.file.stem + '-' + stamp + '.csv')} (and -daily.csv, -yearly.csv)")


if __name__ == "__main__":
    main()
