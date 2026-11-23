"""Run an experiment file and rank every combination honestly.

An experiment file defines `EXPERIMENT = Experiment(...)` (see experiments/).
Every combination is appended to experiments/trials.jsonl, and the Deflated
Sharpe Ratio counts all trials ever logged for the same symbol(s) and split.

With `symbols=[...]` in the experiment (and a reference set holding those
coins, e.g. one built by scripts/import_hf_klines.py), every combination runs
on every coin, and a second table shows how each setting did across coins.

Examples:
    python scripts/run_experiment.py experiments/trend_baseline.py
    python scripts/run_experiment.py experiments/trend_baseline.py --top 5 --show
    python scripts/run_experiment.py experiments/trend_baseline.py --no-log   # dry run, not counted
"""

import argparse
import runpy
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from baat.cli import setup_console
from baat.experiments import DEFAULT_LOG, run_experiment


def main() -> None:
    setup_console()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file", type=Path)
    p.add_argument("--top", type=int, default=10, help="rows to print and curves to chart")
    p.add_argument("--random-runs", type=int, help="override the experiment's random runs")
    p.add_argument("--symbols", help="comma-separated coins, overriding the experiment's (e.g. BTCUSDT,ETHUSDT)")
    p.add_argument("--version", help="reference set to use, e.g. v2 (default: BAAT_REFERENCE_VERSION or v1)")
    p.add_argument("--split", help="override the experiment's split (train, validation, ...)")
    p.add_argument("--timeframes", help="override the experiment's timeframes, comma-separated (e.g. 4h,1d)")
    p.add_argument("--start", help="evaluate only from this date, YYYY-MM-DD (within the split)")
    p.add_argument("--end", help="evaluate only before this date, YYYY-MM-DD")
    p.add_argument("--jobs", type=int, default=1,
                   help="coins to test at the same time (one CPU core each); e.g. 8 on a 12-thread machine")
    p.add_argument("--no-log", action="store_true", help="don't append to the trial log (dry run)")
    p.add_argument("--out", type=Path, default=Path("output") / "experiments")
    p.add_argument("--show", action="store_true")
    args = p.parse_args()

    exp = runpy.run_path(str(args.file))["EXPERIMENT"]
    if args.random_runs is not None:
        exp.random_runs = args.random_runs
    if args.symbols:
        exp.symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    if args.version:
        exp.version = args.version
    if args.split:
        exp.split = args.split
    if args.timeframes:
        exp.timeframes = [t.strip() for t in args.timeframes.split(",") if t.strip()]
    if args.start:
        exp.start = args.start
    if args.end:
        exp.end = args.end
    overrides = {k: getattr(exp, k) for k in ("random_runs", "symbols", "version", "split", "timeframes",
                                               "start", "end")}
    coins = ", ".join(exp.symbol_list())
    strategy_name = getattr(exp.strategy, "__name__", exp.strategy)
    print(f"Experiment {exp.name}: {strategy_name} on {coins} {exp.timeframes}, split {exp.split}, "
          f"{exp.folds} folds")
    if exp.notes:
        print(exp.notes)
    if exp.start or exp.end:
        print(f"Evaluation window: {exp.start or 'split start'} to {exp.end or 'split end'}")
    res = run_experiment(exp, log_path=None if args.no_log else DEFAULT_LOG, jobs=args.jobs,
                         source=(args.file.resolve(), overrides))
    t = res.table

    print(f"\n{len(t)} combinations this run; {res.n_trials_total} trials counted for {coins} / {exp.split} "
          f"(Deflated Sharpe uses this number).\n")
    show = t.head(args.top).copy()
    fmt = pd.DataFrame({
        "combination": show["label"],
        "trades": show["trades"],
        "return": show["return"].map("{:+.1%}".format),
        "max DD": show["max_dd"].map("{:.0%}".format),
        "folds +": show["folds_profitable"].astype(str) + f"/{exp.folds}",
        "random ≥": show["random_better"].map(lambda x: "-" if pd.isna(x) else f"{x:.0%}"),
        "neighbours": show["neighbour_median_return"].map(lambda x: "-" if pd.isna(x) else f"{x:+.1%}"),
        "PSR": show["psr"].map(lambda x: "-" if pd.isna(x) else f"{x:.2f}"),
        "DSR": show["dsr"].map(lambda x: "-" if pd.isna(x) else f"{x:.2f}"),
    })
    print(fmt.to_string(index=False))

    def pct(x):
        return "-" if pd.isna(x) else f"{x:.0%}"

    def num(x, f="{:+.2f}"):
        return "-" if pd.isna(x) else f.format(x)

    print("\nTrade detail (same rows): R = result in units of the initial risk; MFE = best open profit in R")
    print(pd.DataFrame({
        "combination": show["label"],
        "Sharpe": show["sharpe_ann"].map(lambda x: num(x, "{:.2f}")),
        "ret/DD": (show["return"] / show["max_dd"].abs()).map(lambda x: num(x, "{:.1f}")),
        "win": show["win_rate"].map(pct),
        "avg R": show["avg_r"].map(num),
        "longs (n, avg R)": [f"{int(n)}, {num(r)}" for n, r in zip(show["long_trades"], show["long_avg_r"])],
        "shorts (n, avg R)": [f"{int(n)}, {num(r)}" for n, r in zip(show["short_trades"], show["short_avg_r"])],
        "avg win/loss R": [f"{num(w)}/{num(l)}" for w, l in zip(show["avg_win_r"], show["avg_loss_r"])],
        "MFE med": show["mfe_median"].map(lambda x: num(x, "{:.2f}")),
        "reach 3R": show["reach_3r"].map(pct),
        "win gave back R": show["winners_gave_back_r"].map(lambda x: num(x, "{:.2f}")),
    }).to_string(index=False))
    if "long_bull_trades" in show:
        def cell(n, r):
            return "-" if not n else f"{int(n)}, {r:+.2f}"
        print("\nBy market regime (BTC above / below its 200-day average at entry): trades, average R")
        print(pd.DataFrame({
            "combination": show["label"],
            "longs, bull": [cell(n, r) for n, r in zip(show["long_bull_trades"], show["long_bull_avg_r"])],
            "longs, bear": [cell(n, r) for n, r in zip(show["long_bear_trades"], show["long_bear_avg_r"])],
            "shorts, bull": [cell(n, r) for n, r in zip(show["short_bull_trades"], show["short_bull_avg_r"])],
            "shorts, bear": [cell(n, r) for n, r in zip(show["short_bear_trades"], show["short_bear_avg_r"])],
        }).to_string(index=False))
    if len(res.by_combination):
        s = res.by_combination.head(args.top)
        print("\nAcross coins (an edge should show up on most of them, not just one):")
        print(pd.DataFrame({
            "combination": s["combination"],
            "coins +": (s["symbols_profitable"] * s["symbols"]).round().astype(int).astype(str)
                       + "/" + s["symbols"].astype(str),
            "median return": s["median_return"].map("{:+.1%}".format),
            "worst": s["worst_return"].map("{:+.1%}".format),
            "best": s["best_return"].map("{:+.1%}".format),
            "med Sharpe": s["median_sharpe"].map(lambda x: "-" if pd.isna(x) else f"{x:.2f}"),
            "worst Sharpe": s["worst_sharpe"].map(lambda x: "-" if pd.isna(x) else f"{x:.2f}"),
            "med ret/DD": s["median_ret_dd"].map(lambda x: "-" if pd.isna(x) else f"{x:.1f}"),
            "beat buy & hold": s["beat_buy_hold"].map("{:.0%}".format),
            "trades": s["trades"],
        }).to_string(index=False))
    print()
    for key, bh in res.buy_hold.items():
        print(f"Buy and hold {key}: {bh.iloc[-1] / exp.budget - 1:+.1%}")
    print("\nWalk-forward (pick the best on earlier folds, trade it in the next):")
    for w in res.walk_forward.itertuples():
        where = f"{w.symbol} {w.tf}" if len(exp.symbol_list()) > 1 else w.tf
        print(f"  {where}: {w.walk_forward_return:+.1%} vs buy-and-hold {w.buy_hold_same_folds:+.1%} "
              f"and median combination {w.median_combo_same_folds:+.1%} over the same folds")

    best = t.iloc[0]
    print("\nHow to read: DSR above 0.95 means the best result is unlikely to be luck even after "
          "counting every trial. 'random ≥' is the share of random-entry runs that did as well "
          "(want under 5%). 'folds +' shows whether it worked throughout.")
    verdict = ("PASSES the significance bar" if best["dsr"] > 0.95 and best["random_better"] < 0.05
               else "does NOT pass the significance bar")
    print(f"Best combination ({best['label']}) {verdict}.")

    args.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    t.to_csv(args.out / f"{exp.name}-{stamp}.csv", index=False)
    res.folds.to_csv(args.out / f"{exp.name}-{stamp}-folds.csv", index=False)
    if len(res.by_combination):
        res.by_combination.to_csv(args.out / f"{exp.name}-{stamp}-by-coin.csv", index=False)
    fig = go.Figure()
    for tf, bh in res.buy_hold.items():
        fig.add_trace(go.Scatter(x=bh.index, y=bh, name=f"Buy and hold {tf}", line=dict(dash="dash", width=1.5)))
    for label in t["label"].head(args.top):
        eq = res.equity[label]
        fig.add_trace(go.Scatter(x=eq.index, y=eq, name=label, line=dict(width=1.5)))
    fig.add_hline(y=exp.budget, line_dash="dot", opacity=0.5)
    fig.update_layout(title=f"{exp.name}: top {min(args.top, len(t))} of {len(t)} by Deflated Sharpe "
                            f"({res.n_trials_total} trials counted)",
                      template="plotly_dark", height=700, yaxis_title="Account value (USDT)",
                      legend=dict(orientation="h", y=-0.15))
    html = args.out / f"{exp.name}-{stamp}.html"
    fig.write_html(html, include_plotlyjs="cdn")
    print(f"\nResults: {args.out / (exp.name + '-' + stamp + '.csv')}\nChart:   {html}")
    if args.show:
        fig.show(renderer="browser")


if __name__ == "__main__":
    main()
