"""Simulate a strategy with a budget, Binance costs and risk rules.

Prints the results next to buy-and-hold and random entries (same risk rules
and costs), and writes a trades CSV and an HTML chart.

Strategies come from three places:
  --strategy NAME   a built-in (ema_cross, random) or library strategy
                    (sr_bounce, sr_bounce_obv, sr_breakout, ...; see --list)
  --file PATH       your own file defining `strategy = RuleStrategy(...)`
                    (see strategies/example_sr_obv_rsi.py)

Confluence filters can be added to ANY rule-based strategy:
  --filter PATH     a file defining `long_filter` and/or `short_filter`
                    conditions; entries then also require them
                    (see strategies/filters/mtf_trend_momentum.py)

Examples:
    python scripts/backtest.py                                    # EMA 9/21 cross, 1h, train
    python scripts/backtest.py --strategy sr_bounce_obv --param obv_bars=20
    python scripts/backtest.py --file strategies/example_sr_obv_rsi.py --show
    python scripts/backtest.py --file strategies/example_mtf_confluence.py --tf 15m --risk-preset pattern_partial
    python scripts/backtest.py --list
    python scripts/backtest.py --strategy sr_bounce --tf 15m --filter strategies/filters/mtf_trend_momentum.py
    python scripts/backtest.py --param fast=20 --param slow=50 --tf 4h
    python scripts/backtest.py --direction long --profile binance_spot
    python scripts/backtest.py --risk 0.005 --stop-atr 2 --target-atr none --show
"""

import argparse
import runpy
from pathlib import Path

import pandas as pd

from dataclasses import replace

from baat.cli import add_risk_args, risk_from_args, setup_console
from baat.backtest import (
    PROFILES, RISK_PRESETS, STRATEGIES, Risk, buy_and_hold, parse_stop, parse_target,
    random_entry_benchmark, risk_preset, run_backtest,
)
from baat.data import load_ohlcv
from baat.signals import LIBRARY
from baat.viz import backtest_chart

ALL_STRATEGIES = {**STRATEGIES, **LIBRARY}


def parse_value(v: str):
    """'20' -> 20, '0.5' -> 0.5, 'true'/'false' -> bool, anything else stays text."""
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    if v.lower() in ("true", "false"):
        return v.lower() == "true"
    return v


def parse_params(items):
    """NAME=VALUE pairs from --param into keyword arguments."""
    out = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"--param needs NAME=VALUE, got {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = parse_value(v.strip())
    return out


def main() -> None:
    setup_console()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--strategy", default="ema_cross", choices=sorted(ALL_STRATEGIES))
    p.add_argument("--file", type=Path, help="python file defining `strategy`")
    p.add_argument("--filter", type=Path, help="python file defining long_filter / short_filter conditions")
    p.add_argument("--list", action="store_true", help="list available strategies and exit")
    p.add_argument("--param", action="append", metavar="NAME=VALUE", help="strategy parameter, repeatable")
    p.add_argument("--symbol", default="BTCUSDT")
    p.add_argument("--tf", default="1h")
    p.add_argument("--split", default="train", help="a split from the reference manifest (train, holdout, ...) or all")
    p.add_argument("--profile", default="binance_usdm", choices=sorted(PROFILES), help="fees and exchange rules")
    p.add_argument("--direction", default="both", choices=["both", "long", "short"])
    p.add_argument("--budget", type=float, default=10_000)
    add_risk_args(p)
    p.add_argument("--warmup", type=int, default=100, help="candles used only to warm up indicators")
    p.add_argument("--random-runs", type=int, default=50)
    p.add_argument("--out", type=Path, default=Path("output"))
    p.add_argument("--show", action="store_true")
    args = p.parse_args()

    if args.list:
        for name, factory in sorted(ALL_STRATEGIES.items()):
            doc = (factory.__doc__ or "").strip().splitlines()[0] if factory.__doc__ else ""
            print(f"{name:<22}{doc}")
        return

    df = load_ohlcv(args.symbol, args.tf, split=None if args.split == "all" else args.split)
    if args.file:
        ns = runpy.run_path(str(args.file))
        if "strategy" not in ns:
            raise SystemExit(f"{args.file} must define a variable named `strategy`")
        strategy = ns["strategy"]
    else:
        strategy = ALL_STRATEGIES[args.strategy](**parse_params(args.param))
    if args.filter:
        if not hasattr(strategy, "with_filters"):
            raise SystemExit("--filter works with rule-based strategies (library or --file ones)")
        fns = runpy.run_path(str(args.filter))
        strategy = strategy.with_filters(long=fns.get("long_filter"), short=fns.get("short_filter"),
                                         name=f"{strategy.name}+{args.filter.stem}")
    risk = risk_from_args(args, strategy)
    costs = PROFILES[args.profile]
    start = df.index[min(args.warmup, len(df) - 1)]

    res = run_backtest(df, strategy, risk=risk, costs=costs, initial_cash=args.budget,
                       direction=args.direction, start=start)
    bh = buy_and_hold(df, args.budget, costs, start=start)
    rnd = random_entry_benchmark(df, res, runs=args.random_runs) if args.random_runs else pd.DataFrame()
    m = res.metrics

    print(f"{strategy.name} on {args.symbol} {args.tf} ({args.split}), {start:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d}")
    if hasattr(strategy, "describe"):
        print(strategy.describe())
    print(f"budget {args.budget:,.0f} USDT, {costs.name} costs, direction {args.direction}")
    print(f"risk: {risk.describe()}\n")
    rows = [
        ("Final value (USDT)", f"{m['final']:,.0f}", f"{bh.iloc[-1]:,.0f}",
         f"{rnd['final'].median():,.0f}" if len(rnd) else "-"),
        ("Return", f"{m['total_return']:+.1%}", f"{bh.iloc[-1] / args.budget - 1:+.1%}",
         f"{rnd['total_return'].median():+.1%}" if len(rnd) else "-"),
        ("Max drawdown", f"{m['max_drawdown']:.1%}", f"{(bh / bh.cummax() - 1).min():.1%}",
         f"{rnd['max_drawdown'].median():.1%}" if len(rnd) else "-"),
        ("Trades (long/short)", f"{m['trades']} ({m['longs']}/{m['shorts']})", "1",
         f"{rnd['trades'].median():.0f}" if len(rnd) else "-"),
        ("Win rate", f"{m['win_rate']:.0%}", "-", f"{rnd['win_rate'].median():.0%}" if len(rnd) else "-"),
        ("Avg result per trade (R)", f"{m['avg_r']:+.2f}", "-", f"{rnd['avg_r'].median():+.2f}" if len(rnd) else "-"),
        ("Profit factor", f"{m['profit_factor']:.2f}", "-", f"{rnd['profit_factor'].median():.2f}" if len(rnd) else "-"),
        ("Fees + funding (USDT)", f"{m['fees'] + m['funding']:,.0f}", "-",
         f"{(rnd['fees'] + rnd['funding']).median():,.0f}" if len(rnd) else "-"),
        ("Time in a position", f"{m['exposure']:.0%}", "100%", f"{rnd['exposure'].median():.0%}" if len(rnd) else "-"),
    ]
    print(f"{'':<26}{'Strategy':>16}{'Buy & hold':>14}{'Random (median)':>18}")
    for name, a, b, c in rows:
        print(f"{name:<26}{a:>16}{b:>14}{c:>18}")
    if len(rnd):
        beat = (rnd["total_return"] >= m["total_return"]).mean()
        print(f"\n{beat:.0%} of {len(rnd)} random-entry runs did as well or better than the strategy.")
    print("Exit reasons: " + ", ".join(f"{k} {v}" for k, v in res.trades["exit_reason"].value_counts().items()))
    for e in res.events[:5]:
        print(f"Account limit: {e['event']} at {e['time']:%Y-%m-%d %H:%M} (equity {e['equity']:,.0f})")
    if len(res.events) > 5:
        print(f"... {len(res.events) - 5} more account-limit events")

    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"backtest-{strategy.name}-{args.symbol}-{args.tf}-{args.split}"
    res.trades.to_csv(args.out / f"{stem}-trades.csv", index=False)
    fig = backtest_chart(
        df, res, buy_hold=bh,
        title=(f"{strategy.name}, {args.symbol} {args.tf}: {args.budget:,.0f} → {m['final']:,.0f} USDT "
               f"({m['total_return']:+.1%}), max drawdown {m['max_drawdown']:.1%}"),
        subtitle=(f"{m['trades']} trades, win rate {m['win_rate']:.0%}, fees+funding "
                  f"{m['fees'] + m['funding']:,.0f} USDT. Buy & hold {bh.iloc[-1] / args.budget - 1:+.1%}. "
                  f"Costs: {costs.name}. Risk: {risk.describe()}"),
    )
    html = args.out / f"{stem}-chart.html"
    fig.write_html(html, include_plotlyjs="cdn")
    print(f"\nTrades: {args.out / (stem + '-trades.csv')}\nChart:  {html}")
    if args.show:
        fig.show(renderer="browser")


if __name__ == "__main__":
    main()
