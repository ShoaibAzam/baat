"""One strategy on many coins at once, from one account.

Equal share of the capital per coin among the coins trading each day,
rebalanced daily; each coin's share runs the strategy with its usual sizing.
Compared with an equal-weight buy-and-hold of the same coins and with BTC.
Runs on `train` unless told otherwise (keep validation for the real test).

Examples:
    python scripts/portfolio.py --strategy trend_finalist --param system=ema150 --version v3 --jobs 8 --symbols "BTCUSDT,ETHUSDT,..."
    python scripts/portfolio.py --strategy trend_finalist --param system=ema100 --version v3 --symbols "..." --start 2022-01-01 --end 2023-01-01
    python scripts/portfolio.py ... --rebalance monthly --slippage 0.001 --funding 0.0003   # cost stress test

Costs: each coin's trades pay the Binance USD-M regular rates (0.05% taker,
0.02% slippage per fill, 0.01% funding per 8 hours charged to every position);
resetting the coins' shares on rebalancing days pays taker fee + slippage on
the resized part of open positions. --taker-fee, --slippage and --funding
change these for a stress test.
"""

import argparse
from dataclasses import replace
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from baat.cli import setup_console
from baat.backtest import PROFILES, STRATEGIES
from baat.experiments.portfolio import run_portfolio, scaled
from baat.signals import LIBRARY

ALL = {**STRATEGIES, **LIBRARY}


def parse_value(v: str):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return v.lower() == "true" if v.lower() in ("true", "false") else v


def pct(x, signed=True):
    return "-" if x != x else (f"{x:+.1%}" if signed else f"{x:.1%}")


def main() -> None:
    setup_console()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--strategy", default="trend_finalist", choices=sorted(ALL))
    p.add_argument("--param", action="append", default=[], metavar="NAME=VALUE")
    p.add_argument("--symbols", help="comma-separated coins")
    p.add_argument("--symbols-file", type=Path, help="one symbol per line (first column; '#' lines ignored)")
    p.add_argument("--tf", default="4h")
    p.add_argument("--version", help="reference set, e.g. v3")
    p.add_argument("--split", default="train")
    p.add_argument("--start", help="only from this date (YYYY-MM-DD)")
    p.add_argument("--end", help="only before this date")
    p.add_argument("--warmup-days", type=float, default=210,
                   help="each coin starts this many days after its first candle (210 = as in the finalists)")
    p.add_argument("--vol-target", type=float, help="change the strategy's per-position volatility target (e.g. 0.25)")
    p.add_argument("--budget", type=float, default=10_000)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--real-funding", action="store_true",
                   help="charge each coin's actual funding where data/derivs has it (scripts/import_derivs.py)")
    p.add_argument("--account-vol", type=float,
                   help="scale the whole account to this volatility from past returns (e.g. 0.15)")
    p.add_argument("--account-max-scale", type=float, default=2.0,
                   help="cap on that scale (1 = only scale down, never lever up)")
    p.add_argument("--rebalance", default="weekly", choices=["daily", "weekly", "monthly"],
                   help="how often the coins' shares are reset to equal (default weekly)")
    p.add_argument("--taker-fee", type=float, help="fee for market/stop orders, fraction (default 0.0005)")
    p.add_argument("--slippage", type=float, help="adverse price move per fill, fraction (default 0.0002)")
    p.add_argument("--funding", type=float, help="funding per 8 hours, fraction, charged to every position "
                                                  "(default 0.0001; bull markets often run 0.0003+)")
    p.add_argument("--out", type=Path, default=Path("output") / "portfolio")
    args = p.parse_args()

    params = {}
    for item in args.param:
        k, _, v = item.partition("=")
        params[k.strip()] = parse_value(v.strip())
    factory = ALL[args.strategy]
    strat = factory(**params)
    risk = getattr(strat, "default_risk", None)
    if args.vol_target is not None and risk is not None:
        risk = replace(risk, vol_target=args.vol_target)
    symbols = [s.strip().upper() for s in (args.symbols or "").split(",") if s.strip()]
    if args.symbols_file:
        symbols += [line.split(",")[0].strip().upper()
                    for line in args.symbols_file.read_text(encoding="utf-8").splitlines()
                    if line.strip() and not line.strip().startswith("#")]
    if not symbols:
        raise SystemExit("give --symbols or --symbols-file")
    print(f"Portfolio: {strat.name} on {len(symbols)} coins, {args.tf}, split {args.split}"
          + (f", {args.start or ''} to {args.end or ''}" if args.start or args.end else ""))
    if risk is not None:
        print(f"risk per coin: {risk.describe()}")
    changes = {k: v for k, v in {"taker_fee": args.taker_fee, "slippage": args.slippage,
                                 "funding_rate": args.funding}.items() if v is not None}
    costs = PROFILES["binance_usdm"].with_(**changes)
    print(f"costs: taker {costs.taker_fee:.3%}, slippage {costs.slippage:.3%} per fill, funding "
          f"{costs.funding_rate:.3%} per 8h on every position; rebalancing {args.rebalance}")
    res = run_portfolio(symbols, factory, params, tf=args.tf, version=args.version, split=args.split, risk=risk,
                        warmup_days=args.warmup_days, start=args.start, end=args.end, jobs=args.jobs,
                        costs=costs, rebalance=args.rebalance, real_funding=args.real_funding,
                        overlay=(dict(target_vol=args.account_vol, max_scale=args.account_max_scale)
                                 if args.account_vol else None))
    if res.stats.get("overlay"):
        o = res.stats["overlay"]
        print(f"account volatility target {o['target_vol']:.0%} (cap {o['max_scale']:g}x): "
              f"average scale {o['average_scale']:.2f}, highest {o['max_scale_used']:.2f}")
    s, h, b = res.stats["strategy"], res.stats["hold"], res.stats.get("btc", {})
    print(f"{len(res.coins)} coins traded, {res.portfolio.index[0]:%Y-%m-%d} to {res.portfolio.index[-1]:%Y-%m-%d} "
          f"({s['years']:.1f} years); coins trading at once: {int(res.active.min())}-{int(res.active.max())}; "
          f"average correlation between coins' strategy returns: {res.correlation:.2f}\n")

    rows = [("Total return", "total_return"), ("Per year (CAGR)", "cagr"), ("Volatility per year", "vol"),
            ("Sharpe", "sharpe"), ("Worst drawdown", "max_dd"), ("Return per drawdown (Calmar)", "calmar"),
            ("Months positive", "positive_months"), ("Worst month", "worst_month"), ("Best month", "best_month")]
    print(f"{'':<30}{'Strategy (all coins)':>22}{'Equal-weight hold':>20}{'BTC hold':>12}")
    for label, k in rows:
        def f(d):
            v = d.get(k, float("nan"))
            if k in ("sharpe", "calmar"):
                return "-" if v != v else f"{v:.2f}"
            return pct(v, signed=k not in ("vol", "positive_months"))
        print(f"{label:<30}{f(s):>22}{f(h):>20}{f(b):>12}")

    cs, g = res.stats["costs"], res.stats["strategy_no_rebalance_cost"]
    print(f"\nCosts per year (typical coin's own trading, as a share of its capital): fees {cs['fees_per_year']:.2%}, "
          f"funding {cs['funding_per_year']:.2%}; rebalancing ({args.rebalance}) {cs['rebalancing_per_year']:.2%} "
          f"of the account. Average position size {cs['average_exposure']:.0%} of a coin's capital.")
    print(f"Without the rebalancing cost: {pct(g.get('cagr', float('nan')))}/yr, Sharpe {g.get('sharpe', float('nan')):.2f} "
          f"(with it: {pct(s['cagr'])}/yr, Sharpe {s['sharpe']:.2f}).")

    med = res.coins["sharpe"].median()
    print(f"\nSingle coins for comparison: median Sharpe {med:.2f}; the portfolio's is {s['sharpe']:.2f}. "
          f"Coins with a profit: {(res.coins['return'] > 0).sum()}/{len(res.coins)}.")

    print("\nBy calendar year:")
    y = res.yearly.copy()
    for c in ("strategy", "equal-weight hold", "BTC hold"):
        y[c] = y[c].map(pct)
    y["coins"] = y["coins"].astype(int)
    print(y.to_string())

    if len(res.regime):
        print("\nBy market (BTC above / below its 200-day average), annualised:")
        r = res.regime.copy()
        for c in ("strategy, per year", "hold, per year"):
            r[c] = r[c].map(pct)
        r["strategy Sharpe"] = r["strategy Sharpe"].map(lambda v: "-" if v != v else f"{v:.2f}")
        print(r.to_string(index=False))

    print(f"\nWhat {args.budget:,.0f} would have done (same strategy, other risk levels; illustrative):")
    print(f"{'risk level':<28}{'per year':>10}{'worst drawdown':>16}{'end value':>14}")
    base_vol = s["vol"]
    for name, target in (("as tested", base_vol), ("half", base_vol / 2), ("10% volatility", 0.10),
                         ("20% volatility", 0.20)):
        sc = scaled(res.portfolio, target)
        print(f"{name + f' ({target:.0%} vol)':<28}{pct(sc['cagr']):>10}{pct(sc['max_dd']):>16}"
              f"{args.budget * (1 + sc['total_return']):>14,.0f}")
    print("  Scaling uses the whole period's volatility, which nobody knows in advance; "
          "real results would also lose some of the backtest's edge.")

    print("\nCoins (best to worst Sharpe):")
    c = res.coins.copy()
    c["return"] = c["return"].map(pct)
    c["max_dd"] = c["max_dd"].map(pct)
    c["sharpe"] = c["sharpe"].map(lambda v: "-" if v != v else f"{v:.2f}")
    c["start"] = pd.to_datetime(c["start"]).dt.strftime("%Y-%m-%d")
    c["end"] = pd.to_datetime(c["end"]).dt.strftime("%Y-%m-%d")
    print(c.to_string(index=False))

    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"{strat.name}-{args.tf}-{args.split}-{len(res.coins)}coins-{args.rebalance}"
    res.daily.assign(portfolio=res.portfolio, equal_weight_hold=res.hold).to_csv(args.out / f"{stem}-daily.csv")
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.04)
    for name, d, dash in (("Strategy, all coins", res.portfolio, None), ("Equal-weight hold", res.hold, "dot"),
                          ("BTC hold", res.btc, "dash")):
        if len(d):
            eq = args.budget * (1 + d).cumprod()
            fig.add_trace(go.Scatter(x=eq.index, y=eq, name=name, line=dict(dash=dash)), row=1, col=1)
            fig.add_trace(go.Scatter(x=eq.index, y=eq / eq.cummax() - 1, name=f"{name} drawdown",
                                     line=dict(dash=dash), showlegend=False), row=2, col=1)
    fig.update_yaxes(type="log", title_text="Account value (log)", row=1, col=1)
    fig.update_yaxes(tickformat=".0%", title_text="Drawdown", row=2, col=1)
    fig.update_layout(template="plotly_dark", height=750,
                      title=f"{strat.name} on {len(res.coins)} coins: Sharpe {s['sharpe']:.2f}, "
                            f"{pct(s['cagr'])}/yr, worst drawdown {pct(s['max_dd'])}")
    html = args.out / f"{stem}.html"
    fig.write_html(html, include_plotlyjs="cdn")
    print(f"\nDaily returns: {args.out / (stem + '-daily.csv')}\nChart: {html}")


if __name__ == "__main__":
    main()
