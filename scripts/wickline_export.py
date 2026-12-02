"""Export a baat run (patterns, a strategy's signals and backtest trades, zones, indicators) as a
bundle for the Wickline charting app (wickline/, see wickline/BAAT.md).

Examples:
    python scripts/wickline_export.py --patterns-only --pattern all --pattern-tf 4h --start 2025-03-01 --end 2025-06-01
    python scripts/wickline_export.py --strategy multi_pattern --tf 15m --start 2025-03-01 --end 2025-05-01 --zones
    python scripts/wickline_export.py --strategy trend_finalist --param system=ema150 --tf 4h --version v3 --symbol ETHUSDT --split all --ema 150
    python scripts/wickline_export.py --list-json      # strategies, patterns and risk presets (used by Wickline's panel)

Bundles go to output/wickline/ (Wickline's server reads that folder). The backtest runs on
the whole split; --start/--end only limit what's exported (keeps the file small).
"""

import argparse
import json
import runpy
import sys
from pathlib import Path

import pandas as pd

from baat.backtest import RISK_PRESETS, STRATEGIES, run_backtest
from baat.cli import add_risk_args, risk_from_args, setup_console
from baat.data import load_ohlcv
from baat.indicators import compute
from baat.levels import zigzag
from baat.patterns import ALL_FAMILIES, combine, detect
from baat.signals import LIBRARY, FeatureCache, RuleStrategy
from baat.viz.wickline import export_bundle, line_json

ALL = {**STRATEGIES, **LIBRARY}
VIEW_TFS = ["1d", "4h", "1h", "15m", "5m"]
OUT = Path(__file__).resolve().parents[1] / "output" / "wickline"


def parse_params(items) -> dict:
    out = {}
    for item in items or []:
        k, _, v = item.partition("=")
        v = v.strip()
        for cast in (int, float):
            try:
                v = cast(v)
                break
            except ValueError:
                pass
        else:
            v = {"true": True, "false": False}.get(v.lower(), v)
        out[k.strip()] = v
    return out


def safe(s: str) -> str:
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in s)[:100]


def main() -> None:
    setup_console()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list-json", action="store_true", help="print strategies / patterns / risk presets as JSON")
    p.add_argument("--strategy", default="multi_pattern", choices=sorted(ALL))
    p.add_argument("--param", action="append", metavar="NAME=VALUE")
    p.add_argument("--file", type=Path, help="a strategy file defining `strategy`")
    p.add_argument("--symbol", default="BTCUSDT")
    p.add_argument("--version", help="reference set (default: BAAT_REFERENCE_VERSION or v1)")
    p.add_argument("--tf", default="15m", help="the strategy's timeframe")
    p.add_argument("--split", default="all", help="a split from the manifest, or all")
    p.add_argument("--direction", default="both", choices=["both", "long", "short"])
    p.add_argument("--patterns-only", action="store_true")
    p.add_argument("--pattern", help="families to draw, comma-separated or 'all' (default: the strategy's, else all)")
    p.add_argument("--pattern-tf", help="timeframe to detect patterns on (default: setup_tf, else 4h)")
    p.add_argument("--k-atr", type=float, default=3.0)
    p.add_argument("--zones", action="store_true", help="confluence zones on the pattern timeframe")
    p.add_argument("--ema", help="EMA lengths to draw on the strategy timeframe, e.g. 50,150")
    p.add_argument("--tfs", default=",".join(VIEW_TFS), help="timeframes to include")
    p.add_argument("--start", help="export from this date (YYYY-MM-DD)")
    p.add_argument("--end", help="export up to this date")
    p.add_argument("--name", help="bundle name (default: built from the settings)")
    p.add_argument("--out", type=Path, default=OUT)
    add_risk_args(p)
    args = p.parse_args()

    if args.list_json:
        print(json.dumps({"strategies": sorted(ALL), "patterns": list(ALL_FAMILIES),
                          "risk_presets": sorted(RISK_PRESETS), "timeframes": VIEW_TFS}))
        return

    split = None if args.split == "all" else args.split
    lo = pd.Timestamp(args.start, tz="UTC") if args.start else None
    hi = pd.Timestamp(args.end, tz="UTC") if args.end else None

    def window(d: pd.DataFrame) -> pd.DataFrame:
        keep = pd.Series(True, index=d.index)
        if lo is not None:
            keep &= d.index >= lo
        if hi is not None:
            keep &= d.index < hi
        return d[keep.to_numpy()]

    def load(tf):
        return load_ohlcv(args.symbol, tf, version=args.version, split=split)

    tfs = [t.strip() for t in args.tfs.split(",") if t.strip()]
    if args.tf not in tfs:
        tfs.append(args.tf)
    full = {tf: load(tf) for tf in tfs}
    frames = {tf: window(d) for tf, d in full.items()}
    if any(d.empty for d in frames.values()):
        raise SystemExit(f"No candles between {args.start} and {args.end} in split {args.split!r}")
    df = full[args.tf]
    trades = signals = metrics = equity = None
    params, sname, risk_text = {}, "patterns", ""
    if not args.patterns_only:
        strat = runpy.run_path(str(args.file))["strategy"] if args.file else ALL[args.strategy](**parse_params(args.param))
        params, sname = getattr(strat, "params", {}) or {}, strat.name
        risk = risk_from_args(args, strat)
        risk_text = risk.describe()
        res = run_backtest(df, strat, risk=risk, direction=args.direction, start=df.index[min(500, len(df) - 1)])
        metrics, equity = res.metrics, res.equity
        trades = res.trades
        if lo is not None or hi is not None:
            keep = pd.Series(True, index=trades.index)
            if lo is not None:
                keep &= trades["entry_time"] >= lo
            if hi is not None:
                keep &= trades["entry_time"] < hi
            trades = trades[keep].reset_index(drop=True)
            equity = window(equity.to_frame("e"))["e"]
        sig = strat.signals(df, FeatureCache(df, symbol=args.symbol)) if isinstance(strat, RuleStrategy) else strat.signals(df)
        signals = window(sig)
        print(f"{sname}: {res.metrics['trades']} trades on the whole split, return {res.metrics['total_return']:+.1%}; "
              f"{len(trades)} in the exported window")
    ptf = args.pattern_tf or params.get("setup_tf", "4h")
    fam = args.pattern or params.get("families") or params.get("setup_family") or "all"
    fams = list(ALL_FAMILIES) if fam == "all" else [f.strip() for f in str(fam).split(",")]
    pdf = frames[ptf] if ptf in frames else window(load(ptf))
    pats = combine([detect(pdf, f, swings=zigzag(pdf, k_atr=args.k_atr)) for f in fams])
    zones = compute(pdf, "confluence_zones", lookback=180) if args.zones else None
    inds = []
    if args.ema:
        colors = ["#f0b90b", "#7e57c2", "#26c6da", "#ef6c00"]
        for k, n in enumerate(int(x) for x in args.ema.split(",") if x.strip()):
            inds.append(line_json(window(df["close"].ewm(span=n, adjust=False).mean().to_frame("v"))["v"],
                                  f"EMA {n} ({args.tf})", args.tf, colors[k % len(colors)]))
    stamp = f"-{args.start or 'start'}_{args.end or 'end'}" if (args.start or args.end) else ""
    name = args.name or safe(f"{args.symbol}-{sname}-{args.tf}-{args.version or 'default'}-{args.split}{stamp}")
    info = {"strategy": sname, "params": {k: str(v) for k, v in params.items()}, "risk": risk_text,
            "timeframe": args.tf, "split": args.split, "version": args.version or "", "direction": args.direction,
            "pattern_families": fams, "command": " ".join(sys.argv[1:])}
    path = export_bundle(name, frames, args.out, title=f"{args.symbol} · {sname} · {args.tf}", symbol=args.symbol,
                         patterns=pats, pattern_frame=pdf, pattern_tf=ptf, trades=trades, signals=signals,
                         signals_tf=args.tf, zones=zones, zones_tf=ptf, indicators=inds, metrics=metrics,
                         equity=equity, info=info)
    print(f"{len(pats)} patterns on {ptf}; bundle: {path} ({path.stat().st_size / 1e6:.1f} MB)")
    print(json.dumps({"bundle": name}))


if __name__ == "__main__":
    main()
