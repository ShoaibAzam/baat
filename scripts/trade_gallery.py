"""Review a strategy's trades visually: higher-timeframe context next to the entry chart.

Each card shows, on the left, the context timeframe (e.g. 4h) with the most
recent pattern of the chosen family that was known before the entry, and on
the right the strategy's own timeframe around the trade: entry, stop,
target and exit. Good / Bad / Unsure buttons and "Download labels" work as
in the pattern gallery.

Examples:
    python scripts/trade_gallery.py --strategy mtf_confluence --param setup_family=flag --tf 15m
    python scripts/trade_gallery.py --file strategies/example_mtf_confluence.py --tf 15m --pattern flag,rectangle
    python scripts/trade_gallery.py --strategy sr_bounce --tf 15m --filter strategies/filters/mtf_trend_momentum.py --context-tf 1h --pattern converging
"""

import argparse
import runpy
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from baat.cli import setup_console
from baat.backtest import RISK_PRESETS, STRATEGIES, risk_preset, run_backtest
from baat.data import load_ohlcv, resample, timeframe_delta
from baat.levels import zigzag
from baat.patterns import ALL_FAMILIES, PATTERNS, combine, detect
from baat.signals import LIBRARY
from baat.viz import build_gallery, pattern_snapshot

ALL = {**STRATEGIES, **LIBRARY}
HIT, MISS = "#2ecc71", "#ff5252"


def parse(items):
    from importlib.util import module_from_spec, spec_from_file_location
    spec = spec_from_file_location("bt", Path(__file__).with_name("backtest.py"))
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.parse_params(items)


def trade_card(df, htf, htf_step, base_step, pats, t, before=60, after=30):
    fig = make_subplots(rows=1, cols=2, column_widths=[0.45, 0.55], horizontal_spacing=0.06,
                        subplot_titles=("context", "entry"))
    d = 1 if t.side == "long" else -1
    # context: latest pattern in the trade's direction known before the entry
    known = pats[(pats["signal_time"] + htf_step <= t.entry_time) & (pats["direction"] == d)] if len(pats) else pats
    label = "no pattern of this family before the entry"
    if len(known):
        ev = known.iloc[-1]
        snap = pattern_snapshot(htf, ev, after=max(10, int((t.exit_time - ev.signal_time) / htf_step) + 5))
        label = f"{ev.pattern} ({ev.signal_time:%b %d %H:%M})"
    else:
        i = htf.index.searchsorted(t.entry_time)
        w = htf.iloc[max(i - 60, 0): i + 10]
        snap = go.Figure(go.Candlestick(x=w.index, open=w["open"], high=w["high"], low=w["low"], close=w["close"]))
    for tr in snap.data:
        tr.showlegend = False
        fig.add_trace(tr, row=1, col=1)
    fig.add_trace(go.Scatter(x=[t.entry_time], y=[t.entry_price], mode="markers", showlegend=False,
                             marker=dict(symbol="star", size=12, color="white")), row=1, col=1)
    # entry chart on the strategy's own timeframe
    i0 = max(df.index.searchsorted(t.entry_time) - before, 0)
    i1 = min(df.index.searchsorted(t.exit_time) + after, len(df) - 1)
    w = df.iloc[i0: i1 + 1]
    fig.add_trace(go.Candlestick(x=w.index, open=w["open"], high=w["high"], low=w["low"], close=w["close"],
                                 increasing_line_color="#78909c", decreasing_line_color="#455a64",
                                 increasing_fillcolor="#78909c", decreasing_fillcolor="#455a64",
                                 showlegend=False), row=1, col=2)
    for lvl, color in [(t.stop, MISS), (t.target, HIT)]:
        if pd.notna(lvl):
            fig.add_trace(go.Scatter(x=[t.entry_time, t.exit_time], y=[lvl, lvl], mode="lines", showlegend=False,
                                     line=dict(color=color, dash="dot", width=1.2)), row=1, col=2)
    color = HIT if t.pnl > 0 else MISS
    # dashed: this only joins entry and exit; the candles show the path price took
    fig.add_trace(go.Scatter(x=[t.entry_time, t.exit_time], y=[t.entry_price, t.exit_price], mode="lines+markers",
                             showlegend=False, line=dict(color=color, width=1.5, dash="dash"),
                             marker=dict(symbol=["triangle-up" if d > 0 else "triangle-down", "circle"], size=[12, 7])),
                  row=1, col=2)
    seg = df.loc[t.entry_time: t.exit_time]
    best_time = seg["high"].idxmax() if d > 0 else seg["low"].idxmin()
    fig.add_trace(go.Scatter(x=[best_time], y=[t.best_price], mode="markers+text", showlegend=False,
                             text=[f"best {t.mfe_r:+.1f}R"], textposition="top center" if d > 0 else "bottom center",
                             textfont=dict(color="#ffd54f", size=11),
                             marker=dict(symbol="diamond", size=9, color="#ffd54f")), row=1, col=2)
    if pd.notna(getattr(t, "partial_price", float("nan"))):
        fig.add_trace(go.Scatter(x=[t.entry_time, t.exit_time], y=[t.partial_price] * 2, mode="lines",
                                 showlegend=False, line=dict(color="#4dd0e1", dash="dot", width=1)), row=1, col=2)
    fig.update_layout(template="plotly_dark", height=340, margin=dict(l=40, r=10, t=30, b=25), showlegend=False)
    fig.update_xaxes(rangeslider_visible=False)
    return fig, label


def main() -> None:
    setup_console()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--strategy", default="mtf_confluence", choices=sorted(ALL))
    p.add_argument("--param", action="append", metavar="NAME=VALUE")
    p.add_argument("--file", type=Path)
    p.add_argument("--filter", type=Path)
    p.add_argument("--symbol", default="BTCUSDT")
    p.add_argument("--tf", default="15m")
    p.add_argument("--split", default="train", choices=["train", "holdout", "all"])
    p.add_argument("--direction", default="both", choices=["both", "long", "short"])
    p.add_argument("--risk-preset", choices=sorted(RISK_PRESETS), help="override the strategy's risk setup")
    p.add_argument("--context-tf", help="context timeframe (default: the strategy's setup_tf, else 4h)")
    p.add_argument("--pattern", help="pattern families to show for context, comma-separated "
                                     f"({', '.join(PATTERNS)})")
    p.add_argument("--k-atr", type=float, default=3.0)
    p.add_argument("--max", type=int, default=60)
    p.add_argument("--out", type=Path)
    args = p.parse_args()

    df = load_ohlcv(args.symbol, args.tf, split=None if args.split == "all" else args.split)
    strat = runpy.run_path(str(args.file))["strategy"] if args.file else ALL[args.strategy](**parse(args.param))
    if args.filter:
        f = runpy.run_path(str(args.filter))
        strat = strat.with_filters(long=f.get("long_filter"), short=f.get("short_filter"),
                                   name=f"{strat.name}+{args.filter.stem}")
    params = getattr(strat, "params", {}) or {}
    ctx_tf = args.context_tf or params.get("setup_tf", "4h")
    family = args.pattern or params.get("families") or params.get("setup_family", "flag")
    if family == "all":
        family = ",".join(ALL_FAMILIES)
    risk = risk_preset(args.risk_preset) if args.risk_preset else getattr(strat, "default_risk", None)
    res = run_backtest(df, strat, **({"risk": risk} if risk else {}), direction=args.direction,
                       start=df.index[min(500, len(df) - 1)])
    htf = resample(df, ctx_tf)
    swings = zigzag(htf, k_atr=args.k_atr)
    pats = combine([detect(htf, fam.strip(), swings=swings) for fam in family.split(",")])
    step, base_step = timeframe_delta(ctx_tf), timeframe_delta(args.tf)
    cards = []
    for t in res.trades.head(args.max).itertuples():
        fig, label = trade_card(df, htf, step, base_step, pats, t)
        progress = (f", reached {t.target_progress:.0%} of the way to target"
                    if pd.notna(t.target_progress) else "")
        partial = f" · took part profit at {t.partial_price:,.2f}" if pd.notna(t.partial_price) else ""
        cap = (f"<b>{t.side}</b> {t.entry_time:%Y-%m-%d %H:%M} at {t.entry_price:,.2f} → {t.exit_reason} "
               f"{t.exit_time:%m-%d %H:%M} at {t.exit_price:,.2f} · <b>{t.r:+.2f}R</b>{partial}<br>"
               f"best price {t.best_price:,.2f} ({t.mfe_r:+.2f}R{progress}) · held {t.bars} candles<br>"
               f"context ({ctx_tf}): {label}")
        cards.append((f"trade-{t.Index}-{t.entry_time:%Y%m%d%H%M}", fig, cap))
    m = res.metrics
    title = f"{strat.name} trades, {args.symbol} {args.tf} (context {ctx_tf})"
    page = build_gallery(title, {f"Trades ({len(cards)} of {m['trades']})": cards},
                         intro=(f"Left: {ctx_tf} with the latest {family} pattern known before the entry (star = entry). "
                                f"Right: {args.tf} trade, red/green dotted = stop/target, dashed line joins "
                                f"entry and exit (candles show the path), gold diamond = best price reached, "
                                f"cyan dotted = partial profit. "
                                f"Result: {m['total_return']:+.1%}, {m['trades']} trades."),
                         card_width=900)
    out = args.out or Path("output") / f"trades-{strat.name.replace('@', '_').replace('+', '_')}-{args.tf}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    print(f"{m['trades']} trades, return {m['total_return']:+.1%}. Gallery: {out}")


if __name__ == "__main__":
    main()
