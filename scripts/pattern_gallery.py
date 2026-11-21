"""Visual review gallery: a zoomed chart of every detected pattern, with Good / Bad / Unsure buttons.

Open the HTML file in a browser, label the detections, and press
"Download labels" to save a JSON file (commit it under experiments/labels/
so the labels can be used to tune the detectors). Labels are also kept in
the browser between visits.

Each card shows the pattern lines (cyan), any curve (gold, e.g. the cup),
the trigger candle (triangle), the stop (red dotted) and measured-move
target (green dotted), and the candles that followed. The caption says
which was reached first; that's a visual aid, not a statistic.

Examples:
    python scripts/pattern_gallery.py --tf 1h
    python scripts/pattern_gallery.py --tf 15m --pattern cup_handle --max 40
    python scripts/pattern_gallery.py --tf 15m --pattern converging --k-atr 2.5
"""

import argparse
from pathlib import Path

import numpy as np

from baat.cli import setup_console
from baat.data import load_ohlcv
from baat.levels import zigzag
from baat.patterns import PATTERNS, detect
from baat.viz import build_gallery, pattern_snapshot


def what_happened(df, ev, after):
    """Which of target / stop was reached first after the next open (visual aid)."""
    h, l = df["high"].to_numpy(), df["low"].to_numpy()
    start, end = int(ev.signal_pos) + 1, min(int(ev.signal_pos) + after, len(df) - 1)
    for k in range(start, end + 1):
        hit_s = l[k] <= ev.stop_level if ev.direction > 0 else h[k] >= ev.stop_level
        hit_t = h[k] >= ev.target_level if ev.direction > 0 else l[k] <= ev.target_level
        if hit_s:
            return "stop first"
        if hit_t:
            return "target first"
    return "neither yet"


def main() -> None:
    setup_console()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--symbol", default="BTCUSDT")
    p.add_argument("--tf", default="1h")
    p.add_argument("--split", default="train", help="a split from the reference manifest (train, holdout, ...) or all")
    p.add_argument("--pattern", default="all", choices=["all", *PATTERNS])
    p.add_argument("--k-atr", type=float, default=3.0, help="ZigZag reversal size in ATR")
    p.add_argument("--max", type=int, default=24, help="cards per pattern type (spread evenly over time)")
    p.add_argument("--out", type=Path)
    args = p.parse_args()

    df = load_ohlcv(args.symbol, args.tf, split=None if args.split == "all" else args.split)
    swings = zigzag(df, k_atr=args.k_atr)
    fams = list(PATTERNS) if args.pattern == "all" else [args.pattern]
    sections, counts = {}, {}
    for fam in fams:
        found = detect(df, fam, swings=swings)
        for name, grp in found.groupby("pattern", sort=True):
            counts[name] = len(grp)
            pick = grp.iloc[np.unique(np.linspace(0, len(grp) - 1, min(args.max, len(grp))).astype(int))]
            cards = []
            for ev in pick.itertuples():
                span = max(int(ev.signal_pos - ev.start_pos), 10)
                after = max(20, span // 2)
                entry = df["close"].iloc[int(ev.signal_pos)]
                rr = abs(ev.target_level - entry) / max(abs(entry - ev.stop_level), 1e-9)
                cap = (f"<b>{name}</b> · trigger {df.index[int(ev.signal_pos)]:%Y-%m-%d %H:%M} at {entry:,.2f}"
                       f"<br>stop {ev.stop_level:,.2f} · target {ev.target_level:,.2f} · reward/risk {rr:.1f}"
                       f" · then: {what_happened(df, ev, after)}")
                cid = f"{args.tf}-{name.replace(' ', '_')}-{df.index[int(ev.signal_pos)]:%Y%m%d%H%M}"
                cards.append((cid, pattern_snapshot(df, ev, after=after), cap))
            sections[f"{name} (showing {len(pick)} of {len(grp)})"] = cards
    title = f"{args.symbol} {args.tf} pattern review ({args.split}, ZigZag {args.k_atr} ATR)"
    page = build_gallery(title, sections,
                         intro="Cyan = pattern lines, gold = cup curve, triangle = trigger, red/green dotted = stop/target.")
    out = args.out or Path("output") / f"gallery-{args.symbol}-{args.tf}-{args.pattern}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    print("Detections: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    print(f"Gallery: {out}")


if __name__ == "__main__":
    main()
