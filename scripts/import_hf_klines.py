"""Import Binance klines from the Hugging Face dataset rogerdehe/klines-binance
as a reference set, in the same format as data/reference/v1.

Downloads one file per coin (needs: pip install -e ".[hf]"), checks and cleans
it, then writes data/reference/<version>/ with the parquet files, a
MANIFEST.json (checksums, named splits, gaps per coin) and, for futures, the
funding-rate history where the dataset has it. The parquet files stay out of
git (only the manifest is small enough to commit). Afterwards every script
can use it:

    BAAT_REFERENCE_VERSION=v2 python scripts/backtest.py --symbol ETHUSDT --tf 4h --split train

Examples:
    python scripts/import_hf_klines.py --symbols BTCUSDT --check-only --compare-v1 --market spot
    python scripts/import_hf_klines.py --symbols BTCUSDT,ETHUSDT,SOLUSDT,BNBUSDT,XRPUSDT --compare-v1
    python scripts/import_hf_klines.py --symbols BTCUSDT,ETHUSDT --timeframe 15m --version v2-15m
    python scripts/import_hf_klines.py --symbols BTCUSDT --split train=2021-01-01:2024-01-01 --split test=2024-01-01:

Sealed test data (vaults; see experiments/test_sets.json): --sealed NAME marks the set,
so its candles only load inside scripts/test_hypothesis.py. The import itself shows
only candle counts and dates, never prices:
    python scripts/import_hf_klines.py --symbols-file experiments/universes/vault_a.txt --market spot --timeframe 15m --end 2020-01-01 --version vaultA --split vault=: --no-funding --sealed vaultA
    python scripts/import_hf_klines.py --symbols-file experiments/universes/vault_b1.txt --timeframe 15m --version vaultB1 --split vault=: --sealed vaultB1

Splits: by default futures data is cut into
    train       2020-01-01 to 2024-01-01   develop and tune here
    validation  2024-01-01 to 2025-02-01   check what survived training
    seen        2025-02-01 to 2025-12-01   the v1 period: already looked at, so not a fair test
    holdout     2025-12-01 to the end      touch rarely; the honest final test
(spot uses the same dates, with train starting as early as its data). --split NAME=START:END
replaces them all; an empty START or END means the start or end of the data.

The dataset has no taker-buy volume, so the order-flow blocks (CVD, taker buy
ratio, the "flow" confluence category) are unavailable on it; everything else
works.
"""

import argparse
from pathlib import Path

import pandas as pd

from baat.cli import setup_console
from baat.data import load_ohlcv
from baat.data.hf import (
    MARKETS, REPO_ID, clean_candles, compare_frames, download_hf, hf_file, read_hf_funding, read_hf_parquet,
)
from baat.data.reference import write_reference

STORE = ["1m", "5m", "15m", "1h", "4h", "1d"]
DEFAULT_SPLITS = {
    "futures": {"train": ("2020-01-01", "2024-01-01"), "validation": ("2024-01-01", "2025-02-01"),
                "seen": ("2025-02-01", "2025-12-01"), "holdout": ("2025-12-01", "")},
    "spot": {"train": ("2017-01-01", "2024-01-01"), "validation": ("2024-01-01", "2025-02-01"),
             "seen": ("2025-02-01", "2025-12-01"), "holdout": ("2025-12-01", "")},
}


def read_symbols_file(path: Path) -> list[str]:
    """Symbols from a universe file: first comma-separated column of each line, '#' comments skipped."""
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            out.append(line.split(",")[0].strip().upper())
    return out


def parse_splits(items) -> dict:
    out = {}
    for item in items:
        name, sep, rng = item.partition("=")
        start, sep2, end = rng.partition(":")
        if not (sep and sep2 and name.strip()):
            raise SystemExit(f"--split needs NAME=START:END (either side may be empty), got {item!r}")
        out[name.strip()] = (start.strip(), end.strip())
    return out


def resolve_splits(spec: dict, start: pd.Timestamp, end: pd.Timestamp) -> dict:
    """Clip each split to the data; drop splits that fall outside it."""
    out = {}
    for name, (a, b) in spec.items():
        a = max(pd.Timestamp(a, tz="UTC"), start) if a else start
        b = min(pd.Timestamp(b, tz="UTC"), end) if b else end
        if a < b:
            out[name] = (a, b)
        else:
            print(f"  split {name}: outside the data ({start:%Y-%m-%d} to {end:%Y-%m-%d}), left out")
    if not out:
        raise SystemExit("No split overlaps the data")
    return out


def tf_delta(tf: str) -> pd.Timedelta:
    """'1m' / '4h' / '1d' -> Timedelta."""
    units = {"m": "min", "h": "h", "d": "D"}
    return pd.Timedelta(int(tf[:-1]), unit=units[tf[-1].lower()])


def tf_minutes(tf: str) -> float:
    return tf_delta(tf).total_seconds() / 60


def main() -> None:
    setup_console()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--symbols", help="comma-separated, e.g. BTCUSDT,ETHUSDT,SOLUSDT")
    p.add_argument("--symbols-file", type=Path,
                   help="a file with one symbol per line (first column; '#' lines ignored), e.g. "
                        "experiments/universes/fresh_v4.txt")
    p.add_argument("--market", default="futures", choices=MARKETS,
                   help="futures: USDT perpetuals from 2020 incl. delisted coins; spot: from 2017-2020 depending on the coin")
    p.add_argument("--timeframe", default="1m",
                   help="finest timeframe to import (1m is the most flexible; 15m is ~15x smaller)")
    p.add_argument("--timeframes", help=f"timeframes to store (default: those of {','.join(STORE)} "
                                        "not finer than --timeframe); others are resampled on load")
    p.add_argument("--version", default="v2", help="reference set name (write-once)")
    p.add_argument("--split", action="append", default=[], metavar="NAME=START:END",
                   help="replace the default splits; repeatable")
    p.add_argument("--start", help="ignore data before this date (YYYY-MM-DD)")
    p.add_argument("--end", help="ignore data from this date on (YYYY-MM-DD)")
    p.add_argument("--from-dir", type=Path,
                   help="use files already downloaded (same layout as the dataset) instead of downloading")
    p.add_argument("--no-funding", action="store_true", help="skip the funding-rate files")
    p.add_argument("--compare-v1", action="store_true",
                   help="compare BTCUSDT with data/reference/v1 where they overlap (2025-02 to 2025-12)")
    p.add_argument("--check-only", action="store_true", help="download, check and compare; write nothing")
    p.add_argument("--sealed", metavar="TEST_SET",
                   help="mark the set as sealed test data of this test set (e.g. vaultA); no price comparisons")
    p.add_argument("--keep-in-git", action="store_true",
                   help="don't add a .gitignore for the parquet files (they are usually too big for GitHub)")
    args = p.parse_args()

    if not args.symbols and not args.symbols_file:
        raise SystemExit("give --symbols or --symbols-file")
    if args.sealed and args.compare_v1:
        raise SystemExit("--compare-v1 shows prices; don't use it with --sealed")
    symbols = [s.strip().upper() for s in (args.symbols or "").split(",") if s.strip()]
    if args.symbols_file:
        symbols += read_symbols_file(args.symbols_file)
    base = args.timeframe
    stored = ([t.strip() for t in args.timeframes.split(",") if t.strip()] if args.timeframes
              else [t for t in STORE if tf_minutes(t) >= tf_minutes(base)])
    if base not in stored:
        stored.insert(0, base)

    if args.from_dir:
        files = {}
        for sym in symbols:
            path = args.from_dir / hf_file(sym, args.market, base)
            if not path.exists():
                print(f"  {sym}: {path} not found, skipped")
                continue
            fund = args.from_dir / hf_file(sym, args.market, "8h", "funding_rate")
            files[sym] = {"ohlcv": path, "funding": fund if fund.exists() and not args.no_funding else None}
    else:
        print(f"Downloading {args.market} {base} files from {REPO_ID} (reused if already downloaded)")
        files = download_hf(symbols, args.market, base, funding=not args.no_funding)
    if not files:
        raise SystemExit("Nothing to import")

    frames, extra = {}, {}
    print("\nChecking the data")
    for sym, paths in files.items():
        df = read_hf_parquet(paths["ohlcv"])
        if args.start:
            df = df[df.index >= pd.Timestamp(args.start, tz="UTC")]
        if args.end:
            df = df[df.index < pd.Timestamp(args.end, tz="UTC")]
        if df.empty:
            print(f"  {sym}: no data in the chosen dates, skipped")
            continue
        df, dropped = clean_candles(df)
        n_bad = sum(dropped.values())
        step = tf_delta(base)
        expected = int((df.index[-1] - df.index[0]) / step) + 1
        print(f"  {sym}: {len(df):,} candles {df.index[0]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d}, "
              f"{expected - len(df):,} missing ({1 - len(df) / expected:.2%})"
              + (f", {n_bad} bad rows dropped {dict((k, v) for k, v in dropped.items() if v)}" if n_bad else ""))
        frames[sym] = df
        if paths.get("funding"):
            try:
                extra[f"{sym}-funding.parquet"] = read_hf_funding(paths["funding"])
            except Exception as e:  # an unexpected layout shouldn't stop the import
                print(f"  {sym}: funding file not recognised ({e}), skipped")
    if not frames:
        raise SystemExit("Nothing to import")

    if args.compare_v1:
        print("\nComparing BTCUSDT with reference v1 (Binance spot, downloaded directly)")
        if "BTCUSDT" not in frames:
            print("  BTCUSDT is not among --symbols; nothing to compare")
        else:
            try:
                ref = load_ohlcv("BTCUSDT", base, version="v1")
            except Exception as e:
                ref = None
                print(f"  v1 not available: {e}")
            if ref is not None:
                c = compare_frames(frames["BTCUSDT"], ref)
                print(f"  overlap {c['overlap_start']:%Y-%m-%d} to {c['overlap_end']:%Y-%m-%d}: "
                      f"{c['common_rows']:,} candles in both, {c['only_in_reference']:,} only in v1, "
                      f"{c['only_in_new']:,} only in the new data")
                if c["common_rows"]:
                    print(f"  close: median difference {c['close_diff_median']:.4%}, 99th percentile "
                          f"{c['close_diff_p99']:.4%}, max {c['close_diff_max']:.4%}; "
                          f"identical in {c['identical_close_share']:.1%} of candles")
                    print(f"  high/low max difference {c['high_diff_max']:.4%} / {c['low_diff_max']:.4%}; "
                          f"volume ratio (new / v1) median {c['volume_ratio_median']:.3f}")
                    if args.market == "spot":
                        ok = c["identical_close_share"] > 0.99 and abs(c["volume_ratio_median"] - 1) < 0.01
                        print("  -> " + ("matches v1: the dataset looks like a faithful copy of Binance spot."
                                         if ok else "does NOT match v1 closely: look into this before trusting it."))
                    else:
                        print("  -> futures vs spot: prices differ by the basis (expect ~0.01-0.1%) and "
                              "volume is larger on futures. For a strict check run again with --market spot "
                              "--check-only.")

    start = min(df.index[0] for df in frames.values())
    end = max(df.index[-1] for df in frames.values()) + tf_delta(base)
    print("\nSplits")
    splits = resolve_splits(parse_splits(args.split) if args.split else DEFAULT_SPLITS[args.market], start, end)
    for name, (a, b) in splits.items():
        print(f"  {name:<12}{a:%Y-%m-%d} to {b:%Y-%m-%d}")

    if args.check_only:
        print("\n--check-only: nothing written.")
        return
    print(f"\nWriting reference {args.version}")
    try:
        write_reference(
            frames, args.version, splits, timeframes=stored, base_timeframe=base,
            local_only=not args.keep_in_git, allow_gaps=True, extra_files=extra,
            source=f"Hugging Face dataset {REPO_ID}, {args.market} {base} (Binance klines, third-party copy)",
            notes="OHLCV only: no taker-buy volume, quote volume or trade count."
                  + (f" Sealed test data of test set {args.sealed}." if args.sealed else ""),
            sealed=args.sealed,
        )
    except FileExistsError as e:
        raise SystemExit(f"{e}\nPick another --version, or delete that folder to rebuild it.")
    if args.sealed:
        print(f"\nDone. {args.version} is sealed test data ({args.sealed}): it only opens inside "
              f"scripts/test_hypothesis.py --test-set {args.sealed}. Don't chart or study it.")
        return
    print(f"\nDone. Use it with BAAT_REFERENCE_VERSION={args.version} (or version='{args.version}' in "
          f"load_ohlcv / Experiment), e.g.\n  python scripts/backtest.py --symbol {next(iter(frames))} "
          f"--tf 4h --split train")


if __name__ == "__main__":
    main()
