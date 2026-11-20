"""Build a frozen reference dataset from Binance 1m kline files.

Writes data/reference/<version>/<SYMBOL>-<tf>.parquet for each timeframe plus
MANIFEST.json (rows, date range, sha256, train/holdout split). Refuses to
touch a version that already exists: reference data is write-once.

Example (how v1 was built):
    python scripts/build_reference.py Local_btc_data/*/*.csv \\
        --symbol BTCUSDT --version v1 --holdout-start 2025-10-01

Building a larger set from manual downloads (keep the big files local):
    python scripts/build_reference.py data/raw/binance/spot/klines/BTCUSDT/1m/* \\
        --symbol BTCUSDT --version v2 --holdout-start 2025-01-01 --local-only
Then use it everywhere with:  BAAT_REFERENCE_VERSION=v2

--local-only keeps the parquet files out of git (a .gitignore is written in
the folder) and commits only MANIFEST.json, whose checksums still pin the
exact data. Files a missing timeframe needs are resampled from the finest
stored one.
"""

import argparse
import json
from datetime import datetime, timezone

import pandas as pd

from baat.cli import setup_console
from baat.data import read_kline_files, resample, validate_ohlcv
from baat.data.download import sha256_of
from baat.data.reference import MANIFEST, reference_dir

TIMEFRAMES = ["1m", "15m", "1h", "4h", "1d"]
GITHUB_LIMIT_MB = 95   # GitHub rejects files over 100 MB


def iso(ts: pd.Timestamp) -> str:
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


def main() -> None:
    setup_console()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+", help="Binance 1m kline CSV/zip files")
    p.add_argument("--symbol", required=True)
    p.add_argument("--version", required=True)
    p.add_argument("--holdout-start", required=True, help="YYYY-MM-DD; data from here on is holdout")
    p.add_argument("--timeframes", default=",".join(TIMEFRAMES),
                   help="comma-separated timeframes to store (others are resampled on load)")
    p.add_argument("--local-only", action="store_true",
                   help="keep parquet files out of git; commit only the manifest")
    p.add_argument("--allow-gaps", action="store_true",
                   help="accept missing candles (e.g. exchange outages) instead of failing")
    args = p.parse_args()

    out = reference_dir(args.version)
    if out.exists():
        raise SystemExit(f"{out} already exists. Reference versions are write-once; pick a new version.")

    m1 = read_kline_files(sorted(args.files))
    validate_ohlcv(m1, "1m", allow_gaps=args.allow_gaps)
    start = m1.index.min()
    end = m1.index.max() + pd.Timedelta("1min")
    holdout = pd.Timestamp(args.holdout_start, tz="UTC")
    if not start < holdout < end:
        raise SystemExit(f"holdout start {holdout} is outside the data range {start} - {end}")

    out.mkdir(parents=True)
    files = {}
    if args.local_only:
        (out / ".gitignore").write_text("*.parquet\n", encoding="utf-8")
    for tf in [t.strip() for t in args.timeframes.split(",") if t.strip()]:
        df = m1 if tf == "1m" else resample(m1, tf)
        validate_ohlcv(df, tf, allow_gaps=args.allow_gaps)
        name = f"{args.symbol}-{tf}.parquet"
        path = out / name
        df.to_parquet(path, compression="zstd")
        files[name] = {
            "symbol": args.symbol,
            "timeframe": tf,
            "rows": len(df),
            "first_open": iso(df.index.min()),
            "last_open": iso(df.index.max()),
            "bytes": path.stat().st_size,
            "sha256": sha256_of(path),
        }
        print(f"  {name}: {len(df):,} rows, {path.stat().st_size / 1e6:.2f} MB")
        if path.stat().st_size / 1e6 > GITHUB_LIMIT_MB and not args.local_only:
            print(f"  WARNING: {name} is too large for GitHub; rebuild with --local-only "
                  "or leave this timeframe out of --timeframes")

    manifest = {
        "version": args.version,
        "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "Binance spot klines (data.binance.vision), 1m; other timeframes resampled from 1m",
        "symbols": [args.symbol],
        "columns": list(m1.columns),
        "splits": {
            "train": {"start": iso(start), "end": iso(holdout)},
            "holdout": {"start": iso(holdout), "end": iso(end)},
        },
        "notes": "Write-once. Tune on 'train'; touch 'holdout' only to evaluate a near-final strategy.",
        "local_only": bool(args.local_only),
        "files": files,
    }
    (out / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out / MANIFEST}")


if __name__ == "__main__":
    main()
