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

import pandas as pd

from baat.cli import setup_console
from baat.data import read_kline_files, validate_ohlcv
from baat.data.reference import write_reference

TIMEFRAMES = ["1m", "15m", "1h", "4h", "1d"]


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

    m1 = read_kline_files(sorted(args.files))
    validate_ohlcv(m1, "1m", allow_gaps=args.allow_gaps)
    start = m1.index.min()
    end = m1.index.max() + pd.Timedelta("1min")
    holdout = pd.Timestamp(args.holdout_start, tz="UTC")
    if not start < holdout < end:
        raise SystemExit(f"holdout start {holdout} is outside the data range {start} - {end}")
    try:
        write_reference(
            {args.symbol: m1}, args.version,
            splits={"train": (start, holdout), "holdout": (holdout, end)},
            timeframes=[t.strip() for t in args.timeframes.split(",") if t.strip()],
            local_only=args.local_only, allow_gaps=args.allow_gaps,
            source="Binance spot klines (data.binance.vision), 1m; other timeframes resampled from 1m",
        )
    except FileExistsError as e:
        raise SystemExit(str(e))


if __name__ == "__main__":
    main()
