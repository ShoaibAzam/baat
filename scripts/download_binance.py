"""Download Binance spot 1m monthly klines into data/raw (skips files already there).

Example:
    python scripts/download_binance.py BTCUSDT 2020-01 2025-11
    python -c "from baat.data import load_ohlcv; print(load_ohlcv('BTCUSDT', '1h', source='cache'))"
"""

import argparse

import requests

from baat.cli import setup_console
from baat.data.download import download_range, explain_download_error


def main() -> None:
    setup_console()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("symbol", help="e.g. BTCUSDT")
    p.add_argument("start", help="first month, YYYY-MM")
    p.add_argument("end", help="last month, YYYY-MM (inclusive)")
    p.add_argument("--interval", default="1m")
    args = p.parse_args()

    try:
        paths = download_range(args.symbol.upper(), args.interval, args.start, args.end)
    except (requests.exceptions.RequestException, IOError) as exc:
        raise SystemExit(explain_download_error(exc)) from None
    print(f"{len(paths)} files ready in {paths[0].parent}")


if __name__ == "__main__":
    main()
