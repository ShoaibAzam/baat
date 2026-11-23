"""Download funding, open interest / long-short ratios and order-flow candles for chosen coins.

Source: Hugging Face dataset linxy/USDT-M_Perpetual_Futures, a daily-updated
mirror of Binance's public futures data (currently trading coins only; delisted
coins are reported and skipped). Needs: python -m pip install -e ".[hf]"

Stored in data/derivs/ (local only; gitignored with the rest of data/raw-style
files) and read with baat.data.derivs.load_funding / load_metrics / load_flow.

--check compares the mirror's candles with reference set v3 where they overlap
(they should match, both being Binance data), and summarises funding.

Examples:
    python scripts/import_derivs.py --symbols-file experiments/universes/research_v3.txt --check
    python scripts/import_derivs.py --symbols BTCUSDT,ETHUSDT --kinds funding,metrics,flow --flow-tf 1h
"""

import argparse
from pathlib import Path

from baat.cli import setup_console
from baat.data import load_ohlcv
from baat.data.derivs import KINDS, compare_candles, download_derivs, funding_summary, load_flow, load_funding
from baat.validation import SealedDataError, check_symbol_open


def is_test_coin(sym: str) -> bool:
    try:
        check_symbol_open(sym)
        return False
    except SealedDataError:
        return True


def read_symbols_file(path: Path) -> list[str]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            out.append(line.split(",")[0].strip().upper())
    return out


def main() -> None:
    setup_console()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--symbols", help="comma-separated coins")
    p.add_argument("--symbols-file", type=Path, help="one symbol per line, e.g. experiments/universes/research_v3.txt")
    p.add_argument("--kinds", default="funding,metrics,flow", help=f"any of {','.join(KINDS)}")
    p.add_argument("--flow-tf", default="15m", help="candle size for the order-flow klines (5m ... 1d)")
    p.add_argument("--check", action="store_true", help="compare with reference set v3 and summarise funding")
    p.add_argument("--ref-version", default="v3")
    args = p.parse_args()

    symbols = [s.strip().upper() for s in (args.symbols or "").split(",") if s.strip()]
    if args.symbols_file:
        symbols += read_symbols_file(args.symbols_file)
    if not symbols:
        raise SystemExit("give --symbols or --symbols-file")
    kinds = [k.strip() for k in args.kinds.split(",") if k.strip()]
    print(f"Downloading {', '.join(kinds)} for {len(symbols)} coins (reused if already downloaded)")
    got = download_derivs(symbols, kinds, tf=args.flow_tf)

    if not args.check:
        return
    hidden = [s for s in symbols if is_test_coin(s)]
    if hidden:
        print(f"\n{len(hidden)} of these coins belong to a test set (v4 or a vault): downloaded, but left out "
              f"of the check so nothing about them is shown.")
        symbols = [s for s in symbols if s not in hidden]
    print(f"\nCheck: mirror candles vs reference {args.ref_version} ({args.flow_tf}), where both have data")
    print(f"{'coin':<14}{'shared':>9}{'close diff med':>16}{'max':>10}{'identical':>11}{'vol ratio':>11}")
    for sym in symbols:
        if "flow" not in got.get(sym, {}):
            continue
        try:
            ref = load_ohlcv(sym, args.flow_tf, version=args.ref_version)
        except Exception as e:   # noqa: BLE001 - not every coin is in the reference set
            print(f"{sym:<14} not in reference {args.ref_version} ({type(e).__name__})")
            continue
        c = compare_candles(load_flow(sym, args.flow_tf), ref)
        if not c["common"]:
            print(f"{sym:<14} no shared candles")
            continue
        print(f"{sym:<14}{c['common']:>9,}{c['close_diff_median']:>15.4%}{c['close_diff_max']:>10.4%}"
              f"{c['identical_close_share']:>11.1%}{c['volume_ratio_median']:>11.3f}")
    print("  Expect identical closes (~100%) and volume ratio ~1.000: both are Binance futures data.")

    if any("funding" in g for g in got.values()):
        print("\nFunding (paid by longs when positive), per coin:")
        print(f"{'coin':<14}{'from':>12}{'to':>12}{'per year':>10}{'negative':>10}{'max':>10}")
        for sym in symbols:
            if "funding" not in got.get(sym, {}):
                continue
            s = funding_summary(load_funding(sym))
            if s:
                print(f"{sym:<14}{s['start']:%Y-%m-%d}{s['end'].strftime('%Y-%m-%d'):>12}{s['mean_per_year']:>+10.1%}"
                      f"{s['negative_share']:>10.0%}{s['max']:>10.3%}")
        print("  For reference: the 0.01%/8h baseline is about +11%/yr; the backtests assume it for every position.")


if __name__ == "__main__":
    main()
