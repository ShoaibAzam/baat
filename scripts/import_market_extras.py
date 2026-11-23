"""Download CME bitcoin futures candles (Yahoo Finance) and build the options expiry calendar.

Saves to data/extras/:
    cme_btc_1d.parquet      daily, since CME futures started (Dec 2017)
    cme_btc_1h.parquet      hourly, about the last two years (Yahoo's limit)
    options_expiries.parquet  Deribit expiries (weekly / monthly / quarterly), from the rule

Run:  python scripts/import_market_extras.py
"""

from baat.cli import setup_console
from baat.data.extras import cme_gaps, extras_dir, fetch_yahoo, options_expiries


def main() -> None:
    setup_console()
    out = extras_dir()
    out.mkdir(parents=True, exist_ok=True)
    for interval, kw, name in (("1d", {"start": "2017-12-01"}, "cme_btc_1d"), ("1h", {"rng": "730d"}, "cme_btc_1h")):
        try:
            df = fetch_yahoo("BTC=F", interval, **kw)
        except Exception as e:   # noqa: BLE001 - report and carry on
            print(f"  {name}: failed ({type(e).__name__}: {e})")
            continue
        df.to_parquet(out / f"{name}.parquet")
        print(f"  {name}: {len(df):,} candles, {df.index[0]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d}")
        if interval == "1d":
            g = cme_gaps(df, min_pct=0.005)
            print(f"    weekend gaps of 0.5% or more: {len(g)} (how often they fill is left for the "
                  f"pre-registered study)")
    cal = options_expiries()
    cal.to_parquet(out / "options_expiries.parquet")
    print(f"  options_expiries: {len(cal)} Fridays 2019-2027 ({(cal['kind'] == 'monthly').sum()} monthly, "
          f"{(cal['kind'] == 'quarterly').sum()} quarterly)")
    print(f"Saved in {out}")


if __name__ == "__main__":
    main()
