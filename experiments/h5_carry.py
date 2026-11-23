"""H5 exploration: funding carry (hold coins on spot, short the same amount of perpetual,
collect the funding that leveraged longs pay).

Why (written before running): the funding data shows most coins paying shorts about
10-15% a year; that is paid by leveraged longs, a structural return that doesn't depend
on price direction. Main risks: funding turning negative, sudden squeezes against the
short leg (margin), exchange failure. Results report squeeze days separately.

Needs spot candles for the research coins from 2020 on (so the 2017-2019 vault period
stays closed) and their funding:
    python scripts/import_hf_klines.py --symbols-file experiments/universes/research_v3.txt --market spot --timeframe 1h --start 2020-01-01 --version v3spot --no-funding
    python scripts/import_derivs.py --symbols-file experiments/universes/research_v3.txt --kinds funding
Run:
    python scripts/compare_portfolios.py experiments/h5_carry.py --version v3 --symbols-file experiments/universes/research_v3.txt --jobs 8
"""


def carry(**kw):
    p = dict(entry=0.10, exit=0.03, lookback_days=3, slots=5, leverage=2.0)
    p.update(kw)
    return p


CANDIDATES = [
    dict(name="Carry: always hedged, all coins (baseline)", engine="carry",
         params=carry(entry=-10.0, exit=-20.0, slots=None)),
    dict(name="Carry: enter 10%, exit 3%, 5 coins", engine="carry", params=carry()),
    dict(name="Carry: enter 5%, exit 0%, 5 coins", engine="carry", params=carry(entry=0.05, exit=0.0)),
    dict(name="Carry: enter 20%, exit 5%, 5 coins", engine="carry", params=carry(entry=0.20, exit=0.05)),
    dict(name="Carry: enter 10%, exit 3%, 3 coins", engine="carry", params=carry(slots=3)),
    dict(name="Carry: enter 10%, exit 3%, 10 coins", engine="carry", params=carry(slots=10)),
    dict(name="Carry: enter 10%, exit 3%, 5 coins, 7-day signal", engine="carry", params=carry(lookback_days=7)),
    dict(name="Carry: enter 10%, exit 3%, 5 coins, no leverage", engine="carry", params=carry(leverage=1.0)),
    # Added after the first run, for risk reasons only: the same as the 7-day version with the
    # perpetual fully collateralised (returns scaled by 3/4; Sharpe unchanged). At 2x margin the
    # 7-day version had 7 days when a held perp rose more than 45% in a day (squeeze risk).
    dict(name="Carry: enter 10%, exit 3%, 5 coins, 7-day signal, no leverage", engine="carry",
         params=carry(lookback_days=7, leverage=1.0)),
]

NEIGHBOURS = {
    "Carry: enter 10%, exit 3%, 5 coins": ["Carry: enter 5%, exit 0%, 5 coins", "Carry: enter 20%, exit 5%, 5 coins",
                                           "Carry: enter 10%, exit 3%, 3 coins", "Carry: enter 10%, exit 3%, 10 coins"],
}
