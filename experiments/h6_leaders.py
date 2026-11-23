"""H6 exploration: trend following on the market leaders, chosen by a rule.

Why (written before running): every trend success here came from the coins that became
market leaders (BTC, ETH, SOL, ...), picked with hindsight; on coins without the leaders
(v4) the trend system failed twice (H2, H3). The open question is whether the edge holds
for leaders chosen without hindsight: each month, the few most traded coins of the
whole market at that time. v4 can't answer it (it has no leaders); vault A (Binance
spot 2017-2019, the whole market of that time incl. BTC and ETH and the 2018 crash) can.

Pick rule, fixed now: the candidate taken to the gate is "EMA 150, top 5 by volume"
(top 5 = "the leaders"); the others are its neighbours, to check it's not a lone peak.
A 5-coin portfolio also suits small accounts (GOALS.md).

Design data: the 33 research coins, v3, all years:
    python scripts/compare_portfolios.py experiments/h6_leaders.py --version v3 --symbols-file experiments/universes/research_v3.txt --jobs 8
"""

from baat.signals import LIBRARY

FINAL = LIBRARY["trend_finalist"]


def ema(n):
    return [(FINAL, {"system": f"ema{n}"})]


CANDIDATES = [
    dict(name="EMA 150, top 5 by volume", components=ema(150), universe=dict(top=5)),
    dict(name="EMA 150, top 3 by volume", components=ema(150), universe=dict(top=3)),
    dict(name="EMA 150, top 10 by volume", components=ema(150), universe=dict(top=10)),
    dict(name="EMA 100, top 5 by volume", components=ema(100), universe=dict(top=5)),
    dict(name="EMA 200, top 5 by volume", components=ema(200), universe=dict(top=5)),
    dict(name="EMA 150, top 5 by 90-day volume", components=ema(150), universe=dict(top=5, lookback_days=90)),
]

NEIGHBOURS = {
    "EMA 150, top 5 by volume": ["EMA 150, top 3 by volume", "EMA 150, top 10 by volume",
                                 "EMA 100, top 5 by volume", "EMA 200, top 5 by volume",
                                 "EMA 150, top 5 by 90-day volume"],
}
