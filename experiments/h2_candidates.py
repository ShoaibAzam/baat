"""H2 candidates: bull/bear regime switching, bear strategies, portfolio risk control.

Designed on the 33 research coins (experiments/universes/research_v3.txt) using
all years (split "all": 2020 to 2026, incl. the 2022 and 2025-26 bear markets).
The winner is then tested once on the fresh universe (fresh_v4.txt) and forward.

Regime: "bull" while BTC's daily close is above its n-day EMA, "bear" below.
Each candidate is a list of components per coin; gated components only trade
in their regime and close their positions when it ends.

Run:  python scripts/compare_portfolios.py experiments/h2_candidates.py --version v3 --symbols-file experiments/universes/research_v3.txt --jobs 8
"""

from baat.signals import LIBRARY

COMP, FINAL = LIBRARY["regime_component"], LIBRARY["trend_finalist"]


def comp(name, **kw):
    return (COMP, dict(component=name, **kw))


EMA150 = (FINAL, {"system": "ema150"})

CANDIDATES = [
    dict(name="H1b: EMA 150, always on", components=[EMA150]),
    dict(name="Bull only (regime 100), cash in bear", components=[comp("bull_ema150", regime_ema=100)]),
    dict(name="Bull only (regime 200), cash in bear", components=[comp("bull_ema150", regime_ema=200)]),
    dict(name="Bull + bear trend shorts (100)",
         components=[comp("bull_ema150", regime_ema=100), comp("bear_shorts", regime_ema=100)]),
    dict(name="Bull + bear flush buys (100)",
         components=[comp("bull_ema150", regime_ema=100), comp("bear_flush", regime_ema=100)]),
    dict(name="Bull + bear shorts + flush buys (100)",
         components=[comp("bull_ema150", regime_ema=100), comp("bear_shorts", regime_ema=100),
                     comp("bear_flush", regime_ema=100)]),
    dict(name="H1b + portfolio volatility target 20%", components=[EMA150], overlay=dict(target_vol=0.20)),
    dict(name="Bull + bear shorts (100) + volatility target 20%",
         components=[comp("bull_ema150", regime_ema=100), comp("bear_shorts", regime_ema=100)],
         overlay=dict(target_vol=0.20)),
]
