"""H3 exploration: does the extra data help the trend portfolio, and does choosing coins
by a rule (liquidity) instead of hindsight hold up?

Why these (written down before running any of them):
- H2 failed on the fresh coins mostly because the research coins were picked with
  hindsight (the coins that became big). A rule that picks coins as they were then,
  e.g. the most traded coins each month, can be tested honestly anywhere.
- Crowded positioning (high funding, open interest piling in, sellers dominating the
  tape) is the classic reason trend entries fail; the derivatives data lets us veto
  entries in those conditions. Missing data (delisted coins, early years) means no veto.
- Options expiry weeks are said to pin prices and fake breakouts.

Design data: the 33 research coins (research_v3.txt), reference v3, all years. Needs the
derivatives data for them:
    python scripts/import_derivs.py --symbols-file experiments/universes/research_v3.txt --kinds funding,metrics,flow

Run all (logged as trials; saves daily returns for the gate):
    python scripts/compare_portfolios.py experiments/h3_candidates.py --version v3 --symbols-file experiments/universes/research_v3.txt --jobs 8
Then check one candidate:
    python scripts/gate.py experiments/h3_candidates.py --daily <the -daily.csv it saved> --pick "<name>" --version v3 --symbols-file experiments/universes/research_v3.txt --jobs 8

Open interest history starts around 2021-12, so the OI veto is inactive before that.
"""

from baat.signals import LIBRARY

FINAL, FLOW = LIBRARY["trend_finalist"], LIBRARY["trend_flow"]
EMA150 = (FINAL, {"system": "ema150"})


def flow(**kw):
    return (FLOW, dict(system="ema150", **kw))


CANDIDATES = [
    dict(name="EMA 150 (H1b baseline)", components=[EMA150]),
    # positioning vetoes
    dict(name="EMA 150 + funding veto 30%", components=[flow(max_funding=0.3)]),
    dict(name="EMA 150 + funding veto 50%", components=[flow(max_funding=0.5)]),
    dict(name="EMA 150 + funding veto 80%", components=[flow(max_funding=0.8)]),
    dict(name="EMA 150 + exit when funding over 100%", components=[flow(exit_funding=1.0)]),
    dict(name="EMA 150 + open interest veto 30%/7d", components=[flow(max_oi_rise=0.3)]),
    dict(name="EMA 150 + open interest veto 50%/7d", components=[flow(max_oi_rise=0.5)]),
    dict(name="EMA 150 + taker veto 48%/24h", components=[flow(min_taker=0.48)]),
    dict(name="EMA 150 + no entries 2 days before monthly expiry", components=[flow(avoid_expiry_days=2)]),
    # coins chosen by liquidity each month (no hindsight)
    dict(name="EMA 150, top 10 coins by volume", components=[EMA150], universe=dict(top=10)),
    dict(name="EMA 150, top 15 coins by volume", components=[EMA150], universe=dict(top=15)),
    dict(name="EMA 150, top 20 coins by volume", components=[EMA150], universe=dict(top=20)),
    dict(name="EMA 150 + funding veto 50%, top 15 by volume", components=[flow(max_funding=0.5)],
         universe=dict(top=15)),
]

# For the gate's plateau check: a real effect shouldn't vanish when its setting moves a step.
NEIGHBOURS = {
    "EMA 150 + funding veto 50%": ["EMA 150 + funding veto 30%", "EMA 150 + funding veto 80%"],
    "EMA 150 + open interest veto 30%/7d": ["EMA 150 + open interest veto 50%/7d"],
    "EMA 150, top 15 coins by volume": ["EMA 150, top 10 coins by volume", "EMA 150, top 20 coins by volume"],
    "EMA 150 + funding veto 50%, top 15 by volume": ["EMA 150 + funding veto 50%", "EMA 150, top 15 coins by volume"],
}
