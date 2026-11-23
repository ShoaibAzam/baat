# Goals

Written 2026-11-23. Every strategy is judged against these, in yearly return
and worst loss first; Sharpe is the quality score underneath.

## Goal 1: core money (most of the funds)

**+20% a year, worst loss no worse than -25%.** Long term, compounding,
crash-safe.

What that takes (10-year simulations of daily returns, 2,000 runs each):

| Live Sharpe | Swing size needed for +20%/yr | Typical worst loss | Bad-luck worst loss (1 in 10) |
|---|---|---|---|
| 0.8 | 27% | -42% | -58% |
| 1.0 | 20% | -30% | -41% |
| 1.2 | 16% | -23% | -32% |
| **1.5** | **13%** | **-16%** | **-22%** |
| 2.0 | 9% | -10% | -14% |

So the goal needs a **live Sharpe of about 1.5** (1.2 meets it in a typical
decade but not with bad luck). Results usually lose a third or more of their
Sharpe out of sample, so a goal-1 system should test at about 1.8-2.0 on
unseen data. No single strategy here has come close on unseen coins (H2
0.38, H3 0.01); the route is combining 2-3 uncorrelated edges that each have
a reason to exist (trend on market leaders, funding carry, long leaders /
short decaying coins). Real crypto history has fatter tails than these
simulations, so the drawdown figures are optimistic.

Hypothesis criteria for a goal-1 system on a test set (suggested):
`min_cagr: 0.15`, `max_drawdown: -0.25`, `min_sharpe: 1.2`,
`min_positive_years_share: 0.7`.

## Goal 2: learning budget (small, risky, short-term)

**5-10% of monthly income** as a fixed monthly budget for short-timeframe,
leveraged trading, treated as the cost of learning. Expect to lose it unless
a tested edge says otherwise: lower timeframes did worse in our tests (costs
eat a larger share of small moves) and leverage amplifies whatever the
strategy is.

Rules:
- Risk 1-2% of the month's budget per trade; stop for the month at a set
  loss (e.g. half the budget); never top up mid-month.
- Trade ideas with a named counterparty and a cheap test behind them
  (e.g. buying after liquidation flushes, where forced sellers are on the
  other side), not guesses.
- Runs on another machine (this one blocks trading sites by policy).

## Practical constraints

- **Small amounts (PKR).** Exchanges have minimum order sizes (often $5-20
  per order on futures, more on some coins), and fixed costs (deposits,
  withdrawals, PKR to USDT conversion spreads of 1-3% via P2P) weigh more on
  small accounts. A goal-1 system should work with few positions (3-5 coins
  rather than 20), and money should move in and out rarely.
- Use only exchanges and channels that are legal and properly available to
  you; check the current rules in Pakistan before funding anything.
