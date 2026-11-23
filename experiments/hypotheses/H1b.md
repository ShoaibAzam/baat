# H1b: EMA 150 trend following, as a portfolio of many coins

Successor to H1 (rejected on train). Written and committed 2026-11-23, **before**
any validation run. Nothing below changes after the validation run.

## Claim

A slow trend rule (price above a rising 150-period EMA on 4h candles, long
only), traded on many coins at once from one account, makes money after
realistic costs, with drawdowns far smaller than holding the coins, on data
it has never seen.

## How it was chosen (all on `train`, v3, 2020-2023)

- Single coins: the plain EMA trend family was the most consistent rule found;
  every extra filter (confluence, 200-day filter, pattern shorts, room to
  major resistance) made it worse on 31 coins, and range trading had no
  reliable edge.
- Selection rule set before the finalists: highest median Sharpe across
  coins with the worst coin at or above -0.3. **No system met it.** EMA 150
  was best on all 31 coins (median Sharpe 0.63, 29/31 coins profitable) but
  its worst coin was -0.48 (UNI). It goes to validation **flagged as not
  meeting our own single-coin robustness bar**, by explicit decision
  (2026-11-23), because the portfolio result below answers the question that
  matters for an account.
- Portfolio (scripts/portfolio.py, 31 coins, weekly rebalancing, train):

  | | Realistic costs | Harsh costs (slippage 0.1%, funding 0.03%/8h) |
  |---|---|---|
  | Per year | +38.7% | +31.0% |
  | Sharpe | 1.73 | 1.44 |
  | Worst drawdown | -16.3% | -19.7% |
  | 2022 | -7.3% | -10.2% |
  | BTC below its 200-day average | Sharpe 0.99 | Sharpe 0.68 |

  Equal-weight buy-and-hold on the same days: +76%/yr, worst drawdown -83%.
- Caveats known in advance: this is in-sample (EMA 150 chosen on these
  coins and years); 2021 did much of the work; live results are usually
  30-50% below a backtest.

## System (exact)

- Strategy: `trend_finalist(system="ema150")` (src/baat/signals/library.py):
  long while the 4h close is above a 150-period EMA that rose over the last
  5 candles; exit when the close falls below it. No shorts.
- Risk per coin: its default (`TREND_RISK`): position sized for 25% yearly
  volatility (60-candle estimate), stop 3 ATR (4h), no target, max leverage 2x.
- Costs: Binance USD-M regular rates: 0.05% taker, 0.02% slippage per fill,
  0.01% funding per 8 hours on every position.
- Portfolio: equal share per coin among the coins trading that day,
  **rebalanced weekly** (Mondays), rebalancing cost = taker fee + slippage on
  resized open positions; a coin starts 210 days after its first candle in
  the data (`--warmup-days 210`) and stops at delisting.
- Universe: all 33 coins of reference set v3; coins without data in the
  period are skipped automatically.

## Validation run (once)

Split `validation` = 2024-01-01 to 2025-02-01 (13 months). Two commands, the
base case and the harsh-cost case, exactly as in the run guide of the commit
that adds this file.

13 months is short: the Sharpe estimate is uncertain by roughly +/-0.9, so
validation can catch a broken strategy but cannot confirm a Sharpe near 1.7.
The criteria are set accordingly.

## Success on validation: all of

1. Base case: total return above 0 **and** portfolio Sharpe above 0.5.
2. Base case: worst drawdown no worse than -25%.
3. Base case: return per drawdown (Calmar) above the equal-weight buy-and-hold's
   over the same days.
4. Harsh-cost case: total return above 0.
5. Results reported by BTC regime (above/below its 200-day average), with no
   claim beyond the regimes that occurred in the period.

If all pass: one holdout run (2025-12-01 onwards) with the same system and
criteria, then paper trading. If any fails: record it here, and validation
counts as seen for any successor.

## Result

**Validation: PASSED all five criteria (run 2026-11-23, one run per case, no changes).**
29 coins traded (LUNA, SRM, HNT, TOMO had no data in the period; OCEAN and BLZ
left at delisting; WIF and TAO joined after their warm-up), 2024-01-02 to
2025-01-31.

| | Base case | Harsh costs | Equal-weight hold | BTC hold |
|---|---|---|---|---|
| Total return | +39.2% | +30.4% | +84.1% | +131.5% |
| Per year | +35.7% | +27.7% | +75.6% | +116.8% |
| Sharpe | 1.59 | 1.29 | 1.13 | 1.74 |
| Worst drawdown | -18.0% | -20.8% | -48.6% | -26.3% |
| Calmar | 1.98 | 1.33 | 1.56 | 4.45 |
| Months positive | 30.8% | 30.8% | 38.5% | 61.5% |

1. Base return > 0 and Sharpe > 0.5: **+39.2%, 1.59: pass.**
2. Base worst drawdown no worse than -25%: **-18.0%: pass.**
3. Base Calmar above equal-weight hold's: **1.98 vs 1.56: pass.**
4. Harsh-cost return > 0: **+30.4%: pass.**
5. By BTC regime: 323 bull days (Sharpe 1.65, +40.7%/yr), 73 bear days
   (Sharpe 1.55, +15.5%/yr). The bear sample is short (73 days); no claim
   about prolonged bear markets is made from this period.

Notes: 2024 was mostly a bull market; BTC buy-and-hold had a higher return
and Sharpe (1.74) over these 13 months, and equal-weight hold a higher return
with a -49% drawdown. Returns were lumpy (31% of months positive; best month
+27%). Single coins: median Sharpe 0.81, 21/29 profitable; worst XMR and BLZ
(-1.10). Calendar 2024 +42.1%, January 2025 -2.0%.

**Holdout: FAILED criteria 1 and 4 (run 2026-11-23, one run per case, no changes).**
27 coins traded (OCEAN, BLZ and the coins that collapsed earlier had no data),
2025-12-02 to 2026-11-18, a bear market: BTC was below its 200-day average on
266 of 351 days.

| | Base case | Harsh costs | Equal-weight hold | BTC hold |
|---|---|---|---|---|
| Total return | +2.8% | -2.7% | -34.3% | -25.6% |
| Sharpe | 0.27 | -0.11 | -0.39 | -0.47 |
| Worst drawdown | -12.4% | -15.0% | -48.1% | -39.5% |
| Calmar | 0.24 | -0.18 | -0.73 | -0.67 |
| Months positive | 25.0% | 16.7% | 41.7% | 50.0% |

1. Base return > 0 and Sharpe > 0.5: +2.8%, **Sharpe 0.27: fail.**
2. Base worst drawdown no worse than -25%: -12.4%: pass.
3. Base Calmar above equal-weight hold's: 0.24 vs -0.73: pass.
4. Harsh-cost return > 0: **-2.7%: fail.**
5. By BTC regime: 85 bull days (Sharpe 1.91, +58.7%/yr), 266 bear days
   (Sharpe -1.12, -10.3%/yr).

Reading: the system protected capital in a bear year (+2.8% vs -34% for
holding the same coins, worst drawdown -12% vs -48%) but did not make money
in it; its gains come from bull phases. Together with train (2022: -7%) the
evidence is that it is a bull-market capturer with crash protection, not an
all-weather earner. Its "earns in bear markets" result on train/validation
(regime split by BTC) did not hold here. Single coins: median Sharpe 0.06,
13/27 profitable.

**Status: H1b rejected by its own holdout criteria.** Validation and holdout
now count as seen for any successor. No untouched historical data is left
(except the `seen` split, Feb-Nov 2025, untouched for all coins but BTC), so
a successor's real test is forward (paper) trading.
