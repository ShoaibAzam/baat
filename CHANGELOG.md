# Changelog

What has been done in this project and why, newest first. Add an entry
whenever a piece of work lands; keep the "Next up" list at the top current.

Tags used below:
- **Behaviour change:** results differ from before.
- **Data:** the reference dataset changed (should be rare; it gets a new version).

---

## Next up

1. H7 failed on 2025-26. The ML signal persists (IC +0.035) but the
   portfolio loses after costs: work on monetisation (cost-aware trading,
   maker execution) only on design data; respect the gate (3 overrides,
   3 failures)
2. Paper-trading runner (another machine) for whichever combination is chosen
3. Still open: Hyperliquid liquidations, cross-market (stocks) check

---

## 2026-11-25: viz branch: Wickline charting app wired to baat

- Imported Wickline 0.1.10 (MIT, upstream commit 25675b8) into `wickline/`,
  unmodified in its first commit. Security review: no install hooks, one runtime
  dependency (undici), no obfuscated code outside the vendored TradingView
  Lightweight Charts (identical to the official v5.3.0 npm release), user scripts
  sandboxed in a worker, outbound hosts only public market data / news / GitHub,
  hardened Electron settings, least-privilege CI. Nothing malicious found.
- `baat.viz.wickline` + `scripts/wickline_export.py`: bundles (candles per
  timeframe, pattern geometry with gallery-compatible card ids, backtest trades,
  raw signals, confluence zones, indicator lines, metrics, equity).
- Wickline side (`wickline/lib/baat.mjs`, `wickline/public/js/baat.js`): a `BAAT:`
  data source (any timeframe, aggregated from finer candles when needed), an
  overlay drawing patterns / trades / signals / zones / lines, and a baat panel
  (bundle list, layer toggles, backtest summary, pattern and trade lists with
  click-to-jump, Good / Bad / Unsure labels with G/B/U and N/P keys saved to
  `experiments/labels/wickline/`, and a form to run baat's exporter). Local-only,
  no-CORS endpoints; writes need same-origin JSON; run arguments whitelisted,
  no shell. Wickline's own test suite still passes; new tests on both sides.

---

## 2026-11-24: H7 (ML + trend combination) failed on 2025-26

Owner-approved override of the narrow gate fail; one run on research-2025
(research coins, 2025-01 to 2026-06; bar 0.95): combination -2.9%/yr,
Sharpe -0.19, worst drawdown -17.0% (2025 +5.2%, 2026 H1 -9.1%); ML book
-10.5%/yr, Sharpe -0.37, although its IC stayed +0.035 on the unseen data;
trend top 5 +0.4%/yr. Probabilistic Sharpe 0.41. The prediction signal is
real and persistent; turning it into profit after costs is not. Third gate
override, third failed test: the gate's verdicts have been right each time.

---

## 2026-11-24: ML round 4 + combination with trend: strongest result so far, narrowly fails the gate

**Round 4** (8 versions, both out-of-sample windows, selection rule fixed before
running: highest lower-of-two Sharpe). New: derivatives features (funding,
futures premium, open-interest change, taker buy share, long/short ratio from
the Hugging Face mirror of Binance data), seed averaging, rebalancing separate
from the target horizon, training on every 4th hour. Picked: **"R4 lgbm 24h
band40 derivs"**: Sharpe 1.04 (2023-07 to 2024-12) and 0.81 (2022-01 to
2023-06), IC +0.035 / +0.049. Only 24h-target daily versions made money;
mismatched horizons lost (4h target held 24h: IC +0.054 but Sharpe -1.07).

**ML gate** (2022-2024): PBO 0.17 pass, CPCV median 0.82 (75% positive) pass,
random-ranking permutation p 0.02 pass; deflated Sharpe 0.015 fail (27
learned versions, luck benchmark 2.19; probabilistic Sharpe vs 0 0.945),
neighbours 65% fail, months positive 58% fail.

**Combination** (`baat.experiments.combine`, `scripts/combo_eval.py`; rule set
before running: risk parity of the ML book and the trend system on the top 5
coins by volume, monthly). Trend and ML correlate -0.06. 2022-2024:

| | per year | Sharpe | worst | bad-luck 10y | 2022 / 2023 / 2024 |
|---|---|---|---|---|---|
| trend top 5 | +21.5% | 1.04 | -16% | -42% | -13% / +61% / +29% |
| ML book | +27.5% | 0.93 | -31% | -67% | +36% / 0% / +52% |
| **combination (risk parity)** | **+26.4%** | **1.46** | **-21%** | **-33%** | +2% / +39% / +42% |
| + 20% carry sleeve | +21.8% | 1.52 | -17% | -26% | +2% / +31% / +35% |
| trend filtered by ML | +4.5% | 0.50 | -14% | -36% | |

**Combination gate** (`scripts/combo_gate.py`): CPCV median 1.19, positive in
28/28 splits, pass; permutation (ML book replaced by random rankings: median
-0.33, best 0.25) p 0.02 pass; neighbours (equal shares 1.39, with carry 1.52)
pass; **probabilistic Sharpe vs 0: 0.996**. Fails: deflated Sharpe 0.07 (31
trials, luck benchmark 2.27, inflated by structurally different versions such
as 4h rebalancing that pay heavy costs), PBO 0.33 (needs 0.30), months
positive 53% (needs 60%; every year positive). Caveat: the trend component's
EMA 150 was chosen on data that includes 2022-2024.

Test period 2025-01 to 2026-06 (research-2025) not used: gate not passed.

---

## 2026-11-24: ML ranking model (LightGBM), rounds 1-3: a real predictive signal, thin after costs

`baat.experiments.ml`, `scripts/ml_model.py`, `experiments/ml_versions.py`:
hourly features (returns over 1-168h, volatility, range, volume, distance
from averages and 72h high/low, BTC state, hour/weekday, cross-sectional
ranks) for the 33 research coins (1m futures candles, Hugging Face), target
= next-N-hour return relative to the other coins, LightGBM re-trained every
3 months walk-forward, long top 20% / short bottom 20%, taker costs and
funding. Periods fixed before training: compare 2023-07 to 2024-12, test
2025-01 to 2026-06 (once; test set "research-2025"); an extra early window
2022-01 to 2023-06 (models trained on 2020-21 only) was added after round 2.
All versions logged in `experiments/ml_trials.jsonl`.

- **Predictive signal is real and stable:** LightGBM's information
  coefficient (rank correlation of predictions with what happened) +0.039
  at 4h (t 8.8), +0.031 at 12h, +0.024 at 24h in the compare window, and
  +0.030 to +0.051 in the early window; other seeds +0.020 to +0.032.
  Random rankings about 0; linear (ridge) +0.014 at 4h but negative at 24h;
  24h momentum -0.027 (short-term reversal across coins).
- **Costs decide the portfolio:** rebalancing every 4h turns over the whole
  book (costs 8.7 bps vs 4.5 gross per rebalance: -62%/yr). Smoothing the
  predictions kills the short-lived signal. A holding band (keep a coin while
  it stays in the top / bottom 40%) at 24h works best.
- "24h, band 40%" (chosen after round 2): compare +47%/yr, Sharpe 1.28,
  worst drawdown -30%; but neighbours 0.44-0.95, seeds 1.14-1.48, and in the
  early window only Sharpe 0.11. Across settings and both windows the
  portfolio Sharpe is roughly 0.3-0.9 (12h band 40%: 0.44 and 0.54, the most
  consistent). Probabilistic Sharpe of the pick 0.94; after 11+ versions not
  significant. Not ready for the test period.

---

## 2026-11-24: Quick check: "levered in bull, cash in bear" on BTC / ETH (200-day average)

Exploratory, on seen data (BTC and ETH futures, 2020-07 to 2026-11, daily,
0.01%/8h funding and 0.07% per change). BTC hold +35.8%/yr, Sharpe 0.82,
worst drawdown -77%. Timing with the 200-day average: 1x +29.2%, Sharpe 0.81,
-66%; 1.5x +37.2%, -82%; 2x +39.1%, -91%. 100-day 1.5x: Sharpe 0.99, -56%;
300-day: 0.69, -86%. ETH 200-day 1x: Sharpe 1.02, -60%, but 100 / 300 days
0.79 / 0.65. The daily average reacts too slowly to crashes (2021: BTC fell
~50% while still above it), results swing with the average's length, and
leverage multiplies the drawdowns. The 4h EMA trend systems with volatility
sizing and stops (H1b, H6: drawdowns about -20%) are the better form of
this idea, and already tested.

---

## 2026-11-24: Limit-order fades (1m simulation), design 2022-2023: better than market orders, still no pass

`scripts/limit_fade_scan.py` (rules fixed before running): 5 fade signals x
5m/15m x limit offset 0 / 0.25 / 0.5 average ranges x hold 3/6/12 candles x
time or target exit = 180 configurations, 31 coins. Fills only when a later
1-minute candle trades through the limit by 1 bp. **0 passes** (luck-adjusted
t threshold 3.64); test period not run.

- Limit entries turn the fades slightly positive after costs: flush fade
  (15m, at the close, hold 6) +12.8 bps gross, 9.8 bps costs, +3.0 net, t 1.4,
  14 trades a day; 3-candle reversal +3 to +6 net, t under 1.7.
- Deeper limits (0.25-0.5 ranges away) fill 60-80% of the time and gain
  little: the better price is mostly eaten by fills on moves that continue
  (adverse selection, as expected).
- Best: VWAP stretch (z 2) on 5m, entry at the close, take-profit at half
  the candle's range or 30 minutes: +16.7 bps net per trade, t 2.7, 83% of
  months and 71% of coins positive, but only 2 trades a day across 31 coins
  and well short of the 3.64 needed after 180 configurations.

Reading: at retail costs, candle-based short-term fading is at most a few
bps per trade, not reliably distinguishable from zero.

---

## 2026-11-24: Intraday scan (1m / 5m / 15m), design 2022-2023: nothing beats taker costs; fading extremes is real before costs

`scripts/intraday_scan.py` (rules fixed before running): 31 research coins
with 1m futures candles 2022-2023 (Hugging Face rogerdehe), 120 signal
configurations x 2 directions, 6.3 million trades. **0 configurations passed**
(net of taker costs > 0 with t above the luck-adjusted 3.71, 60% of months,
55% of coins); the test period was not run.

- The top rows by net bps (VWAP stretch z=3: +400-490 bps per trade) were a
  few dozen trades, mostly in the first hour after the UTC-midnight VWAP
  reset plus the LUNA crash: outliers, t about 1.
- Signals that trade often: fading extremes has a real gross edge on 15m:
  flush fade (range >= 4x average on 4x volume, hold 6) +15.5 bps per trade,
  t 7.2, 14 trades a day; 3-candle reversal (z 4, hold 6) +28 bps (t 2.5);
  VWAP z 2 on 1m, hold 12, +18.8 bps (t 4.8). That is about the size of taker
  costs (16 bps round trip on altcoins), so net is about zero; with maker
  fees (4 bps) net +6 to +12 bps, if limit orders fill (optimistic: fades get
  filled most when the move continues). BTC-to-altcoin lead-lag: under 10 bps
  gross. Following moves instead of fading: worse.
- Hour of day (UTC, pooled): 00:00 +5.1 bps, 21:00 -6.7, 22-23 +4; real
  (|t| > 3) but far below costs on their own.

Next: simulate fades with limit orders on 1m candles (entry only if price
trades through the limit; models the adverse fills).

---

## 2026-11-24: Short-term order flow (goal 2 feasibility): a real signal, far below costs

Data: every BTCUSDT futures trade (Hugging Face `Obliviongt/binance-futures-aggtrades`,
a copy of Binance's aggTrades; checked against independent 1-minute futures
candles: closes identical 99.95%, volume ratio 1.000), reduced to 1-second
taker buy/sell volume (`baat.experiments.flow`, `scripts/flow_study.py`).
Downloadable in the cloud session through Hugging Face's CDN.

Design months 2025-01 to 2025-03 (split fixed in the script before looking):
order-flow imbalance over the last 10 s predicts the next 10 s (t about 12),
but trading the strongest 5% of seconds in its direction earns only
**0.10-0.25 bps per trade gross** (best: 10 s window, 30 s hold, 750 trades a
day, 52% hit rate), against round-trip costs of 4 bps with maker orders
(assuming fills) and 10 bps with taker orders. Longer windows/holds: no
signal. The edge is 15-40x smaller than retail fees; only near-zero-fee
market makers can use it. The test months were not run (nothing to test).
Goal 2 implication: plain order-flow scalping on BTC is not viable at retail
costs; short-term ideas need moves of tens of bps (events, liquidation
flushes), not seconds-scale flow.

---

## 2026-11-24: H6 failed on vault A; vault A spent

EMA 150 on the top 5 coins by volume, 2018-03 to 2019-12 (9 coins in the top
5 at some point): +10.8%/yr, Sharpe 0.61, worst drawdown -20.2% (hold
-43.6%/yr, -82.6%); 2018 -9.6%, 2019 +32.9%; probabilistic Sharpe 0.80 vs
0.95 needed. Behaved as designed (sidestepped the 2018 crash, caught 2019),
but too small an edge to prove on 1.8 years. Trend on leaders: modest,
consistent, never significant on unseen data. Remaining test data: v4 (2
uses), vault B1-B4 (untouched).

---

## 2026-11-24: Fix: vault A run crashed on guarded funding; resuming crashed tests

The first H6 run on vault A stopped while loading data, before computing
anything: some vault A coins (NEO, ATOM, ...) are also v4 coins, and loading
their funding (derivatives data, which starts in 2020, after vault A ends)
hit the v4 guard. Portfolio and carry runs now treat another test set's
guarded funding as missing and charge the flat rate (identical for vault A,
which predates all funding data). `test_hypothesis.py --resume-crashed`
re-runs a test whose "opened" entry has no result yet (adds a "resumed"
line; same use, same bar; refused once a result exists).

---

## 2026-11-24: H6 written: test on vault A despite the gate fail (owner's decision)

`experiments/hypotheses/H6.md`: "EMA 150, top 5 by volume", one test on
vault A (2017-2019 spot, bar 0.95, about 1.8 years after warm-up). The gate
failed only on the deflated Sharpe (0.93); the owner chose to test anyway
because fresh data answers the "could be luck" question and vault A can test
little else. Criteria: Sharpe 0.7, +5%/yr, worst drawdown no worse than
-30%, Calmar above holding, half the years profitable.

---

## 2026-11-24: H6 gate: narrow fail on the deflated Sharpe

"EMA 150, top 5 by volume" (research coins): CPCV median out-of-sample
Sharpe 1.00 (positive in 28/28 splits), permutation p 0.020 (50 shuffled
runs: median -0.03, best 0.46, real 0.91), neighbours keep 100% of its
Sharpe, 70% of 20 coins and 6 of 7 years profitable; PBO not informative
(candidates correlate 0.90). **Deflated Sharpe 0.93 vs 0.95 required: fail.**
With 66 trials on these coins, luck alone would give a best Sharpe of about
0.33; the probability that its true Sharpe beats that is 93%.

---

## 2026-11-24: H6 exploration; deflated Sharpe compares like with like

H6 (trend on leaders chosen by rule), research coins, all years. The
pre-chosen "EMA 150, top 5 by volume": +18.5%/yr, Sharpe 0.91, worst drawdown
-22.3%, profitable in 6 of 7 years incl. 2025 (+6.1%) and 2026 (+6.5%).
Neighbours: top 3 1.24, top 10 1.11, EMA 100 / 200 0.85 / 0.84, 90-day
volume 0.91. Goal terms: about +10%/yr at a -25% bad-luck worst loss.

Fix (before H6's gate run): the gate's deflated Sharpe took the spread of
Sharpe ratios from all logged trials, which now mix carry (Sharpe 6-7) with
trend systems (about 1); that set a luck benchmark of 6.7 that no trend
system could pass. The count still includes every trial; the spread now
comes from trials of the same kind (`portfolio_trials(engine=)`, trials
logged with their engine; older ones inferred from their names).

---

## 2026-11-24: H5 (funding carry) failed its criteria on v4, but the edge carried over

v4 use 3 (bar 0.983): 55 coins traded. +9.7%/yr, Sharpe 1.17, worst drawdown
-15.9% (hold -5.9%/yr, -92%); 6 of 7 years and 98% of coins profitable;
probabilistic Sharpe 0.999. Failed the pre-set "smooth, low-risk" criteria
(Sharpe >= 2, drawdown no worse than -10%). On altcoins the spot-perp hedge
is much looser than on the research coins (Sharpe 7.4, -0.4% there), so
carry there is a real medium-risk return, not a near-riskless one.
v4 has 2 uses left.

---

## 2026-11-23: H5 passed the gate; H5.md written (test on v4)

"Carry: enter 10%, exit 3%, 5 coins, 7-day signal, no leverage": +6.1%/yr,
Sharpe 7.42, worst drawdown -0.4%, 7/7 years and 25/25 coins profitable.
Gate: PBO 0.08, CPCV median 7.28 (28/28 positive), deflated Sharpe 0.99 over
60 trials; permutation not applicable. `experiments/hypotheses/H5.md`: test
on v4 (use 3, bar 0.983) with carry-specific criteria (+3%/yr, Sharpe 2,
drawdown no worse than -10%, 55% of years and coins profitable).
`test_hypothesis.py` prints carry squeeze / negative-funding days.

---

## 2026-11-23: H5 exploration: funding carry is a real but small, steady return

8 candidates, research coins with spot data (25 of 33), all years, 2x perp margin.
Rule-based versions: +6.5% to +8.2%/yr, worst drawdown -0.4% to -2.8%,
volatility about 1%/yr; neighbouring settings agree (entry 5/10/20%, 3/5/10
coins all +6.5-7.0%; 7-day signal +8.2%). Always hedged on all coins: +3.1%,
-3.9%: choosing when to hold (positive recent funding) roughly doubles it.
Most of it came in 2021 (+28%); since 2022 about -1% to +9% a year, 2025-26
about zero: funding has compressed as the market matured. The very high
Sharpe (6-7) reflects smooth daily returns, not safety: exchange failure,
intraday squeezes of the short leg and execution aren't in daily data. The
"size for goal 1" figures (3x) mean three times the leverage, which is
exactly where those unmodelled risks grow; carry is a steady low-return
component to combine, not a goal-1 system on its own.

Squeeze days (a held perp rose more than 45% in a day, which would liquidate a
2x-margined short without a margin top-up; the backtest assumes it held):
4 for the default (10%/3%/5 coins) over 8,494 held coin-days, 7 for the 7-day
signal, 58 for always-hedged; 0 without leverage (fully collateralised short,
+5.1%/yr). Negative-funding days while held: 5-6% for the rule-based versions,
23% for always-hedged. A "7-day signal, no leverage" candidate was added
afterwards for risk reasons (same strategy scaled by 3/4).

---

## 2026-11-23: H4 exploration: cross-sectional momentum fails on the research coins

10 candidates, 33 research coins, all years, 20% account volatility target.
Best: 14-day lookback +8.5%/yr, Sharpe 0.47, worst drawdown -25.5%; top 20 by
volume 0.43. The base 30-day version: -0.9%/yr, Sharpe 0.08, worst drawdown
-45.5%; 60 / 90 days -0.19 / -0.02; skip-7-days, monthly and no-vol-target
versions negative. Neighbouring settings disagree (noise). In bear markets
(BTC below its 200-day average) every long-short version lost (Sharpe -0.3 to
-1.4), the opposite of what it was meant to add: when the market rebounds,
the shorted losers rally hardest (the documented "momentum crash"). 2026:
-20% to -44% for all. Bad-luck 10-year worst losses -58% to -95%. Nothing
reaches the gate; v4 is not spent on it. Caveat: 33 coins give ~6 per side.

---

## 2026-11-23: New kinds of return: cross-sectional momentum (H4) and funding carry (H5)

- `baat.experiments.xsmom.run_xsmom`: long the strongest / short the weakest
  coins by N-day return, weekly or monthly, quantiles, long-only option,
  liquidity filter, account volatility target, real funding (longs pay,
  shorts receive), turnover costs. Null for its permutation test: random
  rankings (shuffling each coin's returns keeps its average drift, which
  momentum would still pick up; found while testing).
- `baat.experiments.carry.run_carry`: spot long + perpetual short while recent
  funding (per year) is above an entry level, held while above an exit level,
  at most N coins; capital covers spot plus perp margin at a given leverage.
  Funding from data/derivs or the reference set's funding files; reports
  squeeze days (perp rose more than the margin absorbs intraday) and
  negative-funding days. Not permutation-tested (return is the funding).
- Candidates can use `engine="xsmom"` / `engine="carry"`; gate and test
  scripts handle both. Test sets get `extra_versions` (v4spot, vaultB*spot)
  guarded with them.
- `portfolio.drawdown_risk` (worst loss over 10 years, typical and 1-in-10,
  block bootstrap) and `goal_size` (size for a -25% bad-luck worst loss);
  `compare_portfolios.py` prints an "In goal terms" table.
- `experiments/h4_xsmom.py` (10 candidates), `experiments/h5_carry.py` (8).
- Tests: `test_new_engines.py` (409 passing).

---

## 2026-11-23: Goals written down

`GOALS.md`: goal 1 (core funds) +20%/yr with a worst loss no worse than
-25%, which needs a live Sharpe of about 1.5 (so about 1.8-2.0 on unseen
data); goal 2 (learning budget) 5-10% of monthly income for short-term
leveraged trading with fixed risk rules. Small (PKR) amounts mean few
positions and minimal money movement. Results will be reported as yearly
return and worst loss first.

---

## 2026-11-23: H3 failed on v4

One run, v4's second use (bar: probabilistic Sharpe 0.975): EMA 150 on the
top 20 coins by trailing volume, 93 of 106 coins in the top 20 at some point.
-1.2%/yr, Sharpe 0.01, worst drawdown -26.8% (hold of the same coins:
-26.3%/yr, -97.6%), profitable in 2 of 7 years, probabilistic Sharpe 0.51.
Failed the Sharpe, years and confidence criteria. Worse than H2 on the same
coins (0.38). v4 excludes the market leaders by construction (they are the
research coins), so its most traded coins are second-tier: the trend edge
doesn't hold there. v4 has 3 uses left.

---

## 2026-11-23: H3 gate; H3 written; gate treats PBO of near-copies as not informative

Gate on "EMA 150, top 20 coins by volume" (research coins, all years):
CPCV median out-of-sample Sharpe 1.05 (positive in 27 of 28 splits),
deflated Sharpe 1.00 over 33 logged trials, permutation p 0.048 with 20 runs
(shuffled candles: median Sharpe 0.10, best 0.72, real 1.20), 79% of coins
and 5 of 7 years profitable. PBO 0.78: fail, as anticipated before the run,
because the 13 candidates are near-copies and can't be ranked (the
best-in-sample one still made 1.12 out of sample).

- 50-run permutation test: p 0.020 (beat all 50 shuffled paths; their best
  Sharpe 0.89, median 0.05), so H3's precondition is met.
- `experiments/hypotheses/H3.md`: the test on v4 (use 2, bar 0.975), with
  the PBO reasoning and the precondition that a 50-run permutation test
  gives p <= 0.05.
- `scripts/gate.py` (changed after this run, not used for H3's decision):
  reports the candidates' average correlation and marks PBO "not
  informative" above 0.9 instead of failing.

---

## 2026-11-23: H3 exploration: positioning vetoes add nothing; picking coins by volume costs little

13 candidates on the 33 research coins, all years, real funding (27 coins).
Baseline EMA 150: Sharpe 1.24, +24.0%/yr, worst drawdown -21.7%.

- Funding vetoes (30/50/80%): Sharpe 1.22 / 1.21 / 1.17. They only cut
  2020-2021 bull-market gains (2021: +57-63% vs +70%) and change nothing in
  bear years (2022 -6.7% for all), when funding isn't high anyway. Exiting
  when funding passes 100%/yr: 1.08 (2021 +33%). Slow trend entries come
  before positioning gets crowded, and crowded rallies kept running.
- Open interest (1.25 / 1.25), taker flow (1.23), avoiding expiry (1.24):
  all within noise of the baseline.
- Top 10 / 15 / 20 coins by trailing volume, re-chosen monthly: Sharpe
  1.11 / 1.18 / 1.20, worst drawdown -21.1% / -18.9% / -21.8%. Bear-market
  Sharpe falls with fewer coins (0.55 baseline, 0.48 / 0.38 / 0.20).
  Within 0.13 of the hand-picked list, so the rule costs little here; on 33
  coins it is barely selective, so its real test is a broad universe (v4).
- Next: gate "EMA 150, top 20 coins by volume" (best Sharpe of the
  liquidity rows, the selection rule stated before these results).

---

## 2026-11-23: Validation without waiting: gate, test ledger, sealed vaults, positioning features

Historical tests weren't really exhausted: the dataset still holds data no
study has touched, and most overfit ideas can be rejected on seen data.

- **Test sets and ledger** (`experiments/test_sets.json`,
  `experiments/test_ledger.jsonl`, `baat.validation.ledger`): v4 stays usable
  as a reusable test set, at most 5 uses, the k-th needing a probabilistic
  Sharpe of 1 - 0.05/k (H2 recorded as use 1, so the next needs 0.975).
  Sealed vaults for one-time confirmation: `vaultA` = Binance spot
  2017-08 to 2019-12 (37 coins incl. BTC from the 15m files; the 2018 bear
  market; no study has used anything before 2020) and `vaultB1`-`vaultB4` =
  344 futures coins in neither research nor fresh universe, listed before
  2025-06, shuffled with a fixed seed into four batches of 86 (only names and
  listing dates were looked at).
- **Guard**: candles of a test set's version (or a manifest marked `sealed`)
  and derivatives data of its coins raise `SealedDataError` unless
  `BAAT_TEST_OPEN` names that set. `import_hf_klines.py --sealed NAME`.
- **`scripts/gate.py`**: PBO (combinatorially symmetric CV), CPCV of "pick
  the best" (28 splits, purged), deflated Sharpe over all logged portfolio
  trials, permutation test on shuffled candles, neighbours, breadth; JSON report.
- **`scripts/test_hypothesis.py`**: refuses uncommitted hypothesis files or
  ones without a `criteria` block; records the use before running; checks
  criteria + the ledger bar; prints the result table. `TEMPLATE.md` added.
- **Portfolio trial log** (`experiments/portfolio_trials.jsonl`): every
  `compare_portfolios.py` / gate candidate run on a design set; seeded with an
  estimate of 20 earlier runs on the research coins. `compare_portfolios.py`
  also saves all candidates' daily returns (the gate reuses them with --daily).
- **Liquidity-ranked universe**: `run_portfolio(universe=dict(top=N))` trades
  the N coins with the highest trailing 30-day dollar volume, re-chosen
  monthly (no hindsight in the coin list; H2's failure pointed here).
- **Positioning, flow and calendar features** (`baat.signals.market_data`):
  `funding_rate`, `open_interest_change`, `long_short_ratio`,
  `taker_buy_share`, `days_to_expiry`, `cme_gap`, all aligned to when the data
  was published, NaN where a coin has none. `trend_flow` adds them as vetoes
  to a finalist trend system; `regime_component("bull_flow")`.
- **Permutation runs**: `run_portfolio(permute_seed=...)`. **BTC regime on
  sets without BTC** (v4, vault B) falls back to v3's BTC (`btc_daily_close`).
- `load_ohlcv` records the symbol in `df.attrs`; `FeatureCache(df, symbol=)`.
- `experiments/h3_candidates.py`: 13 exploration candidates (funding / open
  interest / taker / expiry vetoes, top 10/15/20 by volume), with NEIGHBOURS.
- Tests: `test_validation.py`, `test_market_data.py` (405 passing).

---

## 2026-11-23: H2 failed on the fresh coin universe

One run on the 106 fresh coins (105 traded), all years: +5.3%/yr, Sharpe
0.38, worst drawdown -29.6% (equal-weight hold -7.8%/yr, -92.8%); positive in
3 of 7 years. Criteria 1 (Sharpe > 0.7) and 4 (4 of 7 years positive) failed.
Single coins: median Sharpe 0.15, 56/105 profitable. The trend edge found on
the 33 research coins (large, well-known coins chosen with hindsight) mostly
doesn't carry over to the broad set of older altcoins; crash protection does.
All historical tests are now used; successors are tested forward.

---

## 2026-11-23: H2 chosen: EMA 150 portfolio with a 15% account volatility target

Round 2: "H1b + portfolio volatility target 15%" Sharpe 1.344967 (worst
drawdown -24.1%), "H1b + scale-down-only 20%" 1.343594 (-19.8%), "bull + shorts
+ scale-down-only" 1.142046. By the pre-set rule (drawdown limit, highest
Sharpe, simplest wins within 0.100 at full precision, tie-break on drawdown
added before reading unrounded values) H2 is the 15% target version: H1b is
0.102795 behind. The margins are noise-sized; the rule decides. Exact system
and the one-time fresh-universe test command are in experiments/hypotheses/H2.md.
`portfolio.py` gained `--account-vol`, `--account-max-scale`, `--symbols-file`.

---

## 2026-11-23: H2 design round 1 results; selection rule fixed

On the 33 research coins, all years, real funding (details in
experiments/hypotheses/H2.md): no candidate clearly beat H1b (Sharpe 1.24,
+24%/yr, worst drawdown -21.7%). Cash in bear markets cut bear-year losses
but missed recoveries (2023 +29% vs +50%); bear trend shorts made 2022 +24%
but lost in the choppy 2025 decline; flush buys (price/volume proxy) did
almost nothing; a volatility target raised Sharpe to 1.33 but deepened the
drawdown to -30%. Differences are within noise. The H2 selection rule is
written down before round 2 (3 more candidates: scale-down-only overlays and
a 15% target).

---

## 2026-11-23: Step 2: real funding, BTC regime switch, bear candidates, portfolio risk control

### Added
- Engine: `run_backtest(..., funding=series)`: real funding per payment while a
  position is open (longs pay positive rates, shorts receive; flat rate outside
  the data's range). Portfolio `real_funding=True` loads each coin's series.
- `btc_regime`, `btc_bull`, `btc_bear` conditions; `regime_gate` and
  `regime_component` (bull_ema150, bear_shorts, bear_flush); `trend_short`,
  `flush_buy` strategies and the `flush_candle` condition.
- Portfolios of components per coin, and an account-level volatility target
  (`vol_overlay`).
- `experiments/h2_candidates.py` (8 candidates, fixed before running) and
  `scripts/compare_portfolios.py` (one account per candidate, side by side:
  all years, each calendar year, bull/bear market).

### Fixed (before any run)
- Regime components read BTC from the run's own reference set (they would
  otherwise have used the default, v1, which only covers 2025).

---

## 2026-11-23: Step 1 data: funding, open interest, order flow, CME, expiries

The data-source check showed this machine's network policy blocks trading
sites (exchange APIs, Hyperliquid, Tardis) but allows Hugging Face, Yahoo
Finance and Deribit. Everything below comes from those.

### Added
- `baat.data.derivs` + `scripts/import_derivs.py`: funding history, 5-minute
  open interest and long/short ratios, and order-flow candles (with taker buy
  volume) from the Hugging Face mirror `linxy/USDT-M_Perpetual_Futures` of
  Binance public data (currently trading coins only). `--check` compares the
  mirror's candles with v3 and summarises funding.
- `baat.data.extras` + `scripts/import_market_extras.py`: CME bitcoin futures
  (Yahoo Finance, daily and hourly), weekend gaps, and the Deribit options
  expiry calendar from its rule.
- `experiments/universes/research_v3.txt`: the 33 research coins.
- Also available on Hugging Face for later steps: `ironflow/hyperliquid-funding`,
  `-open-interest`, `-liquidations` (CC-BY-4.0).

---

## 2026-11-23: Fresh coin universe fixed; data-source check

### Added
- `experiments/universes/fresh_v4.txt`: every USDT perpetual in the dataset
  listed by 2021-12-31, minus the 33 coins already used and non-coin tickers
  (106 coins, 35 later delisted). Chosen by rule before any H2 work and not
  looked at; H2 is designed on the 33 v3 coins and tested once on these.
- `scripts/check_data_sources.py`: one read-only request per candidate data
  source (Bybit, OKX, Bitget, Kraken Futures, Hyperliquid, Coinalyze, Tardis,
  Deribit, Yahoo CME futures) and whether it's usable from this machine.
- `import_hf_klines.py --symbols-file`.

### Plan (agreed)
1. Data: v4 (fresh universe, 15m base), funding/open interest from public
   APIs that answer from the owner's location, CME candles, event calendars.
2. Bull/bear regime switch (BTC vs its n-day EMA), bear-strategy candidates,
   portfolio-level risk control, designed on the 33 coins with all years.
3. Flow/event ideas: sweeps of major levels, weekly/monthly opens,
   liquidation-wick reversals, funding crowding, BTC-leads-alts.
4. Hyperliquid wallet study (public data).
5. Paper-trading runner, alongside.

---

## 2026-11-23: Findings from the v2/v3 research (summary)

Results of the runs done between the builds below, in the order they were
run (all on `train` unless noted; Sharpe = annualised, "median" = across coins).

- **Entry study, multi-pattern, 5 coins:** no-confluence entries beat random
  after 1d/3d/1w (+1.0% vs -0.06% at 3d, 964 entries) but not after 4h;
  with the daily trend +2.48% vs +1.04% (longs, 3d); against it about zero.
  Three confluence categories roughly doubled the edge per entry (+1.89% at
  3d, 463 entries). Per coin, all 5 beat random at 3d (XRP, SOL, BNB strongest).
- **Trend filter in backtests (5 coins):** 200-day filter made all 5 coins
  profitable (median +4.5%) but random entries still often matched.
- **Trend baselines (5 coins, 4h):** Donchian median Sharpe up to 1.18,
  EMA trend up to 1.29, every setting profitable on 5/5; far ahead of the
  pattern strategy (0.8-1.0).
- **Exits (5 coins):** fixed 3R beat the TP ladder (median +12.3% vs +6.6%);
  trails on 15m ATR worst. Stop study: the pattern stop was not the leak (only
  7-8% of entries stopped out that would have been profitable); 1 daily ATR
  gave the most per unit of risk (+0.54R at 1w, with-trend entries).
- **Pattern vs channel entries:** same edge per entry for longs, channel 5x
  more frequent; channel shorts lost, pattern shorts won (+1.60% vs -0.99%
  for random at 1w). In backtests channel entries won (best median Sharpe
  1.11 vs 0.62), so H1 failed.
- **33 coins (v3), entry study:** long edge replicated (+2.69% vs +0.92% at
  3d, 3,353 entries; 21/31 coins beat random); channel shorts no edge; pattern
  shorts replicated (+1.33% vs -0.45% at 1w, 758 entries). Failing coins: DeFi,
  old coins, coins in decline.
- **12-coin core:** EMA 100 long only median Sharpe 1.16 (worst -0.02),
  Donchian 0.96, pattern_trend best 0.93 (worst -1.11); 1h EMA worse (0.96,
  worst -0.61); 1d Donchian worse (0.39-0.72). Performance follows the trend's
  length in days.
- **Finalists (equal 210-day windows):** EMA 100 dropped to 0.81 (the later
  start skipped early bull legs); pattern shorts helped on the 12 coins
  (0.89) but hurt on 19 new coins (0.37) and earned -0.02R in bear markets
  over 31 coins; confluence, 200-day filter, slower EMAs, room-to-resistance
  and range trading all worse. Over 31 coins EMA 150 best (median 0.63, 29/31
  profitable, worst -0.48). EMA longs earned similar R in BTC bull and bear
  regimes per trade on train.
- **Portfolio (31 coins, one account):** EMA 150 Sharpe 1.73, +38.7%/yr,
  worst drawdown -16% (weekly rebalancing, realistic costs); harsh costs
  (slippage 0.1%, funding 0.03%/8h) Sharpe 1.44. Then H1b: validation passed
  (Sharpe 1.59), holdout failed (Sharpe 0.27 in a bear year).

---

## 2026-11-23: H1b failed its holdout

Holdout (2025-12 to 2026-11, 27 coins, mostly a bear market): base case
+2.8% (Sharpe 0.27, worst drawdown -12.4%) against -34% for equal-weight
hold; harsh costs -2.7%. Criteria 1 (Sharpe > 0.5) and 4 (harsh-cost return
> 0) failed, so H1b is rejected by its own rules: it protects capital in bear
markets but doesn't earn in them. All historical splits are now seen; any
successor is tested forward (paper trading).

---

## 2026-11-23: H1b passed validation

One run per case on `validation` (2024-01 to 2025-01, 29 coins): base case
+39.2% (Sharpe 1.59, worst drawdown -18.0%, Calmar 1.98 vs 1.56 for
equal-weight hold); harsh costs +30.4% (Sharpe 1.29). All five pre-set
criteria passed; details and caveats in experiments/hypotheses/H1b.md.
Next: one holdout run, then paper trading.

---

## 2026-11-23: H1b written before validation

EMA 150 trend (4h, long only) as a weekly-rebalanced portfolio of all v3
coins. On train: Sharpe 1.73 (+38.7%/yr, worst drawdown -16%) with realistic
costs, 1.44 with harsh costs (slippage 0.1%, funding 0.03% per 8h). It did
not meet the single-coin robustness bar (worst coin -0.48 vs -0.3) and goes
to validation flagged as such. Criteria in experiments/hypotheses/H1b.md.
Range trading and S/R-aware trend entries were tested and not adopted.

---

## 2026-11-23: Portfolio rebalancing costs and cost stress tests

### Added
- Portfolio rebalancing `daily` / `weekly` (default) / `monthly`: shares drift
  between rebalancing days, new coins get capital at the next one, and
  resizing open positions pays taker fee + slippage (daily exposure is
  rebuilt from each coin's trades). Output shows the result with and without
  the rebalancing cost, and fees, funding and rebalancing per year.
- `--taker-fee`, `--slippage`, `--funding` for cost stress tests.

---

## 2026-11-23: Portfolio backtest (many coins, one account)

### Added
- `baat.experiments.portfolio` / `scripts/portfolio.py`: one strategy on many
  coins from one account (equal share per active coin, rebalanced daily;
  coins join after listing and warm-up, leave at delisting with losses
  counted). Account statistics, calendar years, bull vs bear market, average
  correlation between coins, risk-level scaling, and equal-weight buy-and-hold
  and BTC on the same days; `--jobs` for parallel coins.

---

## 2026-11-23: Major daily S/R levels, range trading, S/R-aware trend entries

### Added
- `major_levels` indicator (`baat.levels.major`): strongest daily pivot levels of
  the last year plus previous week/month high and low, causal.
- Conditions `major_support`, `major_resistance` (nearest to the current close),
  `room_to_major`, `in_range`, `rejected_major`.
- `range_trade` strategy and risk preset `range` (stop beyond the level, target
  before the opposite level, minimum 1.5R); `experiments/range_trading.py`.
- `trend_finalist(system="ema100_room")` and `experiments/sr_aware_trend.py`:
  EMA 100 with and without room to the next major daily resistance.

---

## 2026-11-23: Finalists build: regime split, windows, parallel runs

The 12-coin v3 runs showed the plain 4h EMA trend rule (EMA 100, long only:
median Sharpe 1.16, worst coin -0.02) ahead of everything built on top of
patterns (best `pattern_trend` setup 0.93, worst coin -1.11) and of Donchian
(0.96). H1 is rejected on train (criterion 4); this build tests our building
blocks as additions to the simple rule instead.

### Added
- `trend_finalist` strategy (EMA 100/150/200 long only; + confluence; + 200-day
  filter; + pattern shorts in downtrends; Donchian long only) and
  `pattern_trend(entry="hybrid")` (channel longs + pattern shorts).
- `experiments/finalists_4h.py` and `finalists_15m.py`, sharing one evaluation
  window per coin (`Experiment(warmup_days=210)`).
- Results split by BTC regime (above/below its 200-day average at entry) for
  longs and shorts; printed by `run_experiment.py`.
- `Experiment(start=..., end=...)` and `--start/--end`: evaluate a window of the split.
- `--jobs N`: coins run in parallel processes ("spawn", as on Windows); the
  results match a sequential run (tested).
- `summarize_experiment.py` combines several experiments' results; `--regime`
  totals trades by BTC regime per system over all coins; `--last N` combines
  the newest N runs of an experiment (e.g. the same experiment on two coin sets).
- H1 marked rejected (with the evidence); H1b drafted with its selection rule
  fixed before the finalists run.

### Changed
- Experiment results keep daily equity points (enough for the charts, and
  small enough to pass between processes); each row records its evaluation window.

---

## 2026-11-23: Phase A and B: fixes, stop study, pattern entries with trend exits

The v2 diagnostics showed: pattern entries with the daily trend have a
multi-day edge; plain trend following captures trends far better; the
pattern strategy's exits and tight stops waste the edge. This round fixes
two problems found on the way and builds the pieces to test the combination.

### Fixed
- **Behaviour change:** round-number levels now scale to the coin's price
  (`step="auto"`, a power of ten near 5% of the price). The fixed $1,000
  step meant no round numbers near the price for XRP, BNB or SOL, so one
  level source behind confluence zones (TP1 targets, zone checks) was
  missing on 4 of 5 coins. BTC above $20,000 is unchanged ($1,000 steps).
- `multi_pattern` now sets its measured move as the single target level too.
  Before, risk setups with `LevelTarget` (e.g. "pattern", and the
  "measured_move" exit of `multi_pattern_exits.py`) silently fell back to a
  2R target, so step 4's "measured_move" rows were really 2R.

- `entry_study.py` refuses horizons without a unit and `run_experiment.py`
  refuses unknown timeframes, with a hint: in PowerShell an unquoted `1d`
  becomes the number 1, so `--horizons 1d,3d,1w` arrived as "1,3,1w" (1 and
  3 candles) and `--timeframes 4h,1d` as "4h,1" (the daily run was skipped
  without a word). Quote such lists: `--horizons "1d,3d,1w"`.
- The entry study's minimum gap between entries is now always 4 hours (it
  followed the first horizon, so it changed with `--horizons`).

### Added
- Stop study in `scripts/entry_study.py`: each entry held to the horizon
  unless a stop is hit first (pattern stop, 1-2x 4h ATR, 1-3x daily ATR),
  with the share stopped out, average R, and how many stopped-out entries
  would have been in profit without the stop; plus how far entries and
  winners went against the entry first, in daily ATRs.
- `Risk(atr_tf="1d")` / `--atr-tf`: ATR for stops, targets, trails and caps
  from a higher timeframe (closed candles only).
- `pattern_trend` strategy: daily trend filter, confluence, pattern or
  channel-breakout entry, optional opposite-channel exit; risk preset
  `trend_pattern` (stop 2 daily ATRs, no target). `pattern_confluence`
  shares the confluence check with `multi_pattern` (unchanged behaviour).
- `experiments/pattern_vs_channel.py`: pattern vs channel entries with the
  same filters, stops and exits (3R, daily-ATR trail, one week; with and
  without the channel exit).
- `experiments/hypotheses/`: H1 written down before any validation run.
- The across-coins table shows median and worst Sharpe and median return per
  drawdown; `scripts/summarize_experiment.py` re-summarises a saved results
  CSV (any sort order) without re-running the experiment.

---

## 2026-11-22: Tools to find out why the pattern strategy barely beats random

The first v2 run showed 4h multi-pattern setups mildly profitable on all 5
coins, but random entries with the same exits often did as well. These tools
answer four questions before anything else is built: does the entry have an
edge on its own; does trading with the daily trend fix it; does plain trend
following beat it; and do the exits cut winners short.

### Added
- `scripts/entry_study.py` / `experiments.entry_edge`: forward returns after
  each entry (several horizons, after costs) vs random entries in the same
  coin, direction and daily-trend state; pooled over coins and per coin.
- `experiments/multi_pattern_trend.py` (daily trend filter 0/100/200 days x
  longs/shorts/both) and `experiments/multi_pattern_exits.py` (eight exits).
- Experiment results carry trade detail (longs vs shorts, average win/loss,
  MFE, share reaching 3R, profit given back); `run_experiment.py` prints it
  with Sharpe and return per drawdown, and takes `--timeframes`.

### Changed
- **Behaviour change:** experiments on a split that isn't the first
  (validation, holdout) warm indicators up on the earlier data and evaluate
  from the split's first candle (before, the first `warmup` candles of the
  split were lost). Results on the first split are unchanged.
- Trials are counted per data version, so v1 trials no longer inflate the
  Deflated Sharpe trial count on v2. Older log lines are assigned a version
  automatically (runs with any coin besides BTCUSDT were on v2).

---

## 2026-11-21: Many coins and years (Hugging Face dataset), multi-coin experiments

The Hugging Face dataset `rogerdehe/klines-binance` covers what was missing:
USDT futures 2020-05 to 2026-07 for many coins (delisted ones included),
spot 2017-08 to 2025-05, and funding rates. It is a third-party copy and has
no taker-buy volume, so it is checked against v1 before use and the order-flow
blocks are simply unavailable on it. Its files could not be downloaded from
this development environment, so the import was tested on files shaped like
the dataset's; the owner runs the v1 comparison locally first.

### Added
- `scripts/import_hf_klines.py`: downloads chosen coins (`pip install -e ".[hf]"`),
  drops and reports bad rows, counts gaps, optionally compares BTCUSDT with v1
  (`--compare-v1`, `--check-only`), and writes a local-only reference set with
  named splits (train / validation / seen / holdout by default) and funding files.
- `baat.data.hf`: dataset paths, `read_hf_parquet`, `read_hf_funding`,
  `download_hf`, `clean_candles`, `compare_frames`.
- `reference.write_reference`: one write-once set for several symbols, any
  splits, gaps per symbol in the manifest; `build_reference.py` uses it too.
- Experiments on several coins: `Experiment(symbols=[...], version=...)`, and
  `--symbols`, `--version`, `--split` in `run_experiment.py`. Labels, trial
  log records and walk-forward rows carry the coin; a cross-coin table
  (`ExperimentResult.by_combination`, `symbol_summary`) shows how many coins
  each setting made money on. Grid neighbours are compared on the same coin.
- Every script accepts any split name in the manifest.
- `explore.py --start/--end`: draw only a window of a long split (the backtest
  still covers the whole split); the default file name now includes the coin,
  split and window.

### Changed
- Data without taker volume: `taker_buy_ratio` and `cvd` give NaN (their
  conditions are false) instead of failing; springs skip the taker check.
- `load_ohlcv(..., split=...)` raises a clear error when a coin has no
  candles in that split (listed later or delisted earlier).
- The Deflated Sharpe trial count for a multi-coin run adds up the trials
  logged for all its coins.

---

## 2026-11-20: Stricter stops and shared risk options

The owner asked how to run the multi-pattern experiment with a stricter stop.

### Added
- **`Risk.max_stop_atr` / `max_stop_pct`:** a cap on the stop's distance. A
  pattern stop that's already closer is kept; a further one is pulled in.
- **Shared risk options** (`baat.cli.add_risk_args` / `risk_from_args`):
  `explore.py` and `trade_gallery.py` now accept every risk option
  `backtest.py` does, including `--max-stop-pct`, `--max-stop-atr`,
  `--stop`, the trailing options and `--ladder-min-r`.
- **`experiments/multi_pattern_stops.py`:** the stop variants as a logged
  experiment.

### Quick comparison (backtest.py, not logged; multi_pattern 4h setups, 3 categories, 15m)

| Stop | Trades | Return | Win rate | Random runs as good |
|---|---|---|---|---|
| pattern stop (default) | 11 | -3.2% | 27% | 20% |
| cap 1.5% | 21 | +11.6% | 62% | 0% |
| cap 1% | 21 | +16.4% | 57% | 0% |
| cap 4 ATR (15m) | 19 | +2.1% | 42% | 10% |

- **The capped stops look much better here, but these are 4 variants chosen
  after seeing this data, on about 20 trades.**
- Tighter stops change more than the loss size: trades close sooner, so
  more setups get taken (11 vs 21), and TP1 is more often at least 1R away.
- **Treat this as a hypothesis for the new data, not a result.** Run the
  logged experiment so the trials are counted.

---

## 2026-11-20: Confluence toolkit, levels hub, multi-pattern strategy, interactive explorer

Built from the indicator research (Fibonacci for TP1/TP2, levels hub,
order flow, structure, regime, category-aware scoring) and two requests
from the owner: a TradingView-style chart where they can switch timeframes
and inspect patterns themselves, and an experiment that watches every
pattern at once and trades whichever is identified, verified and
confluenced.

### Added
- **Category-aware confluence:** `category_score` and `at_least_categories`.
  Each category (trend, momentum, flow, level, regime, ...) counts once,
  however many of its signals agree.
- **Fibonacci** (`fib` indicator, `baat.levels.fib_levels`):
  - anchored to the latest *confirmed* ZigZag leg;
  - retracements 0.382-0.786, extensions 1.272-2.0, and A-B-C projections
    1.0 / 1.618 from the running pullback extreme;
  - conditions `fib()`, `in_fib_zone()`, `fib_target()`.
- **Target ladder:** `Risk.take_profits`, e.g. half at TP1 and half at TP2.
  - Sources are strategy levels (`long_tp1_level`...) or R multiples.
  - Exits fill in order of distance; the stop moves to entry after the
    first.
  - `ladder_min_r` skips levels that are too close.
  - `partial_r` now runs on the same mechanism.
  - New preset: `pattern_ladder`.
- **Order flow:** `cvd` (cumulative/rolling delta from taker volume) and
  `absorption`.
- **Market structure:** `structure` (trend state from swing highs/lows,
  break of structure, change of character). **Divergences:** `divergence`
  (RSI/MACD/OBV/CVD at confirmed swings).
- **Regime:** `choppiness`, `efficiency_ratio`, `vol_percentile`; conditions
  `trending()` and `ranging()`.
- **Trailing modes:** `close`, `chandelier`, `supertrend`.
- **Levels hub** (`baat.levels.hub`):
  - previous day/week/month levels;
  - session highs/lows (known only after each session);
  - previous-period volume profile (point of control, value area);
  - anchored VWAP (confirmed swing low/high, week/month);
  - `confluence_zones`: levels clustered within `zone_atr` ATR, with
    strength = the number of distinct kinds;
  - conditions `at_zone`, `zone_level`, `level`.
- **Multi-pattern strategy:**
  - `pattern_signals(family="all")` watches every family at once
    (priority on the same candle; `pattern_code` column);
  - `multi_pattern` = any pattern breakout on the setup timeframe + an
    entry breakout + at least N of 5 categories;
  - stop at the pattern's invalidation, TP1 at the next zone (or the
    Fibonacci projection), TP2 at the measured move;
  - experiment file `experiments/multi_pattern.py`.
- **Interactive explorer** (`scripts/explore.py`, `baat.viz.build_explorer`):
  - built on TradingView's open-source Lightweight Charts;
  - timeframe buttons, with 1m stored around trades, keeping the visible
    range;
  - pattern drawings snapped to the shown timeframe;
  - trade markers and stop/target/partial lines, optional zones;
  - an OHLC legend and clickable trade/pattern lists;
  - tested in a headless browser with no script errors.
- 317 tests in total. Every new indicator is covered by the automatic
  look-ahead test.

### Multi-pattern experiment (train split, 15m entries, 6 combinations logged; 174 trials counted)

| Setup TF | Min categories | Trades | Return | Max DD | Random ≥ |
|---|---|---|---|---|---|
| 4h | 4 | 6 | -1.4% | -5% | 25% |
| 4h | 3 | 11 | -3.2% | -7% | 20% |
| 4h | 2 | 12 | -4.4% | -8% | 35% |
| 1h | 4 | 30 | -8.5% | -9% | 30% |
| 1h | 3 | 48 | -21.9% | -23% | 25% |
| 1h | 2 | 55 | -32.0% | -33% | 35% |

Buy-and-hold over the same period: +16.8%. Walk-forward: -3.4%.

- **Nothing is significant,** and every combination loses over these 8 months.
- **The ordering is consistent:** more required categories means fewer
  trades and smaller losses, on both setup timeframes, and 4h setups beat
  1h. That's the direction category confluence should push, but it needs
  the larger dataset to mean anything.
- **Lesson from building the ladder:** TP1 at the nearest zone was
  sometimes only 0.3R away, and some trades ran +3R without reaching any
  target before losing. Hence `ladder_min_r=1` and trailing after 2R in
  `pattern_ladder`. These settings aren't tuned on this data, and
  shouldn't be.

---

## 2026-11-20: Trade management building blocks, flag stop fix, clearer trade charts

From the owner's review of a losing 4h bull-flag trade (2025-07-13). It went
+1.8R, about two-thirds of the way to its target, then reversed and hit the
stop 12-19 days later.

### Fixed
- **Flag stops used the pole's top candle.** Its long wick (113,271 in the
  example) set a far-too-wide stop. The stop is now the consolidation's own
  low (115,222). The regression test uses the owner's example.

### Added
- **Partial take-profit** (`partial_r`, `partial_frac`, `partial_breakeven`):
  - close part of the position at N R with a limit order (maker fee);
  - then stop to entry from the next candle;
  - if one candle reaches both, the stop wins.
- **`trail_after_r`:** start trailing only once the trade has been N R in
  profit.
  - Without it, a 3-ATR trail on 15m candles closed the example after 3
    hours at +0.09R, because 15m ATR is tiny next to a 4h setup.
- **Risk presets:** `basic`, `pattern`, `pattern_managed`,
  `pattern_partial`, `trend_vol`. Use `risk_preset(name, **changes)` in
  code, or `--risk-preset` in `backtest.py` and `trade_gallery.py`. The
  example MTF strategy now defaults to `pattern_managed`.
- **Per-trade excursion stats:** `best_price`, `mfe_r`, `mae_r`,
  `target_progress`.
- **Clearer trade charts:**
  - the entry-to-exit line is dashed (it isn't the price path);
  - a gold diamond marks the best price reached ("best +1.8R");
  - partial-profit levels are shown;
  - captions say how far towards the target the trade got and how long it
    was held.
- **Optional confluence conditions** `room_to_resistance()` /
  `room_to_support()`: at least N ATR to the next S/R level, on any
  timeframe. They aren't used by any default.

### The example trade under each preset (same entry, 2025-07-13 11:30)
| Preset | Exit | Result |
|---|---|---|
| `pattern` | stop, Jul 25 | -1.19R |
| `pattern_managed` | moved stop, Jul 14 at 121,511 | +1.14R |
| `pattern_partial` | half at 120,955, rest at 121,511 on Jul 14 | +1.05R |

That's one trade (the example strategy makes 5 in total), so this shows
the building blocks work, not that management improves results.

---

## 2026-11-20: Fix crashes on Windows (text encoding)

- The pattern and trade galleries crashed on Windows with `UnicodeEncodeError:
  'charmap' codec can't encode character '\u2192'`.
  - Python on Windows writes text files in the system code page (cp1252),
    which can't store characters such as → or ≥.
  - Every text file the code reads or writes (galleries, logs, manifests,
    checksums) now uses UTF-8 explicitly.
- Printing could crash the same way on legacy Windows consoles (reproduced
  with the old `run_experiment.py`). Every script now calls
  `baat.cli.setup_console()`, which switches output to UTF-8 and replaces any
  character the console can't show.
- Tests now fail if any text read/write omits the encoding, or if a script
  doesn't set up the console.

---

## 2026-11-19: Multi-timeframe confluence, data-integration fixes, rectangles, trade gallery

The owner wants fewer, more selective trades, taken only when several
indicators and timeframes agree, as part of the same plug-and-play system.
They also asked whether manual data downloads would integrate.

### Added
- **Multi-timeframe features:** `tf=` on `ind()`, `price()`,
  `pattern_signal()`, `pattern_level()` and the S/R event conditions.
  - Higher timeframes are resampled from the strategy's candles (complete
    candles only).
  - Each value appears on the last base candle inside its higher candle
    and holds until the next one closes.
  - `tf` equal to the strategy's own timeframe is a no-op.
  - Tests check the alignment by hand and look-ahead for every kind of
    feature.
- **Confluence:** `score()` and `at_least()`; `RuleStrategy.with_filters()`;
  `backtest.py --filter FILE` for any rule-based strategy; an example
  filter, `strategies/filters/mtf_trend_momentum.py`.
- **`Feature.hold(n)` and `Feature.or_else(other)`:** carry a level forward,
  or fall back to another level.
- **`mtf_confluence` library strategy:** a higher-timeframe pattern setup,
  a lower-timeframe entry breakout, and at least N of trend / RSI / taker
  flow. Stops and targets come from the higher-timeframe pattern. Plus
  `strategies/example_mtf_confluence.py`, the same idea built by hand
  (flags or rectangles on 4h, entry on 15m).
- **Rectangle pattern** (`family="rectangle"`):
  - a flat trading range, allowing one fake-out swing;
  - `failed_break_bars` keeps the range alive after a failed break and
    reports the later break.
  - On the owner's July-August 2025 example, loose settings on 4h catch the
    Aug 13 upside break as "rectangle (after failed break)", but also emit
    noisy signals (Aug 6, Aug 18 down).
- **Flags must last at least a third of the pole's duration,** so a brief
  pause right after the pole isn't taken as a flag (`min_flag_frac`).
- **`scripts/trade_gallery.py`:** per-trade cards with higher-timeframe
  context (the latest pattern known before the entry) next to the entry
  chart, with Good / Bad / Unsure labels.
- **Data integration for manual downloads:**
  - the cache loader reads 1m monthly `.zip` or `.csv` files in any
    subfolder;
  - `BAAT_REFERENCE_VERSION` switches every script to another reference set;
  - a missing timeframe is resampled from the coarsest stored one that
    divides it;
  - `build_reference.py` gains `--timeframes`, `--local-only` and
    `--allow-gaps`, and warns about files too big for GitHub.
- **Fix:** pattern `signal_time` keeps its UTC timezone.
- 249 tests in total.

### Effect on trade counts (train split, 15m)
- `pattern_breakout` alone: 25-108 trades depending on the family.
  `mtf_confluence` on the same families: 1-7.
- `sr_bounce` on 15m: 428 trades. With the `mtf_trend_momentum` filter: 199.
- With 8 months of data these counts are far too small to validate anything.
  The point is selectivity, ready for more data.

---

## 2026-11-18: More chart patterns, visual review gallery, pattern strategies

Priority set by the owner: create strategies now (and check them visually),
validate them later with more data. No accuracy or performance tests were
run for the new patterns, so the multiple-testing budget wasn't spent.

### Added
- **New detectors** (`baat.patterns.shapes`), all causal:
  - **cup and handle / inverted cup and handle:**
    - two rims within 1.5 ATR, cup at least 4 ATR deep;
    - roundness checks: a parabola fits the closes with R² at least 0.6,
      its low is in the middle 60%, and at least 40% of the time is spent
      in the lower third (a V spends a third there);
    - a handle no deeper than half the cup; trigger on a close above the
      right rim.
  - **bull/bear flags and pennants:** a pole of at least 4 ATR within 15
    candles, a consolidation of 4-30 candles giving back at most half of
    it, sloping against the pole; trigger on a close through the
    consolidation's trend line.
  - **wedges and triangles** (ascending, descending, symmetrical, rising
    wedge, falling wedge):
    - trend lines through the last five swings must converge and hold
      price;
    - classified by slope in ATR per candle;
    - trigger on a close through the expected line before the apex.
  - **Bearish versions come from exact price mirroring,** so bull and bear
    rules are identical.
- **All detectors now output** `stop_level` (where the pattern is
  invalidated), `target_level` (measured move), and the lines/curve to draw.
  Overlapping detections of the same shape are merged.
- **Visual review gallery** (`scripts/pattern_gallery.py`, `baat.viz.gallery`):
  - an HTML page with a zoomed chart per detection (pattern lines, cup curve,
    trigger, stop/target, what followed);
  - **Good / Bad / Unsure** buttons, with labels kept in the browser and a
    "Download labels" button;
  - `experiments/labels/` for saved labels.
- **Pattern strategies:**
  - the registered indicator `pattern_signals` (covered by the automatic
    look-ahead test);
  - conditions `pattern_signal()` and `pattern_level()`;
  - library strategy **`pattern_breakout(family, only=...)`**: enters on
    the trigger, stops at the invalidation level, targets the measured
    move, and skips trades under 1R.
  - Run with
    `python scripts/backtest.py --strategy pattern_breakout --param family=flag`.
- Tests: constructed examples (cup, V-shape rejected, bull flag and its
  mirror, ascending triangle, falling wedge), look-ahead checks for every
  family, standard columns, gallery page. 229 tests in total.

### Detections on the train split (ZigZag 3 ATR)

| Pattern | 15m | 1h | 4h |
|---|---|---|---|
| double bottom / top | 56 / 58 | 14 / 16 | 3 / 2 |
| head & shoulders / inverse | 8 / 17 | 3 / 7 | 1 / 0 |
| spring / upthrust | 35 / 30 | 9 / 12 | 0 / 3 |
| cup and handle / inverted | 4 / 2 | 0 / 0 | 0 / 0 |
| bull flag / bear flag | 13 / 14 | 3 / 6 | 1 / 0 |
| bull / bear pennant | 5 / 1 | 1 / 0 | 0 / 0 |
| ascending / descending triangle | 29 / 17 | 8 / 8 | 1 / 1 |
| symmetrical triangle | 55 | 12 | 4 |
| rising / falling wedge | 41 / 27 | 10 / 6 | 4 / 3 |

Notes:
- **Shape patterns get rare on higher timeframes;** 15m gives the most
  material to review.
- **Double tops/bottoms rarely pass `pattern_breakout`'s 1R minimum,** because
  entering after the neckline break leaves less room to the measured-move
  target than to the stop. Lower `min_reward_r` or add a retest entry if
  you want to trade them.

---

## 2026-11-18: Chart patterns: causal swings, detectors, accuracy on low timeframes

The owner asked to test how accurate the patterns themselves are, using
lower timeframes for larger samples, accepting that 10 months of data
limits any strategy conclusion.

### Added
- **`baat.levels.zigzag`:** causal ZigZag swings. A swing is confirmed once
  price reverses by `k_atr` ATR, and it records the confirming candle. On
  this data the median confirmation lag is 4-6 candles.
- **`baat.patterns`** detectors, all triggering only after their swings are
  confirmed:
  - double top/bottom: two swings within `tol_atr`, the middle swing at
    least `depth_atr` away, trigger on a close beyond the neckline;
  - head and shoulders (and inverse): five swings, head beyond both
    shoulders, trigger on a close beyond the neckline;
  - spring / upthrust: a quiet range, a wick through its edge, a close back
    inside on heavy volume, takers on the right side.
- **`pattern_study`:**
  - each detection enters at the next open, with an ATR target and stop;
  - it's compared with random entries (same count, same long/short mix);
  - costs are reported in R (Binance futures taker fee + slippage, both
    ways);
  - a vectorised outcome function, tested to match `resolve_touches`
    exactly.
- **`baat.viz.pattern_chart`:** swings, pattern points, neckline, trigger
  and outcome. Plus `scripts/pattern_study.py`.
- 8 tests, including look-ahead checks for the swings and every detector
  (211 in total).

### Results (train split; ZigZag 3 ATR; horizon 48 candles; 300 random draws; 48 tests logged)

| TF | Pattern (both directions) | n | Hit rate 2:1 | Random | Random ≥ | Hit rate 1:1 | Random | Random ≥ | Costs (R) |
|---|---|---|---|---|---|---|---|---|---|
| 1m | double top/bottom | 2,731 | 40% | 37% | 0% | 53% | 50% | 0% | 4.2 |
| 1m | head & shoulders | 623 | 43% | 37% | 0% | 55% | 50% | 0% | 3.9 |
| 1m | spring/upthrust | 155 | 37% | 37% | 53% | 48% | 50% | 69% | 1.9 |
| 5m | double top/bottom | 404 | 32% | 34% | 83% | 45% | 49% | 95% | 1.1 |
| 5m | head & shoulders | 107 | 30% | 34% | 84% | 48% | 50% | 67% | 1.1 |
| 5m | spring/upthrust | 131 | 29% | 34% | 92% | 47% | 50% | 73% | 1.0 |
| 15m | double top/bottom | 113 | 37% | 33% | 19% | 50% | 49% | 43% | 0.6 |
| 15m | head & shoulders | 25 | 52% | 32% | 4% | 76% | 48% | 1% | 0.5 |
| 15m | spring/upthrust | 64 | 34% | 33% | 45% | 52% | 50% | 44% | 0.5 |
| 1h | all three | 10-29 each | | | 33-89% | | | 33-80% | 0.3 |

**Significance of the 1m results,** re-measured with 3,000 random draws (not
logged as new tests). 80 event/pattern tests are logged in total, so the
Bonferroni bar is 0.062%:

| Pattern | Target | z | One-sided p |
|---|---|---|---|
| Double top/bottom | 2:1 | 4.1 | 0.002% (passes the bar) |
| Double top/bottom | 1:1 | 3.2 | 0.08% |
| Head & shoulders | 2:1 | 3.2 | 0.07% |
| Head & shoulders | 1:1 | 2.9 | 0.19% |

- **This is the first result to survive the multiple-testing bar.** 1m double
  tops/bottoms are more accurate than random entries: 40% vs 37% at 2:1, on
  2,731 instances, in both directions and at both target settings.
  Head-and-shoulders on 1m point the same way and come close to the bar.
- **It's a very short-term effect.** On 5m the same patterns do *worse*
  than random. 15m head-and-shoulders look good, but with only 25
  instances. 1h has too few instances to say anything.
- **Accurate is not profitable.** On 1m a 1-ATR stop is about 0.03% of
  price, so Binance taker fees and slippage cost about 4R per trade,
  against an edge of about 0.1R over random. Even maker fees on both sides
  would cost more than 1R.
- **Springs/upthrusts show no edge** on any timeframe.

---

## 2026-11-18: Volatility compression: indicators, expansion study, filters

Tests the research summary's section 1.4: does a quiet market (volatility
compression) predict a big move, and does it help as an entry filter?

### Added
- **Registered indicators**, all covered by the automatic look-ahead test:
  - `bb_width` and `bb_width_rank` (Bollinger bandwidth and its percentile
    over the last N candles);
  - `nr` (narrow-range candle, NR7 by default);
  - `inside_bar`;
  - `atr_ratio` (ATR / its median).
- **Conditions:** `bb_squeeze()`, `narrow_range()`, `inside_bar()`,
  `low_volatility()`, and `compression(kind)` to pick one by name.
- **`baat.edge.compression.expansion_study`:** forward range, absolute move
  and drift after compression onsets, compared with random candles.
  - It counts only the first candle of each compressed stretch.
  - Moves are in units of the typical ATR (median of the last 100), because
    using the current ATR would make any move after a quiet period look
    big.
  - `scripts/compression_study.py` logs each test.
- **Strategies:** `squeeze_breakout` (channel breakout soon after
  compression, with a 200-EMA trend filter) and `ema_trend_filtered`.
  Experiment files: `compression_filters.py` and `squeeze_breakout.py`.
- **Fix: Deflated Sharpe now pools the Sharpe variance across all logged
  trials,** not just the current run. Before, the same combination could get
  a different DSR depending on what else was in the run (0.47 vs 0.59 for
  the unfiltered EMA trend). DSR values in earlier entries used the
  per-run variance and are too generous.
- 196 tests in total.

### Results (train split)

**Expansion study**, next 12 candles after a compression onset. "Random ≥"
is the share of random draws with at least as large a range: low means
compression is followed by bigger moves, high means smaller.

| TF | Measure | Onsets | Range (typical ATR) | Random | Random ≥ |
|---|---|---|---|---|---|
| 1h | Bollinger squeeze | 113 | 3.39 | 3.86 | 99% |
| 1h | NR7 | 752 | 3.69 | 3.86 | 98% |
| 1h | Inside bar | 771 | 3.79 | 3.86 | 83% |
| 1h | Low ATR | 59 | 2.49 | 3.83 | 100% |
| 4h | Bollinger squeeze | 28 | 3.79 | 3.60 | 26% |
| 4h | NR7 | 149 | 3.56 | 3.60 | 63% |
| 4h | Inside bar | 205 | 3.54 | 3.61 | 74% |
| 4h | Low ATR | 24 | 2.74 | 3.60 | 99% |

- **Compression is not followed by bigger moves.** On 1h it's followed by
  clearly *smaller* ones: quiet markets stay quiet (volatility clustering).
  On 4h no measure predicts expansion, and the samples are small.
- **Direction (drift) is near zero throughout,** as expected.

**Filters on the EMA-trend lead** (EMA 50, slope 10, long, vol target):
- **Best: 6h with an inside-bar filter.** +19.0%, max DD -6%, profitable in
  4/4 folds, 7% of random runs as good, 13 trades.
- **Unfiltered 6h:** +16.9%, 3/4 folds, 15 trades. The filter changes only
  two trades.
- **Walk-forward:** +9.9% on 6h (median combination +5.6%), the best
  walk-forward result so far, but still below buy-and-hold over the same
  folds (+11.1%).
- **Pooled DSR with 168 trials:** 0.36 (inside filter), 0.30 (unfiltered),
  0.22 (4h with ATR filter). Far from 0.95.

**Squeeze breakouts:** no edge. The best was +8.5% on 4h with 13 trades and
40% of random runs as good. Walk-forward: -17.8% (1h) and -6.2% (4h).

- **The "compression precedes expansion" idea doesn't hold here,** and
  squeeze breakouts don't work.
- **The EMA-trend lead survives but isn't significant.** It's consistently
  positive with small drawdowns, but has too few trades for the
  multiple-testing bar. Filters don't meaningfully change it.

---

## 2026-11-18: Edge study round 2: bounce vs sweep vs break, pivot vs round levels

Tests the research summary's section 1.2 (and 1.6): which way does price go
after it interacts with a level? All measured on the same causal levels,
entered at the next candle's open, against the same placebo levels.

### Added
- **`baat.edge.find_events`**, three event types at a level known before the
  candle:
  - **bounce:** touches the level, pushes at most 0.1 ATR through it, closes
    back. Expect a reversal.
  - **sweep:** pushes more than 0.1 ATR through the level, closes back.
    Expect a reversal.
  - **break:** closes more than 0.1 ATR beyond the level. Expect
    continuation.
- **`resolve_touches`:** a next-open entry mode. Both target and stop count
  on the entry candle, and both reached counts as a miss.
- **`baat.levels.round_levels`:** the two multiples of $1,000 either side of
  the close. Multiples of $5,000 rank first.
- **`run_event_study`:** pivot or round levels, with a placebo.
  `touch_chart` draws next-open entries.
- **`scripts/event_study.py`:**
  - logs every test to `experiments/event_tests.jsonl`;
  - prints how many tests have been run, how many would pass by chance,
    and the stricter Bonferroni bar.
- 7 new tests (185 in total).

### Results (train split; 24 tests = 3 events x 2 level types x 2 timeframes x 2 target settings)

"Placebo ≥" is the share of 200 placebo runs that did at least as well
(lower is better for the real levels; above 95% means real levels did
clearly worse).

| TF | Levels | Target:stop | Bounce | Sweep | Break |
|---|---|---|---|---|---|
| 1h | pivots | 2:1 | 38% (n=89) | 63% (161) | 10% (190) |
| 1h | pivots | 1:1 | 67% | 24% | 55% |
| 1h | round | 2:1 | 32% (293) | 32% (559) | **5%** (676) |
| 1h | round | 1:1 | 67% | 46% | 69% |
| 4h | pivots | 2:1 | 47% (51) | **99%** (85) | 79% (90) |
| 4h | pivots | 1:1 | **91%** | **90%** | 75% |
| 4h | round | 2:1 | 40% (147) | 56% (287) | 16% (325) |
| 4h | round | 1:1 | 39% | 50% | 44% |

- **No robust edge.** Only one test (1h break at round levels, 2:1) reaches
  5%, and with 24 tests about one is expected to by chance. The
  multiple-testing bar for 24 tests is about 0.2%.
- **The best result is fragile.** The same 1h break test with a 1:1 target
  drops to 69%.
- **On 4h pivot levels, reversal plays do worse than random.** Bounces at
  1:1 are at 91%, and sweeps at 99% / 90%. This agrees with round 1 (price
  breaks 4h pivot levels more than random lines). But **trading the break
  doesn't work either** (79% / 75%): price pushes through, but not cleanly
  enough to profit from entering after the close.
- **Round numbers behave like any evenly spaced grid.** Their placebo (the
  same grid shifted by 1 to 4 ATR) does about as well.
- **A hypothesis to keep for later:** "a sweep that reclaims a 4h pivot level
  tends to fail" (that is, continuation in the sweep direction). It came
  from looking at these results, so it can only be confirmed on data not
  used here: the holdout, or new data.

---

## 2026-11-18: Experiment runner, Deflated Sharpe, volatility targeting, trend baseline

The last framework piece, built with the validation ideas from the owner's
research summary (multiple-testing control, volatility targeting, trend
baseline first). Data items from that summary are deferred: we can't
download more data from this network.

### Added
- **`baat.experiments.stats`:** per-period Sharpe, Probabilistic Sharpe,
  expected best-of-N Sharpe, and Deflated Sharpe (Bailey & López de Prado).
  A test shows the best of 200 random strategies looks good on its own
  (PSR above 0.9) but fails the deflated test.
- **`baat.experiments.run_experiment`:**
  - runs strategy parameters × risk setups × timeframes × directions;
  - for each combination: full-period results, results in each of N
    consecutive folds, random-entry comparison, PSR/DSR, and parameter-
    neighbour returns;
  - walk-forward selection per timeframe: pick the best on earlier folds,
    trade it in the next;
  - signals are computed once per combination and reused across folds.
- **Trial log** `experiments/trials.jsonl`, committed.
  - It records every combination run, with the commit hash.
  - DSR counts all logged trials for the symbol and split. It's seeded with
    74 informal trials from before the runner existed.
  - `--no-log` is for dry runs.
- **`Risk(sizing="vol_target", vol_target=0.25, vol_lookback=60)`:** the
  position is sized from recent annualised volatility known before the
  entry.
- **Trend strategies:** `donchian_breakout` and `ema_trend`, with
  volatility-targeted default risk. Also a `donchian` indicator and
  `Feature.rolling_max` / `rolling_min`.
- **Scripts and files:** `scripts/run_experiment.py` (ranked table,
  walk-forward summary, verdict, CSVs, chart of the top equity curves) and
  `experiments/trend_baseline.py` / `trend_baseline_ema.py`.
- README: an experiments section and the validation checklist every
  candidate must pass.
- 178 tests in total.

### First experiments: trend baseline (train split, 4 folds, vol target 25%/yr, 3 ATR stop, no target)

| Experiment | Best combination | Trades | Return | Max DD | Folds + | Random ≥ | Neighbours | PSR | DSR |
|---|---|---|---|---|---|---|---|---|---|
| Donchian (32 combos) | 6h, entry 30 / exit 20, long | 8 | +3.2% | -9% | 2/4 | 80% | +1.4% | 0.64 | 0.13 |
| EMA trend (36 combos) | 6h, EMA 50, slope 10, long | 15 | +16.9% | -6% | 3/4 | 10% | +5.1% | 0.90 | 0.47 |

Buy-and-hold over the same evaluation periods: +24.8% (4h) and +35.9% (6h),
with drawdowns around -25%. The periods differ slightly because the
200-candle warm-up covers more time on 6h.

Walk-forward (tune on earlier folds, trade the next):
- **Donchian:** -4.9% (4h) and -7.4% (6h).
- **EMA trend:** +2.4% (4h) and +5.4% (6h), against median combinations of
  -1.6% and -3.7%.

- **Nothing passes the bar.** The DSR penalty is real: 142 trials counted so
  far.
- **EMA trend on 6h, long-only, is the most promising lead.** It's
  profitable in 3/4 folds, its neighbours are positive, walk-forward is
  positive, and its drawdown is a quarter of buy-and-hold's. But 15 trades
  is far too few to separate skill from luck.
- **Long+short is worse than long-only** across both families in this
  mostly rising period.
- **Donchian breakouts don't work here,** with few trades and most random
  runs doing as well.

---

## 2026-11-18: Full risk module

Risk management is now a separate, swappable piece: any strategy can be run
with any combination of entry type, stop, target, trailing, breakeven, time
exit and account limits.

### Added
- **`Risk`** options:
  - entry: `market` or `limit` (an order resting at a strategy-supplied
    price for `limit_bars` candles);
  - stops: `AtrStop`, `LevelStop` (beyond the S/R level), `PercentStop`;
  - targets: `AtrTarget`, `RMultipleTarget`, `LevelTarget` (before the next
    level), or none;
  - `trail_atr`, `breakeven_r`, `max_bars`, `min_reward_r`;
  - account limits: `max_daily_loss` (close and pause for the UTC day) and
    `max_drawdown` (kill switch);
  - the old `Risk(stop_atr=, target_atr=)` form still works.
- **Engine:**
  - limit orders fill at their price (or a better open) as maker orders;
  - on the fill candle only the stop is checked;
  - a fill already past its stop is skipped;
  - account limits are checked at each close;
  - trailing, breakeven and time exits update after each close;
  - new exit reasons: `moved_stop`, `time`, `daily_loss`, `kill_switch`;
  - results list account-limit events.
- **Strategies** can supply `*_entry_price`, `*_stop_level` and
  `*_target_level`, plus a `default_risk`. All S/R library strategies now
  carry their levels. New: `sr_limit_bounce` (limit order at the level) and
  `sr_bounce_level_risk`.
- **`backtest.py` options:** `--entry`, `--limit-bars`, `--stop`, `--target`,
  `--trail-atr`, `--breakeven-r`, `--max-bars`, `--min-reward-r`,
  `--daily-loss`, `--max-dd`. The strategy's own risk setup is used unless
  overridden.
- **Random benchmark:** with limit-entry setups it uses market entries
  (random entries have no price).
- 155 tests in total. Every rule has a hand-computed test, plus a
  look-ahead check of a full simulation with all rules switched on.

### Comparison (train split, 4 strategies x 4 risk setups x 2 timeframes, 30 random runs each)

Risk setups:
- **A:** ATR 1.5 stop, ATR 3 target.
- **B:** stop 0.5 ATR beyond the level, target before the next level,
  minimum reward 1.5R.
- **C:** ATR 2 stop, trailing at 2 ATR, no target.
- **D:** ATR 1.5 stop, 2R target, breakeven at 1R, 48-candle limit.

The best and worst combinations:

| TF | Strategy | Risk | Trades | Return | Max DD | Random median | Random runs as good or better |
|---|---|---|---|---|---|---|---|
| 4h | sr_bounce_obv | B | 53 | +3.3% | -22% | -3.5% | 20% |
| 4h | sr_bounce_obv | D | 50 | +1.7% | -10% | -3.5% | 23% |
| 1h | sr_limit_bounce | D | 148 | -20.5% | -24% | -25.4% | 30% |
| 1h | sr_limit_bounce | A | 133 | -16.8% | -25% | -20.0% | 37% |
| 1h | sr_bounce | B | 176 | -47.8% | -52% | -21.8% | 100% |
| 1h | sr_limit_bounce | B | 290 | -49.8% | -61% | -31.3% | 100% |
| 4h | sr_bounce | A | 66 | -19.0% | -22% | -2.5% | 100% |

Buy-and-hold over the same period: +20.9%.

- **Risk rules matter a lot.** The same strategy ranges from about -50% to
  -17% (1h limit bounce) depending on the risk setup.
- **Tight stops just beyond the level (B) are the worst on 1h.** Normal noise
  takes them out (17-22% win rates), and tight stops mean bigger positions,
  so fees eat more of each trade.
- **Nothing clears a meaningful bar.** The best case still has 20% of random
  runs doing as well. With 32 combinations tried, a best-of-32 at that level
  is what luck alone would produce. This is why the experiment runner will
  log every attempt and judge results with that in mind.
- **The most consistent pattern is still negative:** plain S/R bounces on 4h
  do worse than random under most risk setups, in line with the edge study.

---

## 2026-11-18: Condition and strategy builder

Strategies can now be assembled from any registered indicator,
plug-and-play, e.g. "S/R bounce, but only when OBV agrees".

### Added
- `baat.signals`:
  - **`Feature`:** lazy numeric columns from `ind(name, ...)` or prices,
    with arithmetic, `shift`, `change`, `rolling_mean`;
  - **`Condition`:** comparisons, `rising`/`falling`, `crosses_above` /
    `crosses_below`, `within(n)`, combined with `&`, `|`, `~`;
  - **`RuleStrategy`:** entry/exit rules for longs and shorts, plus
    `describe()`;
  - **`FeatureCache`:** each indicator is computed once per run.
- **S/R conditions:** `touched_support`, `touched_resistance`,
  `broke_resistance`, `broke_support`, `near_support`, `near_resistance`.
  They're backed by a new registered indicator, `sr_events`, which also
  records the level involved (for level-based stops later).
- **Strategy library**, as hypotheses to test: `sr_bounce`, `sr_bounce_obv`,
  `sr_bounce_trend`, `sr_breakout`, `sr_breakout_volume`, and
  `rules_ema_cross`. The last produces exactly the same trades as the
  `EmaCross` class (tested).
- **Running strategies:** `scripts/backtest.py --list`, `--strategy NAME
  --param k=v`, and `--file strategies/your_file.py`. The `strategies/`
  folder includes an example file.
- 135 tests in total, including a look-ahead check of every library
  strategy.

### First comparison (train split, default risk: 1%/trade, stop 1.5 ATR, target 3 ATR, futures costs)

| TF | Strategy | Trades | Return | Max DD | Avg R | Random median | Random runs as good or better |
|---|---|---|---|---|---|---|---|
| 1h | sr_bounce | 145 | -22.7% | -31.4% | -0.17 | -25.4% | 42% |
| 1h | sr_bounce_obv | 95 | -13.5% | -19.3% | -0.14 | -14.4% | 48% |
| 1h | sr_bounce_trend | 91 | -11.6% | -19.6% | -0.13 | -14.4% | 44% |
| 1h | sr_breakout | 137 | -30.2% | -31.9% | -0.25 | -23.1% | 68% |
| 1h | sr_breakout_volume | 61 | -4.7% | -9.4% | -0.07 | -6.9% | 42% |
| 4h | sr_bounce | 66 | -19.0% | -21.8% | -0.31 | -3.5% | 98% |
| 4h | sr_bounce_obv | 47 | -1.4% | -9.5% | -0.02 | -2.8% | 42% |
| 4h | sr_breakout | 47 | -3.0% | -10.2% | -0.06 | -4.3% | 44% |

Buy-and-hold over the same period: +20.9%.

- **No strategy beats random entries in a meaningful way.** That's
  consistent with the edge study.
- **Filters reduce losses.** Adding OBV, trend or volume filters roughly
  halves the losses, but random entries trading equally rarely improve by
  the same amount. Trading less, rather than trading better, explains
  most of it.
- **Bounces on 4h do worse than random** (98% of random runs better). This
  matches the edge study's finding that price breaks 4h levels more often
  than chance.
- **Next:** the remaining framework pieces (risk module, experiment
  runner), then a deliberate edge search.

---

## 2026-11-18: Plug-in indicators and the simulator

The first two pieces of the strategy framework the owner asked for:
indicators that plug in by name, and a simulator that runs a strategy with
a real budget, Binance's costs and risk rules. Longs and shorts are both
supported; switching to long-only is one setting.

### Added
- **Indicator registry** (`baat.indicators`):
  - `compute(df, name, **params)`, `add_indicators(df, [...])`,
    `available()`, and `@register` for adding your own;
  - new indicators: SMA, OBV, MACD, Bollinger, ADX (+DI/-DI), taker buy
    ratio, volume SMA, and `sr_nearest` (nearest causal support and
    resistance, with their rank);
  - every registered indicator is tested automatically for look-ahead;
  - SMA, OBV, MACD and Bollinger match pandas-ta exactly; ADX matches after
    warm-up.
- **Simulator** (`baat.backtest`):
  - **Cost profiles** `binance_usdm` (default) and `binance_spot`, with fees,
    slippage, funding, minimum order size, order size step and leverage
    limit;
  - **`Risk`**: % of equity per trade, ATR stop and target, maximum leverage;
  - **`run_backtest`**:
    - one position at a time, signals executed at the next open;
    - conservative fills: gaps through the stop fill at the open, and a
      candle reaching both stop and target is a stop;
    - targets fill as maker orders;
    - funding is charged at each funding time;
    - `direction="both" | "long" | "short"`;
  - **Metrics**: return, max drawdown, win rate, average R, profit factor,
    fees, funding, time in a position, Sharpe;
  - **Benchmarks**: buy-and-hold, and random entries at the same trade
    frequency with the same risk and costs;
  - **Strategies**: `EmaCross` (an engine check, not a recommendation) and
    `RandomEntries`. Any object with `signals(df)` works.
- `baat.viz.backtest_chart` and `scripts/backtest.py`: results table vs
  buy-and-hold and random entries, trades CSV, and a chart (trades on the
  price, account value, drawdown).
- 117 tests in total, including hand-computed trade prices, fees and P&L
  and a no-look-ahead check of the whole simulation.

### Costs used (researched 2026-11-18)
- **Spot:** 0.10% maker and taker for regular users.
- **USD-M futures:** 0.02% maker, 0.05% taker.
- **Funding:** settles every 8 hours (00:00, 08:00, 16:00 UTC), with a
  baseline rate of 0.01% per interval. It's paid between traders, not to
  Binance, and varies in practice.
- **Not modelled:** no BNB discount, VIP tiers, or funding history.
- **Sources:** Binance's futures fee FAQ (binance.com/en/support/faq/360033544231),
  its funding-rate FAQ (binance.com/en/support/faq/360033525031), and
  third-party summaries for spot. Check the live schedule before relying on
  them.

### Observations (engine check only, train split)
- **EMA 9/21 cross on 1h:** 10,000 → 6,475 USDT (-35%) over 251 trades.
  Fees and funding were 3,242 USDT, and 60% of random-entry runs did as
  well or better.
- **EMA 20/50 on 4h:** +4.3% over 25 trades, vs +19.1% buy-and-hold; 18% of
  random runs did as well or better. Too few trades to mean much.
- **The point:** costs dominate frequent trading on 1h, and "made money" or
  "lost money" means little without the random and buy-and-hold
  comparisons.

---

## 2026-11-18: Edge study and hit/miss chart

Measures whether price reacts to S/R levels more often than to random
lines. It became the measuring stick for every later change. Done before
the scoring fixes, at the owner's request, so those can be judged by
numbers instead of by eye.

### Added
- `baat.edge.find_touches`: candles that trade at a level known before the
  candle opened, approached from one side.
  - Support = from above; resistance = from below.
  - A candle that opens past the level (a gap) doesn't count.
- `baat.edge.resolve_touches`: follows each touch forward.
  - **hit** = 2 ATR in the expected direction; **miss** = 1 ATR through
    the level; **timeout** = neither in 48 candles; **open** = data ran
    out.
  - Conservative rules: a candle reaching both target and stop is a miss,
    and the touch candle can only count as a miss.
  - Repeat touches of the same level, and near-identical levels, merge
    into one event.
- `baat.edge.run_edge_study`: real levels vs 200 placebo runs (the levels
  moved by a random 1 to 4 ATR), with a plain-language verdict.
- `baat.viz.touch_chart` and `scripts/edge_study.py`: results table, CSV of
  every touch, and a chart showing for each touch when the level appeared,
  where price touched it, and whether it hit or missed.
- 12 tests for the touch rules and look-ahead (66 in total).

### Results (train split, Mar to Sep 2025, top 5 causal levels)

| Setting | Touches | Hit rate | Avg R | Placebo hit rate | Placebo avg R | Placebo runs as good or better |
|---|---|---|---|---|---|---|
| 1h, 2:1 | 266 | 30% | -0.11 | 31% | -0.04 | 88% |
| 1h, 1:1 | 341 | 46% | -0.08 | 47% | -0.06 | 62% |
| 4h, 2:1 | 138 | 25% | -0.20 | 32% | +0.02 | 98% |

Break-even hit rate is 33% for 2:1 and 50% for 1:1, before fees.

- **No edge for bounces with the current scoring.** Real levels do no better
  than random lines on 1h, and worse on 4h. Splitting by support vs
  resistance, or by level rank, doesn't change this.
- **On 4h, price broke through real levels more often than through random
  lines.** That's one result among several settings tried, so treat it as a
  lead to test, not a finding.
- **Fees make it worse.** About 0.1% per side is roughly 0.3R per round trip
  on 1h, on top of the negative averages above.
- **Hits do happen** (the Sep 17 top, the Sep 23 support, the Sep 29
  resistance all show as hits), but misses outnumber them about 2 to 1 at
  a 2:1 target.

### Methodology notes
- A first version counted "came within 0.25 ATR" as a touch while measuring
  from the level itself. That assumed fills a real order often wouldn't
  get, and made even random levels look profitable. The default is now
  that price must trade at the level (`touch_atr=0`).

---

## 2026-11-18: Look-ahead-free S/R levels (roadmap step 3)

Levels can now be computed as they were known at each candle, so they are
safe to use in a backtest. The original whole-window method is unchanged and
still pinned by its snapshot tests.

### Added
- `baat.levels.confirmed_pivots(df, order)`: swing highs and lows with the
  candle at which each becomes known (`confirmed_index = index + order`).
  - Pivots in the first or last `order` candles are excluded.
  - `swing` gives the size of the move around each pivot.
- `baat.levels.levels_as_of(df, t, lookback=720)`: levels known after
  candle `t` closed.
  - Built from pivots confirmed by `t` within the last `lookback` candles.
  - Band width from the median ATR over the same candles.
- `baat.levels.rolling_levels(df, ...)`: `levels_as_of` for every candle (or
  every N), as one table. About 5 s for the 8-month 1h train set.
- `baat.levels.score_levels` / `score_level_arrays`: the scoring formula,
  split out so both versions share it.
- No-look-ahead tests:
  - replacing every candle after `t` with random data, or cutting them off,
    leaves the levels at `t` identical;
  - `rolling_levels` matches `levels_as_of` at every checked candle;
  - checked on synthetic and real reference data.
- `plot_levels.py --causal`: draw levels as known at the last candle.
  `--history N` also plots how the top N levels moved over time.
- Downloader: plain-language message when Binance refuses the connection,
  a month isn't published, or a checksum fails.
- 54 tests in total.

### Changed
- `build_sr_levels` now calls the shared `score_levels`; its output is
  unchanged (snapshot tests pass to 1e-12).

### Notes
- Causal levels use the same scoring formula as before. Swing ranks are now
  computed among the pivots inside each lookback window, so a level's score
  depends on which pivots are in that window. Step 4 replaces ranks with
  ATR-scaled swing sizes.
- On the reference data, causal levels as of 2025-09-30 23:00 closely
  match the whole-window levels for September. The look-ahead mostly
  affects the most recent candles, but those are exactly the ones a live
  strategy trades on.

---

## 2026-11-18: Restructure into the `baat` package

Turned two scattered experiments into one installable package with tests.
S/R output is identical to the old `v2_pdta.py`.

### Added
- `pyproject.toml`; install with `pip install -e ".[dev]"`.
- `baat.data`:
  - one standard candle format (UTC index, lowercase columns; keeps quote
    volume, trade count and taker-buy volume);
  - a Binance file parser handling both millisecond and 2025+ microsecond
    timestamps;
  - validation, resampling to any coarser timeframe, and `load_ohlcv()`.
- Downloader for data.binance.vision: caches files and verifies checksums.
  Untested live: Binance refuses connections from the owner's network
  (`TLSV1_ALERT_ACCESS_DENIED`), and we are not working around that.
- **Data:** reference dataset `data/reference/v1/`:
  - BTCUSDT spot, 2025-02-01 to 2025-11-30, at 1m/15m/1h/4h/1d (~26 MB);
  - a sha256 manifest;
  - split: `train` = Feb to Sep 2025, `holdout` = Oct to Nov 2025;
  - checked to match Binance's native 1h candles and the old parquet files
    exactly.
- `baat.levels`: pivots, clustering and scoring moved out of `v2_pdta.py`
  as plain functions. Snapshot tests pin them to the original output.
- `baat.indicators`: EMA, RSI, ATR, VWAP in plain pandas (pandas-ta
  dropped), tested against pandas-ta output.
- `baat.viz` and `scripts/plot_levels.py`: one chart script with candles,
  volume, RSI, EMA/VWAP, pivots and the top levels, written to HTML.
- `scripts/build_reference.py`, `scripts/download_binance.py`.
- 33 pytest tests. README with setup, data rules, layout and roadmap.

### Changed
- **Behaviour change:** RSI is blank for its first 14 candles; pandas-ta
  gave unreliable warm-up values there.
- **Behaviour change (chart only):** pivots on the chart now use the same
  setting as level scoring (8 candles each side). The old chart drew
  5-candle pivots.

### Removed
- Raw monthly CSVs, root-level parquet files, `btc_data.py`,
  `combine_monthly_data.py`, `convert_to_hourly.py`,
  `plot_all_timeframes.py`, `src/pandas-ta/`. Everything they did is now
  in the package. The files remain in git history (commit `c12de89`).
- `requirements.txt` (replaced by `pyproject.toml`).

### Moved
- The Coinbase API scripts went to `archive/coinbase/`. That approach was
  dropped because Coinbase returns at most 300 candles per request.

### Known issues carried forward
- S/R levels use future candles (look-ahead), so they aren't safe for
  backtesting yet. *(Fixed: see "Look-ahead-free S/R levels" above.)*
- Pivot ranking depends on the length of the window.
- Clusters can drift wider than intended.
- Equal neighbouring highs/lows both count as pivots.
- The score ignores recency, breaks, support turning into resistance, and
  volume.

---

## Before 2026-11-18: Exploration (commit `c12de89`)

- First attempt: Coinbase public API for candles and charts. Dropped because
  of the 300-candle limit per request.
- Switched to Binance monthly 1m files (Feb to Nov 2025), combined into
  parquet and resampled to 4h.
- S/R prototype across three scripts: `argrelextrema` pivots, ATR-based
  clustering, composite scoring, plotly charts with EMA/RSI/VWAP.
