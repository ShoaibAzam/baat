# H1: pattern-timed trend following

Written 2026-11-23, after the v2 diagnostics on `train` (entry study, trend
filter, trend baselines, exit comparison) and before any `validation` run.

## Claim

Chart-pattern breakouts in the direction of the daily trend, confirmed by
confluence, and held for days with a stop wide enough to survive the first
pullback, make money on most liquid coins after costs, and do better than
the same system entering on a plain channel breakout.

## Why we think so (train, 2020-2023, BTC/ETH/SOL/BNB/XRP)

- Entry study: pattern breakouts with 3 confluence categories beat random
  entries by +1.9% (3 days) and +2.7% (1 week) per entry, pooled; entries
  with the daily trend did best (+3.9% after 3 days for longs vs +1.0% for
  random longs with the trend). The first 4 hours are flat or negative.
- A 200-day trend filter made all 5 coins profitable in the backtest.
- Plain trend following (Donchian, EMA) beat the pattern strategy by a wide
  margin on Sharpe and return per drawdown, with patient exits.
- Exits that banked early (TP ladder, trails on 15m volatility) wasted the
  multi-day edge.

## System

`pattern_trend` (src/baat/signals/library.py): `entry="pattern"`, 4h setups,
any pattern family, `min_categories=3`, `trend_ma=200` (daily SMA), 15m
trigger, long and short. Risk 1% per trade, stop 2 daily ATRs (`atr_tf="1d"`).

## Chosen on train (fill in before validation, then don't change)

- Exit: _one of: 3R target / 2-daily-ATR trail after 1R / 20-candle 4h channel /
  one week; chosen by median Sharpe across coins in experiments/pattern_vs_channel.py_
- Stop: _1 or 2 daily ATRs, by median Sharpe in pattern_vs_channel.py (the stop
  study on a one-week hold: pattern stop +0.26R per entry, 1 daily ATR +0.39R,
  2 daily ATRs +0.27R, with-trend entries)_
- Commit of the final configuration: _hash_

## Success on validation (2024-01-01 to 2025-02-01), all of:

1. Profitable on at least 4 of the 5 coins.
2. Median Sharpe across coins of at least 0.5.
3. Entry study (`scripts/entry_study.py` with the final configuration):
   pooled entries beat random entries after 3 days, with "rnd>=" under 5%.
4. Median Sharpe at least that of the same configuration with
   `entry="channel"`. If channel entries do better, patterns are not the
   entry; H1 fails on this point even if 1-3 pass.

## Result

**Rejected on train, before any validation run (2026-11-23).** Criterion 4
failed: with identical trend filter, confluence, stops and exits, plain 4h
channel-breakout entries beat pattern entries (experiments/pattern_vs_channel.py):

- v2, 5 coins: best channel setup median Sharpe 1.11, best pattern setup 0.62.
- v3, 12 coins: best channel setup 0.93 (worst coin -1.11), best pattern setup 0.68.
- Entry study, 33 coins: longs had the same edge per entry either way (channel 5x
  more often); only pattern **shorts** beat random entries (+1.33% vs -0.45% after
  one week, 758 entries), while channel shorts did not.

Also: the channel version itself fell behind the plain EMA trend rule on 12 coins
(EMA 100, 4h, long only: median Sharpe 1.16, worst coin -0.02). Validation was
not spent. Successor: H1b (experiments/hypotheses/H1b.md), chosen from
experiments/finalists_4h.py and finalists_15m.py.
