# Hn: <one-line name>

Written <date>, before the test. Commit this file before running
scripts/test_hypothesis.py; the script refuses an uncommitted or edited file.

## Idea and why

<What the system does and why it should work. If it was prompted by an earlier
result, say which (e.g. "H2 failed on v4 because the coin list was chosen with
hindsight"). Name the lesson, not specific coins or years of a test set.>

## Design

- Candidates file: experiments/<file>.py, candidate "<exact name>"
- Design data: <coins, version, split>
- Gate: scripts/gate.py report <output/gate/....json>, all checks passed
  (PBO <x>, CPCV median <x>, deflated Sharpe <x>, permutation p <x>)

## Test

Test set: <v4 | vaultA | vaultB1-4> (use <k>, needs probabilistic Sharpe >= <1 - 0.05/k>).
Settings: standard (baat.experiments.candidates: 4h, 210-day warm-up, weekly
rebalancing, real funding where available).

Success, all of the criteria below plus the test set's probabilistic-Sharpe bar:

```criteria
min_sharpe: 0.7
max_drawdown: -0.30
calmar_above_hold: true
min_positive_years_share: 0.55
```

If it passes on v4: confirm once on a vault of the other kind (other coins vs
other years) before paper trading.

## Result

<paste the table scripts/test_hypothesis.py prints; never edit the sections above>
