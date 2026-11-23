# Hypotheses, written down before they are tested

A hypothesis file states, before the deciding run, exactly what will be
tested, on which data, and what counts as success. It is committed first,
so git history shows it wasn't adjusted after seeing the result.

Rules:
1. Everything that can be tuned is tuned on `train` only.
2. Before the `validation` run, the "Final configuration" section is filled
   in and committed. Nothing in it changes afterwards.
3. `validation` is run once. The result is recorded in the file, pass or fail.
4. `holdout` is only for a hypothesis that passed `validation`, once.
5. A failed hypothesis can inspire a new one (H2, ...), tested on data it
   hasn't seen. `validation` then counts as seen for it.

## Since H2: test sets and the ledger

The historical splits of the research coins are used up. Tests now go to the
test sets in `experiments/test_sets.json` through `scripts/test_hypothesis.py`:

6. Design on the research coins (all years); the candidate must pass
   `scripts/gate.py` first.
7. Copy `TEMPLATE.md`, fill it in, including the ```` ```criteria ```` block,
   and commit it. The script refuses an uncommitted or edited file.
8. v4 is reusable up to 5 times with a rising bar (use k needs a probabilistic
   Sharpe of at least 1 - 0.05/k); each hypothesis gets one test per test set.
   Vaults are used once each, only to confirm something that passed v4.
9. Every use is in `experiments/test_ledger.jsonl` (commit it after a test).
   After a test, design the next idea from its pre-registered summary only,
   not from its per-coin or per-year detail.
