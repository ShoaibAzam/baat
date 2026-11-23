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
