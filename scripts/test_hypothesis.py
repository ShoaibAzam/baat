"""Test a hypothesis once on a test set (v4, vaultA, vaultB1-4) and record it in the ledger.

Before running it checks that:
  - the hypothesis file is committed and unchanged (so its criteria were fixed first);
  - it contains a ```criteria block (see experiments/hypotheses/TEMPLATE.md);
  - the test set isn't used up and this hypothesis hasn't been tested on it before.
Then it records the use in experiments/test_ledger.jsonl ("opened"), runs the candidate
on the test set's coins with the standard settings (baat.experiments.candidates),
checks the criteria plus the test set's statistical bar, and records the result.

The bar: the k-th use of a test set needs a probabilistic Sharpe (probability that the
true Sharpe is above zero, from the daily returns) of at least 1 - 0.05/k. v4 has been
used once (H2), so its next use needs 0.975; a sealed vault needs 0.95 on its only use.

Example:
    python scripts/test_hypothesis.py --hypothesis experiments/hypotheses/H3.md --test-set v4 --candidates experiments/h3_candidates.py --pick "EMA 150 + funding veto 50%" --jobs 8

It asks you to type the test set's name before running (or pass --yes). Commit the
updated ledger afterwards, and copy the printed result into the hypothesis file.
"""

import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import kurtosis, skew

from baat.cli import setup_console
from baat.experiments.candidates import find_candidate, load_candidates, run_candidate
from baat.experiments.stats import probabilistic_sharpe
from baat.validation import evaluate_criteria, load_test_sets, parse_criteria
from baat.validation.ledger import OPEN_ENV, ROOT, git_state, next_use, open_test, read_universe, record_result


def pct(x):
    return "-" if x != x else f"{x:+.1%}"


def main() -> None:
    setup_console()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hypothesis", type=Path, required=True)
    p.add_argument("--test-set", required=True)
    p.add_argument("--candidates", type=Path, required=True)
    p.add_argument("--pick", required=True, help="candidate name (as in the hypothesis file)")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--yes", action="store_true", help="don't ask for confirmation")
    p.add_argument("--resume-crashed", action="store_true",
                   help="re-run a test whose earlier run crashed before recording a result (same use)")
    p.add_argument("--allow-uncommitted", action="store_true", help=argparse.SUPPRESS)   # tests only
    args = p.parse_args()

    sets = load_test_sets()
    if args.test_set not in sets:
        raise SystemExit(f"unknown test set {args.test_set!r}; defined: {', '.join(sorted(sets))}")
    ts = sets[args.test_set]
    text = args.hypothesis.read_text(encoding="utf-8")
    try:
        criteria = parse_criteria(text)
    except ValueError as e:
        raise SystemExit(f"{args.hypothesis}: {e}")
    hyp = args.hypothesis.resolve()
    try:
        hyp_rel = hyp.relative_to(ROOT).as_posix()
    except ValueError:
        hyp_rel = str(hyp)
    clean, commit = git_state(hyp)
    if not clean and not args.allow_uncommitted:
        raise SystemExit(f"{hyp_rel} isn't committed, or has changes since its last commit. Commit it first, "
                         f"so the record shows the criteria were fixed before the test.")
    cands, _ = load_candidates(args.candidates)
    cand = find_candidate(cands, args.pick)
    nu = None if args.resume_crashed else next_use(args.test_set)
    symbols = read_universe(ts["universe"])

    print(f"Test set {args.test_set}: {ts.get('description', '')}")
    print(f"  data {ts['version']}, {len(symbols)} coins ({ts['universe']}), split {ts['split']}")
    if nu:
        print(f"  use {nu['use']} of {ts['max_uses']}: needs a probabilistic Sharpe of at least {nu['required_psr']:.3f}")
    else:
        print("  resuming a run that crashed before any result (same use, same bar)")
    print(f"Hypothesis {hyp_rel} (commit {commit or '?'})")
    print(f"Candidate: {cand['name']}")
    print("Criteria: " + "; ".join(f"{k} {v}" for k, v in criteria.items()))
    if not args.yes:
        ans = input(f"\nThis uses the test set (recorded even if the run fails). Type {args.test_set} to go on: ")
        if ans.strip() != args.test_set:
            raise SystemExit("Not confirmed; nothing recorded.")

    settings = {"candidates": str(args.candidates), "pick": cand["name"], "version": ts["version"],
                "split": ts["split"], "coins": len(symbols), "hypothesis_commit": commit}
    entry = open_test(args.test_set, hyp_rel, cand["name"], settings, resume=args.resume_crashed)
    os.environ[OPEN_ENV] = args.test_set          # opens the guarded data, for this run (and its workers) only
    print(f"\nRecorded as use {entry['use']} of {args.test_set}. Running ...", flush=True)
    res = run_candidate(cand, symbols, ts["version"], split=ts["split"], jobs=args.jobs)

    s, h = res.stats["strategy"], res.stats["hold"]
    d = res.portfolio.dropna().to_numpy()
    sr = d.mean() / d.std(ddof=1) if d.std(ddof=1) > 0 else math.nan
    psr = probabilistic_sharpe(sr, len(d), float(skew(d, bias=False)), float(kurtosis(d, fisher=False, bias=False)))
    yrs = res.yearly["strategy"].dropna()
    stats = {"sharpe": s["sharpe"], "cagr": s["cagr"], "max_dd": s["max_dd"], "calmar": s["calmar"],
             "hold_calmar": h.get("calmar", math.nan), "positive_years": int((yrs > 0).sum()), "years": len(yrs),
             "positive_years_share": float((yrs > 0).mean()) if len(yrs) else math.nan,
             "coins_profitable_share": float((res.coins["return"] > 0).mean()), "psr": psr,
             "coins_traded": len(res.coins), **({"carry": res.stats["carry"]} if "carry" in res.stats else {})}
    checks = evaluate_criteria(criteria, stats)
    checks.append({"criterion": f"Probabilistic Sharpe (test set bar, use {entry['use']})", "value": psr,
                   "required": f">= {entry['required_psr']:.3f}", "passed": bool(psr == psr and psr >= entry["required_psr"])})
    passed = all(c["passed"] for c in checks)
    record_result(args.test_set, entry["use"], hyp_rel, passed,
                  {k: (None if isinstance(v, float) and v != v else v) for k, v in stats.items()}, checks)

    print(f"\n{len(res.coins)} coins traded, {res.portfolio.index[0]:%Y-%m-%d} to {res.portfolio.index[-1]:%Y-%m-%d}")
    print(f"{'':<26}{'Strategy':>12}{'Equal-weight hold':>20}")
    for label, k in (("Per year", "cagr"), ("Sharpe", "sharpe"), ("Worst drawdown", "max_dd"), ("Calmar", "calmar")):
        f = (lambda v: "-" if v != v else f"{v:.2f}") if k in ("sharpe", "calmar") else pct
        print(f"{label:<26}{f(s.get(k, math.nan)):>12}{f(h.get(k, math.nan)):>20}")
    print("Years: " + ", ".join(f"{y} {pct(v)}" for y, v in yrs.items()))
    if "carry" in res.stats:
        k = res.stats["carry"]
        print(f"Carry: held {k['average_coins_held']:.1f} coins on average; squeeze days {k['squeeze_days']}; "
              f"negative-funding days {k['negative_funding_days']} of {k['held_coin_days']} held coin-days; "
              f"always hedged: {pct(res.stats['always_hedged'].get('cagr', math.nan))}/yr")
    print("\nResult (copy into the hypothesis file):\n")
    print(f"**Test on {args.test_set} (use {entry['use']}): {'PASSED' if passed else 'FAILED'}**\n")
    print("| Criterion | Value | Required | Result |\n|---|---|---|---|")
    for c in checks:
        v = c["value"]
        vs = "-" if v is None or v != v else (f"{v:.3f}" if "Probabilistic" in c["criterion"] else
                                              f"{v:.2f}" if abs(v) >= 1 or "Sharpe" in c["criterion"]
                                              or "Calmar" in c["criterion"] else f"{v:.1%}")
        print(f"| {c['criterion']} | {vs} | {c['required']} | {'pass' if c['passed'] else 'FAIL'} |")
    print(f"\nLedger updated: {Path(os.environ.get('BAAT_TEST_LEDGER', ROOT / 'experiments' / 'test_ledger.jsonl'))}"
          f" - commit it.")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
