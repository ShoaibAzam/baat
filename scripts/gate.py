"""The internal gate: checks a portfolio candidate must pass on design data before it may
use a test set (v4 or a vault).

Runs every candidate in a candidates file on the design coins (or reuses their saved
daily returns), then checks the chosen one:

  1. Overfitting (PBO)      picking the best candidate in one half of history picks one in the
                            bottom half of the other half at most 30% of the time (reported but
                            not judged when the candidates' daily returns correlate above 0.9 on
                            average: near-copies can't be ranked, which says nothing about their
                            shared edge)
  2. CPCV                   "pick the best in training" scored on held-out blocks, over all
                            28 splits: median Sharpe at least 0.5, positive in 75% of splits
  3. Deflated Sharpe        at least 0.95, counting every portfolio trial logged on these coins
  4. Permutation test       beats at least 95% of runs with nothing to find (p <= 0.05): shuffled
                            candles for per-coin strategies, random rankings for cross-sectional
                            momentum; not applicable to carry
  5. Neighbours             similar candidates (NEIGHBOURS in the file) keep at least 70% of
                            its Sharpe: a plateau, not a lone peak (skipped if none given)
  6. Breadth                at least 55% of coins and 60% of calendar years profitable

Passing doesn't prove an edge; it means the candidate is worth one test on unseen data.
Write the hypothesis file next (experiments/hypotheses/TEMPLATE.md), commit it, then run
scripts/test_hypothesis.py.

Examples:
    python scripts/gate.py experiments/h3_candidates.py --pick "EMA 150 + funding veto 50%" --version v3 --symbols-file experiments/universes/research_v3.txt --jobs 8
    python scripts/gate.py experiments/h3_candidates.py --daily output/compare/h3_candidates-20261124-101500-daily.csv --pick "..." --version v3 --symbols-file experiments/universes/research_v3.txt --permutations 50 --jobs 8

Time: one full run per candidate (skipped with --daily) plus one per permutation
(--permutations, default 20; each about as long as one candidate).
"""

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from baat.cli import setup_console
from baat.experiments.candidates import find_candidate, load_candidates, read_symbols_file, run_candidate
from baat.experiments.portfolio import log_portfolio_trial, portfolio_trials
from baat.experiments.stats import deflated_sharpe
from baat.validation import cpcv_selection, pbo

THRESHOLDS = dict(pbo=0.30, pbo_max_correlation=0.90, cpcv_median=0.5, cpcv_positive=0.75, dsr=0.95, perm_p=0.05, neighbours=0.70,
                  coins_profitable=0.55, years_positive=0.60)
DAYS = 365


def ann_sharpe(d: pd.Series) -> float:
    d = d.dropna()
    return float(d.mean() / d.std() * math.sqrt(DAYS)) if len(d) > 1 and d.std() > 0 else float("nan")


def main() -> None:
    setup_console()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file", type=Path, help="candidates file")
    p.add_argument("--pick", help="the candidate to check (default: the best Sharpe; choosing by result "
                                  "is what PBO and the deflated Sharpe account for)")
    p.add_argument("--symbols-file", type=Path, required=True)
    p.add_argument("--version")
    p.add_argument("--split", default="all")
    p.add_argument("--daily", type=Path, help="daily returns of all candidates saved by compare_portfolios.py")
    p.add_argument("--permutations", type=int, default=20)
    p.add_argument("--pbo-groups", type=int, default=16)
    p.add_argument("--cpcv-groups", type=int, default=8)
    p.add_argument("--cpcv-test-groups", type=int, default=2)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--out", type=Path, default=Path("output") / "gate")
    args = p.parse_args()

    cands, neighbours = load_candidates(args.file)
    symbols = read_symbols_file(args.symbols_file)
    results = {}
    if args.daily:
        daily = pd.read_csv(args.daily, index_col=0, parse_dates=True)
        missing = [c["name"] for c in cands if c["name"] not in daily.columns]
        if missing:
            raise SystemExit(f"{args.daily} lacks candidates {missing}; rerun without --daily")
        daily = daily[[c["name"] for c in cands]]
        print(f"Reusing daily returns of {len(cands)} candidates from {args.daily}")
    else:
        print(f"Running {len(cands)} candidates on {len(symbols)} coins ({args.version or 'default'} data, "
              f"split {args.split})")
        cols = {}
        for c in cands:
            t0 = time.time()
            res = run_candidate(c, symbols, args.version, split=args.split, jobs=args.jobs)
            results[c["name"]], cols[c["name"]] = res, res.portfolio
            log_portfolio_trial(c["name"], symbols, args.version, args.split, res.portfolio,
                                {"file": str(args.file), "via": "gate"}, engine=c.get("engine", "portfolio"))
            print(f"  {c['name']}: Sharpe {res.stats['strategy']['sharpe']:.2f} ({time.time() - t0:.0f}s)")
        daily = pd.DataFrame(cols)
    sharpes = {n: ann_sharpe(daily[n]) for n in daily.columns}
    pick = find_candidate(cands, args.pick)["name"] if args.pick else max(sharpes, key=lambda n: sharpes[n])
    print(f"\nChecking: {pick} (Sharpe {sharpes[pick]:.2f}" + ("" if args.pick else ", chosen as the best")
          + ")\n")
    cand = find_candidate(cands, pick)
    res = results.get(pick) or run_candidate(cand, symbols, args.version, split=args.split, jobs=args.jobs)
    checks, report = [], {"candidate": pick, "file": str(args.file), "version": args.version,
                          "split": args.split, "coins": len(symbols), "sharpes": sharpes}

    def check(name, value, ok, rule, detail=""):
        checks.append({"check": name, "value": value, "passed": ok, "rule": rule, "detail": detail})

    # 1. PBO (only informative when the candidates really differ: ranking near-copies is noise
    # whatever their shared edge; added 2026-11-23 after H3's gate run)
    if daily.shape[1] >= 2:
        pb = pbo(daily, args.pbo_groups)
        corr = daily.corr().to_numpy()
        avg_corr = float(np.nanmean(corr[np.triu_indices_from(corr, k=1)]))
        pb["average_correlation"] = avg_corr
        report["pbo"] = pb
        detail = (f"{pb['cuts']:,} cuts of {pb['candidates']} candidates (average correlation {avg_corr:.2f}); "
                  f"best-in-sample's out-of-sample Sharpe median {pb['oos_sharpe_of_best_median']:.2f}")
        if avg_corr > THRESHOLDS["pbo_max_correlation"]:
            check("Overfitting (PBO)", pb["pbo"], None,
                  f"not informative: candidates correlate above {THRESHOLDS['pbo_max_correlation']}",
                  detail + "; choosing among near-copies is arbitrary, so treat them as one strategy")
        else:
            check("Overfitting (PBO)", pb["pbo"], pb["pbo"] <= THRESHOLDS["pbo"], f"<= {THRESHOLDS['pbo']:.2f}",
                  detail)
        if daily.shape[1] < 5:
            print("  note: PBO with fewer than 5 candidates says little")
    else:
        check("Overfitting (PBO)", float("nan"), None, "needs 2+ candidates")

    # 2. CPCV
    cv = cpcv_selection(daily, args.cpcv_groups, args.cpcv_test_groups, pick=pick)
    med, pos = float(cv["test_sharpe"].median()), float((cv["test_sharpe"] > 0).mean())
    report["cpcv"] = {"splits": len(cv), "median": med, "positive": pos,
                      "pick_median": float(cv["pick_test_sharpe"].median()),
                      "selected_counts": cv["selected"].value_counts().to_dict()}
    check("CPCV out-of-sample Sharpe", med, med >= THRESHOLDS["cpcv_median"] and pos >= THRESHOLDS["cpcv_positive"],
          f"median >= {THRESHOLDS['cpcv_median']}, positive >= {THRESHOLDS['cpcv_positive']:.0%}",
          f"{len(cv)} splits, positive in {pos:.0%}; the pick alone: median {report['cpcv']['pick_median']:.2f}")

    # 3. Deflated Sharpe
    kind = cand.get("engine", "portfolio")
    n_logged, srs = portfolio_trials(symbols, args.version, args.split, engine=kind)
    same_kind = [c["name"] for c in cands if c.get("engine", "portfolio") == kind]
    n_trials = max(n_logged, daily.shape[1])
    pool = srs if len(srs) >= 2 else [ann_sharpe(daily[c]) / math.sqrt(DAYS) for c in same_kind]
    var = float(np.nanvar(pool, ddof=1)) if len(pool) >= 2 else 0.0
    ds = deflated_sharpe(daily[pick].dropna().to_numpy(), n_trials, var)
    report["dsr"] = {**ds, "n_trials": n_trials, "sr_variance": var}
    check("Deflated Sharpe", ds["dsr"], ds["dsr"] >= THRESHOLDS["dsr"], f">= {THRESHOLDS['dsr']}",
          f"{n_trials} trials on these coins (spread of Sharpes from {len(pool)} {kind} trials); luck alone would give a best yearly Sharpe of about "
          f"{ds['sr_benchmark'] * math.sqrt(DAYS):.2f}")

    # 4. Permutation test
    perm_ok = args.permutations > 0
    if perm_ok and cand.get("engine") == "carry":
        perm_ok = False
        check("Permutation test", float("nan"), None,
              "not applicable to carry (its return is the funding itself, not a prediction from prices)")
    if perm_ok:
        real, perm = sharpes[pick], []
        what = "random rankings" if cand.get("engine") == "xsmom" else "shuffled candles"
        print(f"Permutation test: {args.permutations} runs with {what} ...", flush=True)
        t0 = time.time()
        for i in range(args.permutations):
            r = run_candidate(cand, symbols, args.version, split=args.split, jobs=args.jobs, permute_seed=i + 1)
            perm.append(r.stats["strategy"]["sharpe"])
            if i == 0:
                print(f"  first run {time.time() - t0:.0f}s; about {(time.time() - t0) * args.permutations / 60:.0f} "
                      f"min in total", flush=True)
        perm = np.array(perm, float)
        pval = (1 + np.sum(perm >= real)) / (len(perm) + 1)
        report["permutation"] = {"runs": len(perm), "p": float(pval), "shuffled_sharpes": perm.tolist()}
        check("Permutation test", float(pval), pval <= THRESHOLDS["perm_p"], f"p <= {THRESHOLDS['perm_p']}",
              f"{what}: median Sharpe {np.nanmedian(perm):.2f}, best {np.nanmax(perm):.2f}; real {real:.2f}"
              + (f" (with {len(perm)} runs the smallest possible p is {1 / (len(perm) + 1):.3f})"
                 if 1 / (len(perm) + 1) > THRESHOLDS["perm_p"] else ""))
    elif args.permutations <= 0:
        check("Permutation test", float("nan"), None, "skipped (--permutations 0)")

    # 5. Neighbours
    nb = [n for n in neighbours.get(pick, []) if n in sharpes]
    if nb:
        ratio = float(np.median([sharpes[n] for n in nb]) / sharpes[pick]) if sharpes[pick] > 0 else float("nan")
        check("Neighbours", ratio, ratio >= THRESHOLDS["neighbours"], f">= {THRESHOLDS['neighbours']:.0%} of its Sharpe",
              ", ".join(f"{n}: {sharpes[n]:.2f}" for n in nb))
    else:
        check("Neighbours", float("nan"), None, "none listed in NEIGHBOURS")

    # 6. Breadth
    coins_ok = float((res.coins["return"] > 0).mean())
    yrs = res.yearly["strategy"].dropna()
    yrs_ok = float((yrs > 0).mean())
    check("Breadth", coins_ok, coins_ok >= THRESHOLDS["coins_profitable"] and yrs_ok >= THRESHOLDS["years_positive"],
          f"coins >= {THRESHOLDS['coins_profitable']:.0%}, years >= {THRESHOLDS['years_positive']:.0%}",
          f"{coins_ok:.0%} of {len(res.coins)} coins and {int((yrs > 0).sum())} of {len(yrs)} years profitable")

    s = res.stats["strategy"]
    print(f"\n{pick}: {s['cagr']:+.1%}/yr, Sharpe {s['sharpe']:.2f}, worst drawdown {s['max_dd']:.1%}, "
          f"{s['years']:.1f} years\n")
    print(f"{'check':<28}{'value':>9}  {'result':<8}rule / detail")
    for c in checks:
        v = c["value"]
        vs = "-" if v != v else f"{v:.2f}" if abs(v) >= 0.01 or v == 0 else f"{v:.3f}"
        res_s = "skipped" if c["passed"] is None else ("PASS" if c["passed"] else "FAIL")
        print(f"{c['check']:<28}{vs:>9}  {res_s:<8}{c['rule']}")
        if c["detail"]:
            print(f"{'':<47}{c['detail']}")
    done = [c for c in checks if c["passed"] is not None]
    passed = all(c["passed"] for c in done)
    print("\nVerdict: " + ("PASSED the gate. Next: write the hypothesis file with its criteria, commit it, then "
                           "run scripts/test_hypothesis.py on v4." if passed else
                           "did NOT pass the gate. Don't spend a test set on it."))
    if len(done) < len(checks):
        print(f"({len(checks) - len(done)} check(s) skipped; the verdict covers the others.)")
    report.update(checks=checks, passed=passed, stats=s, time=datetime.now(timezone.utc).isoformat())
    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"{args.file.stem}-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    (args.out / f"{stem}.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    if not args.daily:
        daily.to_csv(args.out / f"{stem}-daily.csv")
    print(f"Report: {args.out / (stem + '.json')}")


if __name__ == "__main__":
    main()
