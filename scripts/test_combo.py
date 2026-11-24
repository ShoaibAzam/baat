"""One test of the ML + trend combination on test set "research-2025" (2025-01-01 to 2026-07-01).

Checks the hypothesis file is committed and has a criteria block, records the use in the
test ledger BEFORE running, then:
  1. trains the chosen ML version walk-forward and predicts 2025-01 to 2026-06 (never seen by
     any ML version: every earlier run stopped at 2024-12);
  2. builds its long-short book with costs;
  3. combines it with the trend component's daily returns (risk parity, monthly, as designed);
  4. checks the criteria and the test set's probabilistic-Sharpe bar; records the result.

Example:
    python scripts/test_combo.py --hypothesis experiments/hypotheses/H7.md --ml "R4 lgbm 24h band40 derivs" --trend-daily trend_daily.csv --hf-dir DIR --derivs-dir DIR --symbols-file experiments/universes/research_v3.txt --yes
"""

import argparse
import math
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

from baat.cli import setup_console
from baat.experiments.combine import combine, to_daily
from baat.experiments.ml import build_features, hourly_panel, information_coefficient, portfolio, walk_forward
from baat.experiments.portfolio import _stats, drawdown_risk
from baat.experiments.stats import probabilistic_sharpe
from baat.validation import evaluate_criteria, parse_criteria
from baat.validation.ledger import ROOT, git_state, open_test, record_result

START, END = "2025-01-01", "2026-07-01"


def main() -> None:
    setup_console()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hypothesis", type=Path, required=True)
    p.add_argument("--ml", required=True)
    p.add_argument("--versions", type=Path, default=Path("experiments/ml_versions.py"))
    p.add_argument("--trend-daily", type=Path, required=True)
    p.add_argument("--trend-col", default="trend_top5")
    p.add_argument("--hf-dir", required=True)
    p.add_argument("--derivs-dir", required=True)
    p.add_argument("--symbols-file", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("output") / "test_combo")
    p.add_argument("--yes", action="store_true")
    args = p.parse_args()

    criteria = parse_criteria(args.hypothesis.read_text(encoding="utf-8"))
    clean, commit = git_state(args.hypothesis.resolve())
    if not clean:
        raise SystemExit("commit the hypothesis file first")
    v = {x.name: x for x in runpy.run_path(str(args.versions))["VERSIONS"]}[args.ml]
    hyp = args.hypothesis.resolve().relative_to(ROOT).as_posix()
    if not args.yes and input("Type research-2025 to use the test set: ").strip() != "research-2025":
        raise SystemExit("Not confirmed; nothing recorded.")
    entry = open_test("research-2025", hyp, f"{args.ml} + {args.trend_col} (risk parity)",
                      {"ml": args.ml, "trend": args.trend_col, "hypothesis_commit": commit})
    print(f"Recorded as use {entry['use']} of research-2025 (needs probabilistic Sharpe >= {entry['required_psr']:.3f})")

    from baat.data.hf import read_hf_parquet
    m1 = {}
    for line in args.symbols_file.read_text(encoding="utf-8").splitlines():
        s = line.split(",")[0].strip().upper()
        if not s or s.startswith("#"):
            continue
        f = Path(args.hf_dir) / f"{s[:-4]}_USDT_USDT.parquet"
        if f.exists():
            df = read_hf_parquet(f)
            m1[s] = df[(df.index >= pd.Timestamp("2020-01-01", tz="UTC")) & (df.index < pd.Timestamp(END, tz="UTC"))]
    panel = hourly_panel(m1)
    feats = build_features(panel, v.horizon, [v.rebalance or v.horizon], derivs_dir=args.derivs_dir if v.derivs else None)
    pr = walk_forward(feats, v, START, END)
    ic = information_coefficient(pr)
    book = portfolio(pr, v)
    ml = to_daily(book["net"])
    trend = pd.read_csv(args.trend_daily, index_col=0, parse_dates=True)[args.trend_col]
    idx = ml.index
    both = pd.DataFrame({"trend": trend.reindex(idx), "ml": ml})
    acct, shares = combine(both, "risk_parity")
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"combo": acct, "ml": ml, "trend": both["trend"]}).to_csv(args.out / "test-daily.csv")

    d = acct.dropna().to_numpy()
    sr = d.mean() / d.std(ddof=1)
    psr = probabilistic_sharpe(sr, len(d), float(skew(d)), float(kurtosis(d, fisher=False)))
    s = _stats(acct)
    years = (1 + acct).groupby(acct.index.year).prod() - 1
    hold = _stats(both["trend"].dropna())
    stats = {"sharpe": s["sharpe"], "cagr": s["cagr"], "max_dd": s["max_dd"], "calmar": s["calmar"],
             "hold_calmar": float("nan"), "positive_years": int((years > 0).sum()), "years": len(years),
             "positive_years_share": float((years > 0).mean()), "coins_profitable_share": float("nan"), "psr": psr,
             "ic": float(ic.mean()), "bad_dd": drawdown_risk(acct)["bad"]}
    checks = evaluate_criteria(criteria, stats)
    checks.append({"criterion": "Probabilistic Sharpe (test set bar)", "value": psr,
                   "required": f">= {entry['required_psr']:.3f}", "passed": bool(psr >= entry["required_psr"])})
    passed = all(c["passed"] for c in checks)
    record_result("research-2025", entry["use"], hyp, passed,
                  {k: (None if isinstance(x, float) and x != x else x) for k, x in stats.items()}, checks)

    print(f"\n{START} to {END}: ML IC {ic.mean():+.4f}; correlation trend/ML {both.corr().iloc[0, 1]:+.2f}")
    for name, ser in (("combination", acct), ("ML book", ml), ("trend", both["trend"])):
        x = _stats(ser.dropna())
        print(f"  {name:<12}{x['cagr']:+8.1%}/yr  Sharpe {x['sharpe']:5.2f}  worst {x['max_dd']:7.1%}")
    print("  years: " + ", ".join(f"{y}: {r:+.1%}" for y, r in years.items()))
    print(f"\n**Test on research-2025 (use {entry['use']}): {'PASSED' if passed else 'FAILED'}**\n")
    print("| Criterion | Value | Required | Result |\n|---|---|---|---|")
    for c in checks:
        val = c["value"]
        vs = "-" if val is None or val != val else (f"{val:.3f}" if "Probabilistic" in c["criterion"] else
                                                    f"{val:.2f}" if "Sharpe" in c["criterion"] else f"{val:.1%}")
        print(f"| {c['criterion']} | {vs} | {c['required']} | {'pass' if c['passed'] else 'FAIL'} |")
    del hold, shares, np, math


if __name__ == "__main__":
    main()
