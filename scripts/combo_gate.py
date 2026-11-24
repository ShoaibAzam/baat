"""The gate for a combination of the ML book and the trend system (scripts/combo_eval.py output),
on the 2022-2024 windows.

  1. PBO across the combination candidates (not judged above 0.9 correlation)
  2. CPCV of "pick the best" (median >= 0.5, positive in 75% of splits)
  3. Deflated Sharpe >= 0.95: trials = learned ML versions logged + combination candidates
  4. Permutation: the same combination with the ML book replaced by random-ranking books
     (null-daily-*.csv from scripts/ml_gate.py): does the model add value beyond trend? p <= 0.05
  5. Neighbours: the other combination rules keep >= 70% of its Sharpe
  6. Breadth: 60% of months and at least 2 of 3 years positive

Example:
    python scripts/combo_gate.py --combos output/combo/combos-early-compare.csv --pick combo_rp --null output/ml/null-daily-NAME.csv --trend-daily trend_daily.csv
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from baat.cli import setup_console
from baat.experiments.combine import combine
from baat.experiments.stats import deflated_sharpe
from baat.validation import cpcv_selection, pbo

DAYS = 365


def sharpe(d):
    d = d.dropna()
    return float(d.mean() / d.std() * math.sqrt(DAYS)) if len(d) > 2 and d.std() > 0 else float("nan")


def main() -> None:
    setup_console()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--combos", type=Path, required=True)
    p.add_argument("--pick", default="combo_rp")
    p.add_argument("--candidates", default="combo_rp,combo_eq,trend_filtered,combo_rp_carry")
    p.add_argument("--neighbours", default="combo_eq,combo_rp_carry")
    p.add_argument("--null", type=Path, required=True)
    p.add_argument("--trend-daily", type=Path, required=True)
    p.add_argument("--log", type=Path, default=Path("experiments/ml_trials.jsonl"))
    args = p.parse_args()

    c = pd.read_csv(args.combos, index_col=0, parse_dates=True)
    cands = [x for x in args.candidates.split(",") if x in c]
    daily = c[cands]
    d = daily[args.pick].dropna()
    s_pick = sharpe(d)
    print(f"{args.pick}: Sharpe {s_pick:.2f}, {d.index[0]:%Y-%m-%d} to {d.index[-1]:%Y-%m-%d}\n")
    checks = []
    corr = daily.corr().to_numpy()
    avg_corr = float(np.nanmean(corr[np.triu_indices_from(corr, k=1)]))
    pb = pbo(daily.fillna(0.0), 16)
    checks.append(("Overfitting (PBO)", pb["pbo"], (pb["pbo"] <= 0.3) if avg_corr <= 0.9 else None,
                   f"{len(cands)} candidates, average correlation {avg_corr:.2f}"))
    cv = cpcv_selection(daily.fillna(0.0), 8, 2, pick=args.pick)
    med, pos = float(cv["test_sharpe"].median()), float((cv["test_sharpe"] > 0).mean())
    checks.append(("CPCV out-of-sample Sharpe", med, med >= 0.5 and pos >= 0.75,
                   f"positive in {pos:.0%} of {len(cv)} splits; the pick alone {cv['pick_test_sharpe'].median():.2f}"))
    recs = [json.loads(x) for x in args.log.read_text(encoding="utf-8").splitlines() if x.strip()]
    learned = [r for r in recs if r["version"].get("model") in ("lgbm", "ridge") and r.get("sharpe") is not None]
    n_trials = len({r["version"]["name"] for r in learned}) + len(cands)
    pool = [r["sharpe"] for r in learned] + [sharpe(daily[k]) for k in cands]
    ds = deflated_sharpe(d.to_numpy(), n_trials, float(np.var(np.array(pool) / math.sqrt(DAYS), ddof=1)))
    checks.append(("Deflated Sharpe", ds["dsr"], ds["dsr"] >= 0.95,
                   f"{n_trials} trials; luck alone about {ds['sr_benchmark'] * math.sqrt(DAYS):.2f}; "
                   f"probabilistic Sharpe vs 0 {ds['psr']:.3f}"))
    null = pd.read_csv(args.null, index_col=0, parse_dates=True)
    trend = pd.read_csv(args.trend_daily, index_col=0, parse_dates=True)["trend_top5"]
    ns = []
    for col in null.columns:
        idx = null[col].dropna().index
        both = pd.DataFrame({"trend": trend.reindex(idx), "ml": null[col].reindex(idx)})
        acct, _ = combine(both, "risk_parity")
        ns.append(sharpe(acct))
    ns = np.array(ns)
    pval = (1 + np.sum(ns >= s_pick)) / (len(ns) + 1)
    checks.append(("Permutation (random ML book)", pval, pval <= 0.05,
                   f"trend + random rankings: median Sharpe {np.median(ns):.2f}, best {ns.max():.2f}"))
    nb = [x for x in args.neighbours.split(",") if x in c]
    ratio = float(np.median([sharpe(c[x]) for x in nb]) / s_pick) if nb else float("nan")
    checks.append(("Neighbours", ratio, ratio >= 0.7 if nb else None,
                   ", ".join(f"{x}: {sharpe(c[x]):.2f}" for x in nb)))
    months = (1 + d).groupby(d.index.tz_localize(None).to_period("M")).prod() - 1
    years = (1 + d).groupby(d.index.year).prod() - 1
    checks.append(("Breadth", float((months > 0).mean()), (months > 0).mean() >= 0.6 and (years > 0).sum() >= 2,
                   "years " + ", ".join(f"{y}: {r:+.1%}" for y, r in years.items())))
    print(f"{'check':<32}{'value':>8}  result")
    for name, val, res, det in checks:
        vs = "-" if val != val else f"{val:.3f}"
        print(f"{name:<32}{vs:>8}  {'skipped' if res is None else ('PASS' if res else 'FAIL')}   {det}")
    done = [x for x in checks if x[2] is not None]
    print("\nVerdict: " + ("PASSED" if all(x[2] for x in done) else "did NOT pass"))


if __name__ == "__main__":
    main()
