"""The gate for an ML ranking version, on both out-of-sample windows together (2022-01 to 2024-12).

Uses the per-rebalance results saved by scripts/ml_model.py (early-*.csv and compare-*.csv) for
the candidate set, and runs the random-ranking null itself (same horizon, band and costs).
Checks (as scripts/gate.py):
  1. PBO across the candidate set (not judged if the candidates correlate above 0.9)
  2. CPCV of "pick the best": median out-of-sample Sharpe >= 0.5, positive in 75% of splits
  3. Deflated Sharpe >= 0.95, counting every learned version logged in experiments/ml_trials.jsonl
  4. Permutation: beats 95% of random-ranking runs (p <= 0.05)
  5. Neighbours: median Sharpe of the listed neighbours >= 70% of the pick's
  6. Breadth: positive in 60% of months and in each calendar year 2022, 2023, 2024 at least 2 of 3

Example:
    python scripts/ml_gate.py --pick "R4 ..." --candidates "R4 " --neighbours "A;B" --hf-dir DIR --derivs-dir DIR --symbols-file experiments/universes/research_v3.txt
"""

import argparse
import json
import math
import runpy
from pathlib import Path

import numpy as np
import pandas as pd

from baat.cli import setup_console
from baat.experiments.combine import to_daily
from baat.experiments.ml import build_features, portfolio, walk_forward
from baat.experiments.stats import deflated_sharpe
from baat.validation import cpcv_selection, pbo

DAYS = 365


def stem(name: str) -> str:
    return name.replace(" ", "_").replace("/", "-")


def sharpe(d: pd.Series) -> float:
    d = d.dropna()
    return float(d.mean() / d.std() * math.sqrt(DAYS)) if len(d) > 2 and d.std() > 0 else float("nan")


def daily_returns(out: Path, name: str) -> pd.Series:
    parts = []
    for st in ("early", "compare"):
        f = out / f"{st}-{stem(name)}.csv"
        if not f.exists():
            raise SystemExit(f"missing {f}: run scripts/ml_model.py {st} for {name!r} first")
        parts.append(to_daily(pd.read_csv(f, index_col=0, parse_dates=True)["net"]))
    return pd.concat(parts).sort_index()


def main() -> None:
    setup_console()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--versions", type=Path, default=Path("experiments/ml_versions.py"))
    p.add_argument("--pick", required=True)
    p.add_argument("--candidates", required=True, help="name prefix of the candidate set (e.g. 'R4 ')")
    p.add_argument("--neighbours", default="", help="';'-separated version names")
    p.add_argument("--hf-dir", required=True)
    p.add_argument("--derivs-dir")
    p.add_argument("--symbols-file", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("output") / "ml")
    p.add_argument("--permutations", type=int, default=50)
    p.add_argument("--log", type=Path, default=Path("experiments/ml_trials.jsonl"))
    args = p.parse_args()

    versions = {v.name: v for v in runpy.run_path(str(args.versions))["VERSIONS"]}
    cands = [n for n in versions if n.startswith(args.candidates)]
    daily = pd.DataFrame({n: daily_returns(args.out, n) for n in cands})
    pick = args.pick
    v = versions[pick]
    d = daily[pick].dropna()
    s_pick = sharpe(d)
    print(f"{pick}: Sharpe {s_pick:.2f} over {d.index[0]:%Y-%m-%d} to {d.index[-1]:%Y-%m-%d} "
          f"({len(cands)} candidates)\n")
    checks = []

    corr = daily.corr().to_numpy()
    avg_corr = float(np.nanmean(corr[np.triu_indices_from(corr, k=1)])) if len(cands) > 1 else 1.0
    if len(cands) >= 2:
        pb = pbo(daily.fillna(0.0), 16)
        judged = avg_corr <= 0.9
        checks.append(("Overfitting (PBO)", pb["pbo"], (pb["pbo"] <= 0.30) if judged else None,
                       f"{len(cands)} candidates, average correlation {avg_corr:.2f}"
                       + ("" if judged else " (not judged: near-copies)")))
    cv = cpcv_selection(daily.fillna(0.0), 8, 2, pick=pick)
    med, pos = float(cv["test_sharpe"].median()), float((cv["test_sharpe"] > 0).mean())
    checks.append(("CPCV out-of-sample Sharpe", med, med >= 0.5 and pos >= 0.75,
                   f"positive in {pos:.0%} of {len(cv)} splits; the pick alone {cv['pick_test_sharpe'].median():.2f}"))

    recs = [json.loads(x) for x in args.log.read_text(encoding="utf-8").splitlines() if x.strip()]
    learned = [r for r in recs if r["version"].get("model") in ("lgbm", "ridge") and r.get("sharpe") is not None]
    n_trials = len({r["version"]["name"] for r in learned})
    srs = np.array([r["sharpe"] for r in learned]) / math.sqrt(DAYS)
    ds = deflated_sharpe(d.to_numpy(), n_trials, float(np.var(srs, ddof=1)))
    checks.append(("Deflated Sharpe", ds["dsr"], ds["dsr"] >= 0.95,
                   f"{n_trials} learned versions tried; luck alone would give about "
                   f"{ds['sr_benchmark'] * math.sqrt(DAYS):.2f}; probabilistic Sharpe vs 0: {ds['psr']:.3f}"))

    panel = pd.concat([pd.read_parquet(args.out / "panel-compare.parquet")])
    feats = build_features(panel, v.horizon, [v.rebalance or v.horizon],
                           derivs_dir=args.derivs_dir if v.derivs else None)
    null, null_daily = [], {}
    for k in range(1, args.permutations + 1):
        rv = type(v)(**{**v.__dict__, "name": "null", "model": "random", "seed": k, "seeds": ()})
        r = pd.concat([portfolio(walk_forward(feats, rv, a, b), rv) for a, b in
                       (("2022-01-01", "2023-07-01"), ("2023-07-01", "2025-01-01"))])
        nd = to_daily(r["net"])
        null.append(sharpe(nd))
        null_daily[f"null_{k}"] = nd
    pd.DataFrame(null_daily).to_csv(args.out / f"null-daily-{stem(pick)}.csv")   # for the combination gate
    null = np.array(null)
    pval = (1 + np.sum(null >= s_pick)) / (len(null) + 1)
    checks.append(("Permutation (random rankings)", pval, pval <= 0.05,
                   f"random: median Sharpe {np.median(null):.2f}, best {null.max():.2f}; real {s_pick:.2f}"))

    nb = [n.strip() for n in args.neighbours.split(";") if n.strip()]
    if nb:
        ns = []
        for n in nb:
            try:
                ns.append(sharpe(daily_returns(args.out, n)))
            except SystemExit:
                pass
        ratio = float(np.median(ns) / s_pick) if ns and s_pick > 0 else float("nan")
        checks.append(("Neighbours", ratio, ratio >= 0.7, ", ".join(f"{a}: {b:.2f}" for a, b in zip(nb, ns))))
    else:
        checks.append(("Neighbours", float("nan"), None, "none given"))

    months = (1 + d).groupby(d.index.tz_localize(None).to_period("M")).prod() - 1
    years = (1 + d).groupby(d.index.year).prod() - 1
    ok = (months > 0).mean() >= 0.6 and (years > 0).sum() >= 2
    checks.append(("Breadth", float((months > 0).mean()), ok,
                   "years " + ", ".join(f"{y}: {r:+.1%}" for y, r in years.items())))

    print(f"{'check':<32}{'value':>8}  result")
    for name, val, res, det in checks:
        vs = "-" if val != val else f"{val:.3f}"
        print(f"{name:<32}{vs:>8}  {'skipped' if res is None else ('PASS' if res else 'FAIL')}   {det}")
    done = [c for c in checks if c[2] is not None]
    print("\nVerdict: " + ("PASSED" if all(c[2] for c in done) else "did NOT pass"))


if __name__ == "__main__":
    main()
