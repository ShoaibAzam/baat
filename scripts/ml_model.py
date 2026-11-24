"""Train and compare machine-learning ranking models (baat.experiments.ml), walk-forward.

Periods (fixed 2026-11-24, before any model was trained):
  training data from 2020 on; models re-trained on everything before each step
  compare:  2023-07-01 to 2025-01-01  - try as many versions as you like; every one is
            logged in experiments/ml_trials.jsonl and the table shows the luck-adjusted
            (deflated) Sharpe for the number of versions tried
  test:     2025-01-01 to 2026-07-01  - once, for one chosen version, recorded in the test
            ledger (test set "research-2025")
Coins: the research coins (experiments/universes/research_v3.txt), 1-minute futures candles.

Examples:
    python scripts/ml_model.py compare experiments/ml_versions.py --hf-dir DIR --symbols-file experiments/universes/research_v3.txt
    python scripts/ml_model.py compare experiments/ml_versions.py --only "lgbm" ...
    python scripts/ml_model.py test experiments/ml_versions.py --pick "NAME" --hypothesis experiments/hypotheses/H7.md ...
"""

import argparse
import json
import math
import runpy
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from baat.cli import setup_console
from baat.experiments.ml import build_features, evaluate, hourly_panel, information_coefficient, portfolio, \
    version_dict, walk_forward

PERIODS = {"compare": ("2023-07-01", "2025-01-01"), "test": ("2025-01-01", "2026-07-01"),
           "early": ("2022-01-01", "2023-07-01")}   # added after round 2: an extra out-of-sample window
DATA_START = "2020-01-01"
LOG = Path(__file__).resolve().parents[1] / "experiments" / "ml_trials.jsonl"


def read_symbols(path: Path) -> list[str]:
    return [line.split(",")[0].strip().upper() for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")]


def load_panel(args, end: str, cache: Path) -> pd.DataFrame:
    if cache.exists():
        return pd.read_parquet(cache)
    m1 = {}
    for s in read_symbols(args.symbols_file):
        try:
            if args.hf_dir:
                from baat.data.hf import read_hf_parquet
                p = Path(args.hf_dir) / f"{s[:-4]}_USDT_USDT.parquet"
                if not p.exists():
                    continue
                df = read_hf_parquet(p)
            else:
                from baat.data import load_ohlcv
                df = load_ohlcv(s, "1m", version=args.version)
        except (FileNotFoundError, ValueError):
            continue
        m1[s] = df[(df.index >= pd.Timestamp(DATA_START, tz="UTC")) & (df.index < pd.Timestamp(end, tz="UTC"))]
    panel = hourly_panel(m1)
    cache.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(cache)
    return panel


def logged_sharpes(path: Path) -> list[float]:
    """Sharpe ratios of logged learned versions (lgbm, ridge): the trials that count for the luck
    benchmark. The random and momentum comparisons aren't candidates and would distort it."""
    if not path.exists():
        return []
    out = []
    for x in path.read_text(encoding="utf-8").splitlines():
        if not x.strip():
            continue
        r = json.loads(x)
        if r.get("stage") == "compare" and r.get("sharpe") is not None and \
                r.get("version", {}).get("model") in ("lgbm", "ridge"):
            out.append(r["sharpe"])
    return out


def main() -> None:
    setup_console()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["compare", "early", "test"],
                   help="compare: the main comparison window; early: an extra, earlier out-of-sample window "
                        "(models trained on 2020-21 only); test: once")
    p.add_argument("versions", type=Path, help="file defining VERSIONS = [Version(...), ...]")
    p.add_argument("--symbols-file", type=Path, required=True)
    p.add_argument("--hf-dir")
    p.add_argument("--version")
    p.add_argument("--derivs-dir", help="folder of derivatives files from linxy/USDT-M_Perpetual_Futures")
    p.add_argument("--only", help="run only versions whose name contains this text")
    p.add_argument("--exact", action="store_true", help="--only must match the whole name")
    p.add_argument("--pick", help="test: the version to test")
    p.add_argument("--hypothesis", type=Path, help="test: the committed hypothesis file")
    p.add_argument("--yes", action="store_true")
    p.add_argument("--out", type=Path, default=Path("output") / "ml")
    p.add_argument("--log", type=Path, default=LOG)
    args = p.parse_args()

    versions = runpy.run_path(str(args.versions))["VERSIONS"]
    if args.only:
        versions = [v for v in versions if (v.name == args.only if args.exact else args.only.lower() in v.name.lower())]
    start, end = PERIODS[args.stage]
    if args.stage == "test":
        if not (args.pick and args.hypothesis):
            raise SystemExit("test needs --pick and --hypothesis")
        versions = [v for v in versions if v.name == args.pick]
        if not versions:
            raise SystemExit(f"no version named {args.pick!r}")
        from baat.validation.ledger import ROOT, git_state, next_use, open_test
        clean, commit = git_state(args.hypothesis.resolve())
        if not clean:
            raise SystemExit("commit the hypothesis file first")
        nu = next_use("research-2025")
        print(f"Test set research-2025 (2025-01 to 2026-07, research coins), use {nu['use']}: needs a "
              f"probabilistic Sharpe of at least {nu['required_psr']:.3f}")
        if not args.yes and input("Type research-2025 to go on: ").strip() != "research-2025":
            raise SystemExit("Not confirmed; nothing recorded.")
        entry = open_test("research-2025", args.hypothesis.resolve().relative_to(ROOT).as_posix(), args.pick,
                          {"versions": str(args.versions), "hypothesis_commit": commit})

    cache = args.out / f"panel-{args.stage}.parquet"
    t0 = time.time()
    panel = load_panel(args, end, cache)
    print(f"{panel['symbol'].nunique()} coins, {len(panel):,} coin-hours "
          f"({panel['time'].min():%Y-%m-%d} to {panel['time'].max():%Y-%m-%d}), {time.time() - t0:.0f}s")
    feats = {}
    rows = []
    rebs = {}
    for v in versions:
        rebs.setdefault((v.horizon, v.derivs), set()).add(v.rebalance or v.horizon)
    for v in versions:
        t1 = time.time()
        key = (v.horizon, v.derivs)
        if key not in feats:
            if v.derivs and not args.derivs_dir:
                raise SystemExit(f"{v.name} needs --derivs-dir")
            feats[key] = build_features(panel, v.horizon, sorted(rebs[key]),
                                        derivs_dir=args.derivs_dir if v.derivs else None)
        pr = walk_forward(feats[key], v, start, end)
        if pr.empty:
            print(f"- {v.name}: no predictions")
            continue
        ic = information_coefficient(pr)
        r = portfolio(pr, v)
        ev = evaluate(r, ic, v.rebalance or v.horizon)
        rows.append({"version": v.name, **ev})
        print(f"- {v.name}: IC {ev['ic']:+.4f} (t {ev['ic_t']:.1f}), {ev['cagr']:+.1%}/yr, Sharpe {ev['sharpe']:.2f}, "
              f"net {ev['net_bps']:+.1f} bps per rebalance ({time.time() - t1:.0f}s)", flush=True)
        if args.stage in ("compare", "early"):
            rec = {"time": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "stage": args.stage,
                   "version": version_dict(v), **{k: (None if isinstance(x, float) and math.isnan(x) else x)
                                                  for k, x in ev.items()}}
            args.log.parent.mkdir(parents=True, exist_ok=True)
            with open(args.log, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        stem = f"{args.stage}-{v.name.replace(' ', '_').replace('/', '-')}"
        r.to_csv(args.out / f"{stem}.csv")
        pr.to_parquet(args.out / f"{stem}-predictions.parquet")      # per coin and rebalance, for combinations
    t = pd.DataFrame(rows)
    if t.empty:
        return
    pd.set_option("display.width", 220)
    fmt = t.copy()
    for c in ("cagr", "max_dd", "bad_dd", "months_positive", "ic_positive"):
        fmt[c] = fmt[c].map(lambda x: "-" if x != x else f"{x:+.1%}" if c in ("cagr", "max_dd", "bad_dd") else f"{x:.0%}")
    for c in ("sharpe", "gross_bps", "cost_bps", "net_bps", "turnover", "ic_t"):
        fmt[c] = fmt[c].map(lambda x: f"{x:.2f}")
    fmt["ic"] = t["ic"].map(lambda x: f"{x:+.4f}")
    print(f"\n{args.stage} {start} to {end}:")
    print(fmt[["version", "ic", "ic_t", "ic_positive", "gross_bps", "cost_bps", "net_bps", "turnover", "cagr",
               "sharpe", "max_dd", "bad_dd", "months_positive"]].to_string(index=False))
    print("ic: rank correlation of predictions with what happened (0 = none; 0.02-0.05 is useful at this "
          "scale); bps per rebalance; bad_dd: bad-luck worst loss over 10 years")
    if args.stage in ("compare", "early"):
        from baat.experiments.stats import expected_max_sharpe
        srs = [x for x in logged_sharpes(args.log) if x == x]
        if len(srs) >= 2:
            per = math.sqrt(365)
            bench = expected_max_sharpe(float(np.var(np.array(srs) / per, ddof=1)), len(srs)) * per
            print(f"{len(srs)} versions logged so far; the best of that many by luck alone would show a Sharpe of "
                  f"about {bench:.2f} in this period")
    else:
        from scipy.stats import kurtosis, skew
        from baat.experiments.stats import probabilistic_sharpe
        from baat.validation.ledger import record_result
        net = pd.read_csv(args.out / f"test-{args.pick.replace(' ', '_').replace('/', '-')}.csv", index_col=0,
                          parse_dates=True)["net"]
        d = ((1 + net).groupby(net.index.floor("D")).prod() - 1).to_numpy()
        sr = d.mean() / d.std(ddof=1)
        psr = probabilistic_sharpe(sr, len(d), float(skew(d)), float(kurtosis(d, fisher=False)))
        row = rows[0]
        passed = bool(psr >= entry["required_psr"] and row["sharpe"] > 0)
        record_result("research-2025", entry["use"], entry["hypothesis"], passed, {**row, "psr": psr},
                      [{"criterion": "probabilistic Sharpe", "value": psr, "required": entry["required_psr"]}])
        print(f"\nProbabilistic Sharpe {psr:.3f} vs {entry['required_psr']:.3f} needed: "
              f"{'PASSED' if passed else 'FAILED'} (plus the hypothesis file's own criteria). Ledger updated.")


if __name__ == "__main__":
    main()
