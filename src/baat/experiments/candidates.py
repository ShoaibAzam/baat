"""Portfolio candidates defined in a file, run the same way everywhere.

A candidates file (e.g. experiments/h3_candidates.py) defines::

    CANDIDATES = [dict(name="...", components=[(factory, params), ...],
                       overlay=dict(target_vol=0.15) or absent,
                       universe=dict(top=20) or absent,     # liquidity-ranked coins
                       tf="4h" or absent), ...]
    NEIGHBOURS = {"candidate name": ["similar candidate", ...]}   # optional, for the gate

Candidates may also use another engine instead of per-coin strategies:

    dict(name="...", engine="xsmom", params=dict(lookback=30, quantile=0.2, vol_target=0.2))
    dict(name="...", engine="carry", params=dict(entry=0.10, exit=0.03, slots=5))

``xsmom`` is cross-sectional momentum (baat.experiments.xsmom); ``carry`` is funding
carry (baat.experiments.carry), which also needs spot candles in reference
``<version>spot`` (or ``params["spot_version"]``).

scripts/compare_portfolios.py, scripts/gate.py and scripts/test_hypothesis.py all
run candidates through ``run_candidate`` so design, gate and test use identical
settings: 4h candles, coins start 210 days after their first candle, weekly
rebalancing, Binance USD-M costs, real funding where data/derivs has it.
"""

import runpy
from pathlib import Path

from ..backtest import PROFILES
from .portfolio import PortfolioResult, run_portfolio

SETTINGS = dict(tf="4h", warmup_days=210, rebalance="weekly", real_funding=True)


def load_candidates(path) -> tuple[list[dict], dict]:
    ns = runpy.run_path(str(path))
    cands = ns["CANDIDATES"]
    names = [c["name"] for c in cands]
    if len(set(names)) != len(names):
        raise ValueError("candidate names must be unique")
    return cands, ns.get("NEIGHBOURS", {})


def find_candidate(cands: list[dict], name: str) -> dict:
    exact = [c for c in cands if c["name"] == name]
    if exact:
        return exact[0]
    part = [c for c in cands if name.lower() in c["name"].lower()]
    if len(part) == 1:
        return part[0]
    raise SystemExit(f"candidate {name!r} " + ("is ambiguous: " + "; ".join(c["name"] for c in part)
                                               if part else "not found"))


def read_symbols_file(path) -> list[str]:
    return [line.split(",")[0].strip().upper() for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")]


def run_candidate(c: dict, symbols, version: str | None, split: str = "all", jobs: int = 1, costs=None,
                  permute_seed: int | None = None, start=None, end=None, **overrides) -> PortfolioResult:
    s = {**SETTINGS, **{k: v for k, v in overrides.items() if v is not None}}
    engine = c.get("engine", "portfolio")
    if engine == "xsmom":
        from .xsmom import run_xsmom
        return run_xsmom(symbols, version, costs=costs, start=start, end=end, permute_seed=permute_seed,
                         warmup_days=s["warmup_days"], progress=None,
                         **c.get("params", {}))
    if engine == "carry":
        if permute_seed is not None:
            raise NotImplementedError("the permutation test doesn't apply to carry: its return is the "
                                      "funding itself, not a prediction from price paths")
        from .carry import run_carry
        prm = dict(c.get("params", {}))
        spot = prm.pop("spot_version", None) or f"{version}spot"
        return run_carry(symbols, version, spot, costs=costs, start=start, end=end, jobs=jobs, progress=None,
                         warmup_days=s["warmup_days"], **prm)
    if engine != "portfolio":
        raise ValueError(f"unknown engine {engine!r}")
    if c.get("tf"):
        s["tf"] = c["tf"]
    return run_portfolio(symbols, c["components"], tf=s["tf"], version=version, split=split,
                         warmup_days=s["warmup_days"], start=start, end=end, jobs=jobs,
                         costs=costs or PROFILES["binance_usdm"], rebalance=s["rebalance"],
                         real_funding=s["real_funding"], overlay=c.get("overlay"), universe=c.get("universe"),
                         permute_seed=permute_seed, progress=None)
