import json
import math
import os
import subprocess
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from baat.data import load_ohlcv
from baat.data.load import btc_daily_close
from baat.data.reference import write_reference
from baat.experiments.portfolio import liquidity_mask, portfolio_trials, log_portfolio_trial, run_portfolio
from baat.signals import LIBRARY
from baat.validation import (
    SealedDataError, check_version_open, cpcv_selection, cpcv_splits, evaluate_criteria, parse_criteria,
    pbo, permute_candles,
)
from baat.validation import ledger as L
from tests.conftest import make_candles

ROOT = Path(__file__).resolve().parents[1]


# --- PBO / CPCV ------------------------------------------------------------------------

def _days(n):
    return pd.date_range("2021-01-01", periods=n, freq="D", tz="UTC")


def test_pbo_is_high_for_noise_and_low_for_a_real_edge():
    rng = np.random.default_rng(0)
    noise = pd.DataFrame(rng.normal(0, 0.01, (1600, 10)), index=_days(1600))
    assert 0.25 < pbo(noise, 8)["pbo"] < 0.8
    edge = noise.copy()
    edge[0] = rng.normal(0.003, 0.01, 1600)          # consistently better everywhere
    r = pbo(edge, 8)
    assert r["pbo"] < 0.05 and r["cuts"] == math.comb(8, 4) and r["oos_sharpe_of_best_median"] > 2
    with pytest.raises(ValueError):
        pbo(noise[[0]], 8)


def test_cpcv_splits_cover_all_combinations_and_purge():
    splits = list(cpcv_splits(800, 8, 2, purge=10))
    assert len(splits) == math.comb(8, 2)
    for tr, te, groups in splits:
        assert not set(tr) & set(te)
        for g in groups:
            lo, hi = g * 100, g * 100 + 99
            assert not any((lo - 10 <= i < lo) or (hi < i <= hi + 10) for i in tr)
    cv = cpcv_selection(pd.DataFrame(np.random.default_rng(1).normal(0, 0.01, (800, 3)), index=_days(800),
                                     columns=["a", "b", "c"]), pick="b")
    assert len(cv) == 28 and {"selected", "test_sharpe", "pick_test_sharpe"} <= set(cv.columns)


# --- permutation -----------------------------------------------------------------------

def test_permuted_candles_keep_shapes_and_ends_but_lose_order():
    df = make_candles(n=2000, freq="1h", seed=3)
    df["close"] = df["close"] + np.linspace(0, 80, len(df))            # a strong trend
    df["open"] = np.r_[df["close"].iloc[0], df["close"].iloc[:-1]]
    df["high"] = df[["open", "close"]].max(axis=1) + 0.2
    df["low"] = df[["open", "close"]].min(axis=1) - 0.2
    p = permute_candles(df, 7)
    assert p.index.equals(df.index)
    assert p["close"].iloc[-1] == pytest.approx(df["close"].iloc[-1]) and p["close"].iloc[0] == pytest.approx(df["close"].iloc[0])
    assert (p["high"] >= p[["open", "close"]].max(axis=1) - 1e-9).all()
    assert (p["low"] <= p[["open", "close"]].min(axis=1) + 1e-9).all()
    body = lambda d: np.sort(np.log(d["close"] / d["open"]).to_numpy()[1:])
    np.testing.assert_allclose(body(p), body(df))
    assert not np.allclose(p["close"], df["close"])
    assert not np.allclose(permute_candles(df, 8)["close"], p["close"])
    # the trend's path is gone: the shuffled path wanders away from the straight line
    assert np.abs(p["close"] - df["close"]).max() > 1


# --- criteria --------------------------------------------------------------------------

def test_criteria_parse_and_evaluate():
    text = "x\n```criteria\nmin_sharpe: 0.7\nmax_drawdown: -0.30  # note\ncalmar_above_hold: true\n```\n"
    c = parse_criteria(text)
    assert c == {"min_sharpe": 0.7, "max_drawdown": -0.3, "calmar_above_hold": True}
    ok = evaluate_criteria(c, {"sharpe": 0.9, "max_dd": -0.2, "calmar": 1.0, "hold_calmar": 0.2})
    assert all(r["passed"] for r in ok)
    bad = evaluate_criteria(c, {"sharpe": 0.5, "max_dd": -0.4, "calmar": 0.1, "hold_calmar": 0.2})
    assert not any(r["passed"] for r in bad)
    with pytest.raises(ValueError):
        parse_criteria("no block")
    with pytest.raises(ValueError):
        parse_criteria("```criteria\nmin_luck: 1\n```")


# --- ledger and guard ------------------------------------------------------------------

@pytest.fixture
def testsets(tmp_path, monkeypatch):
    uni = tmp_path / "uni.txt"
    uni.write_text("# test\nAAAUSDT\nBBBUSDT,2021-01-01\n", encoding="utf-8")
    sets = {"_about": "x",
            "reuse": {"kind": "reusable", "version": "vr", "universe": str(uni), "split": "all",
                      "max_uses": 3, "alpha": 0.05, "guard_symbols": True},
            "vault": {"kind": "sealed", "version": "vv", "universe": str(uni), "split": "all", "max_uses": 1,
                      "alpha": 0.05}}
    (tmp_path / "sets.json").write_text(json.dumps(sets), encoding="utf-8")
    monkeypatch.setenv("BAAT_TEST_SETS", str(tmp_path / "sets.json"))
    monkeypatch.setenv("BAAT_TEST_LEDGER", str(tmp_path / "ledger.jsonl"))
    monkeypatch.delenv("BAAT_TEST_OPEN", raising=False)
    return tmp_path


def test_ledger_bar_rises_and_uses_run_out(testsets):
    assert L.next_use("reuse") == {"use": 1, "alpha": 0.05, "required_psr": 0.95}
    e = L.open_test("reuse", "H9.md", "cand")
    assert e["use"] == 1
    with pytest.raises(SealedDataError):
        L.open_test("reuse", "H9.md", "cand")                 # one test per hypothesis per set
    L.open_test("reuse", "H10.md", "cand")
    assert L.next_use("reuse")["required_psr"] == pytest.approx(1 - 0.05 / 3)
    L.open_test("reuse", "H11.md", "cand")
    with pytest.raises(SealedDataError):
        L.next_use("reuse")
    L.open_test("vault", "H10.md", "cand")
    with pytest.raises(SealedDataError):
        L.open_test("vault", "H11.md", "cand")
    L.record_result("vault", 1, "H10.md", False, {"sharpe": 0.1}, [])
    assert [x["event"] for x in L.ledger_entries()][-1] == "result"


def test_guard_blocks_test_set_data_outside_a_test(testsets, monkeypatch):
    frames = {"AAAUSDT": make_candles(n=24 * 30, freq="1h", seed=1, start="2021-01-01")}
    for v in ("vr", "vs"):
        write_reference(frames, v, {"all": ("2021-01-01", "2021-02-01")}, timeframes=("1h",), base_timeframe="1h",
                        local_only=True, root=testsets, log=lambda *_: None, sealed="other" if v == "vs" else None)
    monkeypatch.setenv("BAAT_DATA_DIR", str(testsets))
    with pytest.raises(SealedDataError):
        load_ohlcv("AAAUSDT", "1h", version="vr")
    with pytest.raises(SealedDataError):                 # sealed in its manifest
        load_ohlcv("AAAUSDT", "1h", version="vs")
    monkeypatch.setenv("BAAT_TEST_OPEN", "reuse")
    assert len(load_ohlcv("AAAUSDT", "1h", version="vr")) == 24 * 30
    assert load_ohlcv("AAAUSDT", "1h", version="vr").attrs["symbol"] == "AAAUSDT"
    with pytest.raises(SealedDataError):
        check_version_open("vs")
    monkeypatch.setenv("BAAT_TEST_OPEN", "other")
    check_version_open("vs")


def test_guard_covers_derivatives_of_test_coins(testsets, monkeypatch):
    from baat.data import derivs
    monkeypatch.setenv("BAAT_DATA_DIR", str(testsets))
    with pytest.raises(SealedDataError):
        derivs.load_funding("AAAUSDT")
    with pytest.raises(FileNotFoundError):              # not a test coin: just missing
        derivs.load_funding("ZZZUSDT")
    monkeypatch.setenv("BAAT_TEST_OPEN", "reuse")
    with pytest.raises(FileNotFoundError):
        derivs.load_funding("AAAUSDT")


def test_btc_falls_back_to_v3_for_sets_without_btc(tmp_path, monkeypatch):
    btc = make_candles(n=24 * 40, freq="1h", seed=2, start="2021-01-01")
    write_reference({"BTCUSDT": btc}, "v3", {"all": ("2021-01-01", "2021-03-01")}, timeframes=("1h", "1d"),
                    base_timeframe="1h", local_only=True, root=tmp_path, log=lambda *_: None)
    write_reference({"XUSDT": btc}, "vx", {"all": ("2021-01-01", "2021-03-01")}, timeframes=("1h", "1d"),
                    base_timeframe="1h", local_only=True, root=tmp_path, log=lambda *_: None)
    monkeypatch.setenv("BAAT_DATA_DIR", str(tmp_path))
    pd.testing.assert_series_equal(btc_daily_close("vx"), load_ohlcv("BTCUSDT", "1d", version="v3")["close"])


# --- portfolio additions ---------------------------------------------------------------

def test_liquidity_mask_uses_only_past_volume():
    days = _days(120)
    dv = pd.DataFrame({"A": 100.0, "B": 50.0, "C": 10.0}, index=days)
    dv.loc[days[59]:, "C"] = 1000.0          # C becomes the most traded from the last day of February
    active = pd.DataFrame(True, index=days, columns=["A", "B", "C"])
    m = liquidity_mask(dv, active, top=2, lookback_days=10)
    assert m.sum(axis=1).max() == 2
    march1 = pd.Timestamp("2021-03-01", tz="UTC")
    # chosen on Mar 1 from volume up to Feb 28: one day of C's jump in a 10-day average isn't enough
    assert not m.loc[march1, "C"]
    assert m.loc[pd.Timestamp("2021-03-31", tz="UTC"), ["A", "B"]].all()
    assert m.loc[pd.Timestamp("2021-04-01", tz="UTC"), "C"]     # April: chosen
    inactive = active.copy()
    inactive["A"] = False
    assert not liquidity_mask(dv, inactive, top=2, lookback_days=10)["A"].any()


@pytest.fixture(scope="module")
def refset(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    frames = {s: make_candles(n=24 * 400, freq="1h", seed=i + 70, start="2021-01-01")
              for i, s in enumerate(["BTCUSDT", "AAAUSDT", "BBBUSDT", "CCCUSDT"])}
    frames["BBBUSDT"]["volume"] *= 20
    write_reference(frames, "vq", {"all": ("2021-01-01", "2022-02-05")}, timeframes=("1h", "4h", "1d"),
                    base_timeframe="1h", local_only=True, root=root, log=lambda *_: None)
    return root


def test_portfolio_universe_and_permutation(refset, monkeypatch):
    monkeypatch.setenv("BAAT_DATA_DIR", str(refset))
    syms = ["BTCUSDT", "AAAUSDT", "BBBUSDT", "CCCUSDT"]
    kw = dict(tf="4h", version="vq", split="all", warmup_days=40, progress=None)
    base = run_portfolio(syms, LIBRARY["trend_finalist"], {"system": "ema100"}, **kw)
    top = run_portfolio(syms, LIBRARY["trend_finalist"], {"system": "ema100"}, universe=dict(top=2), **kw)
    assert top.active.max() == 2 and top.universe is not None and top.stats["universe"]["top"] == 2
    assert top.universe["BBBUSDT"].iloc[-1]                     # the high-volume coin is always in
    perm = run_portfolio(syms, LIBRARY["trend_finalist"], {"system": "ema100"}, permute_seed=1, **kw)
    assert not np.allclose(perm.portfolio.to_numpy(), base.portfolio.reindex(perm.portfolio.index).to_numpy())


def test_portfolio_trial_log_counts(tmp_path):
    log = tmp_path / "p.jsonl"
    d = pd.Series(np.random.default_rng(0).normal(0.001, 0.01, 300), index=_days(300))
    log_portfolio_trial("a", ["X", "Y"], "v3", "all", d, path=log)
    log_portfolio_trial("b", ["Y", "X"], "v3", "all", d, path=log)
    log_portfolio_trial("c", ["X"], "v3", "all", d, path=log)
    with open(log, "a") as f:
        f.write(json.dumps({"universe": __import__("baat.experiments.portfolio", fromlist=["x"]).universe_key(["X", "Y"]),
                            "version": "v3", "split": "all", "count": 5}) + "\n")
    n, srs = portfolio_trials(["X", "Y"], "v3", "all", path=log)
    assert n == 7 and len(srs) == 2


# --- scripts ---------------------------------------------------------------------------

CANDS = '''
from baat.signals import LIBRARY
F = LIBRARY["trend_finalist"]
CANDIDATES = [dict(name="ema100", components=[(F, {"system": "ema100"})]),
              dict(name="ema150", components=[(F, {"system": "ema150"})]),
              dict(name="ema200", components=[(F, {"system": "ema200"})])]
NEIGHBOURS = {"ema150": ["ema100", "ema200"]}
'''


def test_gate_and_test_hypothesis_scripts(refset, tmp_path):
    cands = tmp_path / "cands.py"
    cands.write_text(CANDS, encoding="utf-8")
    uni = tmp_path / "uni.txt"
    uni.write_text("BTCUSDT\nAAAUSDT\nBBBUSDT\nCCCUSDT\n", encoding="utf-8")
    sets = {"t": {"kind": "sealed", "version": "vq", "universe": str(uni), "split": "all", "max_uses": 1,
                  "alpha": 0.05}}
    (tmp_path / "sets.json").write_text(json.dumps(sets), encoding="utf-8")
    env = {**os.environ, "BAAT_DATA_DIR": str(refset), "BAAT_PORTFOLIO_LOG": str(tmp_path / "p.jsonl"),
           "BAAT_TEST_SETS": str(tmp_path / "sets.json"), "BAAT_TEST_LEDGER": str(tmp_path / "ledger.jsonl")}
    env.pop("BAAT_TEST_OPEN", None)
    # the gate needs a design set that isn't a test set: use a separate sets file without vq
    genv = {**env, "BAAT_TEST_SETS": str(tmp_path / "none.json")}
    g = subprocess.run([sys.executable, "scripts/gate.py", str(cands), "--pick", "ema150", "--version", "vq",
                        "--symbols-file", str(uni), "--permutations", "2", "--pbo-groups", "4",
                        "--out", str(tmp_path / "gate")], capture_output=True, text=True, env=genv, cwd=ROOT)
    assert g.returncode == 0, g.stderr
    assert "Overfitting (PBO)" in g.stdout and "Permutation test" in g.stdout and "Verdict" in g.stdout
    assert len((tmp_path / "p.jsonl").read_text().splitlines()) == 3
    hyp = tmp_path / "H9.md"
    hyp.write_text("# H9\n```criteria\nmin_sharpe: -99\n```\n", encoding="utf-8")
    t = subprocess.run([sys.executable, "scripts/test_hypothesis.py", "--hypothesis", str(hyp), "--test-set", "t",
                        "--candidates", str(cands), "--pick", "ema150", "--yes", "--allow-uncommitted"],
                       capture_output=True, text=True, env=env, cwd=ROOT)
    assert t.returncode in (0, 1), t.stderr
    assert "Result (copy into the hypothesis file)" in t.stdout
    events = [json.loads(x)["event"] for x in (tmp_path / "ledger.jsonl").read_text().splitlines()]
    assert events == ["opened", "result"]
    again = subprocess.run([sys.executable, "scripts/test_hypothesis.py", "--hypothesis", str(hyp), "--test-set",
                            "t", "--candidates", str(cands), "--pick", "ema150", "--yes", "--allow-uncommitted"],
                           capture_output=True, text=True, env=env, cwd=ROOT)
    assert again.returncode != 0 and "used up" in (again.stderr + again.stdout)
    # outside the test the set's data stays closed
    closed = subprocess.run([sys.executable, "-c", "from baat.data import load_ohlcv; load_ohlcv('AAAUSDT','4h',version='vq')"],
                            capture_output=True, text=True, env=env, cwd=ROOT)
    assert closed.returncode != 0 and "SealedDataError" in closed.stderr


def test_project_test_sets_and_universes_are_consistent():
    sets = L.load_test_sets(ROOT / "experiments" / "test_sets.json")
    assert {"v4", "vaultA", "vaultB1", "vaultB4"} <= set(sets)
    research = set(L.read_universe("experiments/universes/research_v3.txt"))
    fresh = set(L.read_universe("experiments/universes/fresh_v4.txt"))
    batches = [set(L.read_universe(f"experiments/universes/vault_b{i}.txt")) for i in range(1, 5)]
    for a, b in combinations(batches, 2):
        assert not a & b
    for b in batches:
        assert not b & (research | fresh) and len(b) == 86
    assert "BTCUSDT" in L.read_universe("experiments/universes/vault_a.txt")


def test_resume_only_after_a_crash_without_result(testsets):
    e = L.open_test("vault", "H20.md", "cand")
    r = L.open_test("vault", "H20.md", "cand", resume=True)           # crashed: no result yet
    assert r["event"] == "resumed" and r["use"] == e["use"] and L.uses("vault") == 1
    with pytest.raises(SealedDataError):
        L.open_test("vault", "H20.md", "other", resume=True)          # must be the same candidate
    L.record_result("vault", 1, "H20.md", True, {}, [])
    with pytest.raises(SealedDataError):
        L.open_test("vault", "H20.md", "cand", resume=True)           # has a result: final
    with pytest.raises(SealedDataError):
        L.open_test("reuse", "H21.md", "cand", resume=True)           # never opened


def test_portfolio_uses_flat_funding_for_coins_of_another_closed_test_set(testsets, monkeypatch):
    from baat.experiments.portfolio import coin_returns
    frames = {"AAAUSDT": make_candles(n=24 * 300, freq="1h", seed=5, start="2021-01-01")}
    write_reference(frames, "vfree", {"all": ("2021-01-01", "2022-01-01")}, timeframes=("1h", "4h", "1d"),
                    base_timeframe="1h", local_only=True, root=testsets, log=lambda *_: None)
    monkeypatch.setenv("BAAT_DATA_DIR", str(testsets))
    (testsets / "derivs").mkdir(exist_ok=True)
    t = pd.date_range("2021-01-01", periods=10, freq="8h", tz="UTC")
    pd.DataFrame({"funding_rate": 0.001}, index=t.rename("time")).to_parquet(testsets / "derivs" / "AAAUSDT_funding.parquet")
    # AAAUSDT is a guarded coin of test set "reuse"; a run on another data set must not open it
    out = coin_returns("AAAUSDT", LIBRARY["trend_finalist"], {"system": "ema100"}, "4h", "vfree", "all", None,
                       "binance_usdm", 200, 40, None, None, real_funding=True)
    assert "skip" not in out and out["real_funding"] is False
