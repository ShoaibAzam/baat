"""Test sets, the ledger of their uses, and the guard that keeps their data closed.

``experiments/test_sets.json`` defines each test set: its reference version,
coin universe, split, how many times it may be used and its significance
level. ``experiments/test_ledger.jsonl`` records every use (an "opened" line
written before the run, so a crashed run still counts, and a "result" line).

The bar rises with use: the k-th use of a test set needs a probabilistic
Sharpe (the probability that the true Sharpe is above zero) of at least
``1 - alpha / k``. With alpha 0.05: 0.95, then 0.975, 0.983, ... A sealed
vault has max_uses 1.

Guard: candles of a version that belongs to a test set (or whose manifest is
marked ``sealed``) only load while the environment variable ``BAAT_TEST_OPEN``
names that test set; scripts/test_hypothesis.py sets it for its own run. For
test sets with ``guard_symbols``, the coins' derivatives data is guarded the
same way. This is a guard against accidents and habits, not a lock.

Paths can be redirected with ``BAAT_TEST_SETS`` and ``BAAT_TEST_LEDGER`` (used by tests).
"""

import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OPEN_ENV = "BAAT_TEST_OPEN"


class SealedDataError(PermissionError):
    """Raised when sealed or ledger-counted test data is loaded outside a recorded test."""


def test_sets_path() -> Path:
    return Path(os.environ.get("BAAT_TEST_SETS", ROOT / "experiments" / "test_sets.json"))


def ledger_path() -> Path:
    return Path(os.environ.get("BAAT_TEST_LEDGER", ROOT / "experiments" / "test_ledger.jsonl"))


def load_test_sets(path: Path | None = None) -> dict:
    p = Path(path) if path else test_sets_path()
    if not p.exists():
        return {}
    return {k: v for k, v in json.loads(p.read_text(encoding="utf-8")).items() if not k.startswith("_")}


def ledger_entries(path: Path | None = None) -> list[dict]:
    p = Path(path) if path else ledger_path()
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def uses(test_set: str, entries: list[dict] | None = None) -> int:
    entries = ledger_entries() if entries is None else entries
    return sum(1 for e in entries if e.get("event") == "opened" and e.get("test_set") == test_set)


def next_use(test_set: str, sets: dict | None = None, entries: list[dict] | None = None) -> dict:
    """The next use of ``test_set``: {use, alpha, required_psr}. Raises if it is used up."""
    sets = load_test_sets() if sets is None else sets
    if test_set not in sets:
        raise KeyError(f"unknown test set {test_set!r}; defined: {sorted(sets)}")
    ts = sets[test_set]
    k = uses(test_set, entries) + 1
    if k > ts.get("max_uses", 1):
        raise SealedDataError(f"test set {test_set} is used up ({k - 1} of {ts.get('max_uses', 1)} uses)")
    alpha = ts.get("alpha", 0.05) / k
    return {"use": k, "alpha": alpha, "required_psr": 1 - alpha}


def _manifest_sealed(version: str) -> str | None:
    try:
        from ..data.reference import read_manifest
        return read_manifest(version).get("sealed") or None
    except (FileNotFoundError, ValueError, OSError):
        return None


def test_set_of_version(version: str, sets: dict | None = None) -> str | None:
    sets = load_test_sets() if sets is None else sets
    for name, ts in sets.items():
        if ts.get("version") == version or version in ts.get("extra_versions", []):
            return name
    return _manifest_sealed(version)


def check_version_open(version: str) -> None:
    """Raise ``SealedDataError`` if ``version`` belongs to a test set that isn't open now."""
    name = test_set_of_version(version)
    if name and os.environ.get(OPEN_ENV) != name:
        raise SealedDataError(
            f"Reference {version} is test set {name!r}: its candles only load inside a recorded test "
            f"(scripts/test_hypothesis.py). Design and explore on research data (v3) instead.")


def read_universe(path) -> list[str]:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    return [line.split(",")[0].strip().upper() for line in p.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")]


_SYMBOL_GUARD: dict | None = None


def _guarded_symbols() -> dict:
    global _SYMBOL_GUARD
    key = str(test_sets_path())
    if _SYMBOL_GUARD is None or _SYMBOL_GUARD.get("_key") != key:
        g = {"_key": key}
        for name, ts in load_test_sets().items():
            if ts.get("guard_symbols") and ts.get("universe"):
                try:
                    for s in read_universe(ts["universe"]):
                        g.setdefault(s, name)
                except FileNotFoundError:
                    pass
        _SYMBOL_GUARD = g
    return _SYMBOL_GUARD


def check_symbol_open(symbol: str) -> None:
    """Raise ``SealedDataError`` if ``symbol`` is a guarded test-set coin and that set isn't open."""
    name = _guarded_symbols().get(symbol)
    if name and os.environ.get(OPEN_ENV) != name:
        raise SealedDataError(f"{symbol} is a coin of test set {name!r}: its data only loads inside a recorded "
                              f"test (scripts/test_hypothesis.py).")


def git_state(path: Path) -> tuple[bool, str]:
    """(committed and unchanged, commit) for a file in the repository."""
    try:
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(path)], cwd=ROOT,
                                 capture_output=True, text=True, timeout=10).returncode == 0
        dirty = subprocess.run(["git", "status", "--porcelain", "--", str(path)], cwd=ROOT,
                               capture_output=True, text=True, timeout=10).stdout.strip()
        commit = subprocess.run(["git", "log", "-1", "--format=%h", "--", str(path)], cwd=ROOT,
                                capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return False, ""
    return tracked and not dirty, commit


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _append(entry: dict, path: Path | None = None) -> None:
    p = Path(path) if path else ledger_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def open_test(test_set: str, hypothesis: str, candidate: str, settings: dict | None = None,
              path: Path | None = None, resume: bool = False) -> dict:
    """Record that ``test_set`` is opened for ``hypothesis`` and return the entry (with use and alpha).

    Refuses a test set that is used up, or a hypothesis already tested on it. With ``resume``,
    re-runs a test whose earlier run crashed before recording any result (its "opened" entry has
    no "result"): a "resumed" line is added and the same use continues; nothing new is spent.
    """
    entries = ledger_entries(path)
    if resume:
        opened = [e for e in entries if e.get("event") == "opened" and e.get("test_set") == test_set
                  and e.get("hypothesis") == hypothesis]
        done = [e for e in entries if e.get("event") == "result" and e.get("test_set") == test_set
                and e.get("hypothesis") == hypothesis]
        if not opened:
            raise SealedDataError(f"nothing to resume: {hypothesis} was never opened on {test_set}")
        if done:
            raise SealedDataError(f"{hypothesis} already has a result on {test_set}; it can't be re-run")
        if opened[-1].get("candidate") != candidate:
            raise SealedDataError(f"the crashed run was for candidate {opened[-1].get('candidate')!r}, "
                                  f"not {candidate!r}")
        entry = {**opened[-1], "event": "resumed", "time": _now(), "settings": settings or {}}
        _append(entry, path)
        return entry
    for e in entries:
        if e.get("event") == "opened" and e.get("test_set") == test_set and e.get("hypothesis") == hypothesis:
            raise SealedDataError(f"{hypothesis} was already tested on {test_set} ({e.get('time')}); "
                                  f"a hypothesis gets one test per test set")
    nu = next_use(test_set, entries=entries)
    entry = {"event": "opened", "test_set": test_set, "use": nu["use"], "hypothesis": hypothesis,
             "candidate": candidate, "time": _now(), "alpha": nu["alpha"], "required_psr": nu["required_psr"],
             "settings": settings or {}}
    _append(entry, path)
    return entry


def record_result(test_set: str, use: int, hypothesis: str, passed: bool, stats: dict, checks: list,
                  path: Path | None = None) -> dict:
    entry = {"event": "result", "test_set": test_set, "use": use, "hypothesis": hypothesis, "time": _now(),
             "passed": bool(passed), "stats": stats, "checks": checks}
    _append(entry, path)
    return entry
