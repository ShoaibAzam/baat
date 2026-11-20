"""Command-line helpers in scripts/."""

import importlib.util
from pathlib import Path

import pytest


def load_script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"script_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_backtest_parse_params_handles_text_numbers_and_bools():
    bt = load_script("backtest")
    out = bt.parse_params(["family=flag", "k_atr=2.5", "entry=20", "only=falling wedge,ascending triangle",
                           "flag=true"])
    assert out == {"family": "flag", "k_atr": 2.5, "entry": 20,
                   "only": "falling wedge,ascending triangle", "flag": True}
    with pytest.raises(SystemExit):
        bt.parse_params(["nonsense"])


def test_text_files_are_always_read_and_written_as_utf8():
    """Windows defaults to cp1252, which can't store characters like → or ≥ (it crashed the galleries)."""
    import re
    root = Path(__file__).resolve().parents[1]
    offenders = []
    for path in list((root / "src").rglob("*.py")) + list((root / "scripts").glob("*.py")):
        for no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            text_io = re.search(r"\.(write_text|read_text)\(|\bopen\(", line)
            binary = re.search(r'["\'](rb|wb|ab)["\']', line) or "ZipFile" in line
            if text_io and not binary and "encoding" not in line:
                offenders.append(f"{path.relative_to(root)}:{no}: {line.strip()}")
    assert not offenders, "text I/O without encoding='utf-8':\n" + "\n".join(offenders)


def test_every_script_sets_up_the_console():
    root = Path(__file__).resolve().parents[1]
    missing = [p.name for p in (root / "scripts").glob("*.py")
               if "def main()" in p.read_text(encoding="utf-8") and "setup_console()" not in p.read_text(encoding="utf-8")]
    assert not missing, f"scripts without setup_console(): {missing}"


def test_shared_risk_args_apply_to_any_strategy():
    import argparse
    from baat.cli import add_risk_args, risk_from_args
    from baat.signals import LIBRARY
    p = argparse.ArgumentParser()
    add_risk_args(p)
    strat = LIBRARY["multi_pattern"]()
    risk = risk_from_args(p.parse_args(["--max-stop-pct", "0.01", "--stop-atr", "2"]), strat)
    assert risk.max_stop_pct == 0.01 and risk.stop_rule.mult == 2.0
    assert risk.take_profits == strat.default_risk.take_profits          # the rest of the preset is kept
    assert risk_from_args(p.parse_args([]), strat) == strat.default_risk
