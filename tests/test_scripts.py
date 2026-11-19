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
