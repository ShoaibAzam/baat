import json

import pandas as pd
import pytest

from baat.viz.wickline import card_id, export_bundle
from tests.conftest import make_candles


def test_bundle_has_bars_patterns_trades_and_is_valid_json(tmp_path):
    df = make_candles(n=200, freq="1h", start="2024-01-01")
    pats = pd.DataFrame([{"pattern": "double top", "direction": -1, "signal_pos": 50, "start_pos": 20,
                          "lines": [((20, 101.0), (50, 101.0))], "curve": None, "points": [(20, 105.0), (35, 101.0)],
                          "neckline": 101.0, "stop_level": 106.0, "target_level": 96.0}])
    trades = pd.DataFrame([{"side": "short", "entry_time": df.index[51], "entry_price": 100.5, "exit_time": df.index[60],
                            "exit_price": 99.0, "initial_stop": 106.0, "stop": 106.0, "target": None, "exit_reason": "signal",
                            "r": 0.27, "pnl": 12.0}])
    path = export_bundle("test-bundle", {"1h": df, "4h": df.resample("4h").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})}, tmp_path,
        patterns=pats, pattern_frame=df, pattern_tf="1h", trades=trades, metrics={"trades": 1, "sharpe": float("nan")})
    b = json.loads(path.read_text(encoding="utf-8"))
    assert b["tfs"] == ["1h", "4h"] and len(b["bars"]["1h"]) == 200
    p = b["patterns"][0]
    assert p["card"] == card_id("1h", "double top", df.index[50]) and p["signal"] == int(df.index[50].timestamp())
    assert p["stop"] == 106.0 and p["lines"][0][0][1] == 101.0
    assert b["trades"][0]["id"] == "t1" and b["trades"][0]["target"] is None
    assert b["metrics"] == {"trades": 1.0}                     # NaN dropped, file stays valid JSON


def test_bundle_names_are_restricted(tmp_path):
    with pytest.raises(ValueError):
        export_bundle("../evil", {"1h": make_candles(n=10, freq="1h")}, tmp_path)


def test_script_runs_without_a_date_window(tmp_path):
    """No --start/--end exports the whole split (this used to crash)."""
    import subprocess
    import sys
    from pathlib import Path
    script = Path(__file__).resolve().parents[1] / "scripts" / "wickline_export.py"
    r = subprocess.run([sys.executable, str(script), "--strategy", "donchian_breakout", "--tf", "4h",
                        "--tfs", "1d,4h", "--name", "nowindow", "--out", str(tmp_path)],
                       capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr[-500:]
    b = json.loads((tmp_path / "nowindow.json").read_text(encoding="utf-8"))
    assert b["bars"]["4h"] and b["metrics"]
