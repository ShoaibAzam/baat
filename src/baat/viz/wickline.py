"""Bundles for the Wickline charting app (wickline/ on the viz branch).

A bundle is one JSON file in ``output/wickline/`` holding everything Wickline needs to show a
baat run on its charts:

- ``bars``: candles per timeframe (``{"4h": [[time, open, high, low, close, volume], ...]}``,
  times in UTC seconds);
- ``patterns``: detections with their geometry (lines, curve, key points, neckline, stop,
  target), the timeframe they were found on and a ``card`` id (``<tf>-<pattern>-<signal time>``,
  the same id the HTML galleries use, so labels from either place line up);
- ``trades``: a backtest's trades (entry/exit time and price, stop, target, exit reason, R);
- ``signals``: the strategy's raw entry signals (before risk rules decide what's taken);
- ``zones``: nearest confluence zone above / below over time;
- ``indicators``: line series (e.g. EMAs) on a given timeframe;
- ``metrics`` and ``equity``: the backtest's summary and equity curve.

Build one with ``export_bundle`` or ``scripts/wickline_export.py``; Wickline lists the folder,
opens a bundle as the symbol ``BAAT:<name>`` and draws the rest on top. Labels made in Wickline
are saved by its server to ``experiments/labels/wickline/<name>.json`` (card id -> label).
"""

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

TF_SECONDS = {"1m": 60, "3m": 180, "5m": 300, "15m": 900, "30m": 1800, "1h": 3600, "2h": 7200,
              "4h": 14400, "6h": 21600, "8h": 28800, "12h": 43200, "1d": 86400}


def _ts(t) -> int:
    return int(pd.Timestamp(t).timestamp())


def _f(x, nd: int = 8):
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return round(v, nd) if math.isfinite(v) else None


def candles(df: pd.DataFrame) -> list:
    t = (df.index.as_unit("s").asi8).tolist()
    cols = [df[c].astype(float).tolist() for c in ("open", "high", "low", "close", "volume")]
    return [[a, *(_f(v) for v in row)] for a, *row in zip(t, *cols)]


def card_id(tf: str, pattern: str, signal_time) -> str:
    return f"{tf}-{pattern}-{pd.Timestamp(signal_time).strftime('%Y%m%dT%H%M')}"


def patterns_json(patterns: pd.DataFrame | None, frame: pd.DataFrame | None, tf: str) -> list:
    if patterns is None or not len(patterns) or frame is None:
        return []
    idx = frame.index
    t = lambda p: _ts(idx[min(max(int(p), 0), len(idx) - 1)])
    out = []
    for k, ev in enumerate(patterns.itertuples()):
        sig = idx[min(max(int(ev.signal_pos), 0), len(idx) - 1)]
        out.append({
            "id": f"p{k}", "card": card_id(tf, ev.pattern, sig), "name": ev.pattern, "tf": tf,
            "dir": int(ev.direction), "signal": t(ev.signal_pos), "start": t(ev.start_pos),
            "lines": [[[t(a), _f(u)], [t(b), _f(v)]] for (a, u), (b, v) in (getattr(ev, "lines", None) or [])],
            "curve": [[t(p), _f(v)] for p, v in (getattr(ev, "curve", None) or [])],
            "points": [[t(p), _f(v)] for p, v in (getattr(ev, "points", None) or [])],
            "neckline": _f(getattr(ev, "neckline", None)), "stop": _f(getattr(ev, "stop_level", None)),
            "target": _f(getattr(ev, "target_level", None)),
        })
    return out


def trades_json(trades: pd.DataFrame | None) -> list:
    if trades is None or not len(trades):
        return []
    out = []
    for k, tr in enumerate(trades.itertuples()):
        out.append({
            "id": f"t{k + 1}", "side": tr.side, "entry_t": _ts(tr.entry_time), "entry": _f(tr.entry_price),
            "exit_t": _ts(tr.exit_time), "exit": _f(tr.exit_price), "stop": _f(getattr(tr, "initial_stop", None)),
            "final_stop": _f(getattr(tr, "stop", None)), "target": _f(getattr(tr, "target", None)),
            "reason": str(getattr(tr, "exit_reason", "")), "r": _f(getattr(tr, "r", None), 3),
            "pnl": _f(getattr(tr, "pnl", None), 2),
        })
    return out


def signals_json(signals: pd.DataFrame | None) -> list:
    """Raw entry signals (long_entry / short_entry columns) as [time, +1/-1]."""
    if signals is None or not len(signals):
        return []
    out = []
    for col, side in (("long_entry", 1), ("short_entry", -1)):
        if col in signals:
            s = signals[col].fillna(False).astype(bool)
            out += [[_ts(t), side] for t in s.index[s.to_numpy()]]
    return sorted(out)


def zones_json(zones: pd.DataFrame | None, tf: str) -> dict | None:
    if zones is None or not len(zones):
        return None
    zt = (zones.index.as_unit("s").asi8).tolist()
    return {"tf": tf,
            "above": [[a, _f(v)] for a, v in zip(zt, zones["zone_above_1"]) if _f(v) is not None],
            "below": [[a, _f(v)] for a, v in zip(zt, zones["zone_below_1"]) if _f(v) is not None]}


def line_json(series: pd.Series, name: str, tf: str, color: str = "#f0b90b") -> dict:
    s = series.dropna()
    return {"name": name, "tf": tf, "color": color,
            "points": [[a, _f(v)] for a, v in zip((s.index.as_unit("s").asi8).tolist(), s.tolist())]}


def metrics_json(metrics: dict | None) -> dict:
    out = {}
    for k, v in (metrics or {}).items():
        if isinstance(v, (int, float, np.integer, np.floating)) and math.isfinite(float(v)):
            out[k] = float(v)
    return out


def export_bundle(name: str, frames: dict, out_dir: Path, title: str = "", symbol: str = "",
                  patterns: pd.DataFrame | None = None, pattern_frame: pd.DataFrame | None = None,
                  pattern_tf: str = "", trades: pd.DataFrame | None = None, signals: pd.DataFrame | None = None,
                  signals_tf: str = "", zones: pd.DataFrame | None = None, zones_tf: str = "",
                  indicators: list | None = None, metrics: dict | None = None, equity: pd.Series | None = None,
                  info: dict | None = None) -> Path:
    """Write ``<out_dir>/<name>.json`` and return its path. ``name``: letters, digits, '.', '_', '-'."""
    import re
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,120}", name):
        raise ValueError(f"bundle name {name!r}: use letters, digits, '.', '_' or '-' only")
    eq = []
    if equity is not None and len(equity):
        e = equity.resample("1D").last().dropna()
        eq = [[a, _f(v, 2)] for a, v in zip((e.index.as_unit("s").asi8).tolist(), e.tolist())]
    bundle = {
        "format": 1, "name": name, "title": title or name, "symbol": symbol,
        "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "info": info or {},
        "tfs": [tf for tf in TF_SECONDS if tf in frames],
        "bars": {tf: candles(df) for tf, df in frames.items()},
        "patterns": patterns_json(patterns, pattern_frame, pattern_tf), "pattern_tf": pattern_tf,
        "trades": trades_json(trades), "signals": signals_json(signals), "signals_tf": signals_tf,
        "zones": zones_json(zones, zones_tf), "indicators": indicators or [],
        "metrics": metrics_json(metrics), "equity": eq,
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.json"
    path.write_text(json.dumps(bundle, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    return path
