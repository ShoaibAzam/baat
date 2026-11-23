"""The frozen reference dataset committed under ``data/reference/<version>/``.

Each version holds parquet files named ``<SYMBOL>-<timeframe>.parquet`` and a
``MANIFEST.json`` describing them (date range, rows, sha256, train/holdout
split). A version is written once and never modified; a new snapshot gets a
new version folder. ``verify_reference`` proves the files still match.
"""

import json
import os
from pathlib import Path

import pandas as pd

from .download import sha256_of

MANIFEST = "MANIFEST.json"
DEFAULT_VERSION = "v1"


def default_version() -> str:
    """Reference version used when none is given: ``$BAAT_REFERENCE_VERSION`` or v1.

    Set ``BAAT_REFERENCE_VERSION=v2`` once a v2 set is built to make every
    script use it without other changes.
    """
    return os.environ.get("BAAT_REFERENCE_VERSION", DEFAULT_VERSION)


def reference_dir(version: str | None = None, root: Path | None = None) -> Path:
    from .load import data_dir

    return (root or data_dir()) / "reference" / (version or default_version())


def read_manifest(version: str | None = None, root: Path | None = None) -> dict:
    version = version or default_version()
    path = reference_dir(version, root) / MANIFEST
    if not path.exists():
        raise FileNotFoundError(f"No reference manifest at {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def verify_reference(version: str | None = None, root: Path | None = None) -> None:
    """Raise if any reference file is missing or its sha256 has changed."""
    version = version or default_version()
    folder = reference_dir(version, root)
    manifest = read_manifest(version, root)
    bad = []
    for name, meta in manifest["files"].items():
        path = folder / name
        if not path.exists():
            bad.append(f"{name}: missing")
        elif sha256_of(path) != meta["sha256"]:
            bad.append(f"{name}: sha256 changed")
    if bad:
        raise ValueError(f"Reference data {version} does not match its manifest: {bad}")


def split_bounds(split: str, version: str | None = None, root: Path | None = None):
    """Return ``(start, end)`` timestamps (end exclusive) for a named split."""
    splits = read_manifest(version, root).get("splits", {})
    if split not in splits:
        raise ValueError(f"Unknown split {split!r}; manifest defines {list(splits)}")
    s = splits[split]
    return pd.Timestamp(s["start"]), pd.Timestamp(s["end"])


GITHUB_LIMIT_MB = 95   # GitHub rejects files over 100 MB


def _iso(ts: pd.Timestamp) -> str:
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


def write_reference(frames: dict, version: str, splits: dict, timeframes=("1m", "15m", "1h", "4h", "1d"),
                    base_timeframe: str = "1m", local_only: bool = False, allow_gaps: bool = False,
                    source: str = "", notes: str = "", extra_files: dict | None = None,
                    root: Path | None = None, log=print, sealed: str | None = None) -> dict:
    """Write a new, write-once reference set for one or more symbols.

    frames : {symbol: canonical candles on ``base_timeframe``}. Coarser
        timeframes are resampled from them (incomplete candles dropped).
    splits : {name: (start, end)} with end exclusive, e.g. train / holdout.
    local_only : keep parquet files out of git (a .gitignore is written)
        and commit only the manifest, whose checksums still pin the data.
    extra_files : {file name: DataFrame} saved alongside (e.g. funding rates).
    sealed : name of the test set this data is (e.g. "vaultA"); its candles then only load
        inside a recorded test (``baat.validation.ledger``).
    Returns the manifest.
    """
    from datetime import datetime, timezone

    from .resample import resample
    from .schema import timeframe_delta
    from .validate import find_gaps, validate_ohlcv

    out = reference_dir(version, root)
    if out.exists():
        raise FileExistsError(f"{out} already exists. Reference versions are write-once; pick a new version.")
    out.mkdir(parents=True)
    if local_only:
        (out / ".gitignore").write_text("*.parquet\n", encoding="utf-8")
    base_step = timeframe_delta(base_timeframe)
    files, columns, gaps = {}, set(), {}
    for symbol, base in frames.items():
        validate_ohlcv(base, base_timeframe, allow_gaps=allow_gaps)
        g = find_gaps(base, base_timeframe)
        if len(g):
            gaps[symbol] = {"count": int(len(g)), "missing_candles": int(g["missing"].sum()),
                            "largest_days": round(float(g["missing"].max() * base_step / pd.Timedelta("1D")), 2)}
        columns.update(base.columns)
        for tf in timeframes:
            if timeframe_delta(tf) < base_step:
                continue
            df = base if tf == base_timeframe else resample(base, tf)
            validate_ohlcv(df, tf, allow_gaps=True)
            name = f"{symbol}-{tf}.parquet"
            path = out / name
            df.to_parquet(path, compression="zstd")
            size = path.stat().st_size
            files[name] = {"symbol": symbol, "timeframe": tf, "rows": len(df),
                           "first_open": _iso(df.index.min()), "last_open": _iso(df.index.max()),
                           "bytes": size, "sha256": sha256_of(path)}
            log(f"  {name}: {len(df):,} rows, {size / 1e6:.2f} MB")
            if size / 1e6 > GITHUB_LIMIT_MB and not local_only:
                log(f"  WARNING: {name} is too large for GitHub; use local_only or drop this timeframe")
    for name, df in (extra_files or {}).items():
        path = out / name
        df.to_parquet(path, compression="zstd")
        files[name] = {"rows": len(df), "bytes": path.stat().st_size, "sha256": sha256_of(path)}
        log(f"  {name}: {len(df):,} rows")
    manifest = {
        "version": version,
        "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": source,
        "symbols": sorted(frames),
        "columns": sorted(columns),
        "base_timeframe": base_timeframe,
        "splits": {k: {"start": _iso(pd.Timestamp(a)), "end": _iso(pd.Timestamp(b))} for k, (a, b) in splits.items()},
        "gaps": gaps,
        "notes": notes or "Write-once. Tune on 'train'; touch 'holdout' only to evaluate a near-final strategy.",
        "local_only": bool(local_only),
        "files": files,
    }
    if sealed:
        manifest["sealed"] = sealed
    (out / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    log(f"Wrote {out / MANIFEST}")
    return manifest
