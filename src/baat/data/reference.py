"""The frozen reference dataset committed under ``data/reference/<version>/``.

Each version holds parquet files named ``<SYMBOL>-<timeframe>.parquet`` and a
``MANIFEST.json`` describing them (date range, rows, sha256, train/holdout
split). A version is written once and never modified; a new snapshot gets a
new version folder. ``verify_reference`` proves the files still match.
"""

import json
from pathlib import Path

import pandas as pd

from .download import sha256_of

MANIFEST = "MANIFEST.json"
DEFAULT_VERSION = "v1"


def reference_dir(version: str = DEFAULT_VERSION, root: Path | None = None) -> Path:
    from .load import data_dir

    return (root or data_dir()) / "reference" / version


def read_manifest(version: str = DEFAULT_VERSION, root: Path | None = None) -> dict:
    path = reference_dir(version, root) / MANIFEST
    if not path.exists():
        raise FileNotFoundError(f"No reference manifest at {path}")
    return json.loads(path.read_text())


def verify_reference(version: str = DEFAULT_VERSION, root: Path | None = None) -> None:
    """Raise if any reference file is missing or its sha256 has changed."""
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


def split_bounds(split: str, version: str = DEFAULT_VERSION, root: Path | None = None):
    """Return ``(start, end)`` timestamps (end exclusive) for a named split."""
    splits = read_manifest(version, root).get("splits", {})
    if split not in splits:
        raise ValueError(f"Unknown split {split!r}; manifest defines {list(splits)}")
    s = splits[split]
    return pd.Timestamp(s["start"]), pd.Timestamp(s["end"])
