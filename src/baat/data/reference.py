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
