"""Guards the committed reference dataset against accidental changes."""

import os

import pytest

from baat.data import load_ohlcv, read_manifest, validate_ohlcv, verify_reference
from baat.data.reference import reference_dir

pytestmark = pytest.mark.skipif(
    "BAAT_DATA_DIR" in os.environ or not (reference_dir("v1") / "MANIFEST.json").exists(),
    reason="reference dataset v1 not present",
)


def test_reference_v1_matches_manifest():
    verify_reference("v1")


@pytest.mark.parametrize("tf", ["1h", "4h", "1d"])
def test_reference_v1_is_valid(tf):
    df = load_ohlcv("BTCUSDT", tf)
    validate_ohlcv(df, tf)
    meta = read_manifest("v1")["files"][f"BTCUSDT-{tf}.parquet"]
    assert len(df) == meta["rows"]


def test_reference_v1_splits_do_not_overlap():
    train = load_ohlcv("BTCUSDT", "1d", split="train")
    hold = load_ohlcv("BTCUSDT", "1d", split="holdout")
    assert train.index.max() < hold.index.min()
    assert len(train) + len(hold) == len(load_ohlcv("BTCUSDT", "1d"))
