import hashlib
import io
import json
import zipfile

import pandas as pd
import pytest

from baat.data import (
    DataValidationError, find_gaps, load_ohlcv, read_kline_file, resample,
    validate_ohlcv, verify_reference,
)
import requests

from baat.data.download import download_month, explain_download_error, month_range
from baat.data.reference import split_bounds
from tests.conftest import make_candles

ROW_US = "1738368000000000,102429.56,102431.38,102333.00,102333.01,13.95,1738368059999999,1428274.95,3208,2.41,247693.80,0"
ROW_US2 = "1738368060000000,102333.01,102360.02,102328.29,102340.67,6.13,1738368119999999,628315.57,1939,3.99,408551.32,0"
ROW_MS = "1609459200000,28923.63,28961.66,28913.12,28961.66,27.45,1609459259999,794382.0,1292,16.77,485390.8,0"


# --- binance parsing ---------------------------------------------------------

def test_read_microsecond_csv(tmp_path):
    p = tmp_path / "k.csv"
    p.write_text(f"{ROW_US}\n{ROW_US2}\n")
    df = read_kline_file(p)
    assert df.index[0] == pd.Timestamp("2025-02-01", tz="UTC")
    assert list(df.columns)[:5] == ["open", "high", "low", "close", "volume"]
    assert df["trades"].dtype == "int64"
    assert len(df) == 2


def test_read_millisecond_csv_with_header(tmp_path):
    p = tmp_path / "k.csv"
    p.write_text("open_time,open,high,low,close,volume,close_time,quote_volume,count,"
                 "taker_buy_volume,taker_buy_quote_volume,ignore\n" + ROW_MS + "\n")
    df = read_kline_file(p)
    assert df.index[0] == pd.Timestamp("2021-01-01", tz="UTC")


def test_read_zip(tmp_path):
    p = tmp_path / "k.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("k.csv", f"{ROW_US}\n")
    assert len(read_kline_file(p)) == 1


# --- validation -----------------------------------------------------------------

def test_validate_good(candles):
    validate_ohlcv(candles, "1m")


def test_validate_detects_gap(candles):
    gappy = candles.drop(candles.index[100:105])
    with pytest.raises(DataValidationError, match="gaps"):
        validate_ohlcv(gappy, "1m")
    validate_ohlcv(gappy, "1m", allow_gaps=True)
    gaps = find_gaps(gappy, "1m")
    assert len(gaps) == 1 and gaps["missing"].iloc[0] == 5


def test_validate_detects_bad_high(candles):
    bad = candles.copy()
    bad.iloc[3, bad.columns.get_loc("high")] = bad["low"].iloc[3] - 1
    with pytest.raises(DataValidationError, match="high"):
        validate_ohlcv(bad)


def test_validate_requires_utc(candles):
    with pytest.raises(DataValidationError, match="UTC"):
        validate_ohlcv(candles.tz_convert(None))


# --- resampling -------------------------------------------------------------

def test_resample_aggregates(candles):
    h = resample(candles, "1h")
    assert len(h) == 10  # 600 minutes, aligned to the hour
    first = candles.iloc[:60]
    row = h.iloc[0]
    assert row["open"] == first["open"].iloc[0]
    assert row["close"] == first["close"].iloc[-1]
    assert row["high"] == first["high"].max()
    assert row["low"] == first["low"].min()
    assert row["volume"] == pytest.approx(first["volume"].sum())
    assert row["trades"] == first["trades"].sum()
    validate_ohlcv(h, "1h")


def test_resample_drops_partial_bins(candles):
    h = resample(candles.iloc[30:], "1h")  # first hour incomplete
    assert h.index[0] == pd.Timestamp("2025-03-01 01:00", tz="UTC")
    gappy = candles.drop(candles.index[200:201])  # hour 3 is missing a minute
    assert pd.Timestamp("2025-03-01 03:00", tz="UTC") not in resample(gappy, "1h").index


def test_resample_rejects_finer_target(candles):
    with pytest.raises(ValueError):
        resample(resample(candles, "1h"), "15m")


# --- download ---------------------------------------------------------------

class FakeResponse:
    def __init__(self, content):
        self.content = content

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size):
        yield self.content

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass


class FakeSession:
    def __init__(self, payload, checksum=None):
        self.payload = payload
        self.checksum = checksum or hashlib.sha256(payload).hexdigest()
        self.calls = []

    def get(self, url, **kw):
        self.calls.append(url)
        if url.endswith(".CHECKSUM"):
            return FakeResponse(f"{self.checksum}  file.zip\n".encode())
        return FakeResponse(self.payload)


def test_download_once_then_skip(tmp_path):
    s = FakeSession(b"zipbytes")
    p = download_month("BTCUSDT", "1m", "2025-02", dest=tmp_path, session=s)
    assert p.name == "BTCUSDT-1m-2025-02.zip" and p.read_bytes() == b"zipbytes"
    assert s.calls[1].endswith("/BTCUSDT/1m/BTCUSDT-1m-2025-02.zip")
    download_month("BTCUSDT", "1m", "2025-02", dest=tmp_path, session=s)
    assert len(s.calls) == 2  # second run made no requests


def test_download_checksum_mismatch(tmp_path):
    s = FakeSession(b"zipbytes", checksum="0" * 64)
    with pytest.raises(IOError, match="Checksum"):
        download_month("BTCUSDT", "1m", "2025-02", dest=tmp_path, session=s)
    assert not list(tmp_path.glob("*.zip"))


def test_month_range():
    assert month_range("2024-11", "2025-02") == ["2024-11", "2024-12", "2025-01", "2025-02"]


# --- loading from a reference folder -----------------------------------------

@pytest.fixture
def fake_reference(tmp_path, monkeypatch):
    folder = tmp_path / "reference" / "v1"
    folder.mkdir(parents=True)
    m = make_candles(n=3 * 24 * 60, start="2025-03-01")
    path = folder / "TESTUSDT-1m.parquet"
    m.to_parquet(path)
    manifest = {
        "files": {path.name: {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}},
        "splits": {
            "train": {"start": "2025-03-01T00:00:00Z", "end": "2025-03-03T00:00:00Z"},
            "holdout": {"start": "2025-03-03T00:00:00Z", "end": "2025-03-04T00:00:00Z"},
        },
    }
    (folder / "MANIFEST.json").write_text(json.dumps(manifest))
    monkeypatch.setenv("BAAT_DATA_DIR", str(tmp_path))
    return folder


def test_load_reference_resamples_and_splits(fake_reference):
    h = load_ohlcv("TESTUSDT", "1h")
    assert len(h) == 72
    train = load_ohlcv("TESTUSDT", "1h", split="train")
    hold = load_ohlcv("TESTUSDT", "1h", split="holdout")
    assert len(train) == 48 and len(hold) == 24
    assert train.index.max() < hold.index.min()
    part = load_ohlcv("TESTUSDT", "1h", start="2025-03-02", end="2025-03-02 06:00")
    assert len(part) == 6


def test_verify_reference_detects_change(fake_reference):
    verify_reference()
    p = fake_reference / "TESTUSDT-1m.parquet"
    p.write_bytes(p.read_bytes() + b"x")
    with pytest.raises(ValueError, match="sha256"):
        verify_reference()


def test_explain_access_denied():
    exc = requests.exceptions.SSLError(
        "HTTPSConnectionPool(host='data.binance.vision', port=443): Max retries exceeded "
        "(Caused by SSLError(SSLError(1, '[SSL: TLSV1_ALERT_ACCESS_DENIED] tlsv1 alert access denied')))"
    )
    assert "refused the connection" in explain_download_error(exc)


def test_explain_404():
    resp = requests.Response()
    resp.status_code = 404
    resp.request = requests.Request("GET", "https://data.binance.vision/x.zip").prepare()
    exc = requests.exceptions.HTTPError("404", response=resp, request=resp.request)
    assert "not found" in explain_download_error(exc)


# --- manual downloads and reference versions ----------------------------------------

def _month_csv(path, start, n):
    """A Binance-style monthly 1m CSV (microsecond timestamps, no header)."""
    m = make_candles(n=n, start=start)
    us = (m.index.as_unit("us").asi8).astype("int64")
    rows = [f"{t},{r.open},{r.high},{r.low},{r.close},{r.volume},{t + 59_999_999},{r.quote_volume},"
            f"{r.trades},{r.taker_buy_base},{r.taker_buy_quote},0" for t, r in zip(us, m.itertuples())]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(rows) + "\n")
    return m


def test_cache_reads_manual_csv_and_zip_in_subfolders(tmp_path, monkeypatch):
    monkeypatch.setenv("BAAT_DATA_DIR", str(tmp_path))
    raw = tmp_path / "raw" / "binance" / "spot" / "klines" / "TESTUSDT" / "1m"
    a = _month_csv(raw / "2025-03" / "TESTUSDT-1m-2025-03.csv", "2025-03-01", 120)
    b_csv = raw / "tmp" / "TESTUSDT-1m-2025-04.csv"
    b = _month_csv(b_csv, "2025-03-01 02:00", 120)
    with zipfile.ZipFile(raw / "TESTUSDT-1m-2025-04.zip", "w") as z:
        z.write(b_csv, b_csv.name)
    b_csv.unlink()
    df = load_ohlcv("TESTUSDT", "1m", source="cache")
    assert len(df) == 240 and df.index[0] == a.index[0] and df.index[-1] == b.index[-1]
    h = load_ohlcv("TESTUSDT", "1h", source="cache")
    assert len(h) == 4


def test_reference_version_env_and_resample_from_coarsest(fake_reference, monkeypatch):
    v2 = fake_reference.parent / "v2"
    v2.mkdir()
    m = load_ohlcv("TESTUSDT", "1m")
    resample(m, "15m").to_parquet(v2 / "TESTUSDT-15m.parquet")       # no 1m stored in v2
    (v2 / "MANIFEST.json").write_text(json.dumps({"files": {}, "splits": {}}))
    monkeypatch.setenv("BAAT_REFERENCE_VERSION", "v2")
    h = load_ohlcv("TESTUSDT", "1h")                                  # built from 15m
    pd.testing.assert_frame_equal(h, resample(m, "1h"))
    with pytest.raises(FileNotFoundError):
        load_ohlcv("TESTUSDT", "5m")                                  # finer than anything stored
