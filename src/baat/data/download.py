"""Download Binance monthly kline files from data.binance.vision, once.

Files land in ``data/raw/binance/spot/klines/<SYMBOL>/<interval>/`` and are
verified against Binance's published ``.CHECKSUM`` (sha256). A file that is
already present and verified is never fetched again, so re-running is cheap.
"""

import hashlib
from pathlib import Path

import pandas as pd
import requests

BASE_URL = "https://data.binance.vision/data/spot/monthly/klines"


def monthly_file_name(symbol: str, interval: str, month: str) -> str:
    return f"{symbol}-{interval}-{month}.zip"


def monthly_url(symbol: str, interval: str, month: str) -> str:
    return f"{BASE_URL}/{symbol}/{interval}/{monthly_file_name(symbol, interval, month)}"


def raw_dir(symbol: str, interval: str, root: Path | None = None) -> Path:
    from .load import data_dir

    root = root or data_dir()
    return root / "raw" / "binance" / "spot" / "klines" / symbol / interval


def month_range(start: str, end: str) -> list[str]:
    """Inclusive list of ``YYYY-MM`` strings between two months."""
    months = pd.period_range(pd.Period(start, "M"), pd.Period(end, "M"), freq="M")
    return [str(m) for m in months]


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _expected_sha(checksum_path: Path) -> str:
    return checksum_path.read_text(encoding="utf-8").split()[0].strip().lower()


def download_month(
    symbol: str,
    interval: str,
    month: str,
    dest: Path | None = None,
    session: requests.Session | None = None,
    timeout: float = 60,
) -> Path:
    """Fetch one monthly zip (plus checksum) unless a verified copy exists."""
    dest = dest or raw_dir(symbol, interval)
    dest.mkdir(parents=True, exist_ok=True)
    session = session or requests.Session()

    name = monthly_file_name(symbol, interval, month)
    zip_path = dest / name
    sum_path = dest / f"{name}.CHECKSUM"
    url = monthly_url(symbol, interval, month)

    if zip_path.exists() and sum_path.exists():
        if sha256_of(zip_path) == _expected_sha(sum_path):
            return zip_path

    resp = session.get(f"{url}.CHECKSUM", timeout=timeout)
    resp.raise_for_status()
    sum_path.write_bytes(resp.content)

    tmp = zip_path.with_suffix(".zip.part")
    with session.get(url, timeout=timeout, stream=True) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                f.write(chunk)

    actual, expected = sha256_of(tmp), _expected_sha(sum_path)
    if actual != expected:
        tmp.unlink(missing_ok=True)
        raise IOError(f"Checksum mismatch for {name}: got {actual}, expected {expected}")
    tmp.replace(zip_path)
    return zip_path


def explain_download_error(exc: Exception) -> str:
    """Turn a download failure into a plain-language message."""
    text = str(exc)
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if "ACCESS_DENIED" in text or status in (403, 451):
        return (
            "Binance refused the connection from this network (access denied). "
            "data.binance.vision isn't available from every country or network. "
            "Nothing is wrong with your setup, and the reference dataset in "
            "data/reference/ doesn't need downloading."
        )
    if status == 404:
        return f"File not found on Binance (month not published yet, or wrong symbol?): {exc.request.url if exc.request else ''}"
    if isinstance(exc, IOError) and "Checksum mismatch" in text:
        return f"{text}. The partial file was deleted; try again."
    if isinstance(exc, requests.exceptions.RequestException):
        return f"Network error while downloading from Binance: {text}"
    return text


def download_range(
    symbol: str,
    interval: str,
    start: str,
    end: str,
    dest: Path | None = None,
    session: requests.Session | None = None,
) -> list[Path]:
    """Fetch every month from ``start`` to ``end`` (``YYYY-MM``, inclusive)."""
    session = session or requests.Session()
    return [
        download_month(symbol, interval, m, dest=dest, session=session)
        for m in month_range(start, end)
    ]
