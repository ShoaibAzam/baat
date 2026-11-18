import numpy as np
import pandas as pd


def ema(close: pd.Series, length: int) -> pd.Series:
    """Exponential moving average, seeded with the SMA of the first ``length`` values."""
    out = close.astype(float).copy()
    out.iloc[: length - 1] = np.nan
    out.iloc[length - 1] = close.iloc[:length].mean()
    out.iloc[length:] = close.iloc[length:]
    return out.ewm(span=length, adjust=False, ignore_na=True).mean().rename(f"ema_{length}")


def _rma(s: pd.Series, length: int) -> pd.Series:
    """Wilder's moving average (``alpha = 1/length``)."""
    return s.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()


def rsi(close: pd.Series, length: int = 14) -> pd.Series:
    """Relative Strength Index with Wilder smoothing (0-100).

    The first ``length`` values are NaN (pandas-ta returns unstable warm-up
    values there instead; after warm-up the two agree).
    """
    delta = close.diff()
    gain = _rma(delta.clip(lower=0), length)
    loss = _rma((-delta).clip(lower=0), length)
    return (100 * gain / (gain + loss)).rename(f"rsi_{length}")


def true_range(df: pd.DataFrame) -> pd.Series:
    """Max of high-low, |high - prev close|, |low - prev close|.

    The first candle (no previous close) uses high - low.
    """
    prev = df["close"].shift(1)
    return pd.concat(
        [df["high"] - df["low"], (df["high"] - prev).abs(), (df["low"] - prev).abs()],
        axis=1,
    ).max(axis=1).rename("tr")


def atr(df: pd.DataFrame, length: int = 14, method: str = "wilder") -> pd.Series:
    """Average True Range.

    ``method="wilder"`` matches pandas-ta: seeded with the mean of the first
    ``length`` true ranges, then Wilder smoothing. ``method="sma"`` is a plain
    rolling mean of the true range, which is what the S/R tolerance has used.
    """
    tr = true_range(df)
    if method == "sma":
        return tr.rolling(length).mean().rename(f"atr_{length}")
    if method != "wilder":
        raise ValueError("method must be 'wilder' or 'sma'")
    seeded = tr.copy()
    seeded.iloc[: length - 1] = np.nan
    seeded.iloc[length - 1] = tr.iloc[:length].mean()
    return seeded.ewm(alpha=1.0 / length, adjust=False, ignore_na=True).mean().rename(f"atr_{length}")


def vwap(df: pd.DataFrame, anchor: str = "D") -> pd.Series:
    """Volume-weighted average of the typical price (h+l+c)/3, reset each ``anchor`` period (UTC)."""
    tp = (df["high"] + df["low"] + df["close"]) / 3
    if anchor:
        groups = df.index.tz_convert("UTC").tz_localize(None).to_period(anchor)
    else:
        groups = np.zeros(len(df))
    pv = (tp * df["volume"]).groupby(groups).cumsum()
    v = df["volume"].groupby(groups).cumsum()
    return (pv / v).rename("vwap")
