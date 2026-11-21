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


def sma(close: pd.Series, length: int) -> pd.Series:
    """Simple moving average."""
    return close.rolling(length).mean().rename(f"sma_{length}")


def obv(df: pd.DataFrame) -> pd.Series:
    """On-Balance Volume: running total of volume, added on up closes and subtracted on down closes.

    The first value is NaN (no previous close), matching pandas-ta.
    """
    signed = np.sign(df["close"].diff()) * df["volume"]
    return signed.cumsum().rename("obv")


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """MACD line (fast EMA - slow EMA), its signal EMA, and the histogram (line - signal)."""
    line = ema(close, fast) - ema(close, slow)
    valid = line.dropna()
    sig = pd.Series(np.nan, index=close.index)
    if len(valid) >= signal:
        sig.loc[valid.index] = ema(valid, signal).to_numpy()
    return pd.DataFrame({"macd": line, "macd_signal": sig, "macd_hist": line - sig})


def bollinger(close: pd.Series, length: int = 20, std: float = 2.0) -> pd.DataFrame:
    """Bollinger Bands: SMA +/- ``std`` rolling standard deviations (sample std, ddof=1)."""
    mid = close.rolling(length).mean()
    dev = close.rolling(length).std(ddof=1)
    return pd.DataFrame({"bb_lower": mid - std * dev, "bb_mid": mid, "bb_upper": mid + std * dev})


def adx(df: pd.DataFrame, length: int = 14) -> pd.DataFrame:
    """Average Directional Index with +DI/-DI (Wilder smoothing).

    ``adx`` measures trend strength (roughly: above 25 = trending, below 20 =
    ranging); ``plus_di`` > ``minus_di`` means the trend is up.
    """
    up = df["high"].diff()
    down = -df["low"].diff()
    plus_dm = ((up > down) & (up > 0)) * up
    minus_dm = ((down > up) & (down > 0)) * down
    a = atr(df, length)
    plus_di = 100 * _rma(plus_dm, length) / a
    minus_di = 100 * _rma(minus_dm, length) / a
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    return pd.DataFrame({"adx": _rma(dx, length), "plus_di": plus_di, "minus_di": minus_di})


def taker_buy_ratio(df: pd.DataFrame, length: int = 1) -> pd.Series:
    """Share of volume where the aggressor was a buyer (0-1), summed over ``length`` candles.

    Above 0.5 means buyers were lifting offers more than sellers were hitting
    bids. Needs the ``taker_buy_base`` column (Binance data has it); without
    it the result is NaN, so conditions using it are simply never true.
    """
    if "taker_buy_base" not in df.columns:
        # data without taker volume (e.g. the Hugging Face dataset): no value, so conditions are False
        return pd.Series(np.nan, index=df.index, name=f"taker_buy_ratio_{length}")
    buy = df["taker_buy_base"].rolling(length).sum()
    vol = df["volume"].rolling(length).sum()
    return (buy / vol).rename(f"taker_buy_ratio_{length}")
