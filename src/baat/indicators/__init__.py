"""Technical indicators on canonical candle frames (plain pandas, no pandas-ta).

Use them directly (``ema(df["close"], 9)``) or by name through the registry
(``compute(df, "ema", length=9)``), which is how strategies plug them in.

Formulas follow pandas-ta's defaults so results line up with the earlier
exploration scripts; tests pin them against pandas-ta output.
"""

from .core import adx, atr, bollinger, ema, macd, obv, rsi, sma, taker_buy_ratio, true_range, vwap
from .registry import IndicatorSpec, add_indicators, available, compute, get, register

__all__ = [
    "adx", "atr", "bollinger", "ema", "macd", "obv", "rsi", "sma", "taker_buy_ratio",
    "true_range", "vwap",
    "IndicatorSpec", "add_indicators", "available", "compute", "get", "register",
]
