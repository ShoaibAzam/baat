"""Major support/resistance levels from a higher timeframe (normally daily candles).

``major_levels`` lists, for every candle, the strongest causal pivot levels
of the last ``lookback`` candles (``rolling_levels``, ranked by strength)
plus the previous week's and month's high and low. Used with ``tf="1d"`` in
strategy conditions, each base candle sees the levels as of the last closed
daily candle. The conditions in ``baat.signals.conditions`` then pick the
nearest level below / above the *current* close (``major_support``,
``major_resistance``), which a higher-timeframe "nearest level" can't do:
that one is measured from the higher timeframe's own close.
"""

import numpy as np
import pandas as pd


def major_levels(df: pd.DataFrame, lookback: int = 365, top: int = 6, pivot_order: int = 5,
                 atr_mult: float = 0.25, periods: bool = True) -> pd.DataFrame:
    """Columns ``lvl_1`` ... ``lvl_{top}`` (pivot levels by strength rank) and, with ``periods``,
    ``prev_w_high``, ``prev_w_low``, ``prev_m_high``, ``prev_m_low``. NaN where not (yet) known."""
    from .causal import rolling_levels
    from .hub import period_levels

    out = pd.DataFrame(index=df.index)
    lv = rolling_levels(df, lookback=lookback, pivot_order=pivot_order, atr_mult=atr_mult, top=top)
    if len(lv):
        wide = lv.pivot_table(index="asof", columns="rank", values="price", aggfunc="first")
        for r in range(1, top + 1):
            out[f"lvl_{r}"] = wide[r].reindex(df.index) if r in wide.columns else np.nan
    else:
        for r in range(1, top + 1):
            out[f"lvl_{r}"] = np.nan
    if periods:
        w, m = period_levels(df, "W"), period_levels(df, "M")
        out["prev_w_high"], out["prev_w_low"] = w["prev_w_high"], w["prev_w_low"]
        out["prev_m_high"], out["prev_m_low"] = m["prev_m_high"], m["prev_m_low"]
    return out.astype(float)


def nearest_levels(levels: pd.DataFrame, close: pd.Series) -> tuple[pd.Series, pd.Series]:
    """The nearest level at or below, and above, each close (NaN if there is none)."""
    arr = levels.to_numpy(float)
    c = close.to_numpy(float)[:, None]
    with np.errstate(invalid="ignore"):
        below = np.where(arr <= c, arr, -np.inf).max(axis=1)
        above = np.where(arr > c, arr, np.inf).min(axis=1)
    below = np.where(np.isfinite(below), below, np.nan)
    above = np.where(np.isfinite(above), above, np.nan)
    return pd.Series(below, index=close.index), pd.Series(above, index=close.index)
