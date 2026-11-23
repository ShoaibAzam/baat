import numpy as np
import pandas as pd


def max_drawdown(equity: pd.Series) -> float:
    """Largest fall from a peak, as a negative fraction (-0.2 = -20%)."""
    if equity.empty:
        return 0.0
    return float((equity / equity.cummax() - 1).min())


def compute_metrics(equity: pd.Series, position: pd.Series, trades: pd.DataFrame,
                    initial_cash: float) -> dict:
    final = float(equity.iloc[-1]) if len(equity) else initial_cash
    n = len(trades)
    wins = trades["pnl"][trades["pnl"] > 0] if n else pd.Series(dtype=float)
    losses = trades["pnl"][trades["pnl"] <= 0] if n else pd.Series(dtype=float)
    daily = equity.resample("1D").last().ffill().pct_change(fill_method=None).dropna()
    sharpe = float(daily.mean() / daily.std() * np.sqrt(365)) if len(daily) > 1 and daily.std() > 0 else np.nan
    return {
        "initial": initial_cash,
        "final": final,
        "total_return": final / initial_cash - 1,
        "max_drawdown": max_drawdown(equity),
        "trades": n,
        "longs": int((trades["side"] == "long").sum()) if n else 0,
        "shorts": int((trades["side"] == "short").sum()) if n else 0,
        "win_rate": float(len(wins) / n) if n else np.nan,
        "avg_r": float(trades["r"].mean()) if n else np.nan,
        "profit_factor": float(wins.sum() / -losses.sum()) if n and losses.sum() < 0 else np.nan,
        "avg_pnl": float(trades["pnl"].mean()) if n else np.nan,
        "fees": float(trades["fees"].sum()) if n else 0.0,
        "funding": float(trades["funding"].sum()) if n else 0.0,
        "exposure": float((position != 0).mean()) if len(position) else 0.0,
        "sharpe": sharpe,
    }


def start_position(df: pd.DataFrame, start) -> int:
    """Position of the first candle opening at or after ``start`` (naive = UTC)."""
    if start is None:
        return 0
    t = pd.Timestamp(start)
    t = t.tz_localize("UTC") if t.tz is None else t.tz_convert("UTC")
    return int(df.index.searchsorted(t))


def buy_and_hold(df: pd.DataFrame, initial_cash: float, costs, start=None) -> pd.Series:
    """Equity of buying at the first open (with fee and slippage) and holding."""
    d = df.iloc[start_position(df, start):]
    entry = d["open"].iloc[0] * (1 + costs.slippage)
    qty = initial_cash * (1 - costs.taker_fee) / entry
    return (qty * d["close"]).rename("buy_and_hold")


def random_entry_benchmark(df: pd.DataFrame, result, runs: int = 50, seed: int = 0) -> pd.DataFrame:
    """Re-run ``result``'s setup (risk, costs, budget, direction) with random entries.

    The entry rate is set so the random runs trade about as often as the
    real strategy did. Returns one row of metrics per run. A strategy worth
    trading should beat most of these.

    Random entries have no price or levels, so limit entries become market
    entries and level-based stops/targets use their ATR/R fallbacks.
    """
    from dataclasses import replace

    from .engine import run_backtest
    from .strategy import RandomEntries

    p = dict(result.params)
    if p["risk"].entry == "limit":
        p["risk"] = replace(p["risk"], entry="market")
    flat_bars = max(int((result.position == 0).sum()), 1)
    rate = min(max(result.metrics["trades"], 1) / flat_bars, 1.0)
    rows = []
    for k in range(runs):
        res = run_backtest(df, RandomEntries(rate=rate, seed=seed + k), risk=p["risk"],
                           costs=p["cost_model"], initial_cash=p["initial_cash"],
                           direction=p["direction"], start=p["start"])
        rows.append({"run": k, **res.metrics})
    return pd.DataFrame(rows)
