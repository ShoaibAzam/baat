from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..indicators import atr
from .costs import BINANCE_USDM, CostModel
from .metrics import compute_metrics, start_position
from .risk import Risk
from .strategy import SIGNAL_COLUMNS

DIRECTIONS = {"both": (True, True), "long": (True, False), "short": (False, True)}

TRADE_COLUMNS = [
    "side", "entry_time", "entry_price", "exit_time", "exit_price", "qty", "notional",
    "stop", "target", "exit_reason", "gross_pnl", "fees", "funding", "pnl", "r",
    "bars", "equity_after",
]


@dataclass
class BacktestResult:
    equity: pd.Series                 # account value at each candle close
    position: pd.Series               # +1 long, -1 short, 0 flat, per candle
    trades: pd.DataFrame
    metrics: dict
    params: dict = field(default_factory=dict)


def _funding_counts(index: pd.DatetimeIndex, hours: int) -> np.ndarray:
    """Number of funding timestamps falling inside each candle [open, next open)."""
    f = np.int64(hours * 3600 * 10**9)
    t = index.as_unit("ns").asi8
    step = np.diff(t).min() if len(t) > 1 else f
    end = t + step
    return ((end - 1) // f - (t - 1) // f).astype(int)


def run_backtest(
    df: pd.DataFrame,
    strategy,
    risk: Risk = Risk(),
    costs: CostModel = BINANCE_USDM,
    initial_cash: float = 10_000.0,
    direction: str = "both",
    start=None,
) -> BacktestResult:
    """Simulate ``strategy`` on ``df`` with one position at a time.

    direction : "both", "long" or "short" (which entry signals are taken).
    start : first candle that may trade (open time); earlier candles only
        warm up indicators. Default: the first candle.

    Rules:
    - entries and signal exits fill at the next candle's open, plus slippage,
      paying the taker fee;
    - the stop fills at the stop price (or the open, if the candle gaps past
      it), plus slippage, taker fee;
    - the target is a resting limit order: fills at the target (or a better
      open), maker fee, no slippage;
    - if a candle reaches both stop and target, the stop is assumed first;
    - funding (futures) is charged on the position value at each funding
      time while a position is open;
    - an open position is closed at the last candle's close.
    """
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {list(DIRECTIONS)}")
    allow_long, allow_short = DIRECTIONS[direction]
    if allow_short and not costs.allows_short:
        raise ValueError(f"{costs.name} doesn't allow shorting; use direction='long' or a futures profile")

    sig = strategy.signals(df)
    missing = set(SIGNAL_COLUMNS) - set(sig.columns)
    if missing or not sig.index.equals(df.index):
        raise ValueError(f"{strategy.name}: signals must have columns {SIGNAL_COLUMNS} on df.index")
    sig = sig[SIGNAL_COLUMNS].fillna(False).astype(bool).to_numpy()
    LE, LX, SE, SX = range(4)

    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    atr_v = atr(df, risk.atr_period).to_numpy()
    fund_n = _funding_counts(df.index, costs.funding_hours) if costs.funding_rate else np.zeros(len(df), int)
    n = len(df)
    first = start_position(df, start)

    slip = costs.slippage
    balance = float(initial_cash)
    equity = np.full(n, np.nan)
    position = np.zeros(n, dtype=int)
    trades = []
    pos = None
    halted = False

    def close(i, price, reason, fee_rate):
        nonlocal balance, pos
        d, qty = pos["side"], pos["qty"]
        gross = d * qty * (price - pos["entry"])
        fee = qty * price * fee_rate
        balance += gross - fee
        fees = pos["entry_fee"] + fee
        pnl = gross - fees - pos["funding"]
        trades.append({
            "side": "long" if d > 0 else "short",
            "entry_time": df.index[pos["i"]], "entry_price": pos["entry"],
            "exit_time": df.index[i], "exit_price": price, "qty": qty,
            "notional": qty * pos["entry"], "stop": pos["stop"], "target": pos["target"],
            "exit_reason": reason, "gross_pnl": gross, "fees": fees, "funding": pos["funding"],
            "pnl": pnl, "r": pnl / pos["risk_amount"] if pos["risk_amount"] else np.nan,
            "bars": i - pos["i"] + 1, "equity_after": balance,
        })
        pos = None

    for i in range(first, n):
        # 1) orders from the previous candle's signals, at this candle's open
        if i > first and not halted:
            if pos is not None:
                exit_col = LX if pos["side"] > 0 else SX
                if sig[i - 1, exit_col]:
                    close(i, o[i] * (1 - pos["side"] * slip), "signal", costs.taker_fee)
            if pos is not None or np.isnan(atr_v[i - 1]):
                pass
            else:
                go_long = allow_long and sig[i - 1, LE]
                go_short = allow_short and sig[i - 1, SE]
                if go_long != go_short:
                    d = 1 if go_long else -1
                    entry = o[i] * (1 + d * slip)
                    stop, target = risk.stop_and_target(entry, d, atr_v[i - 1])
                    qty = risk.size(balance, entry, stop, costs)
                    if qty > 0:
                        fee = qty * entry * costs.taker_fee
                        balance -= fee
                        pos = {"side": d, "qty": qty, "entry": entry, "stop": stop,
                               "target": target, "i": i, "entry_fee": fee, "funding": 0.0,
                               "risk_amount": qty * abs(entry - stop)}

        # 2) funding at the funding times inside this candle
        if pos is not None and fund_n[i]:
            amount = pos["qty"] * o[i] * costs.funding_rate * fund_n[i]
            if costs.funding_mode == "signed":
                amount *= pos["side"]
            balance -= amount
            pos["funding"] += amount

        # 3) stop / target inside this candle
        if pos is not None:
            d, stop, target = pos["side"], pos["stop"], pos["target"]
            stop_hit = l[i] <= stop if d > 0 else h[i] >= stop
            tgt_hit = target is not None and (h[i] >= target if d > 0 else l[i] <= target)
            if stop_hit:
                fill = min(o[i], stop) if d > 0 else max(o[i], stop)
                close(i, fill * (1 - d * slip), "stop", costs.taker_fee)
            elif tgt_hit:
                fill = max(o[i], target) if d > 0 else min(o[i], target)
                close(i, fill, "target", costs.maker_fee)

        # 4) mark to market at the close
        unreal = 0.0 if pos is None else pos["side"] * pos["qty"] * (c[i] - pos["entry"])
        equity[i] = balance + unreal
        position[i] = 0 if pos is None else pos["side"]
        if equity[i] <= 0 and not halted:
            halted = True
            if pos is not None:
                close(i, c[i], "account_empty", costs.taker_fee)
                equity[i] = balance

    if pos is not None:
        close(n - 1, c[n - 1] * (1 - pos["side"] * slip), "end_of_data", costs.taker_fee)
        equity[n - 1] = balance

    eq = pd.Series(equity, index=df.index, name="equity").iloc[first:]
    posn = pd.Series(position, index=df.index, name="position").iloc[first:]
    tr = pd.DataFrame(trades, columns=TRADE_COLUMNS)
    params = {"strategy": strategy.name, "risk": risk, "costs": costs.name, "cost_model": costs,
              "initial_cash": initial_cash, "direction": direction, "start": df.index[first]}
    return BacktestResult(eq, posn, tr, compute_metrics(eq, posn, tr, initial_cash), params)
