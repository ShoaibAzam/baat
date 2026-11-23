from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..indicators import atr
from .costs import BINANCE_USDM, CostModel
from .metrics import compute_metrics, start_position
from .risk import Risk
from .strategy import SIGNAL_COLUMNS

DIRECTIONS = {"both": (True, True), "long": (True, False), "short": (False, True)}

# Optional float columns a strategy may add to its signals:
#   *_entry_price   price for a limit entry (used when risk.entry == "limit")
#   *_stop_level    reference level for LevelStop (e.g. the support under a long)
#   *_target_level  reference level for LevelTarget (e.g. the next resistance)
PRICE_COLUMNS = [
    "long_entry_price", "short_entry_price", "long_stop_level", "short_stop_level",
    "long_target_level", "short_target_level",
    "long_tp1_level", "long_tp2_level", "long_tp3_level",
    "short_tp1_level", "short_tp2_level", "short_tp3_level",
]

TRADE_COLUMNS = [
    "side", "entry_type", "entry_time", "entry_price", "exit_time", "exit_price", "qty",
    "notional", "initial_stop", "stop", "target", "exit_reason", "gross_pnl", "fees",
    "funding", "pnl", "r", "bars", "equity_after",
    "partial_price", "partial_qty", "tp_hits", "best_price", "mfe_r", "mae_r", "target_progress",
]


@dataclass
class BacktestResult:
    equity: pd.Series                 # account value at each candle close
    position: pd.Series               # +1 long, -1 short, 0 flat, per candle
    trades: pd.DataFrame
    metrics: dict
    params: dict = field(default_factory=dict)
    events: list = field(default_factory=list)   # account-limit events (daily loss, kill switch)


def _funding_counts(index: pd.DatetimeIndex, hours: int) -> np.ndarray:
    """Number of funding timestamps falling inside each candle [open, next open)."""
    f = np.int64(hours * 3600 * 10**9)
    t = index.as_unit("ns").asi8
    step = np.diff(t).min() if len(t) > 1 else f
    end = t + step
    return ((end - 1) // f - (t - 1) // f).astype(int)


def _real_funding(index: pd.DatetimeIndex, funding: pd.Series | None, hours: int):
    """Per candle: sum of real funding rates paid inside it, and whether real data covers the candle."""
    n = len(index)
    if funding is None or not len(funding):
        return np.zeros(n), np.zeros(n, bool)
    f = funding.dropna().sort_index()
    t = index.as_unit("ns").asi8
    ft = pd.DatetimeIndex(f.index).as_unit("ns").asi8
    pos = np.searchsorted(t, ft, side="right") - 1
    ok = pos >= 0
    out = np.zeros(n)
    np.add.at(out, pos[ok], f.to_numpy(float)[ok])
    lo, hi = ft.min(), ft.max() + np.int64(hours * 3600 * 10**9)
    cov = (t >= lo) & (t < hi)
    return np.where(cov, out, 0.0), cov


def risk_atr(df: pd.DataFrame, risk) -> np.ndarray:
    """ATR for the risk rules: on the strategy's candles, or on ``risk.atr_tf``.

    A higher-timeframe ATR only uses closed higher-timeframe candles (the
    same alignment as ``tf=`` in strategy conditions), so it adds no look-ahead.
    """
    if not getattr(risk, "atr_tf", None):
        return atr(df, risk.atr_period).to_numpy()
    from ..signals.core import FeatureCache
    v = FeatureCache(df).indicator("atr", tf=risk.atr_tf, length=risk.atr_period)
    return (v.iloc[:, 0] if isinstance(v, pd.DataFrame) else v).to_numpy(float)


def run_backtest(
    df: pd.DataFrame,
    strategy,
    risk: Risk = Risk(),
    costs: CostModel = BINANCE_USDM,
    initial_cash: float = 10_000.0,
    direction: str = "both",
    start=None,
    funding: pd.Series | None = None,
) -> BacktestResult:
    """Simulate ``strategy`` on ``df`` with one position at a time.

    direction : "both", "long" or "short" (which entry signals are taken).
    start : first candle that may trade (open time); earlier candles only
        warm up indicators. Default: the first candle.
    funding : optional real funding history (rate per payment, indexed by
        payment time). Inside its date range, each position pays (longs) or
        receives (shorts) the actual rates of the payments it was open for
        (negative rates reverse that); outside it, ``costs.funding_rate`` applies.

    Order of events in each candle:

    1. At the open, act on the previous candle's signals: exit signals and
       time exits close the position (market, taker fee, slippage); entry
       signals open a market position, or place a limit order when
       ``risk.entry == "limit"`` and the strategy supplies an entry price.
    2. A resting limit order fills if price reaches it (at the limit price,
       or at the open if the candle opens beyond it), maker fee, no slippage.
    3. Funding (futures) at each funding time inside the candle.
    4. Stop and target: the stop fills at the stop price (or the open if the
       candle gaps past it), plus slippage, taker fee; the target fills as a
       maker order. A candle reaching both counts as a stop. On the candle a
       limit order fills, only the stop is checked (we can't tell whether
       the target was reached before or after the fill). A partial profit
       (``risk.partial_r``) fills like a target, for part of the position,
       if the stop wasn't hit on that candle.
    5. At the close: mark to market; apply the account limits (daily loss,
       kill switch), which close any position at the close; then update the
       trailing stop / breakeven / time exit for the next candle.
    """
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {list(DIRECTIONS)}")
    allow_long, allow_short = DIRECTIONS[direction]
    if allow_short and not costs.allows_short:
        raise ValueError(f"{costs.name} doesn't allow shorting; use direction='long' or a futures profile")

    sig_df = strategy.signals(df)
    missing = set(SIGNAL_COLUMNS) - set(sig_df.columns)
    if missing or not sig_df.index.equals(df.index):
        raise ValueError(f"{strategy.name}: signals must have columns {SIGNAL_COLUMNS} on df.index")
    sig = sig_df[SIGNAL_COLUMNS].fillna(False).astype(bool).to_numpy()
    LE, LX, SE, SX = range(4)
    extra = {c: (sig_df[c].to_numpy(float) if c in sig_df.columns else np.full(len(df), np.nan))
             for c in PRICE_COLUMNS}

    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    atr_v = risk_atr(df, risk)
    step_s = (df.index[1] - df.index[0]).total_seconds() if len(df) > 1 else 86400.0
    bars_per_year = 365 * 24 * 3600 / step_s
    ann_vol = (np.log(df["close"]).diff().rolling(risk.vol_lookback).std()
               * np.sqrt(bars_per_year)).to_numpy()
    fund_n = _funding_counts(df.index, costs.funding_hours) if costs.funding_rate else np.zeros(len(df), int)
    real_sum, real_cov = _real_funding(df.index, funding, costs.funding_hours)
    fund_n = np.where(real_cov, 0, fund_n)          # inside the real data's range, only real payments count
    days = df.index.normalize().asi8
    n = len(df)
    first = start_position(df, start)

    slip = costs.slippage
    balance = float(initial_cash)
    equity = np.full(n, np.nan)
    position = np.zeros(n, dtype=int)
    trades, events = [], []
    pos = None
    pending = None
    halted = False
    day_blocked = False
    day_start_equity = balance
    peak = balance

    def build_ladder(price, d, stop, tps):
        unit = abs(price - stop)
        items = []
        if risk.partial_r is not None:
            items.append((price + d * risk.partial_r * unit, risk.partial_frac, f"partial", risk.partial_breakeven))
        for src, frac in risk.take_profits:
            if src.startswith("r:"):
                px = price + d * float(src[2:]) * unit
            else:
                px = tps.get(src, np.nan)
            if np.isfinite(px) and d * (px - price) > max(risk.ladder_min_r * unit, 0):
                items.append((px, frac, src, risk.ladder_breakeven))
        items.sort(key=lambda it: d * (it[0] - price))
        return [{"price": p, "frac": f, "label": lab, "breakeven": be, "done": False} for p, f, lab, be in items]

    def open_position(i, d, price, fee_rate, entry_type, stop, target, vol, tps=None):
        nonlocal balance, pos
        if d * (price - stop) <= 0:   # fill would already be past the stop (gap): skip
            return
        if not risk.reward_ok(price, stop, target):
            return
        qty = risk.size(balance, price, stop, costs, vol)
        if qty <= 0:
            return
        fee = qty * price * fee_rate
        balance -= fee
        pos = {"side": d, "qty": qty, "orig_qty": qty, "entry": price, "stop": stop, "initial_stop": stop,
               "target": target, "i": i, "entry_fee": fee, "funding": 0.0, "type": entry_type,
               "risk_amount": qty * abs(price - stop), "time_exit": False,
               "partial_gross": 0.0, "partial_fee": 0.0, "tp_hits": 0,
               "partial_price": np.nan, "partial_qty": 0.0, "move_to_entry": False,
               "ladder": build_ladder(price, d, stop, tps or {})}

    def close(i, price, reason, fee_rate):
        nonlocal balance, pos
        d, qty = pos["side"], pos["qty"]
        gross_rest = d * qty * (price - pos["entry"])
        fee = qty * price * fee_rate
        balance += gross_rest - fee
        gross = gross_rest + pos["partial_gross"]
        fees = pos["entry_fee"] + pos["partial_fee"] + fee
        pnl = gross - fees - pos["funding"]
        # how far the trade went in its favour (and against it) while open
        unit = abs(pos["entry"] - pos["initial_stop"])
        best = h[pos["i"]: i + 1].max() if d > 0 else l[pos["i"]: i + 1].min()
        worst = l[pos["i"]: i + 1].min() if d > 0 else h[pos["i"]: i + 1].max()
        tgt = pos["target"]
        trades.append({
            "side": "long" if d > 0 else "short", "entry_type": pos["type"],
            "entry_time": df.index[pos["i"]], "entry_price": pos["entry"],
            "exit_time": df.index[i], "exit_price": price, "qty": pos["orig_qty"],
            "notional": pos["orig_qty"] * pos["entry"], "initial_stop": pos["initial_stop"],
            "stop": pos["stop"], "target": tgt, "exit_reason": reason,
            "gross_pnl": gross, "fees": fees, "funding": pos["funding"], "pnl": pnl,
            "r": pnl / pos["risk_amount"] if pos["risk_amount"] else np.nan,
            "bars": i - pos["i"] + 1, "equity_after": balance,
            "partial_price": pos["partial_price"], "partial_qty": pos["partial_qty"],
            "tp_hits": pos["tp_hits"] + (1 if reason in ("tp1", "tp2", "tp3") or reason.startswith("r:") else 0),
            "best_price": best, "mfe_r": d * (best - pos["entry"]) / unit if unit else np.nan,
            "mae_r": d * (worst - pos["entry"]) / unit if unit else np.nan,
            "target_progress": (d * (best - pos["entry"]) / (d * (tgt - pos["entry"]))
                                if tgt is not None and tgt != pos["entry"] else np.nan),
        })
        pos = None

    def levels(i, d):
        side = "long" if d > 0 else "short"
        return extra[f"{side}_stop_level"][i], extra[f"{side}_target_level"][i]

    def tp_levels(i, d):
        side = "long" if d > 0 else "short"
        return {k: extra[f"{side}_{k}_level"][i] for k in ("tp1", "tp2", "tp3")}

    for i in range(first, n):
        if i == first or days[i] != days[i - 1]:
            day_start_equity = equity[i - 1] if i > first else balance
            day_blocked = False
        limit_filled_now = False

        # 1) act at the open on the previous candle's signals
        if i > first and not halted:
            if pos is not None:
                exit_col = LX if pos["side"] > 0 else SX
                if sig[i - 1, exit_col] or pos["time_exit"]:
                    reason = "signal" if sig[i - 1, exit_col] else "time"
                    close(i, o[i] * (1 - pos["side"] * slip), reason, costs.taker_fee)
            if pos is None and not day_blocked and not np.isnan(atr_v[i - 1]):
                go_long = allow_long and sig[i - 1, LE]
                go_short = allow_short and sig[i - 1, SE]
                if go_long != go_short:
                    d = 1 if go_long else -1
                    side = "long" if d > 0 else "short"
                    limit_px = extra[f"{side}_entry_price"][i - 1]
                    stop_lv, tgt_lv = levels(i - 1, d)
                    if risk.entry == "limit" and np.isfinite(limit_px):
                        pending = {"side": d, "price": limit_px, "expires": i - 1 + risk.limit_bars,
                                   "atr": atr_v[i - 1], "stop_level": stop_lv, "target_level": tgt_lv,
                                   "vol": ann_vol[i - 1], "tps": tp_levels(i - 1, d)}
                    elif risk.entry == "market":
                        entry = o[i] * (1 + d * slip)
                        stop, target = risk.stop_and_target(entry, d, atr_v[i - 1], stop_lv, tgt_lv)
                        open_position(i, d, entry, costs.taker_fee, "market", stop, target,
                                      ann_vol[i - 1], tp_levels(i - 1, d))

        # 2) resting limit order
        if pending is not None and pos is None and not halted and not day_blocked:
            d, px = pending["side"], pending["price"]
            fill = None
            if (d > 0 and o[i] <= px) or (d < 0 and o[i] >= px):
                fill = o[i]
            elif (d > 0 and l[i] <= px) or (d < 0 and h[i] >= px):
                fill = px
            if fill is not None:
                stop, target = risk.stop_and_target(px, d, pending["atr"], pending["stop_level"],
                                                    pending["target_level"])
                open_position(i, d, fill, costs.maker_fee, "limit", stop, target, pending["vol"], pending["tps"])
                if pos is not None:
                    limit_filled_now = "price" if fill == px else "open"
                pending = None
        if pending is not None and (i >= pending["expires"] or pos is not None):
            pending = None

        # 3) funding
        if pos is not None and fund_n[i]:
            amount = pos["qty"] * o[i] * costs.funding_rate * fund_n[i]
            if costs.funding_mode == "signed":
                amount *= pos["side"]
            balance -= amount
            pos["funding"] += amount
        if pos is not None and real_sum[i] != 0.0:
            amount = pos["qty"] * o[i] * real_sum[i] * pos["side"]     # longs pay positive rates, shorts receive
            balance -= amount
            pos["funding"] += amount

        # 4) stop / target inside the candle
        if pos is not None:
            d, stop, target = pos["side"], pos["stop"], pos["target"]
            stop_hit = l[i] <= stop if d > 0 else h[i] >= stop
            tgt_hit = (target is not None and not limit_filled_now
                       and (h[i] >= target if d > 0 else l[i] <= target))
            if stop_hit:
                fill = min(o[i], stop) if d > 0 else max(o[i], stop)
                if limit_filled_now == "price":
                    fill = stop  # filled on the way down, so the stop came after the open
                moved = stop != pos["initial_stop"]
                close(i, fill * (1 - d * slip), "moved_stop" if moved else "stop", costs.taker_fee)
            else:
                # partial profits / target ladder: resting limit orders for parts of the position
                if not limit_filled_now:
                    for lv in pos["ladder"]:
                        if lv["done"]:
                            continue
                        px = lv["price"]
                        if target is not None and d * (px - target) >= 0:
                            break                           # the main target comes first
                        if not (h[i] >= px if d > 0 else l[i] <= px):
                            break                           # levels are in order of distance
                        pfill = max(o[i], px) if d > 0 else min(o[i], px)
                        pq = min(pos["orig_qty"] * lv["frac"], pos["qty"])
                        if costs.qty_step:
                            pq = np.floor(pq / costs.qty_step + 1e-9) * costs.qty_step
                        lv["done"] = True
                        if pos["qty"] - pq <= 1e-12:
                            close(i, pfill, lv["label"], costs.maker_fee)
                            break
                        if pq <= 0:
                            continue
                        pg = d * pq * (pfill - pos["entry"])
                        pf = pq * pfill * costs.maker_fee
                        balance += pg - pf
                        pos["qty"] -= pq
                        pos["partial_gross"] += pg
                        pos["partial_fee"] += pf
                        pos["partial_qty"] += pq
                        pos["tp_hits"] += 1
                        if not np.isfinite(pos["partial_price"]):
                            pos["partial_price"] = pfill
                        if lv["breakeven"]:
                            pos["move_to_entry"] = True
                if pos is not None and tgt_hit:
                    fill = max(o[i], target) if d > 0 else min(o[i], target)
                    close(i, fill, "target", costs.maker_fee)

        # 5) close of the candle
        unreal = 0.0 if pos is None else pos["side"] * pos["qty"] * (c[i] - pos["entry"])
        eq = balance + unreal
        if not halted and risk.max_drawdown is not None and eq <= peak * (1 - risk.max_drawdown):
            if pos is not None:
                close(i, c[i] * (1 - pos["side"] * slip), "kill_switch", costs.taker_fee)
            halted, pending = True, None
            events.append({"time": df.index[i], "event": "kill_switch", "equity": balance})
            eq = balance
        elif (not halted and not day_blocked and risk.max_daily_loss is not None
              and eq <= day_start_equity * (1 - risk.max_daily_loss)):
            if pos is not None:
                close(i, c[i] * (1 - pos["side"] * slip), "daily_loss", costs.taker_fee)
            day_blocked, pending = True, None
            events.append({"time": df.index[i], "event": "daily_loss_limit", "equity": balance})
            eq = balance
        if eq <= 0 and not halted:
            if pos is not None:
                close(i, c[i], "account_empty", costs.taker_fee)
            halted, pending = True, None
            eq = balance
        equity[i] = eq
        peak = max(peak, eq)
        position[i] = 0 if pos is None else pos["side"]

        if pos is not None:
            d = pos["side"]
            if risk.max_bars is not None and i - pos["i"] + 1 >= risk.max_bars:
                pos["time_exit"] = True
            unit_risk = abs(pos["entry"] - pos["initial_stop"])
            best_so_far = (h[pos["i"]: i + 1].max() - pos["entry"]) if d > 0 else (pos["entry"] - l[pos["i"]: i + 1].min())
            trailing_on = risk.trail_after_r is None or best_so_far >= risk.trail_after_r * unit_risk
            if risk.trail_atr is not None and trailing_on and not np.isnan(atr_v[i]):
                if risk.trail_mode == "chandelier":       # from the best price since entry
                    ref = h[pos["i"]: i + 1].max() if d > 0 else l[pos["i"]: i + 1].min()
                elif risk.trail_mode == "supertrend":     # from the candle's mid-price
                    ref = (h[i] + l[i]) / 2
                else:
                    ref = c[i]
                cand = ref - d * risk.trail_atr * atr_v[i]
                pos["stop"] = max(pos["stop"], cand) if d > 0 else min(pos["stop"], cand)
            if pos["move_to_entry"]:
                pos["stop"] = max(pos["stop"], pos["entry"]) if d > 0 else min(pos["stop"], pos["entry"])
            if risk.breakeven_r is not None:
                unit_risk = abs(pos["entry"] - pos["initial_stop"])
                if d * (c[i] - pos["entry"]) >= risk.breakeven_r * unit_risk:
                    pos["stop"] = max(pos["stop"], pos["entry"]) if d > 0 else min(pos["stop"], pos["entry"])

    if pos is not None:
        close(n - 1, c[n - 1] * (1 - pos["side"] * slip), "end_of_data", costs.taker_fee)
        equity[n - 1] = balance

    eq_s = pd.Series(equity, index=df.index, name="equity").iloc[first:]
    posn = pd.Series(position, index=df.index, name="position").iloc[first:]
    tr = pd.DataFrame(trades, columns=TRADE_COLUMNS)
    params = {"strategy": strategy.name, "risk": risk, "costs": costs.name, "cost_model": costs,
              "initial_cash": initial_cash, "direction": direction, "start": df.index[first]}
    metrics = compute_metrics(eq_s, posn, tr, initial_cash)
    metrics["kill_switch"] = any(e["event"] == "kill_switch" for e in events)
    metrics["daily_limit_hits"] = sum(e["event"] == "daily_loss_limit" for e in events)
    return BacktestResult(eq_s, posn, tr, metrics, params, events)
