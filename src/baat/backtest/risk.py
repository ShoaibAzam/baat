"""Position sizing and exits.

This is the basic version used by the simulator today; roadmap step 4
extends it (trailing stops, level-based stops, daily loss limits,
drawdown kill switch).
"""

import math
from dataclasses import dataclass

from .costs import CostModel


@dataclass(frozen=True)
class Risk:
    """How much to risk per trade and where to get out.

    risk_per_trade : fraction of current equity lost if the stop is hit
        (before fees and slippage). 0.01 = 1%.
    stop_atr : stop distance from the entry price, in ATR.
    target_atr : take-profit distance in ATR, or None for no target (exit
        only on the strategy's exit signal or the stop).
    max_leverage : cap on position value / equity. Sizing from the stop can
        ask for a big position when the stop is tight; this limits it. Also
        capped by the cost model (spot = 1).
    """

    risk_per_trade: float = 0.01
    stop_atr: float = 1.5
    target_atr: float | None = 3.0
    atr_period: int = 14
    max_leverage: float = 3.0

    def stop_and_target(self, entry: float, direction: int, atr: float) -> tuple[float, float | None]:
        stop = entry - direction * self.stop_atr * atr
        target = None if self.target_atr is None else entry + direction * self.target_atr * atr
        return stop, target

    def size(self, equity: float, entry: float, stop: float, costs: CostModel) -> float:
        """Quantity to trade, or 0 if the order would be too small."""
        dist = abs(entry - stop)
        if equity <= 0 or dist <= 0 or not math.isfinite(dist):
            return 0.0
        qty = equity * self.risk_per_trade / dist
        max_notional = equity * min(self.max_leverage, costs.max_leverage)
        qty = min(qty, max_notional / entry)
        if costs.qty_step:
            qty = math.floor(qty / costs.qty_step) * costs.qty_step
        if qty * entry < costs.min_notional:
            return 0.0
        return qty
