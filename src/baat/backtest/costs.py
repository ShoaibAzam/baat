"""Trading costs and exchange constraints.

Rates are Binance's published regular-user (VIP 0) rates, without a BNB
discount. Check the live fee schedule before relying on them.
"""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class CostModel:
    name: str
    taker_fee: float            # market and stop orders (fraction of notional)
    maker_fee: float            # resting limit orders (used for take-profit exits)
    slippage: float = 0.0002    # adverse price move on market/stop fills (fraction)
    funding_rate: float = 0.0   # per funding interval, as a fraction of notional
    funding_hours: int = 8      # funding interval (Binance perpetuals: 00:00, 08:00, 16:00 UTC)
    funding_mode: str = "conservative"  # "conservative": every position pays;
                                        # "signed": longs pay, shorts receive
    allows_short: bool = False
    max_leverage: float = 1.0
    qty_step: float = 0.0       # order size increment (0 = no rounding)
    min_notional: float = 0.0   # smallest order value accepted

    def with_(self, **changes) -> "CostModel":
        """Copy with some fields changed, e.g. ``BINANCE_USDM.with_(slippage=0.0005)``."""
        return replace(self, **changes)


# Spot: 0.10% maker / 0.10% taker. No shorting, no leverage.
BINANCE_SPOT = CostModel(
    name="binance_spot", taker_fee=0.001, maker_fee=0.001, slippage=0.0002,
    allows_short=False, max_leverage=1.0, qty_step=0.00001, min_notional=5.0,
)

# USD-M perpetual futures: 0.02% maker / 0.05% taker, funding every 8h at the
# 0.01% baseline. Real funding varies (and can be negative); we have no
# funding history, so the conservative default charges it to longs and
# shorts alike.
BINANCE_USDM = CostModel(
    name="binance_usdm", taker_fee=0.0005, maker_fee=0.0002, slippage=0.0002,
    funding_rate=0.0001, funding_hours=8, funding_mode="conservative",
    allows_short=True, max_leverage=125.0, qty_step=0.001, min_notional=100.0,
)

PROFILES = {m.name: m for m in (BINANCE_SPOT, BINANCE_USDM)}
