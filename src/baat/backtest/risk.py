"""Risk management: how much to trade, where to get out, and when to stop trading.

A ``Risk`` bundles every decision that isn't "should I enter":

- **entry**: ``"market"`` (next candle's open) or ``"limit"`` (a resting
  order at a price the strategy supplies, e.g. the support level, valid for
  ``limit_bars`` candles);
- **size**: ``sizing="risk"`` (default): ``risk_per_trade`` of current
  equity is lost if the stop is hit; ``sizing="vol_target"``: position
  value = equity x ``vol_target`` / recent annualised volatility, so the
  position's expected volatility is about ``vol_target`` (e.g. 0.25 =
  25%/year) whatever the market is doing. Both are capped by ``max_leverage``;
- **stop**: ``AtrStop``, ``LevelStop`` (just beyond the S/R level),
  ``PercentStop``; optionally trailing and/or moved to breakeven;
- **target**: ``AtrTarget``, ``RMultipleTarget``, ``LevelTarget`` (just
  before the next level), or None; ``min_reward_r`` skips trades whose
  target is too close for the risk taken;
- **time**: ``max_bars`` closes a position that has run too long;
- **partial profit**: ``partial_r`` closes ``partial_frac`` of the position
  once it's that many R in profit (a resting limit order, maker fee), and
  by default moves the stop to the entry for the rest;
- **target ladder**: ``take_profits`` lists exits as (source, fraction of
  the position), e.g. ``(("tp1", 0.5), ("tp2", 0.5))``. Sources are the
  strategy's ``tp1``/``tp2``/``tp3`` levels (e.g. Fibonacci projections or
  the next confluence zone) or ``"r:1.5"`` (1.5 x the stop distance). Levels
  are filled in order of distance; fractions adding up to 1 close the whole
  position at the last one;
- **account limits**: ``max_daily_loss`` stops trading for the rest of the
  UTC day, ``max_drawdown`` stops trading for good (kill switch).

Any strategy can be run with any ``Risk``. The old keyword form
``Risk(stop_atr=1.5, target_atr=3.0)`` still works.
"""

import math
from dataclasses import dataclass, replace

from .costs import CostModel


def _finite(x) -> bool:
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


# --- stops -------------------------------------------------------------------------

@dataclass(frozen=True)
class AtrStop:
    """Stop ``mult`` ATR from the entry."""
    mult: float = 1.5

    def price(self, entry, d, atr, level):
        return entry - d * self.mult * atr

    def __str__(self):
        return f"atr:{self.mult:g}"


@dataclass(frozen=True)
class PercentStop:
    """Stop ``pct`` (fraction) from the entry."""
    pct: float = 0.02

    def price(self, entry, d, atr, level):
        return entry * (1 - d * self.pct)

    def __str__(self):
        return f"pct:{self.pct:g}"


@dataclass(frozen=True)
class LevelStop:
    """Stop ``buffer_atr`` ATR beyond the strategy's reference level.

    For a long the level is a support below the entry (stop goes under it);
    for a short, a resistance above. If the strategy gives no level, or the
    level is on the wrong side of the entry, falls back to ``fallback``.
    """
    buffer_atr: float = 0.25
    fallback: AtrStop = AtrStop(1.5)

    def price(self, entry, d, atr, level):
        if _finite(level):
            stop = level - d * self.buffer_atr * atr
            if d * (entry - stop) > 0:
                return stop
        return self.fallback.price(entry, d, atr, level)

    def __str__(self):
        return f"level:{self.buffer_atr:g}"


# --- targets -----------------------------------------------------------------------

@dataclass(frozen=True)
class AtrTarget:
    """Target ``mult`` ATR from the entry."""
    mult: float = 3.0

    def price(self, entry, d, atr, stop, level):
        return entry + d * self.mult * atr

    def __str__(self):
        return f"atr:{self.mult:g}"


@dataclass(frozen=True)
class RMultipleTarget:
    """Target ``r`` times the stop distance from the entry (2 = reward twice the risk)."""
    r: float = 2.0

    def price(self, entry, d, atr, stop, level):
        return entry + d * self.r * abs(entry - stop)

    def __str__(self):
        return f"r:{self.r:g}"


@dataclass(frozen=True)
class LevelTarget:
    """Target ``buffer_atr`` ATR before the strategy's target level (e.g. the next resistance).

    Falls back to ``fallback`` if there's no level or it's on the wrong side.
    """
    buffer_atr: float = 0.1
    fallback: RMultipleTarget = RMultipleTarget(2.0)

    def price(self, entry, d, atr, stop, level):
        if _finite(level):
            target = level - d * self.buffer_atr * atr
            if d * (target - entry) > 0:
                return target
        return self.fallback.price(entry, d, atr, stop, level)

    def __str__(self):
        return f"level:{self.buffer_atr:g}"


_UNSET = object()


@dataclass(frozen=True)
class Risk:
    risk_per_trade: float = 0.01
    stop_atr: float = 1.5                 # shorthand for stop=AtrStop(stop_atr)
    target_atr: float | None = 3.0        # shorthand for target=AtrTarget(target_atr); None = no target
    atr_period: int = 14
    atr_tf: str | None = None             # measure ATR on this higher timeframe (e.g. "4h", "1d") for stops,
                                          # targets, trailing and caps; None = the strategy's own candles
    max_leverage: float = 3.0
    stop: object = None                   # AtrStop / LevelStop / PercentStop (overrides stop_atr)
    target: object = _UNSET               # AtrTarget / RMultipleTarget / LevelTarget / None
    entry: str = "market"                 # "market" or "limit"
    limit_bars: int = 3                   # candles a limit order stays open
    trail_atr: float | None = None        # trailing stop distance in ATR, updated at each close
    trail_after_r: float | None = None    # only start trailing once the trade has been this many R in profit
    trail_mode: str = "close"             # "close": close - N ATR; "chandelier": best price since entry - N ATR;
                                          # "supertrend": mid-price (high+low)/2 - N ATR
    breakeven_r: float | None = None      # move stop to entry once the trade is this many R in profit
    max_bars: int | None = None           # close at the next open after this many candles
    min_reward_r: float | None = None     # skip trades whose target is closer than this many R
    max_daily_loss: float | None = None   # e.g. 0.03: stop trading for the UTC day after -3%
    max_drawdown: float | None = None     # e.g. 0.20: stop trading for good after -20% from peak
    partial_r: float | None = None        # take part profit when the trade is this many R in profit
    partial_frac: float = 0.5             # share of the position closed at partial_r
    partial_breakeven: bool = True        # after the partial, move the stop to the entry (from the next candle)
    max_stop_atr: float | None = None     # cap: the stop is never further than this many ATR from the entry
    max_stop_pct: float | None = None     # cap: ... or this fraction of the price (e.g. 0.01 = 1%)
    take_profits: tuple = ()              # target ladder: (("tp1", 0.5), ("tp2", 0.5)) or ("r:1.5", 0.3)...
    ladder_breakeven: bool = True         # after the first ladder exit, move the stop to the entry
    ladder_min_r: float = 0.0             # ignore ladder levels closer than this many R (TP1 too close to bother)
    sizing: str = "risk"                  # "risk" (from the stop) or "vol_target"
    vol_target: float = 0.25              # annualised volatility per position for vol_target sizing
    vol_lookback: int = 60                # candles of returns used to estimate volatility

    def __post_init__(self):
        if self.entry not in ("market", "limit"):
            raise ValueError("entry must be 'market' or 'limit'")
        if self.trail_mode not in ("close", "chandelier", "supertrend"):
            raise ValueError("trail_mode must be 'close', 'chandelier' or 'supertrend'")
        if self.sizing not in ("risk", "vol_target"):
            raise ValueError("sizing must be 'risk' or 'vol_target'")
        if not 0 < self.partial_frac < 1:
            raise ValueError("partial_frac must be between 0 and 1")
        for item in self.take_profits:
            src, frac = item
            if not (src in ("tp1", "tp2", "tp3") or str(src).startswith("r:")) or not 0 < frac <= 1:
                raise ValueError(f"bad take_profits entry {item!r}; use ('tp1', 0.5) or ('r:1.5', 0.3)")
        if sum(f for _, f in self.take_profits) > 1 + 1e-9:
            raise ValueError("take_profits fractions add up to more than 1")

    @property
    def stop_rule(self):
        return self.stop if self.stop is not None else AtrStop(self.stop_atr)

    @property
    def target_rule(self):
        if self.target is not _UNSET:
            return self.target
        return None if self.target_atr is None else AtrTarget(self.target_atr)

    def stop_and_target(self, entry: float, direction: int, atr: float,
                        stop_level: float = math.nan, target_level: float = math.nan):
        """Stop and target prices for an entry (target may be None).

        ``max_stop_atr`` / ``max_stop_pct`` tighten the stop when the rule
        (e.g. a pattern's invalidation level) would put it further away.
        """
        stop = self.stop_rule.price(entry, direction, atr, stop_level)
        caps = []
        if self.max_stop_atr is not None and math.isfinite(atr):
            caps.append(self.max_stop_atr * atr)
        if self.max_stop_pct is not None:
            caps.append(self.max_stop_pct * entry)
        if caps and abs(entry - stop) > min(caps):
            stop = entry - direction * min(caps)
        rule = self.target_rule
        target = None if rule is None else rule.price(entry, direction, atr, stop, target_level)
        return stop, target

    def reward_ok(self, entry: float, stop: float, target) -> bool:
        """False if ``min_reward_r`` is set and the target is too close."""
        if self.min_reward_r is None or target is None:
            return True
        risk = abs(entry - stop)
        return risk > 0 and abs(target - entry) / risk >= self.min_reward_r

    def size(self, equity: float, entry: float, stop: float, costs: CostModel,
             ann_vol: float = math.nan) -> float:
        """Quantity to trade, or 0 if the order would be too small.

        ``ann_vol`` (annualised volatility known before the entry) is needed
        for ``sizing="vol_target"``; without it no trade is taken.
        """
        dist = abs(entry - stop)
        if equity <= 0 or dist <= 0 or not math.isfinite(dist):
            return 0.0
        if self.sizing == "vol_target":
            if not (math.isfinite(ann_vol) and ann_vol > 0):
                return 0.0
            qty = equity * self.vol_target / ann_vol / entry
        else:
            qty = equity * self.risk_per_trade / dist
        max_notional = equity * min(self.max_leverage, costs.max_leverage)
        qty = min(qty, max_notional / entry)
        if costs.qty_step:
            qty = math.floor(qty / costs.qty_step + 1e-9) * costs.qty_step
        if qty * entry < costs.min_notional:
            return 0.0
        return qty

    def describe(self) -> str:
        size = (f"vol target {self.vol_target:.0%}/yr ({self.vol_lookback} bars)"
                if self.sizing == "vol_target" else f"risk {self.risk_per_trade:.1%}/trade")
        parts = [size, f"entry {self.entry}"
                 + (f" ({self.limit_bars} bars)" if self.entry == "limit" else ""),
                 f"stop {self.stop_rule}", f"target {self.target_rule}"]
        if self.partial_r is not None:
            parts.append(f"take {self.partial_frac:.0%} at {self.partial_r:g}R"
                         + (" then breakeven" if self.partial_breakeven else ""))
        if self.take_profits:
            parts.append("take profits " + ", ".join(f"{f:.0%} at {src}" for src, f in self.take_profits)
                         + (" (breakeven after the first)" if self.ladder_breakeven else ""))
        if self.max_stop_atr is not None:
            parts.append(f"stop at most {self.max_stop_atr:g} ATR away")
        if self.max_stop_pct is not None:
            parts.append(f"stop at most {self.max_stop_pct:.2%} away")
        if self.trail_atr is not None and self.trail_mode != "close":
            parts.append(f"{self.trail_mode} trail")
        if self.trail_atr is not None and self.trail_after_r is not None:
            parts.append(f"trailing starts at {self.trail_after_r:g}R")
        for name, label in [("trail_atr", "trail {:g} ATR"), ("breakeven_r", "breakeven at {:g}R"),
                            ("max_bars", "max {} bars"), ("min_reward_r", "min reward {:g}R"),
                            ("max_daily_loss", "daily loss limit {:.0%}"),
                            ("max_drawdown", "kill switch at {:.0%} drawdown")]:
            v = getattr(self, name)
            if v is not None:
                parts.append(label.format(v))
        if self.atr_tf:
            parts.append(f"ATR on {self.atr_tf}")
        parts.append(f"max leverage {self.max_leverage:g}x")
        return ", ".join(parts)


def parse_stop(spec: str):
    """'atr:1.5' | 'level:0.25' | 'pct:0.02'."""
    kind, _, val = spec.partition(":")
    if kind == "atr":
        return AtrStop(float(val or 1.5))
    if kind == "level":
        return LevelStop(float(val or 0.25))
    if kind == "pct":
        return PercentStop(float(val or 0.02))
    raise ValueError(f"Unknown stop {spec!r}; use atr:N, level:N or pct:N")


def parse_target(spec: str):
    """'atr:3' | 'r:2' | 'level' | 'level:0.1' | 'none'."""
    if spec.lower() == "none":
        return None
    kind, _, val = spec.partition(":")
    if kind == "atr":
        return AtrTarget(float(val or 3.0))
    if kind == "r":
        return RMultipleTarget(float(val or 2.0))
    if kind == "level":
        return LevelTarget(float(val or 0.1))
    raise ValueError(f"Unknown target {spec!r}; use atr:N, r:N, level[:N] or none")


# --- presets: named risk setups to combine with any strategy -------------------------------

PATTERN = Risk(stop=LevelStop(0.1), target=LevelTarget(0.0), min_reward_r=1.0)

RISK_PRESETS = {
    # ATR stop and target, 1% per trade
    "basic": Risk(),
    # pattern levels: stop just beyond the invalidation level, target at the measured move
    "pattern": PATTERN,
    # ... plus: stop to entry at +1R, and only then trail at 3 ATR
    "pattern_managed": replace(PATTERN, breakeven_r=1.0, trail_atr=3.0, trail_after_r=1.0),
    # ... plus: take half at +1R (stop to entry for the rest), then trail the rest at 3 ATR
    "pattern_partial": replace(PATTERN, partial_r=1.0, partial_frac=0.5, trail_atr=3.0, trail_after_r=1.0),
    # pattern stop; half at TP1, rest at TP2 (strategy levels, e.g. Fibonacci), stop to entry after TP1
    # (levels closer than 1R are skipped; trailing at 3 ATR starts once the trade is 2R in profit)
    "pattern_ladder": replace(PATTERN, target=None, min_reward_r=None, take_profits=(("tp1", 0.5), ("tp2", 0.5)),
                              ladder_min_r=1.0, trail_atr=3.0, trail_after_r=2.0),
    # range_trade: stop just beyond the major level, target just before the opposite one
    # (buffers in daily ATRs), and only if the target is at least 1.5x the risk away
    "range": Risk(stop=LevelStop(0.25), target=LevelTarget(0.25), min_reward_r=1.5, atr_tf="1d"),
    # pattern_trend: stop 2 daily ATRs from the entry, no target (exit by the strategy's channel or a trail)
    "trend_pattern": Risk(stop=AtrStop(2.0), atr_tf="1d", target=None),
    # trend following: size for 25%/yr volatility, wide 3 ATR stop, no target
    "trend_vol": Risk(sizing="vol_target", vol_target=0.25, stop=AtrStop(3.0), target=None, max_leverage=2.0),
}


def risk_preset(name: str, **changes) -> Risk:
    """A named preset, optionally with some fields changed: ``risk_preset("pattern", max_bars=96)``."""
    if name not in RISK_PRESETS:
        raise KeyError(f"Unknown risk preset {name!r}; presets: {sorted(RISK_PRESETS)}")
    return replace(RISK_PRESETS[name], **changes)
