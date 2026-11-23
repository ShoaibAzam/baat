"""Named starting strategies built with the condition builder.

These are hypotheses to test, not recommendations. Each factory takes
keyword parameters, so ``scripts/backtest.py --strategy sr_bounce --param top=3``
works.
"""

from ..backtest.risk import AtrStop
from .conditions import (
    broke_resistance, broke_support, close, compression, high, ind, low, pattern_level, pattern_signal,
    touched_resistance, touched_support, volume,
)
from ..backtest.risk import LevelStop, LevelTarget, Risk
from .conditions import near_resistance, near_support
from .core import RuleStrategy


def ema_cross(fast: int = 9, slow: int = 21) -> RuleStrategy:
    """Long when the fast EMA crosses above the slow one, short on the opposite cross."""
    f, s = ind("ema", length=fast), ind("ema", length=slow)
    up, down = f.crosses_above(s), f.crosses_below(s)
    return RuleStrategy(long_entry=up, long_exit=down, short_entry=down, short_exit=up,
                        name=f"rules_ema_cross_{fast}_{slow}", params=dict(fast=fast, slow=slow))


def _levels(**p):
    """Features for the touched level and the nearest opposite level (for level stops/targets)."""
    ev = lambda col: ind("sr_events", column=col, **p)
    near = lambda col: ind("sr_nearest", column=col, top=p["top"], lookback=p["lookback"])
    return dict(
        long_stop_level=ev("touched_support_level"), short_stop_level=ev("touched_resistance_level"),
        long_target_level=near("sr_resistance"), short_target_level=near("sr_support"),
    )


def sr_bounce(top: int = 5, lookback: int = 720) -> RuleStrategy:
    """Buy when a support level holds, sell short when a resistance level holds."""
    p = dict(top=top, lookback=lookback)
    return RuleStrategy(long_entry=touched_support(**p), short_entry=touched_resistance(**p),
                        name="sr_bounce", notes="level held on the touch candle", params=p,
                        **_levels(**p))


def sr_bounce_level_risk(top: int = 5, lookback: int = 720, stop_buffer: float = 0.5,
                         min_reward: float = 1.5) -> RuleStrategy:
    """sr_bounce with the stop just beyond the level and the target before the next level."""
    s = sr_bounce(top=top, lookback=lookback)
    s.name = "sr_bounce_level_risk"
    s.notes = "stop beyond the touched level, target before the next level"
    s.params = {**s.params, "stop_buffer": stop_buffer, "min_reward": min_reward}
    s.default_risk = Risk(stop=LevelStop(stop_buffer), target=LevelTarget(), min_reward_r=min_reward)
    return s


def sr_limit_bounce(top: int = 5, lookback: int = 720, near_atr: float = 1.0, limit_bars: int = 3,
                    stop_buffer: float = 0.5, min_reward: float = 1.5) -> RuleStrategy:
    """Rest a limit order AT the support (or resistance) when price comes near it.

    Closest to what the edge study measured: the order fills at the level
    itself, the stop sits just beyond it, the target just before the next
    level, and trades offering less than ``min_reward`` R are skipped.
    """
    p = dict(top=top, lookback=lookback)
    sup = ind("sr_nearest", column="sr_support", **p)
    res = ind("sr_nearest", column="sr_resistance", **p)
    return RuleStrategy(
        long_entry=near_support(atr_mult=near_atr, **p),
        short_entry=near_resistance(atr_mult=near_atr, **p),
        long_entry_price=sup, short_entry_price=res,
        long_stop_level=sup, short_stop_level=res,
        long_target_level=res, short_target_level=sup,
        name="sr_limit_bounce", notes="limit order resting at the level",
        params={**p, "near_atr": near_atr, "limit_bars": limit_bars,
                "stop_buffer": stop_buffer, "min_reward": min_reward},
        default_risk=Risk(entry="limit", limit_bars=limit_bars, stop=LevelStop(stop_buffer),
                          target=LevelTarget(), min_reward_r=min_reward),
    )


def sr_bounce_obv(top: int = 5, lookback: int = 720, obv_bars: int = 10) -> RuleStrategy:
    """sr_bounce, but only when OBV agrees (rising for longs, falling for shorts)."""
    p = dict(top=top, lookback=lookback)
    obv = ind("obv")
    return RuleStrategy(
        long_entry=touched_support(**p) & obv.rising(obv_bars),
        short_entry=touched_resistance(**p) & obv.falling(obv_bars),
        name="sr_bounce_obv", notes="bounce confirmed by OBV direction",
        params={**p, "obv_bars": obv_bars}, **_levels(**p),
    )


def sr_bounce_trend(top: int = 5, lookback: int = 720, ema: int = 200) -> RuleStrategy:
    """sr_bounce, only in the direction of the trend (price above/below a long EMA)."""
    p = dict(top=top, lookback=lookback)
    trend = ind("ema", length=ema)
    return RuleStrategy(
        long_entry=touched_support(**p) & (close > trend),
        short_entry=touched_resistance(**p) & (close < trend),
        name="sr_bounce_trend", notes="bounces with the trend only", params={**p, "ema": ema},
        **_levels(**p),
    )


def _breakout_levels(**p):
    """Stop beyond the level just broken (it should now act as support/resistance)."""
    ev = lambda col: ind("sr_events", column=col, **p)
    near = lambda col: ind("sr_nearest", column=col, top=p["top"], lookback=p["lookback"])
    return dict(
        long_stop_level=ev("broke_resistance_level"), short_stop_level=ev("broke_support_level"),
        long_target_level=near("sr_resistance"), short_target_level=near("sr_support"),
    )


def sr_breakout(top: int = 5, lookback: int = 720, buffer_atr: float = 0.25) -> RuleStrategy:
    """Buy a close above resistance, short a close below support."""
    p = dict(top=top, lookback=lookback, buffer_atr=buffer_atr)
    return RuleStrategy(long_entry=broke_resistance(**p), short_entry=broke_support(**p),
                        name="sr_breakout", notes="close beyond a level by buffer_atr ATR", params=p,
                        **_breakout_levels(**p))


def sr_breakout_volume(top: int = 5, lookback: int = 720, buffer_atr: float = 0.25,
                       volume_mult: float = 1.5, taker: float = 0.55) -> RuleStrategy:
    """sr_breakout confirmed by high volume and aggressive buyers (or sellers)."""
    p = dict(top=top, lookback=lookback, buffer_atr=buffer_atr)
    loud = volume > volume_mult * ind("volume_sma", length=20)
    tbr = ind("taker_buy_ratio")
    return RuleStrategy(
        long_entry=broke_resistance(**p) & loud & (tbr > taker),
        short_entry=broke_support(**p) & loud & (tbr < 1 - taker),
        name="sr_breakout_volume", notes="breakout with volume and taker-flow confirmation",
        params={**p, "volume_mult": volume_mult, "taker": taker}, **_breakout_levels(**p),
    )


TREND_RISK = Risk(sizing="vol_target", vol_target=0.25, stop=AtrStop(3.0), target=None, max_leverage=2.0)


def donchian_breakout(entry: int = 20, exit: int = 10) -> RuleStrategy:
    """Trend following: buy a close above the highest high of the last ``entry`` candles.

    Exit a long on a close below the lowest low of the last ``exit`` candles
    (shorts mirror it). Default risk: volatility-targeted size (25%/yr), a
    wide 3 ATR protective stop, no target; the exit signal does the work.
    """
    up = close > high.rolling_max(entry).shift(1)
    down = close < low.rolling_min(entry).shift(1)
    long_exit = close < low.rolling_min(exit).shift(1)
    short_exit = close > high.rolling_max(exit).shift(1)
    return RuleStrategy(long_entry=up, short_entry=down, long_exit=long_exit, short_exit=short_exit,
                        name=f"donchian_{entry}_{exit}", notes="channel breakout trend following",
                        params=dict(entry=entry, exit=exit), default_risk=TREND_RISK)


def ema_trend(length: int = 50, slope_bars: int = 5) -> RuleStrategy:
    """Trend following: long while price is above a rising EMA, short below a falling one.

    Enters when both hold, exits when price crosses back over the EMA.
    Default risk as ``donchian_breakout``.
    """
    ema = ind("ema", length=length)
    rising, falling = ema.rising(slope_bars), ema.falling(slope_bars)
    return RuleStrategy(
        long_entry=(close > ema) & rising, short_entry=(close < ema) & falling,
        long_exit=close < ema, short_exit=close > ema,
        name=f"ema_trend_{length}_{slope_bars}", notes="price vs sloping EMA",
        params=dict(length=length, slope_bars=slope_bars), default_risk=TREND_RISK,
    )


def squeeze_breakout(channel: int = 20, squeeze: str = "bb", within: int = 6,
                     trend_ema: int = 200) -> RuleStrategy:
    """Channel breakout only shortly after volatility compression, in the trend's direction.

    Long: compression (``squeeze`` = bb, nr7, inside or atr) in the last
    ``within`` candles, close above the ``channel``-candle high, and close
    above the ``trend_ema`` EMA (0 = no trend filter). Shorts mirror it.
    Exit on the half-length opposite channel.
    """
    comp = compression(squeeze).within(within)
    up = close > high.rolling_max(channel).shift(1)
    down = close < low.rolling_min(channel).shift(1)
    if trend_ema:
        ema = ind("ema", length=trend_ema)
        up, down = up & (close > ema), down & (close < ema)
    half = max(channel // 2, 2)
    return RuleStrategy(
        long_entry=comp & up, short_entry=comp & down,
        long_exit=close < low.rolling_min(half).shift(1), short_exit=close > high.rolling_max(half).shift(1),
        name=f"squeeze_breakout_{squeeze}_{channel}", notes="compression then breakout with the trend",
        params=dict(channel=channel, squeeze=squeeze, within=within, trend_ema=trend_ema),
        default_risk=TREND_RISK,
    )


def ema_trend_filtered(length: int = 50, slope_bars: int = 10, squeeze: str = "none",
                       within: int = 6) -> RuleStrategy:
    """ema_trend, but entries only shortly after volatility compression (``squeeze`` = none for no filter)."""
    base = ema_trend(length=length, slope_bars=slope_bars)
    if squeeze != "none":
        comp = compression(squeeze).within(within)
        base.long_entry = base.long_entry & comp
        base.short_entry = base.short_entry & comp
    base.name = f"ema_trend_{length}_{slope_bars}_{squeeze}"
    base.params = {**base.params, "squeeze": squeeze, "within": within}
    return base


from ..backtest.risk import RISK_PRESETS

PATTERN_RISK = RISK_PRESETS["pattern"]


def pattern_breakout(family: str = "converging", k_atr: float = 3.0, only: str = "") -> RuleStrategy:
    """Trade chart-pattern breakouts: enter on the trigger, stop at the pattern's invalidation level,
    target its measured move.

    ``family``: double, head_shoulders, spring, cup_handle, flag, converging
    (wedges and triangles). ``only``: optional comma-separated pattern names,
    e.g. "falling wedge,ascending triangle". Default risk: 1% per trade,
    stop 0.1 ATR beyond the invalidation level, target at the measured move,
    skip trades offering less than 1R.
    """
    p = dict(family=family, k_atr=k_atr, only=only)
    return RuleStrategy(
        long_entry=pattern_signal(side="long", **p), short_entry=pattern_signal(side="short", **p),
        long_stop_level=pattern_level(which="long_stop", **p),
        short_stop_level=pattern_level(which="short_stop", **p),
        long_target_level=pattern_level(which="long_target", **p),
        short_target_level=pattern_level(which="short_target", **p),
        name=f"pattern_{family}" + (f"_{only.replace(' ', '_').replace(',', '+')}" if only else ""),
        notes="chart-pattern breakout with pattern stop and measured-move target",
        params=p, default_risk=PATTERN_RISK,
    )


def mtf_confluence(setup_family: str = "flag", setup_tf: str = "4h", trend_tf: str = "1d",
                   trend_ema: int = 50, momentum_tf: str = "1h", setup_hold: int = 24, entry_channel: int = 8,
                   min_confirm: int = 2, k_atr: float = 3.0, only: str = "") -> RuleStrategy:
    """Multi-timeframe confluence: higher-timeframe setup, lower-timeframe entry, extra confirmations.

    Long when ALL of:
      - setup: a ``setup_family`` pattern broke out upwards on ``setup_tf``
        within the last ``setup_hold`` candles of the strategy's timeframe;
      - entry trigger: the strategy's own candle closes above the highest high
        of its previous ``entry_channel`` candles;
    and at least ``min_confirm`` of:
      - trend: close above the ``trend_ema`` EMA on ``trend_tf``;
      - momentum: RSI(14) above 50 on ``momentum_tf``;
      - flow: taker buy ratio over the last 4 candles above 0.5.
    Shorts mirror it. Stop and target come from the higher-timeframe
    pattern (its invalidation level and measured move), carried forward
    while the setup is active. Run it on a lower timeframe than
    ``setup_tf``, e.g. ``--tf 15m``.
    """
    p = dict(family=setup_family, k_atr=k_atr, only=only, tf=setup_tf)
    setup_long = pattern_signal(side="long", **p).within(setup_hold)
    setup_short = pattern_signal(side="short", **p).within(setup_hold)
    trigger_long = close > high.rolling_max(entry_channel).shift(1)
    trigger_short = close < low.rolling_min(entry_channel).shift(1)
    trend = close > ind("ema", length=trend_ema, tf=trend_tf)
    rsi = ind("rsi", length=14, tf=momentum_tf)
    flow = ind("taker_buy_ratio", length=4)
    from .core import at_least
    confirm_long = at_least(min_confirm, trend, rsi > 50, flow > 0.5)
    confirm_short = at_least(min_confirm, ~trend, rsi < 50, flow < 0.5)
    lvl = lambda which: pattern_level(which=which, **p).hold(setup_hold)
    return RuleStrategy(
        long_entry=setup_long & trigger_long & confirm_long,
        short_entry=setup_short & trigger_short & confirm_short,
        long_stop_level=lvl("long_stop"), short_stop_level=lvl("short_stop"),
        long_target_level=lvl("long_target"), short_target_level=lvl("short_target"),
        name=f"mtf_{setup_family}@{setup_tf}",
        notes=f"{setup_tf} {setup_family} setup + entry breakout + {min_confirm} of trend@{trend_tf}/"
              f"RSI@{momentum_tf}/taker flow",
        params=dict(setup_family=setup_family, setup_tf=setup_tf, trend_tf=trend_tf, trend_ema=trend_ema,
                    momentum_tf=momentum_tf, setup_hold=setup_hold, entry_channel=entry_channel,
                    min_confirm=min_confirm, k_atr=k_atr, only=only),
        default_risk=PATTERN_RISK,
    )


def multi_pattern(families: str = "all", setup_tf: str = "4h", k_atr: float = 3.0, setup_hold: int = 24,
                  entry_channel: int = 8, min_categories: int = 3, trend_tf: str = "1d",
                  momentum_tf: str = "1h", zone_lookback: int = 180) -> RuleStrategy:
    """Every chart pattern at once: whichever is identified, triggered and confluenced, trades.

    Long when ALL of:
      - setup: any pattern of ``families`` ("all", or e.g. "flag,rectangle,cup_handle")
        broke out upwards on ``setup_tf`` within the last ``setup_hold`` candles;
      - trigger: the strategy's candle closes above its previous ``entry_channel`` highs;
      - confluence: at least ``min_categories`` of these categories agree
        (each counts once, however many of its signals agree):
          trend    daily close above the daily 50 EMA, or setup-timeframe swing structure up
          momentum RSI(14) above 50 or MACD histogram above 0, on ``momentum_tf``
          flow     cumulative volume delta rising (16 candles) or taker buy ratio above 0.5
          level    at least 2 ATR of room to the next resistance on ``setup_tf``
          regime   setup timeframe trending (efficiency ratio at least 0.3)
    Shorts mirror it.

    Exits: stop at the pattern's invalidation level; TP1 at the next
    confluence zone (or the Fibonacci 1.0 projection if there's no zone),
    TP2 at the pattern's measured move (default risk ``pattern_ladder``:
    half at each, stop to entry after TP1).
    """
    from ..backtest.risk import RISK_PRESETS
    from .conditions import fib_target

    p = dict(family=families, k_atr=k_atr, tf=setup_tf)
    setup_long = pattern_signal(side="long", **p).within(setup_hold)
    setup_short = pattern_signal(side="short", **p).within(setup_hold)
    trig_long = close > high.rolling_max(entry_channel).shift(1)
    trig_short = close < low.rolling_min(entry_channel).shift(1)
    conf_long, conf_short = pattern_confluence(min_categories, setup_tf, k_atr, trend_tf, momentum_tf, zone_lookback)
    zl = dict(tf=setup_tf, lookback=zone_lookback)
    lvl = lambda which: pattern_level(which=which, **p).hold(setup_hold)
    zone_long = ind("confluence_zones", column="zone_above_1", **zl)
    zone_short = ind("confluence_zones", column="zone_below_1", **zl)
    proj = fib_target("proj", 1.0, k_atr=k_atr, tf=setup_tf)
    return RuleStrategy(
        long_entry=setup_long & trig_long & conf_long,
        short_entry=setup_short & trig_short & conf_short,
        long_stop_level=lvl("long_stop"), short_stop_level=lvl("short_stop"),
        long_tp1_level=zone_long.or_else(proj), short_tp1_level=zone_short.or_else(proj),
        long_tp2_level=lvl("long_target"), short_tp2_level=lvl("short_target"),
        # the measured move also as the single target, for risk setups with LevelTarget (e.g. "pattern")
        long_target_level=lvl("long_target"), short_target_level=lvl("short_target"),
        name=f"multi_pattern@{setup_tf}_min{min_categories}",
        notes=f"any of {families} on {setup_tf} + entry breakout + {min_categories} of 5 categories",
        params=dict(families=families, setup_tf=setup_tf, k_atr=k_atr, setup_hold=setup_hold,
                    entry_channel=entry_channel, min_categories=min_categories, trend_tf=trend_tf,
                    momentum_tf=momentum_tf, zone_lookback=zone_lookback),
        default_risk=RISK_PRESETS["pattern_ladder"],
    )


def pattern_confluence(min_categories: int = 3, setup_tf: str = "4h", k_atr: float = 3.0, trend_tf: str = "1d",
                       momentum_tf: str = "1h", zone_lookback: int = 180):
    """The multi-pattern confluence check: (long condition, short condition).

    At least ``min_categories`` of: trend (daily close vs its 50 EMA, or swing
    structure on ``setup_tf``), momentum (RSI/MACD on ``momentum_tf``), flow
    (CVD / taker buy ratio; never met on data without taker volume), level
    (2 ATR of room to the next level on ``setup_tf``), regime (trending).
    """
    from .conditions import cvd_falling, cvd_rising, room_to_resistance, room_to_support, structure_trend, trending
    from .core import at_least_categories

    daily_up = price_close_tf(trend_tf) > ind("ema", length=50, tf=trend_tf)
    rsi = ind("rsi", length=14, tf=momentum_tf)
    hist = ind("macd", column="macd_hist", tf=momentum_tf)
    tbr = ind("taker_buy_ratio", length=4)
    regime = trending(0.3, tf=setup_tf)
    conf_long = at_least_categories(
        min_categories,
        trend=[daily_up, structure_trend("long", k_atr, tf=setup_tf)],
        momentum=[rsi > 50, hist > 0],
        flow=[cvd_rising(16), tbr > 0.5],
        level=room_to_resistance(2.0, tf=setup_tf, lookback=zone_lookback),
        regime=regime,
    )
    conf_short = at_least_categories(
        min_categories,
        trend=[~daily_up, structure_trend("short", k_atr, tf=setup_tf)],
        momentum=[rsi < 50, hist < 0],
        flow=[cvd_falling(16), tbr < 0.5],
        level=room_to_support(2.0, tf=setup_tf, lookback=zone_lookback),
        regime=regime,
    )
    return conf_long, conf_short


def pattern_trend(entry: str = "pattern", setup_tf: str = "4h", min_categories: int = 3, trend_ma: int = 200,
                  families: str = "all", k_atr: float = 3.0, setup_hold: int = 24, entry_channel: int = 8,
                  channel: int = 20, exit_channel: int = 0, trend_tf: str = "1d", momentum_tf: str = "1h",
                  zone_lookback: int = 180) -> RuleStrategy:
    """Trend following with pattern-timed entries (built from the v2 findings).

    Long when ALL of:
      - trend: the daily close is above its ``trend_ma``-day simple average
        (0 = no trend filter); shorts only below it;
      - setup, by ``entry``:
          "pattern": any pattern of ``families`` broke out upwards on ``setup_tf``
                     within ``setup_hold`` candles, and the strategy's candle closes
                     above its previous ``entry_channel`` highs (as ``multi_pattern``);
          "channel": the close breaks above the highest high of the last ``channel``
                     ``setup_tf`` candles (a plain Donchian breakout: the comparison
                     that shows whether patterns add anything);
          "hybrid":  channel breakouts for longs, pattern breakdowns for shorts (on v2,
                     channel and pattern longs had the same edge per entry, but only
                     pattern shorts beat random entries);
      - confluence: at least ``min_categories`` categories agree (``pattern_confluence``).
    Exit: ``exit_channel`` > 0 closes a long when the close falls below the lowest
    low of the last ``exit_channel`` ``setup_tf`` candles (shorts mirror), the
    trend follower's patient exit. Stops and targets come from the risk setup;
    the default stops at 2 daily ATRs with no target (``RISK_PRESETS["trend_pattern"]``).
    Pattern entries also carry the pattern's stop, target and TP levels, so
    the pattern risk presets work with them too.
    """
    from ..backtest.risk import RISK_PRESETS

    if entry not in ("pattern", "channel", "hybrid"):
        raise ValueError("entry must be 'pattern', 'channel' or 'hybrid'")
    conf_long, conf_short = pattern_confluence(min_categories, setup_tf, k_atr, trend_tf, momentum_tf, zone_lookback)
    levels = {}
    p = dict(family=families, k_atr=k_atr, tf=setup_tf)
    lvl = lambda which: pattern_level(which=which, **p).hold(setup_hold)
    dc = dict(length=channel, tf=setup_tf)
    if entry == "pattern":
        setup_long = pattern_signal(side="long", **p).within(setup_hold) & (close > high.rolling_max(entry_channel).shift(1))
        levels.update(long_stop_level=lvl("long_stop"), long_target_level=lvl("long_target"),
                      long_tp2_level=lvl("long_target"))
    else:
        setup_long = close > ind("donchian", column=f"dc_upper_{channel}", **dc)
    if entry in ("pattern", "hybrid"):
        setup_short = pattern_signal(side="short", **p).within(setup_hold) & (close < low.rolling_min(entry_channel).shift(1))
        levels.update(short_stop_level=lvl("short_stop"), short_target_level=lvl("short_target"),
                      short_tp2_level=lvl("short_target"))
    else:
        setup_short = close < ind("donchian", column=f"dc_lower_{channel}", **dc)
    long_entry, short_entry = setup_long & conf_long, setup_short & conf_short
    if trend_ma:
        up = price_close_tf(trend_tf) > ind("sma", length=trend_ma, tf=trend_tf)
        long_entry, short_entry = long_entry & up, short_entry & ~up
    exits = {}
    if exit_channel:
        dx = dict(length=exit_channel, tf=setup_tf)
        exits = dict(long_exit=close < ind("donchian", column=f"dc_lower_{exit_channel}", **dx),
                     short_exit=close > ind("donchian", column=f"dc_upper_{exit_channel}", **dx))
    name = (f"pattern_trend@{entry}_{setup_tf}_min{min_categories}_ma{trend_ma}"
            + (f"_x{exit_channel}" if exit_channel else ""))
    return RuleStrategy(
        long_entry=long_entry, short_entry=short_entry, **exits, **levels, name=name,
        notes=f"{entry} entries on {setup_tf}, {min_categories} categories, trend {trend_ma}d"
              + (f", exit on {exit_channel}-candle channel" if exit_channel else ""),
        params=dict(entry=entry, setup_tf=setup_tf, min_categories=min_categories, trend_ma=trend_ma,
                    families=families, k_atr=k_atr, setup_hold=setup_hold, entry_channel=entry_channel,
                    channel=channel, exit_channel=exit_channel, trend_tf=trend_tf, momentum_tf=momentum_tf,
                    zone_lookback=zone_lookback),
        default_risk=RISK_PRESETS["trend_pattern"],
    )


def range_trade(level_tf: str = "1d", lookback: int = 365, top: int = 6, near_atr: float = 0.5,
                min_width_atr: float = 2.5, max_width_atr: float = 12.0, max_er: float = 0.3) -> RuleStrategy:
    """Range trading between major higher-timeframe support and resistance.

    Long when the market is in a range (``in_range``: a major support and
    resistance ``min_width_atr``-``max_width_atr`` ``level_tf``-ATRs apart, and
    the ``level_tf`` efficiency ratio at most ``max_er``) and this candle was
    rejected at major support (``rejected_major``: reached within ``near_atr``
    ATRs of it, closed above it and above its open). Shorts mirror it at
    major resistance. Major levels: the strongest ``level_tf`` pivots of the
    last ``lookback`` candles plus the previous week/month high and low.

    Stop just beyond the level, target just before the opposite level, TP1 at
    the middle of the range (default risk ``RISK_PRESETS["range"]``).
    """
    from ..backtest.risk import RISK_PRESETS
    from .conditions import in_range, major_resistance, major_support, rejected_major

    lv = dict(lookback=lookback, top=top)
    sup, res = major_support(level_tf, **lv), major_resistance(level_tf, **lv)
    rng = in_range(level_tf, min_width_atr=min_width_atr, max_width_atr=max_width_atr, max_er=max_er, **lv)
    mid = (sup + res) / 2
    return RuleStrategy(
        long_entry=rng & rejected_major("long", near_atr, level_tf, **lv),
        short_entry=rng & rejected_major("short", near_atr, level_tf, **lv),
        long_stop_level=sup, short_stop_level=res,
        long_target_level=res, short_target_level=sup,
        long_tp1_level=mid, short_tp1_level=mid, long_tp2_level=res, short_tp2_level=sup,
        name=f"range_trade@{level_tf}_er{max_er:g}_near{near_atr:g}",
        notes=f"rejections at major {level_tf} S/R inside a range",
        params=dict(level_tf=level_tf, lookback=lookback, top=top, near_atr=near_atr,
                    min_width_atr=min_width_atr, max_width_atr=max_width_atr, max_er=max_er),
        default_risk=RISK_PRESETS["range"],
    )


def trend_short(length: int = 100, slope_bars: int = 5) -> RuleStrategy:
    """The EMA trend rule's short side only: short while the close is below a falling EMA; exit above it."""
    from dataclasses import replace

    s = ema_trend(length=length, slope_bars=slope_bars)
    s = replace(s, long_entry=None, long_exit=None, params=dict(s.params))
    s.name = f"trend_short_{length}_{slope_bars}"
    return s


def flush_buy(min_range_atr: float = 2.5, volume_mult: float = 2.0, exit_ema: int = 20) -> RuleStrategy:
    """Buy a forced-selling flush that was bought back (``flush_candle``); exit when the close gets back
    above its ``exit_ema`` EMA (the bounce), or at the stop. Long only."""
    from .conditions import flush_candle

    return RuleStrategy(
        long_entry=flush_candle(min_range_atr, 0.6, volume_mult), long_exit=close > ind("ema", length=exit_ema),
        name=f"flush_buy_{min_range_atr:g}_{volume_mult:g}", notes="liquidation-wick reversal (price/volume proxy)",
        params=dict(min_range_atr=min_range_atr, volume_mult=volume_mult, exit_ema=exit_ema),
        default_risk=TREND_RISK,
    )


def regime_gate(strategy: RuleStrategy, regime: str = "bull", ema_days: int = 100,
                version: str | None = None) -> RuleStrategy:
    """Trade ``strategy`` only in one BTC regime: entries need it, and positions close when it ends.

    regime "bull": BTC's daily close above its ``ema_days`` EMA; "bear": below.
    """
    from dataclasses import replace

    from .conditions import btc_bear, btc_bull, btc_regime

    on = btc_bull(ema_days, version) if regime == "bull" else btc_bear(ema_days, version)
    r = btc_regime(ema_days, version)
    ended = r.crosses_below(0.5) if regime == "bull" else r.crosses_above(0.5)
    s = replace(strategy, params=dict(strategy.params))
    for side in ("long", "short"):
        entry, exit_ = getattr(s, f"{side}_entry"), getattr(s, f"{side}_exit")
        if entry is not None:
            setattr(s, f"{side}_entry", entry & on)
            setattr(s, f"{side}_exit", (exit_ | ended) if exit_ is not None else ended)
    s.name = f"{strategy.name}@{regime}{ema_days}"
    s.params = {**s.params, "regime": regime, "regime_ema": ema_days}
    return s


REGIME_COMPONENTS = ("bull_ema150", "bull_flow", "bear_shorts", "bear_flush")


def regime_component(component: str = "bull_ema150", regime_ema: int = 100, version: str | None = None,
                     **kw) -> RuleStrategy:
    """One building block of a bull/bear system, gated by the BTC regime (for portfolios of components).

      bull_ema150   EMA 150 trend longs (H1b's rule) while BTC is above its ``regime_ema``-day EMA
      bull_flow     ``trend_flow(**kw)`` (trend longs with positioning vetoes) while BTC is above it
      bear_shorts   EMA 100 trend shorts while BTC is below it
      bear_flush    flush (liquidation-wick) buys while BTC is below it
    """
    if component == "bull_ema150":
        return regime_gate(trend_finalist(system="ema150"), "bull", regime_ema, version)
    if component == "bull_flow":
        return regime_gate(trend_flow(**kw), "bull", regime_ema, version)
    if component == "bear_shorts":
        return regime_gate(trend_short(**kw), "bear", regime_ema, version)
    if component == "bear_flush":
        return regime_gate(flush_buy(**kw), "bear", regime_ema, version)
    raise ValueError(f"component must be one of {REGIME_COMPONENTS}")


FINALIST_SYSTEMS = ("ema100", "ema150", "ema200", "ema100_conf", "ema100_ma200", "ema100_pshort", "donchian")


def trend_finalist(system: str = "ema100", slope_bars: int = 5, setup_tf: str = "4h", min_categories: int = 3,
                   trend_ma: int = 200, families: str = "all", k_atr: float = 3.0,
                   room_atr: float = 2.0) -> RuleStrategy:
    """The simple trend benchmark and our building blocks added to it, one at a time (run on 4h candles).

    system:
      ema100 / ema150 / ema200  long while the close is above a rising EMA of that length
                                (``ema_trend``, long side only); exit when it closes below
      ema100_conf               ema100, entries also need ``min_categories`` confluence categories
      ema100_ma200              ema100, entries also need the daily close above its ``trend_ma``-day average
      ema100_pshort             ema100 longs, plus shorts on pattern breakdowns while the daily
                                close is below its ``trend_ma``-day average (with confluence);
                                shorts exit when the close goes back above the EMA
      donchian                  Donchian 20/10 breakout, long side only
      ema100_room               ema100, entries also need ``room_atr`` daily ATRs of room to the
                                next major daily resistance (S/R-aware; not one of the finalists)
    Default risk as ``donchian_breakout``: volatility-targeted size, 3 ATR stop, no target.
    """
    from dataclasses import replace

    if system not in FINALIST_SYSTEMS + ("ema100_room",):
        raise ValueError(f"system must be one of {FINALIST_SYSTEMS + ('ema100_room',)}")
    if system == "donchian":
        base = donchian_breakout(entry=20, exit=10)
    else:
        base = ema_trend(length=int(system.split("_")[0][3:]), slope_bars=slope_bars)
    s = replace(base, short_entry=None, short_exit=None, params=dict(base.params))
    conf_long, conf_short = (pattern_confluence(min_categories, setup_tf, k_atr, "1d", setup_tf)
                             if system in ("ema100_conf", "ema100_pshort") else (None, None))
    up = price_close_tf("1d") > ind("sma", length=trend_ma, tf="1d")
    if system == "ema100_conf":
        s.long_entry = s.long_entry & conf_long
    elif system == "ema100_ma200":
        s.long_entry = s.long_entry & up
    elif system == "ema100_room":
        from .conditions import room_to_major
        s.long_entry = s.long_entry & room_to_major("long", room_atr, "1d")
    elif system == "ema100_pshort":
        p = dict(family=families, k_atr=k_atr, tf=setup_tf)
        s.short_entry = (pattern_signal(side="short", **p).within(2) & (close < low.rolling_min(2).shift(1))
                         & conf_short & ~up)
        s.short_exit = close > ind("ema", length=100)
    s.name = f"finalist_{system}"
    s.notes = f"{system} (trend benchmark and building blocks)"
    s.params = dict(system=system, slope_bars=slope_bars, setup_tf=setup_tf, min_categories=min_categories,
                    trend_ma=trend_ma, families=families, k_atr=k_atr, room_atr=room_atr)
    return s


def trend_flow(system: str = "ema150", max_funding: float | None = None, funding_days: float = 3,
               max_oi_rise: float | None = None, oi_days: float = 7, min_taker: float | None = None,
               taker_hours: float = 24, exit_funding: float | None = None,
               avoid_expiry_days: float | None = None) -> RuleStrategy:
    """A finalist trend system with vetoes from derivatives positioning, order flow and the expiry calendar.

    Each option is off when None:
      max_funding        no new long while funding over ``funding_days`` is above this per year
                         (crowded longs), e.g. 0.5
      max_oi_rise        no new long after open interest rose more than this over ``oi_days``
                         (leverage piling in), e.g. 0.3
      min_taker          no new long while market buyers' share of volume over ``taker_hours``
                         is below this (sellers in control), e.g. 0.48
      exit_funding       also close longs when funding goes above this per year
      avoid_expiry_days  no new long within this many days of a monthly options expiry
    Where a coin has no derivatives data (delisted coins, early years) the vetoes don't apply
    and it trades as the plain system (``baat.signals.market_data``).
    """
    from dataclasses import replace

    from .market_data import days_to_expiry, funding_rate, open_interest_change, taker_buy_share

    base = trend_finalist(system=system)
    s = replace(base, params=dict(base.params))
    vetoes = []
    if max_funding is not None:
        vetoes.append(funding_rate(funding_days) > max_funding)
    if max_oi_rise is not None:
        vetoes.append(open_interest_change(oi_days) > max_oi_rise)
    if min_taker is not None:
        vetoes.append(taker_buy_share(taker_hours) < min_taker)
    if avoid_expiry_days is not None:
        vetoes.append(days_to_expiry("monthly") < avoid_expiry_days)
    for v in vetoes:
        s.long_entry = s.long_entry & ~v
    if exit_funding is not None:
        s.long_exit = s.long_exit | (funding_rate(funding_days) > exit_funding)
    opts = dict(max_funding=max_funding, funding_days=funding_days, max_oi_rise=max_oi_rise, oi_days=oi_days,
                min_taker=min_taker, taker_hours=taker_hours, exit_funding=exit_funding,
                avoid_expiry_days=avoid_expiry_days)
    on = {k: v for k, v in opts.items() if v is not None and k in
          ("max_funding", "max_oi_rise", "min_taker", "exit_funding", "avoid_expiry_days")}
    s.name = f"flow_{system}" + "".join(f"_{k}{v:g}" for k, v in on.items())
    s.notes = f"{system} with vetoes {on or 'none'}"
    s.params = dict(system=system, **opts)
    return s


def price_close_tf(tf):
    from .conditions import price
    return price("close", tf=tf)


LIBRARY = {
    "multi_pattern": multi_pattern,
    "pattern_trend": pattern_trend,
    "trend_finalist": trend_finalist,
    "trend_flow": trend_flow,
    "range_trade": range_trade,
    "trend_short": trend_short,
    "flush_buy": flush_buy,
    "regime_component": regime_component,
    "mtf_confluence": mtf_confluence,
    "pattern_breakout": pattern_breakout,
    "donchian_breakout": donchian_breakout,
    "squeeze_breakout": squeeze_breakout,
    "ema_trend_filtered": ema_trend_filtered,
    "ema_trend": ema_trend,
    "rules_ema_cross": ema_cross,
    "sr_bounce": sr_bounce,
    "sr_bounce_level_risk": sr_bounce_level_risk,
    "sr_limit_bounce": sr_limit_bounce,
    "sr_bounce_obv": sr_bounce_obv,
    "sr_bounce_trend": sr_bounce_trend,
    "sr_breakout": sr_breakout,
    "sr_breakout_volume": sr_breakout_volume,
}
