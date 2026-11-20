"""Risk module: entry types, stop/target types, trailing, breakeven, time exits, account limits."""

import math

import numpy as np
import pandas as pd
import pytest

from baat.backtest import (
    AtrStop, AtrTarget, LevelStop, LevelTarget, PercentStop, Risk, RMultipleTarget,
    parse_stop, parse_target, run_backtest,
)
from baat.backtest.strategy import SIGNAL_COLUMNS
from baat.indicators import atr
from baat.signals import LIBRARY
from tests.conftest import make_candles
from tests.test_backtest import COSTS, FLAT, candles

SLIP, TAKER, MAKER = 0.001, 0.001, 0.0005


class Script:
    """Signals and price columns at given rows: {row: {"long_entry": True, "long_entry_price": 99.5}}."""
    name = "script"

    def __init__(self, rows):
        self.rows = rows

    def signals(self, df):
        out = pd.DataFrame(False, index=df.index, columns=SIGNAL_COLUMNS)
        for r, vals in self.rows.items():
            for k, v in vals.items():
                if k not in out.columns:
                    out[k] = np.nan
                out.iloc[r, out.columns.get_loc(k)] = v
        return out


def bt(rows, script, **risk_kw):
    df = candles(rows)
    return df, run_backtest(df, Script(script), risk=Risk(**risk_kw), costs=COSTS)


LIMIT = {19: {"long_entry": True, "long_entry_price": 99.5}}


# --- risk object -------------------------------------------------------------------

def test_backward_compatible_shorthand():
    r = Risk(stop_atr=2.0, target_atr=None)
    assert r.stop_rule == AtrStop(2.0) and r.target_rule is None
    assert Risk().target_rule == AtrTarget(3.0)
    assert Risk(target=RMultipleTarget(2)).target_rule == RMultipleTarget(2)
    with pytest.raises(ValueError):
        Risk(entry="stop")


def test_stop_and_target_rules():
    assert LevelStop(0.25).price(100, 1, 2, 98) == pytest.approx(97.5)
    assert LevelStop(0.25).price(100, 1, 2, 101) == pytest.approx(97.0)      # wrong side -> ATR 1.5
    assert LevelStop(0.25).price(100, -1, 2, 102) == pytest.approx(102.5)
    assert LevelStop(0.25).price(100, 1, 2, math.nan) == pytest.approx(97.0)
    assert PercentStop(0.02).price(100, -1, 2, None) == pytest.approx(102)
    assert RMultipleTarget(2).price(100, 1, 2, 97, None) == pytest.approx(106)
    assert LevelTarget(0.1).price(100, 1, 2, 97, 104) == pytest.approx(103.8)
    assert LevelTarget(0.1).price(100, 1, 2, 97, 99) == pytest.approx(106)   # wrong side -> 2R
    assert Risk(min_reward_r=1.5).reward_ok(100, 98, 102.9) is False
    assert Risk(min_reward_r=1.5).reward_ok(100, 98, 103.0) is True


def test_parse_specs():
    assert parse_stop("level:0.5") == LevelStop(0.5)
    assert parse_stop("pct:0.01") == PercentStop(0.01)
    assert parse_target("r:2.5") == RMultipleTarget(2.5)
    assert parse_target("level") == LevelTarget(0.1)
    assert parse_target("none") is None
    with pytest.raises(ValueError):
        parse_stop("magic:1")


# --- limit entries -------------------------------------------------------------------

def test_limit_fills_at_price_with_maker_fee():
    _, r = bt([FLAT, FLAT], LIMIT, entry="limit")
    t = r.trades.iloc[0]
    assert t.entry_type == "limit" and t.entry_price == pytest.approx(99.5)
    assert t.initial_stop == pytest.approx(99.5 - 3.0) and t.target == pytest.approx(99.5 + 6.0)
    assert t.fees == pytest.approx(t.qty * 99.5 * MAKER + t.qty * t.exit_price * TAKER)


def test_limit_fills_at_better_open():
    _, r = bt([(99.2, 99.6, 99.0, 99.3), FLAT], LIMIT, entry="limit")
    assert r.trades.iloc[0].entry_price == pytest.approx(99.2)


def test_limit_expires():
    above = (100.0, 100.5, 99.8, 100.0)
    _, r = bt([above, above, above, FLAT, FLAT], LIMIT, entry="limit", limit_bars=3)
    assert r.trades.empty


def test_limit_ignored_with_market_entry_and_vice_versa():
    _, r = bt([FLAT, FLAT], LIMIT, entry="market")
    assert r.trades.iloc[0].entry_type == "market"
    _, r = bt([FLAT, FLAT], {19: {"long_entry": True}}, entry="limit")   # no price -> no order
    assert r.trades.empty


def test_limit_fill_candle_counts_stop_but_not_target():
    _, r = bt([(100, 106, 99, 105), FLAT, FLAT], LIMIT, entry="limit")
    assert r.trades.iloc[0].exit_reason == "end_of_data"
    _, r = bt([(100, 100.5, 96, 97)], LIMIT, entry="limit")
    t = r.trades.iloc[0]
    assert t.exit_reason == "stop" and t.exit_price == pytest.approx(96.5 * (1 - SLIP))


def test_limit_gap_past_stop_is_skipped():
    _, r = bt([(96.0, 96.4, 95.5, 96.0), FLAT], LIMIT, entry="limit")
    assert r.trades.empty


# --- level-based stops and targets, min reward ------------------------------------------

def test_level_stop_and_target_from_strategy_columns():
    script = {19: {"long_entry": True, "long_stop_level": 98.0, "long_target_level": 104.0}}
    _, r = bt([FLAT, FLAT], script, stop=LevelStop(0.25), target=LevelTarget(0.1))
    t = r.trades.iloc[0]
    assert t.initial_stop == pytest.approx(98.0 - 0.5)
    assert t.target == pytest.approx(104.0 - 0.2)


def test_min_reward_skips_poor_trades():
    script = {19: {"long_entry": True, "long_stop_level": 98.0, "long_target_level": 101.0}}
    _, r = bt([FLAT, FLAT], script, stop=LevelStop(0.25), target=LevelTarget(0.1), min_reward_r=1.5)
    assert r.trades.empty


# --- trailing, breakeven, time ---------------------------------------------------------------

def test_trailing_stop_follows_price_up_only():
    rows = [(100, 102, 99.5, 101.5), (101.5, 103.5, 101, 103), (103, 104, 102.5, 103.5),
            (103.5, 103.6, 100, 100.5)]
    df, r = bt(rows, {19: {"long_entry": True}}, trail_atr=1.0, target=None)
    t = r.trades.iloc[0]
    a, c = atr(df).to_numpy(), df["close"].to_numpy()
    stop = 100.0 * (1 + SLIP) - 1.5 * a[19]
    for i in (20, 21, 22):
        stop = max(stop, c[i] - a[i])
    assert t.exit_reason == "moved_stop"
    assert t.stop == pytest.approx(stop)
    assert t.exit_price == pytest.approx(stop * (1 - SLIP))


def test_breakeven_moves_stop_to_entry():
    entry = 100.0 * (1 + SLIP)
    rows = [(100, 103.5, 99.8, 103.4), (103.4, 103.5, 99.0, 99.5)]
    _, r = bt(rows, {19: {"long_entry": True}}, breakeven_r=1.0, target=None)
    t = r.trades.iloc[0]
    assert t.stop == pytest.approx(entry) and t.exit_reason == "moved_stop"
    assert t.exit_price == pytest.approx(entry * (1 - SLIP))


def test_max_bars_exits_at_next_open():
    rows = [FLAT, FLAT, FLAT, (100.4, 101, 99, 100)]
    df, r = bt(rows, {19: {"long_entry": True}}, max_bars=3, target=None)
    t = r.trades.iloc[0]
    assert t.exit_reason == "time" and t.exit_time == df.index[23]
    assert t.exit_price == pytest.approx(100.4 * (1 - SLIP))


# --- account limits --------------------------------------------------------------------

LOSS = (100, 100.5, 96.0, 96.5)   # hits the 97.1 stop


def test_daily_loss_blocks_rest_of_day_only():
    # loss at 21:00 on day 1; signal at 21:00 (entry 22:00) blocked; signal at 00:00 day 2 taken
    rows = [FLAT, LOSS, FLAT, FLAT, FLAT, FLAT, FLAT]
    script = {19: {"long_entry": True}, 21: {"long_entry": True}, 24: {"long_entry": True}}
    df, r = bt(rows, script, max_daily_loss=0.005)
    assert [e["event"] for e in r.events] == ["daily_loss_limit"]
    assert list(r.trades["entry_time"]) == [df.index[20], df.index[25]]
    assert r.metrics["daily_limit_hits"] == 1


def test_kill_switch_stops_for_good():
    rows = [FLAT, LOSS, FLAT, FLAT, FLAT, FLAT, FLAT]
    script = {19: {"long_entry": True}, 24: {"long_entry": True}}
    _, r = bt(rows, script, max_drawdown=0.005)
    assert len(r.trades) == 1 and r.metrics["kill_switch"]
    assert r.events[0]["event"] == "kill_switch"


def test_daily_loss_closes_open_position_at_close():
    rows = [FLAT, (100, 100.5, 98.0, 98.2), FLAT, FLAT]   # -0.6% open loss, stop not hit
    _, r = bt(rows, {19: {"long_entry": True}}, max_daily_loss=0.005, target=None)
    t = r.trades.iloc[0]
    assert t.exit_reason == "daily_loss" and t.exit_price == pytest.approx(98.2 * (1 - SLIP))


# --- whole simulation stays look-ahead free with the new rules ------------------------------

def test_no_look_ahead_with_limits_and_trailing():
    df = make_candles(n=1500, freq="1h", seed=31)
    strat = LIBRARY["sr_limit_bounce"](lookback=200)
    risk = Risk(entry="limit", stop=LevelStop(0.5), target=LevelTarget(), trail_atr=2.0,
                breakeven_r=1.0, max_bars=48, min_reward_r=1.0, max_daily_loss=0.05)
    pos = 1000
    scrambled = df.copy()
    scrambled.iloc[pos + 1:, :4] = scrambled.iloc[pos + 1:, :4].to_numpy()[::-1]
    a = run_backtest(df, strat, risk=risk, costs=COSTS)
    b = run_backtest(scrambled, strat, risk=risk, costs=COSTS)
    assert len(a.trades) > 5
    cut = df.index[pos]
    pd.testing.assert_series_equal(a.equity[:cut], b.equity[:cut])
    pd.testing.assert_frame_equal(a.trades[a.trades["exit_time"] <= cut].reset_index(drop=True),
                                  b.trades[b.trades["exit_time"] <= cut].reset_index(drop=True))


# --- volatility-targeted sizing ------------------------------------------------------------

def test_vol_target_sizing_formula():
    from baat.backtest.risk import Risk as R
    r = R(sizing="vol_target", vol_target=0.25)
    qty = r.size(10_000, 100.0, 95.0, COSTS, ann_vol=0.5)
    assert qty * 100.0 == pytest.approx(10_000 * 0.25 / 0.5)       # 5,000 notional
    assert r.size(10_000, 100.0, 95.0, COSTS, ann_vol=float("nan")) == 0.0
    capped = R(sizing="vol_target", vol_target=1.0, max_leverage=2).size(10_000, 100, 95, COSTS, 0.1)
    assert capped * 100 == pytest.approx(20_000)
    with pytest.raises(ValueError):
        R(sizing="kelly")


def test_vol_target_in_engine_uses_volatility_known_before_entry():
    df = make_candles(n=400, freq="1h", seed=12)
    script = {300: {"long_entry": True}}
    res = run_backtest(df, Script(script), risk=Risk(sizing="vol_target", vol_target=0.2, max_leverage=50),
                       costs=COSTS)
    t = res.trades.iloc[0]
    vol = (np.log(df["close"]).diff().rolling(60).std() * np.sqrt(365 * 24)).iloc[300]
    assert t.notional == pytest.approx(10_000 * 0.2 / vol, rel=1e-9)


# --- partial take-profit and excursion stats ------------------------------------------------

def test_partial_profit_then_breakeven_stop():
    # entry 100.1, stop 97.1 (unit risk 3): partial at 1R = 103.1, then stop moves to entry
    rows = [(100, 103.5, 99.5, 103.2), (103, 103.4, 99.0, 99.5)]
    _, r = bt(rows, {19: {"long_entry": True}}, target=None, partial_r=1.0, partial_frac=0.5)
    t = r.trades.iloc[0]
    entry = 100.0 * (1 + SLIP)
    qty = 10_000 * 0.01 / 3.0
    assert t.partial_price == pytest.approx(entry + 3.0) and t.partial_qty == pytest.approx(qty / 2)
    assert t.exit_reason == "moved_stop" and t.stop == pytest.approx(entry)
    exit_px = entry * (1 - SLIP)
    gross = qty / 2 * 3.0 + qty / 2 * (exit_px - entry)
    fees = qty * entry * TAKER + qty / 2 * (entry + 3.0) * MAKER + qty / 2 * exit_px * TAKER
    assert t.pnl == pytest.approx(gross - fees)
    assert t.qty == pytest.approx(qty)                          # reported size is the original
    assert r.equity.iloc[-1] == pytest.approx(10_000 + t.pnl)


def test_stop_on_the_same_candle_beats_the_partial():
    _, r = bt([(100, 103.5, 96.5, 98)], {19: {"long_entry": True}}, target=None, partial_r=1.0)
    t = r.trades.iloc[0]
    assert t.exit_reason == "stop" and np.isnan(t.partial_price)


def test_partial_skipped_when_target_comes_first():
    _, r = bt([(100, 103.5, 99.5, 103)], {19: {"long_entry": True}}, target=AtrTarget(1.0), partial_r=1.0)
    t = r.trades.iloc[0]
    assert t.exit_reason == "target" and np.isnan(t.partial_price)


def test_partial_frac_validated():
    with pytest.raises(ValueError):
        Risk(partial_frac=1.0)


def test_excursion_stats():
    rows = [(100, 102.5, 99.5, 102), (102, 102.2, 96.5, 97)]     # up to 102.5, then stopped
    _, r = bt(rows, {19: {"long_entry": True}})
    t = r.trades.iloc[0]
    entry = 100.0 * (1 + SLIP)
    assert t.best_price == pytest.approx(102.5)
    assert t.mfe_r == pytest.approx((102.5 - entry) / 3.0)
    assert t.mae_r == pytest.approx((96.5 - entry) / 3.0)
    assert t.target_progress == pytest.approx((102.5 - entry) / 6.0)


def test_risk_presets():
    from baat.backtest import RISK_PRESETS, risk_preset
    assert {"basic", "pattern", "pattern_managed", "pattern_partial", "trend_vol"} <= set(RISK_PRESETS)
    m = risk_preset("pattern_managed")
    assert m.breakeven_r == 1.0 and m.trail_atr == 3.0 and isinstance(m.stop_rule, LevelStop)
    assert risk_preset("pattern", max_bars=96).max_bars == 96
    assert RISK_PRESETS["pattern"].max_bars is None            # presets aren't modified
    with pytest.raises(KeyError):
        risk_preset("yolo")


def test_trailing_waits_for_trail_after_r():
    # entry 100.1, unit risk 3; first candle +0.6R only: a 1-ATR trail would tighten, trail_after_r=1 must not
    rows = [(100, 101.9, 99.8, 101.8), (101.8, 101.9, 99.6, 99.8), FLAT]
    _, early = bt(rows, {19: {"long_entry": True}}, target=None, trail_atr=1.0)
    _, late = bt(rows, {19: {"long_entry": True}}, target=None, trail_atr=1.0, trail_after_r=1.0)
    assert early.trades.iloc[0].exit_reason == "moved_stop"     # trailed up and got hit at ~99.6
    assert late.trades.iloc[0].exit_reason == "end_of_data"     # stop stayed at 97.1
    assert late.trades.iloc[0].stop == pytest.approx(100.0 * (1 + SLIP) - 3.0)


# --- target ladder (TP1 / TP2) ---------------------------------------------------------------

def test_ladder_tp1_then_tp2_from_strategy_levels():
    # entry 100.1 (stop 97.1); TP1 102 (half), TP2 104 (rest); stop to entry after TP1
    rows = [(100, 102.5, 99.8, 102.3), (102.3, 104.5, 102.0, 104.2)]
    script = {19: {"long_entry": True, "long_tp1_level": 102.0, "long_tp2_level": 104.0}}
    _, r = bt(rows, script, target=None, take_profits=(("tp1", 0.5), ("tp2", 0.5)))
    t = r.trades.iloc[0]
    entry, qty = 100.0 * (1 + SLIP), 10_000 * 0.01 / 3.0
    assert t.exit_reason == "tp2" and t.exit_price == pytest.approx(104.0)
    assert t.partial_price == pytest.approx(102.0) and t.tp_hits == 2
    gross = qty / 2 * (102 - entry) + qty / 2 * (104 - entry)
    fees = qty * entry * TAKER + qty / 2 * 102 * MAKER + qty / 2 * 104 * MAKER
    assert t.pnl == pytest.approx(gross - fees)


def test_ladder_breakeven_after_tp1():
    rows = [(100, 102.5, 99.8, 102.3), (102.3, 102.4, 99.0, 99.5)]
    script = {19: {"long_entry": True, "long_tp1_level": 102.0, "long_tp2_level": 104.0}}
    _, r = bt(rows, script, target=None, take_profits=(("tp1", 0.5), ("tp2", 0.5)))
    t = r.trades.iloc[0]
    assert t.exit_reason == "moved_stop" and t.stop == pytest.approx(100.0 * (1 + SLIP)) and t.tp_hits == 1


def test_ladder_r_multiples_and_missing_levels():
    rows = [(100, 103.5, 99.8, 103.2), (103.2, 103.6, 102.8, 103.0)]
    # tp1 missing (NaN) -> skipped; r:1 = 103.1 takes 30%; remainder exits at the end
    script = {19: {"long_entry": True, "long_tp2_level": float("nan")}}
    _, r = bt(rows, script, target=None, take_profits=(("tp1", 0.5), ("r:1", 0.3)))
    t = r.trades.iloc[0]
    assert t.partial_price == pytest.approx(100.0 * (1 + SLIP) + 3.0)
    assert t.partial_qty == pytest.approx(0.3 * t.qty)
    assert t.exit_reason == "end_of_data"


def test_ladder_validation():
    with pytest.raises(ValueError):
        Risk(take_profits=(("tp9", 0.5),))
    with pytest.raises(ValueError):
        Risk(take_profits=(("tp1", 0.7), ("tp2", 0.6)))


def test_ladder_skips_levels_closer_than_min_r():
    rows = [(100, 101.0, 99.8, 100.9), (100.9, 104.5, 100.5, 104.2)]
    script = {19: {"long_entry": True, "long_tp1_level": 100.6, "long_tp2_level": 104.0}}   # tp1 only 0.17R away
    _, r = bt(rows, script, target=None, take_profits=(("tp1", 0.5), ("tp2", 0.5)), ladder_min_r=1.0)
    t = r.trades.iloc[0]
    # tp1 skipped; tp2 takes its 50% at 104; the other half is still open at the end
    assert t.partial_price == pytest.approx(104.0) and t.tp_hits == 1
    assert t.partial_qty == pytest.approx(t.qty / 2) and t.exit_reason == "end_of_data"


def test_stop_distance_caps():
    from baat.backtest import LevelStop
    r = Risk(stop=LevelStop(0.1), max_stop_atr=1.0)
    # pattern level far away (90): capped to 1 ATR (2) below the entry
    stop, _ = r.stop_and_target(100.0, 1, 2.0, stop_level=90.0)
    assert stop == pytest.approx(98.0)
    # pattern level already closer than the cap: kept
    stop, _ = r.stop_and_target(100.0, 1, 2.0, stop_level=99.5)
    assert stop == pytest.approx(99.5 - 0.2)
    # percentage cap, shorts
    stop, _ = Risk(stop=LevelStop(0.1), max_stop_pct=0.01).stop_and_target(100.0, -1, 2.0, stop_level=110.0)
    assert stop == pytest.approx(101.0)
    assert "at most 1 ATR" in r.describe()
