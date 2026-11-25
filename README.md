# baat

Research toward automated crypto trading, starting from support/resistance
(S/R) levels found in Binance historical candles.

Current state: a clean data pipeline, a frozen reference dataset, S/R level
detection and charts. Signals, backtesting and execution are the next stages.

Goals and the bar every strategy is judged against: [GOALS.md](GOALS.md).

## Visual checking in Wickline (viz branch)

`wickline/` holds a copy of Wickline, a TradingView-style charting app (MIT,
see `wickline/UPSTREAM.md`), wired to baat: export a run with
`scripts/wickline_export.py`, start `npm start` in `wickline/`, and open it from
the **baat** panel. Patterns (geometry, stop, target), backtest trades, raw
signals, confluence zones and indicator lines are drawn on real charts at any
timeframe; patterns can be labelled Good / Bad / Unsure (saved to
`experiments/labels/wickline/`), and new runs started from the panel. Details:
`wickline/BAAT.md`.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Quick start

```python
from baat.data import load_ohlcv
from baat.levels import levels_as_of, rolling_levels

df = load_ohlcv("BTCUSDT", "1h", split="train")   # frozen reference data

# Levels as a strategy would have known them after the 2025-09-15 12:00 candle closed
levels, band = levels_as_of(df, "2025-09-15 12:00", lookback=720)

# The same, for every candle (one row per level per candle)
history = rolling_levels(df, lookback=720, top=5)
```

Chart levels, pivots and indicators to HTML:

```bash
python scripts/plot_levels.py --tf 1h --start 2025-09-01 --end 2025-10-01 --causal --history 3 --show
```

Without `--causal` the chart uses the original whole-window method.

## Data

### Reference dataset (committed, frozen)

`data/reference/v1/` holds BTCUSDT spot candles from **2025-02-01 to
2025-11-30** at 1m, 15m, 1h, 4h and 1d (zstd parquet, about 26 MB). The
coarser timeframes are resampled from 1m and were checked against Binance's
own 1h candles. `MANIFEST.json` records rows, date range and a sha256 for
every file; `tests/test_reference.py` fails if anything changes.

Rules:

- **All strategy research runs on the reference data by default**, so
  results stay comparable between experiments.
- **Never modify a version.** For a new snapshot, build `v2` next to `v1`
  with `scripts/build_reference.py`. Results from different versions are
  not comparable.
- **Train / holdout split.** `train` is Feb to Sep 2025, `holdout` is Oct to
  Nov 2025. Tune on `train`; evaluate on `holdout` only when a strategy is
  close to final. Every look at the holdout makes it less useful.

```python
load_ohlcv("BTCUSDT", "4h")                     # everything
load_ohlcv("BTCUSDT", "4h", split="train")      # tuning
load_ohlcv("BTCUSDT", "4h", split="holdout")    # final checks only
load_ohlcv("BTCUSDT", "5m")                     # any other timeframe is resampled from 1m
```

### Many coins and years: the Hugging Face dataset

[rogerdehe/klines-binance](https://huggingface.co/datasets/rogerdehe/klines-binance)
is a third-party copy of Binance klines: USDT perpetual futures from 2020-05
(delisted coins included, plus funding rates for many) and spot (BTCUSDT
from 2020-01 to late 2026). One command turns it into a reference set in the same format as
v1:

```bash
pip install -e ".[hf]"
```

```bash
python scripts/import_hf_klines.py --symbols BTCUSDT --market spot --check-only --compare-v1
```

```bash
python scripts/import_hf_klines.py --symbols BTCUSDT,ETHUSDT,SOLUSDT,BNBUSDT,XRPUSDT --compare-v1
```

- The first command writes nothing: it checks the dataset against v1 (which
  came straight from Binance) over Feb to Nov 2025. Expect "matches v1"
  before trusting it.
- The second writes `data/reference/v2/` (futures, 1m plus 5m/15m/1h/4h/1d,
  about 100-150 MB per coin; `--timeframe 15m` is ~15x smaller). Files are
  downloaded once to `data/raw/hf/` and reused. The parquet files stay out of
  git; `MANIFEST.json` (checksums, splits, gaps per coin) can be committed.
- Default splits: `train` 2020 to 2023, `validation` 2024 to Jan 2025,
  `seen` Feb to Nov 2025 (the v1 period, already looked at), `holdout` Dec
  2025 on. `--split NAME=START:END` replaces them.
- **Limit:** the dataset has no taker-buy volume, so CVD, taker buy ratio and
  the "flow" confluence category are unavailable (they read as "not met");
  everything else works.

Then use it with `BAAT_REFERENCE_VERSION=v2` (PowerShell:
`$env:BAAT_REFERENCE_VERSION="v2"`), or `--version v2` in
`run_experiment.py`. Every script takes `--symbol` and any split name, and an
experiment can run on several coins at once (see Experiments).

### Funding, open interest and order flow (derivatives mirror)

```bash
python scripts/import_derivs.py --symbols-file experiments/universes/research_v3.txt --check
```

From the Hugging Face dataset `linxy/USDT-M_Perpetual_Futures` (MIT), a
daily-updated mirror of Binance's public futures data for currently trading
coins (delisted ones are skipped): funding history, 5-minute open interest
and long/short ratios, and candles with taker buy volume (which brings the
order-flow building blocks back). Stored in `data/derivs/`, read with
`baat.data.derivs.load_funding`, `load_metrics`, `load_flow`. `--check`
compares the mirror's candles with reference set v3 (both are Binance data,
so they should match) and summarises funding per coin.

### CME futures and the options expiry calendar

```bash
python scripts/import_market_extras.py
```

CME bitcoin futures candles from Yahoo Finance (daily since 2017, hourly for
about two years) for the weekend-gap idea, and the Deribit expiry calendar
(08:00 UTC Fridays; monthly and quarterly marked) built from the rule.
Stored in `data/extras/`.

### Adding more data (manual downloads)

1. **Download** Binance spot monthly **1m** klines (other timeframes are built
   from 1m), e.g. `BTCUSDT-1m-2024-01.zip`.
2. **Put them in** `data/raw/binance/spot/klines/<SYMBOL>/1m/`. Either the
   zips or the extracted CSVs work, in any subfolder; checksum files are
   optional.
3. **Quick use:** `load_ohlcv("BTCUSDT", "4h", source="cache")`.
4. **For research, freeze them as a new reference set:**

   ```bash
   python scripts/build_reference.py data/raw/binance/spot/klines/BTCUSDT/1m/* --symbol BTCUSDT --version v2 --holdout-start 2025-01-01 --local-only
   ```

   - `--local-only` keeps the large parquet files out of git (GitHub refuses
     files over 100 MB) and commits only `MANIFEST.json`, whose checksums
     still pin the exact data.
   - `--timeframes` chooses what to store; anything else is resampled on
     load.
   - `--allow-gaps` accepts exchange outages.
5. **Switch every script to it:** set `BAAT_REFERENCE_VERSION=v2`.

### More data (downloaded once, not committed)

```bash
python scripts/download_binance.py BTCUSDT 2020-01 2025-11
```

Monthly 1m files go to `data/raw/` and are verified against Binance's
checksums; files already present are skipped, so re-running is cheap. Read
them with `load_ohlcv(..., source="cache")`, which builds a parquet cache
under `data/cache/` on first use. Both folders are gitignored. Set
`BAAT_DATA_DIR` to keep data somewhere other than `./data`.

### Candle format

Every function takes and returns the same frame: a UTC `DatetimeIndex` of
candle open times and columns `open, high, low, close, volume,
quote_volume, trades, taker_buy_base, taker_buy_quote`. Sell-side taker
volume is `volume - taker_buy_base`. See `src/baat/data/schema.py`.

## Layout

```
src/baat/
  data/         parse Binance files, validate, resample, download, load_ohlcv
  indicators/   plug-in registry: EMA, SMA, RSI, ATR, VWAP, OBV, MACD,
                Bollinger, ADX, taker buy ratio, nearest S/R, ...
  levels/       S/R: pivots -> clusters -> scored levels
  edge/         edge study: level touches, outcomes, placebo comparison
  backtest/     simulator: costs, risk/sizing, engine, metrics, benchmarks
  experiments/  experiment runner and statistics (Deflated Sharpe)
  signals/      condition builder and strategy library (plug-and-play rules)
  viz/          plotly charts (drawing only)
  execution/    (later) paper/live trading
scripts/        command-line entry points
strategies/     your own strategy files (run with backtest.py --file)
experiments/    experiment files and trials.jsonl, the log of every trial
tests/          pytest; fixtures pin S/R and indicator output
data/reference/ frozen datasets (committed)
archive/        the earlier Coinbase API attempt, kept for reference
```

Exploration belongs in notebooks or scratch scripts; move code into
`src/baat` once it works, with a test.

## How S/R levels are built

1. **Pivots**: a swing high is a candle whose high is the highest of the 8
   candles either side (swing lows likewise).
2. **Swing size**: each pivot is ranked by how far price moved away from it
   within that window.
3. **Clusters**: pivot prices within `0.15 x median ATR` of each other are
   grouped into one level.
4. **Score**: `sum(1/rank) x touches^1.5 / (1 + mean_rank/10)` across the
   pivots touching the level.

### Two versions: whole-window and causal

- `build_sr_levels(df)` is the original method, unchanged and pinned by
  tests. It looks at the whole window at once, including candles after each
  pivot and pivots that weren't confirmed yet. **Charts and exploration
  only.**
- `levels_as_of(df, t)` and `rolling_levels(df)` use only what was known
  when candle `t` closed:
  - a pivot counts once the 8 candles after it have closed;
  - only pivots from the last `lookback` candles (default 720, i.e. 30 days
    of 1h) are used, and the band width comes from the ATR over those same
    candles;
  - a decision based on levels as of `t` can act at the open of the next
    candle.

  Tests prove this: replacing every candle after `t` with random data never
  changes the levels at `t`. **Use these for anything that simulates
  trading.**

### Known issues (next milestone)

Scoring is still the original formula, in both versions:

- **Window-dependent ranking**: `1/rank` changes with the window length;
  measuring swing size in ATR units would make scores comparable.
- **Cluster drift**: clusters grow around a moving mean and can become wider
  than intended.
- **Equal highs/lows** next to each other are both counted as pivots.
- The score ignores recency, breaks through the level, support turning into
  resistance, and volume.

## Edge study: do levels work?

```bash
python scripts/edge_study.py                      # 1h, train split
python scripts/edge_study.py --tf 4h
python scripts/edge_study.py --chart-start 2025-09-01 --chart-end 2025-10-01 --show
```

How a touch is measured (all on causal levels):

1. **Touch:** a candle trades at a top-5 level that was known before the
   candle opened, coming from one side. From above, the level is support
   (expect a bounce up); from below, it's resistance (expect a turn down).
2. **Outcome**, measured from the level:
   - **hit**: price moves 2 ATR away in the expected direction;
   - **miss**: price breaks 1 ATR through the level first;
   - **timeout**: neither happens within 48 candles.

   If one candle reaches both target and stop, it counts as a miss.
3. **Placebo:** the same measurement on the real levels moved up or down by
   a random 1 to 4 ATR, repeated 200 times. This shows what chance looks
   like.

Output:
- a table (real vs placebo, split by support/resistance and by level rank)
  and a one-line verdict;
- a CSV of every touch;
- a chart showing each prediction: when the level appeared, where price
  touched it, and whether it hit or missed.

**Result so far (train split, current scoring): the levels show no edge.**
See the CHANGELOG entry for the numbers.

### Round 2: bounce vs sweep vs break

```bash
python scripts/event_study.py                       # all three events, pivot levels, 1h
python scripts/event_study.py --levels round --tf 4h
python scripts/event_study.py --event break --levels round --show   # with chart
```

Each event is entered at the next open (what a strategy could actually do)
and compared with placebo levels. Every test is logged in
`experiments/event_tests.jsonl`, and the script says how many tests have
been run, so a "5%" result can be read in context.

## Chart patterns

```bash
python scripts/pattern_gallery.py --tf 15m              # visual review page for every pattern type
python scripts/pattern_gallery.py --tf 15m --pattern cup_handle --max 40
python scripts/backtest.py --strategy pattern_breakout --param family=flag --tf 15m
python scripts/pattern_study.py --tf 1m                 # accuracy vs random entries (logged as tests)
```

Families and the patterns they find:

| `family` | Patterns |
|---|---|
| `double` | double bottom, double top |
| `head_shoulders` | head and shoulders, inverse head and shoulders |
| `spring` | spring, upthrust (Wyckoff) |
| `cup_handle` | cup and handle, inverted cup and handle |
| `flag` | bull/bear flag, bull/bear pennant |
| `converging` | ascending/descending/symmetrical triangle, rising/falling wedge |
| `rectangle` | trading range (fake-outs allowed; optional failed-break mode) |

Every detection records its trigger candle, direction, invalidation level
(stop) and measured-move target.

**Review gallery:** open the HTML page, mark each detection Good / Bad /
Unsure, then "Download labels" and save the file in `experiments/labels/`.
Those labels are how we'll tune the detectors.

**As a strategy:** `pattern_breakout(family, only="falling wedge,...")`
enters on the trigger, stops at the invalidation level and targets the
measured move.

- **Swings:** a causal ZigZag (`baat.levels.zigzag`). A swing counts only
  once price has reversed `k_atr` ATR from it.
- **Patterns** (`baat.patterns.detect`): double top/bottom, head and
  shoulders (and inverse), spring/upthrust. Each triggers on a candle
  close, after all its swings are confirmed.
- **Accuracy:** each detection enters at the next open and is followed to
  an ATR target or stop, compared with random entries.
- **Costs:** reported separately in R, so "accurate" and "profitable" stay
  apart.

## Indicators (plug-in)

Every indicator is registered by name and called the same way, so
strategies can combine them freely:

```python
from baat.indicators import available, compute, add_indicators

available()                                   # names, descriptions, defaults
compute(df, "obv")                            # one indicator
df2 = add_indicators(df, ["obv", ("ema", {"length": 50}), "adx", "sr_nearest"])
```

To add your own, write a function and register it:

```python
from baat.indicators import register

@register("range_pct", "Candle range as % of close", length=1)
def range_pct(df, length):
    return ((df["high"] - df["low"]) / df["close"] * 100).rolling(length).mean().rename("range_pct")
```

Every registered indicator is tested automatically for look-ahead: changing
candles after `t` must never change its value at `t`.

## Building strategies (plug and play)

Rules are built from any registered indicator and combined with `&` (and),
`|` (or), `~` (not):

```python
from baat.signals import RuleStrategy, ind, close, touched_support, touched_resistance

obv, rsi = ind("obv"), ind("rsi", length=14)
strategy = RuleStrategy(
    long_entry=touched_support() & obv.rising(10) & (rsi < 60),
    short_entry=touched_resistance() & obv.falling(10) & (rsi > 40),
    long_exit=rsi > 75,
    name="my_idea",
)
```

Building blocks:

| What | Examples |
|---|---|
| Indicators | `ind("rsi", length=14)`, `ind("macd", column="macd_signal")`, `ind("adx")` |
| Prices | `close`, `open_`, `high`, `low`, `volume` |
| Compare | `rsi < 30`, `close > ind("ema", length=200)`, `obv > obv.shift(5)` |
| Arithmetic | `(close - ind("sma", length=20)) / ind("atr")` |
| Direction | `obv.rising(10)`, `rsi.falling(3)`, `fast.crosses_above(slow)` |
| Timing | `cond.within(3)` (true on any of the last 3 candles), `x.shift(n)` (n candles ago) |
| Compression | `bb_squeeze(0.2)`, `narrow_range(7)`, `inside_bar()`, `low_volatility(0.8)`, `compression("nr7")` |
| Room to run | `room_to_resistance(4, tf="1d", lookback=120)`, `room_to_support(...)`: at least N ATR to the next S/R level |
| Fibonacci | `in_fib_zone(0.5, 0.618, "long", tf="4h")`, `fib("fib_618")`, `fib_target("proj", 1.618)` (anchored to confirmed swings) |
| Order flow | `cvd_rising(10)`, `cvd_falling(10)`, `absorption()`, `divergence("cvd", "long")` |
| Structure | `structure_trend("long", tf="4h")`, `structure_break("bos" or "choch", "long")`, `divergence("rsi", "short")` |
| Regime | `trending(0.3)` (efficiency ratio), `ranging(61.8)` (choppiness index) |
| Levels hub | `at_zone("long", max_atr=0.5, min_strength=2)`, `zone_level("long", 1)`, `level("period_levels", "prev_d_high")`, `level("volume_profile", "w_poc", period="W")`, `level("anchored_vwap", "avwap_swing_low")` |
| Confluence | `at_least_categories(3, trend=[...], momentum=[...], flow=[...], level=..., regime=...)`: each category counts once |
| S/R | `touched_support()`, `touched_resistance()`, `broke_resistance(buffer_atr=0.25)`, `broke_support()`, `near_support(atr_mult=0.5)` |

Rules can't look into the future: `shift` refuses negative values, and
every indicator and library strategy is tested for look-ahead.

Three ways to run a strategy:

```bash
python scripts/backtest.py --list                                  # built-in and library strategies
python scripts/backtest.py --strategy sr_bounce_obv --param obv_bars=20
python scripts/backtest.py --file strategies/example_sr_obv_rsi.py # your own file
```

For your own file, copy `strategies/example_sr_obv_rsi.py`, change the
rules, and run it with `--file`.

## Levels hub and confluence zones

Reference levels from many sources, all causal:

| Source | Levels |
|---|---|
| `period_levels` | previous day / week / month high, low, close; current period open |
| `session_levels` | high and low of the last completed Asia (00-08 UTC), London (07-16), New York (13-21) session |
| `volume_profile` | previous period's point of control and value area high/low (70% of volume) |
| `anchored_vwap` | VWAP from the latest confirmed swing low / high, or week / month start |
| `fib` | retracements (0.382-0.786), extensions (1.272-2.0) and A-B-C projections of the latest confirmed swing leg |
| pivots, round numbers | the S/R levels, and round numbers scaled to the coin's price (`step="auto"`: $1,000 for BTC at 30,000, $100 for ETH at 2,000, $0.01 for XRP at 0.50) |

`confluence_zones` groups levels within `zone_atr` ATR of each other. A
zone's **strength** is the number of *different kinds* of level in it (a
0.618 retracement + weekly low + point of control = 3). Use zones as
entry conditions (`at_zone`) or as take-profit levels (`zone_level`).

## Confluence by category

Indicators measuring the same thing shouldn't be counted as separate
agreements (RSI, Stochastic and MACD are all momentum).
`at_least_categories` counts at most one point per category:

```python
confluence = at_least_categories(3,
    trend=[daily_up, structure_trend("long", tf="4h")],
    momentum=[ind("rsi", tf="1h") > 50, ind("macd", column="macd_hist", tf="1h") > 0],
    flow=[cvd_rising(16), ind("taker_buy_ratio", length=4) > 0.5],
    level=room_to_resistance(2.0, tf="4h"),
    regime=trending(0.3, tf="4h"),
)
```

## Every pattern at once

`multi_pattern` watches **all pattern families at the same time** (cup and
handle, flags/pennants, rectangles, triangles/wedges, head and shoulders,
double tops/bottoms, springs/upthrusts). Whichever one breaks out on the
setup timeframe, is triggered on the strategy's timeframe, and passes the
category confluence gets traded:
- **stop:** the pattern's invalidation level;
- **TP1:** the next confluence zone (or the Fibonacci 1.0 projection);
- **TP2:** the pattern's measured move;
- **default risk** `pattern_ladder`: half at each target, stop to entry
  after TP1, targets closer than 1R skipped, trailing after 2R.

```bash
python scripts/backtest.py --strategy multi_pattern --tf 15m --param setup_tf=4h --param min_categories=3
python scripts/run_experiment.py experiments/multi_pattern.py
```

## Interactive explorer

```bash
python scripts/explore.py --strategy multi_pattern --tf 15m --zones
python scripts/explore.py --patterns-only --pattern-tf 4h --pattern all
python scripts/explore.py --strategy multi_pattern --symbol ETHUSDT --split train --start 2022-01-01 --end 2022-04-01 --zones
```

On long data (v2) use `--start/--end` to show a few months: the backtest
still runs on the whole split (so trades match the experiment), and only the
window is drawn, which keeps the page small enough to open quickly.

A TradingView-style page (TradingView's open-source Lightweight Charts):
- **timeframe buttons** (1d, 4h, 1h, 15m, 5m, and 1m around each trade)
  keep your zoom position, so you can drill from a 4h pattern down to the
  15m or 1m entry;
- **pattern drawings** snap to the timeframe you're viewing;
- **trades** show entry/exit markers and stop, target and partial lines;
- **confluence zones** are optional;
- **a clickable list** of trades and patterns jumps the chart there.

The library loads from a CDN. For offline use, download
`lightweight-charts.standalone.production.js` (v4.2.3) once and pass
`--inline-js`.

## Multi-timeframe and confluence

Any indicator, price or pattern can come from a higher timeframe with
`tf=`. A higher-timeframe value only appears once its candle has closed,
and holds until the next one closes:

```python
from baat.signals import ind, price, pattern_signal, at_least, score

daily_up = price("close", tf="1d") > ind("ema", length=50, tf="1d")
flag_4h = pattern_signal("flag", side="long", tf="4h").within(24)   # active for 24 base candles
entry_15m = close > high.rolling_max(8).shift(1)

long_entry = flag_4h & entry_15m & at_least(2, daily_up, ind("rsi", tf="1h") > 50, ind("taker_buy_ratio") > 0.5)
```

Confluence building blocks:
- `score(a, b, (c, 2))` counts (or weights) agreeing conditions;
  `at_least(k, ...)` is true when k agree.
- `strategy.with_filters(long=..., short=...)` adds confirmation to any
  strategy.

Ways to use it:

| | Command |
|---|---|
| Ready-made strategy | `python scripts/backtest.py --strategy mtf_confluence --param setup_family=flag --tf 15m` |
| Filter any strategy | `python scripts/backtest.py --strategy sr_bounce --tf 15m --filter strategies/filters/mtf_trend_momentum.py` |
| Your own file | `python scripts/backtest.py --file strategies/example_mtf_confluence.py --tf 15m` |
| Review the trades | `python scripts/trade_gallery.py --file strategies/example_mtf_confluence.py --tf 15m --pattern flag,rectangle` |

`mtf_confluence` requires:
- a pattern breakout on `setup_tf`;
- a breakout of the last few candles on the strategy's own timeframe;
- at least `min_confirm` of: trend on `trend_tf`, RSI on `momentum_tf`,
  taker flow.

Stops and targets come from the higher-timeframe pattern.

The trade gallery shows each trade's higher-timeframe context (the latest
pattern known before the entry) next to the entry chart, with Good / Bad /
Unsure labels.

## Backtesting (simulator)

```bash
python scripts/backtest.py                                   # EMA 9/21 cross, 1h, train
python scripts/backtest.py --tf 4h --param fast=20 --param slow=50 --show
python scripts/backtest.py --direction long --profile binance_spot
```

- **Budget:** 10,000 USDT by default, with compounding (position sizes
  follow the account).
- **Costs:** Binance regular-user rates, as two profiles:
  - `binance_usdm` (default): USD-M futures, longs and shorts. 0.05% taker
    for entries, stops and signal exits; 0.02% maker for take-profits;
    0.02% slippage; funding of 0.01% every 8 hours, charged to both sides
    to stay on the cautious side.
  - `binance_spot`: 0.10% fees, long only, no leverage.
  - Check the live fee schedule before relying on these rates.
- **Direction:** `--direction both|long|short`, or
  `run_backtest(..., direction="long")`.
- **Risk:** see "Risk management" below. Default: 1% of equity per trade,
  ATR stop and target, maximum 3x leverage.
- **Timing:** a signal at a candle's close executes at the next open.
  - The stop fills at the stop price, or at the open if the candle gapped
    past it.
  - If a candle reaches both stop and target, the stop is assumed first.
- **Reference points:** results are shown next to buy-and-hold and 50
  random-entry runs with the same risk rules and costs. A strategy worth
  pursuing should beat most random runs, not just make money.
- **Output:** a table, a trades CSV, and a chart with every trade on the
  price, the account value vs buy-and-hold, and drawdown.

The built-in `ema_cross` strategy is there to check the engine, not to trade.

## Risk management

A `Risk` holds every decision except "should I enter". Any strategy can be
run with any risk setup.

| Setting | Options | Command line |
|---|---|---|
| Size | `risk_per_trade` (% of equity lost at the stop), or `sizing="vol_target"` with `vol_target=0.25` (position sized so its volatility is ~25%/yr); both capped by `max_leverage` | `--risk 0.01 --max-leverage 3` |
| Entry | `"market"` (next open) or `"limit"`: an order resting at the strategy's price (e.g. the support level) for `limit_bars` candles | `--entry limit --limit-bars 3` |
| Stop | `AtrStop(1.5)`, `LevelStop(0.25)` (just beyond the S/R level), `PercentStop(0.02)` | `--stop level:0.25` |
| Stricter stop | `max_stop_atr` / `max_stop_pct`: the stop is never further than N ATR / N% from the entry; a closer pattern stop is kept | `--max-stop-pct 0.01` |
| Target | `AtrTarget(3)`, `RMultipleTarget(2)` (2x the risk), `LevelTarget()` (just before the next level), `None` | `--target r:2` |
| ATR timeframe | `atr_tf="1d"`: stops, targets, trails and caps measured in ATRs of a higher timeframe (closed candles only), so a 15m strategy can hold a stop sized for multi-day moves | `--atr-tf 1d` |
| Trailing stop | `trail_atr`: follows the close at N ATR, never moves back; `trail_after_r`: only once the trade has been N R in profit | `--trail-atr 3 --trail-after-r 1` |
| Partial profit | `partial_r`: close `partial_frac` of the position at N R (limit order), then stop to entry for the rest | `--partial-r 1 --partial-frac 0.5` |
| Target ladder | `take_profits=(("tp1", 0.5), ("tp2", 0.5))`: exits at the strategy's TP levels (Fibonacci, zones, measured move) or `"r:1.5"`; `ladder_min_r` skips levels too close | preset `pattern_ladder` |
| Trailing mode | `trail_mode`: `close` (close - N ATR), `chandelier` (best price since entry - N ATR), `supertrend` (mid-price - N ATR) | `--trail-mode chandelier` |
| Breakeven | `breakeven_r`: stop moves to the entry once the trade is N R in profit | `--breakeven-r 1` |
| Time exit | `max_bars`: close after N candles | `--max-bars 48` |
| Reward filter | `min_reward_r`: skip trades whose target is under N R away | `--min-reward-r 1.5` |
| Daily loss limit | `max_daily_loss`: after this loss, close and stop for the rest of the UTC day | `--daily-loss 0.03` |
| Kill switch | `max_drawdown`: after this fall from the peak, close and stop for good | `--max-dd 0.2` |

```python
from baat.backtest import Risk, LevelStop, LevelTarget
risk = Risk(risk_per_trade=0.01, entry="limit", stop=LevelStop(0.5), target=LevelTarget(),
            min_reward_r=1.5, trail_atr=2.0, max_daily_loss=0.03, max_drawdown=0.2)
```

All risk options work the same in `backtest.py`, `explore.py` and
`trade_gallery.py`, e.g.
`python scripts/explore.py --strategy multi_pattern --tf 15m --max-stop-pct 0.01`.

**Risk presets** are named setups you can attach to any strategy
(`--risk-preset NAME`, or `risk_preset("pattern_managed", max_bars=96)` in
code):

| Preset | What it does |
|---|---|
| `basic` | 1% per trade, ATR 1.5 stop, ATR 3 target |
| `pattern` | stop just beyond the pattern's invalidation level, target at its measured move, skip trades under 1R |
| `pattern_managed` | `pattern`, plus stop to entry at +1R and then trail at 3 ATR |
| `pattern_partial` | `pattern`, plus take half at +1R (stop to entry for the rest), then trail at 3 ATR |
| `pattern_ladder` | pattern stop; half at TP1, half at TP2 (strategy levels); stop to entry after TP1; levels under 1R skipped; trail after 2R |
| `trend_vol` | volatility-targeted size (25%/yr), 3 ATR stop, no target |

Each trade also records `best_price`, `mfe_r` / `mae_r` (furthest in and
against its favour, in R) and `target_progress` (share of the way to the
target it reached).

Fill rules, cautious by design:
- **Limit orders** fill at their price (or a better open), with the maker fee
  and no slippage.
- **On the candle a limit order fills,** only the stop is checked, because
  we can't tell whether the target came before or after the fill.
- **A limit fill that would already be past its stop** (price gapped through
  both) is skipped.
- **Trailing stops, breakeven and time exits** update at a candle's close and
  apply from the next candle.

Strategies can supply the prices these rules need: `long_entry_price`,
`long_stop_level` and `long_target_level`, plus the short equivalents. They
can also carry a `default_risk` they were designed for, e.g.
`sr_limit_bounce` rests a limit order at the support, with the stop beyond
it and the target before the next resistance.

## Experiments (judging strategies honestly)

```bash
python scripts/run_experiment.py experiments/trend_baseline_ema.py
python scripts/run_experiment.py experiments/trend_baseline.py --no-log   # dry run, not counted
```

An experiment file defines a grid of strategy parameters, risk setups,
timeframes and directions:

```python
EXPERIMENT = Experiment(
    name="trend_baseline_ema", strategy="ema_trend",
    grid={"length": [30, 50, 100], "slope_bars": [3, 5, 10]},
    risks={"vol25": Risk(sizing="vol_target", vol_target=0.25, stop=AtrStop(3.0), target=None)},
    timeframes=["4h", "6h"], directions=["long", "both"], folds=4,
)
```

**Several coins:** add `symbols=["BTCUSDT", "ETHUSDT", ...]` to the
experiment, or override it on the command line. Every combination then runs
on every coin, and a second table shows each setting across coins (how many
coins were profitable, median, worst and best return). An edge that only
shows up on one coin is probably luck. Coins without data in the split are
skipped with a note.

```bash
python scripts/run_experiment.py experiments/multi_pattern.py --version v2 --split train --symbols BTCUSDT,ETHUSDT,SOLUSDT
```

`python scripts/summarize_experiment.py <experiment name>` re-reads the
newest saved results CSV and prints the across-coins table again (median and
worst Sharpe, return per drawdown), sorted by `--sort`.

For every combination the runner reports:

| Column | Meaning | Want |
|---|---|---|
| return, max DD | full `train` period, after costs | |
| folds + | profitable in how many of the consecutive time windows | most or all |
| random ≥ | share of random-entry runs (same risk and costs) that did as well | under 5% |
| neighbours | median return of the combinations one grid step away | similar to the row itself |
| PSR | probability the true Sharpe is above 0, given sample length, skew and fat tails | |
| DSR | the same, against the best Sharpe expected by luck from all trials so far | above 0.95 |

It also runs a **walk-forward selection**: in each fold, pick the combination
that did best in the earlier folds and record how it does in this one. That
tests the whole "tune, then trade" process, not just one lucky setting.

Every combination is appended to `experiments/trials.jsonl`. The log is
committed, and Deflated Sharpe counts **all** trials ever logged for the
same symbol and split, including the 74 informal ones from before the
runner existed. Use `--no-log` only for dry runs whose results you won't
act on.

### Does the entry itself have an edge?

```bash
python scripts/entry_study.py --strategy multi_pattern --param setup_tf=4h --param min_categories=3 --symbols BTCUSDT,ETHUSDT,SOLUSDT,BNBUSDT,XRPUSDT --split train
```

Measures the move from each entry to 4h, 1d, 3d and 1w later (after costs,
no stops or targets) against random entries in the same coin, direction and
daily-trend state, pooled over the coins. If the entry doesn't beat random
here, no exit rule will make it a real edge. `--horizons`, `--trend-ma`
change the windows and the trend definition.

**PowerShell:** quote lists that contain `1d` (`--horizons "1d,3d,1w"`,
`--timeframes "4h,1d"`); unquoted, PowerShell turns `1d` into the number 1.

Two experiments go with it: `experiments/multi_pattern_trend.py` (daily
trend filter on/off, longs vs shorts) and `experiments/multi_pattern_exits.py`
(the same entries with eight exit styles). `run_experiment.py` prints a
trade-detail table for the top rows: Sharpe, return per drawdown, longs vs
shorts, average win and loss, how far trades ran (MFE) and how much winners
gave back. `--timeframes 4h,1d` overrides an experiment's timeframes.

**How far against you first, and which stop survives it:** the entry study
also prints a stop table (no stop, the pattern stop, 1-2x 4h ATR, 1-3x daily
ATR): each entry held to the horizon unless that stop is hit first, with the
share stopped out and the average R. A second table shows how far entries,
and winners in particular, went against the entry before each horizon, in
daily ATRs. A stop tighter than what most winners go through first cuts
them out before the move.

### Pattern entries with trend-following exits (`pattern_trend`)

Built from the v2 findings: a daily 200-day trend filter, 3-category
confluence, and either a pattern breakout (`entry="pattern"`) or a plain
4h channel breakout (`entry="channel"`) as the trigger; optional exit on
the opposite 4h channel (`exit_channel=20`); default stop 2 daily ATRs, no
target (risk preset `trend_pattern`).

```bash
python scripts/run_experiment.py experiments/pattern_vs_channel.py --split train --symbols BTCUSDT,ETHUSDT,SOLUSDT,BNBUSDT,XRPUSDT
```

compares the two triggers with identical filters, stops and exits. If
patterns don't beat a channel breakout, they belong as a filter rather than
the entry.

### Finalists, regimes, windows and speed

```bash
python scripts/run_experiment.py experiments/finalists_4h.py --version v3 --split train --jobs 8 --symbols "BTCUSDT,ETHUSDT,..."
python scripts/run_experiment.py experiments/finalists_15m.py --version v3 --split train --jobs 8 --symbols "BTCUSDT,ETHUSDT,..."
python scripts/summarize_experiment.py finalists_4h finalists_15m
```

- **Finalists:** the EMA trend benchmark (EMA 100/150/200 on 4h, long only),
  our building blocks added to it one at a time (`trend_finalist`: confluence,
  200-day filter, pattern shorts), Donchian, and the `pattern_trend` versions
  (channel longs, both sides, `entry="hybrid"`: channel longs + pattern shorts).
  `warmup_days=210` gives every strategy the same evaluation window per coin.
- **Market regime:** each result is split by whether BTC was above or below
  its 200-day average when the trade was entered (longs and shorts
  separately); printed as "By market regime", and in the results CSV.
- **`--start` / `--end`:** evaluate only a window inside the split, e.g.
  `--start 2022-01-01 --end 2023-01-01` for the 2022 bear market.
- **`--jobs N`:** test N coins at the same time (one CPU core each); results
  are identical to a sequential run.
- `summarize_experiment.py` combines several experiments into one table;
  `--regime` adds trades by BTC regime per system, totalled over all coins.

### Major S/R levels and range trading

`major_levels` (use with `tf="1d"`) lists the strongest daily pivot levels of
the last year plus the previous week's and month's high and low, from closed
daily candles only. On top of it:

| Building block | What it does |
|---|---|
| `major_support()` / `major_resistance()` | nearest major level below / above the **current** close (not the daily close) |
| `room_to_major("long", 2.0)` | at least 2 daily ATRs to the next major resistance (or none above): S/R-aware entries |
| `in_range()` | a major support and resistance 2.5-12 daily ATRs apart, and the daily market not trending |
| `rejected_major("long", 0.5)` | the candle reached major support, closed back above it and above its open |

Strategy `range_trade`: inside a range, buy rejections at major support and
sell rejections at major resistance; stop just beyond the level, target just
before the opposite one (risk preset `range`). Two experiments:

```bash
python scripts/run_experiment.py experiments/range_trading.py --version v3 --split train --jobs 8 --symbols "..."
python scripts/run_experiment.py experiments/sr_aware_trend.py --version v3 --split train --jobs 8 --symbols "..."
```

`sr_aware_trend.py` compares EMA 100 with and without "room to the next major
daily resistance" (1, 2 or 3 daily ATRs).

### Many coins at once, from one account (portfolio)

```bash
python scripts/portfolio.py --strategy trend_finalist --param system=ema150 --version v3 --jobs 8 --symbols "BTCUSDT,ETHUSDT,..."
```

Trades the strategy on every coin from one account: each coin gets an equal
share of the capital among the coins trading that day (rebalanced daily) and
runs the strategy with its usual sizing. Coins join after listing plus the
warm-up (`--warmup-days`, 210 as in the finalists) and leave when delisted,
losses included. Prints the account's yearly return, volatility, Sharpe,
worst drawdown, months positive, each calendar year, bull vs bear market,
the coins' average correlation, what an amount would have done at other risk
levels, and the same for an equal-weight buy-and-hold and BTC. Runs on
`train` unless `--split` says otherwise.

`--rebalance weekly` (default) or `monthly` resets the coins' shares only on
those days (they drift in between), charging taker fee + slippage on the
resized part of open positions; `daily` is the frictionless ideal plus
costs. `--taker-fee`, `--slippage` and `--funding` (per 8 hours) stress the
cost assumptions; the output shows fees, funding and rebalancing per year.

### Bull/bear regime switching (H2 candidates)

```bash
python scripts/compare_portfolios.py experiments/h2_candidates.py --version v3 --symbols-file experiments/universes/research_v3.txt --jobs 8
```

- `btc_regime(ema_days)`, `btc_bull`, `btc_bear`: BTC's daily close above /
  below its n-day EMA (closed daily candles only), usable on any coin.
- `regime_gate(strategy, "bull" | "bear", ema_days)`: entries only in that
  regime, positions closed when it ends. `regime_component` builds the
  pieces: `bull_ema150` (H1b's rule), `bear_shorts` (EMA trend shorts),
  `bear_flush` (buying liquidation-style flushes: wide-range candle closing
  near its high on heavy volume).
- A portfolio candidate is a list of components per coin (their returns add
  up; they trade at different times) plus an optional account-level
  volatility target (`overlay=dict(target_vol=0.20)`: scale by past realised
  volatility, capped at 2x, costs on resizing).
- Real funding: `run_backtest(..., funding=series)` charges/credits the actual
  rates while a position is open (flat rate outside the data's range);
  `compare_portfolios.py` uses it by default, `portfolio.py --real-funding`.

### Positioning, flow and calendar features (`trend_flow`)

Features from data beyond the coin's candles (`baat.signals.market_data`),
usable in any strategy:

| Feature | From | Meaning |
|---|---|---|
| `funding_rate(days)` | derivs funding | average funding over `days`, per year (high = crowded longs) |
| `open_interest_change(days)` | derivs metrics | change of open interest (USD) over `days` |
| `long_short_ratio(kind)` | derivs metrics | Binance account / top-trader long-short ratios |
| `taker_buy_share(hours)` | derivs flow klines | share of volume bought by market orders (0.5 = balanced) |
| `days_to_expiry(kind)` | calendar | days to the next weekly / monthly / quarterly options expiry |
| `cme_gap(min_pct)` | CME daily candles | distance to the latest unfilled CME weekend gap (BTC) |

Each value is used only once it was published (funding at its payment time,
open interest at its snapshot, flow at its candle's close). Coins without
data (delisted, early years; open interest starts around 2021-12) get NaN;
write filters as vetoes (`~(funding_rate() > 0.5)`) so missing data means
"no veto". `trend_flow(system, max_funding, max_oi_rise, min_taker,
exit_funding, avoid_expiry_days)` adds these vetoes to a finalist trend
system; `regime_component("bull_flow", ...)` gates it by the BTC regime.

Portfolios can also pick their coins by a rule instead of a list:
`run_portfolio(..., universe=dict(top=15))` trades only the 15 coins with the
highest average dollar volume over the previous 30 days, re-chosen monthly
(candidates file: `universe=dict(top=15)`). The H3 exploration set is
`experiments/h3_candidates.py`.

### Other kinds of return: cross-sectional momentum and funding carry

Two engines that aren't per-coin strategies, run through the same candidates
files, `compare_portfolios.py`, `gate.py` and `test_hypothesis.py`
(`engine="xsmom"` / `engine="carry"` in a candidate):

- **Cross-sectional momentum** (`baat.experiments.xsmom`, `experiments/h4_xsmom.py`):
  each week rank the coins by their return over the last N days, long the top
  fifth and short the bottom fifth (or long only), optional account volatility
  target and liquidity filter. Costs on turnover, funding paid by longs and
  received by shorts. Its permutation test ranks coins at random instead.
- **Funding carry** (`baat.experiments.carry`, `experiments/h5_carry.py`): hold a
  coin on spot and short the same amount of its perpetual while its recent
  funding is above a threshold; collect the funding. Spot candles come from
  reference `<version>spot` (import from 2020 on, so the vault period stays
  closed). Reports days a 2x-margined short would have been squeezed and days
  funding was negative while held; the permutation test doesn't apply.

`compare_portfolios.py` now also prints an **"In goal terms"** table: worst
losses expected over 10 years of trading like this (typical, and bad luck
1 in 10, from the history resampled in 30-day blocks), and the position size
at which the bad-luck worst loss is -25% with the yearly return at that size
(GOALS.md's goal 1).

### Hypotheses are written down first

`experiments/hypotheses/` holds each hypothesis to be tested on
`validation`: the claim, the exact system, the success criteria, written and
committed before the run. H1 (pattern-timed trend following) is there now;
its final settings are chosen on `train` and filled in before validation.

Experiments on a split that isn't the first (validation, holdout) use the
earlier data to warm indicators up, so the evaluation starts on the split's
first candle. Trials are counted per data version (v1 and v2 separately).

### Validation without waiting months

Paper trading answers "does execution match the backtest?", which takes
weeks. Whether there is an edge at all is decided on data, in tiers:

| Tier | Data | Use |
|---|---|---|
| Explore | research coins (v3, `research_v3.txt`), all years | unlimited; every portfolio run is logged in `experiments/portfolio_trials.jsonl` |
| Gate | same | `scripts/gate.py`: must pass before any test |
| Reusable test | v4 (`fresh_v4.txt`, 106 coins) | one test per hypothesis, at most 5 uses; the k-th use needs a probabilistic Sharpe of at least 1 - 0.05/k (H2 was use 1, so next is 0.975) |
| Confirmation | sealed vaults: `vaultA` (spot 2017-08 to 2019-12, 37 coins, incl. the 2018 bear market) and `vaultB1`-`vaultB4` (344 never-used futures coins in four random batches of 86, mostly 2024-2026) | each opened once, only for something that passed v4 |
| Execution | paper trading on another machine | weeks, small size |

**The gate** (`scripts/gate.py`) runs every candidate of a candidates file on
the design coins and checks the chosen one: probability of backtest
overfitting (PBO <= 0.30), combinatorial purged cross-validation of "pick the
best" (median out-of-sample Sharpe >= 0.5, positive in 75% of 28 splits),
deflated Sharpe >= 0.95 counting all logged portfolio trials, a permutation
test (beats 95% of runs on shuffled candles: same candle shapes in random
order, nothing to find), neighbours (similar settings keep 70% of the Sharpe)
and breadth (55% of coins, 60% of years profitable).

**The test** (`scripts/test_hypothesis.py`) refuses a hypothesis file that
isn't committed or lacks a ```` ```criteria ```` block
(`experiments/hypotheses/TEMPLATE.md`), records the use in
`experiments/test_ledger.jsonl` before running (a crash still counts), runs
the candidate with the standard settings and prints the result table for the
hypothesis file. Test sets are defined in `experiments/test_sets.json`.

**The guard**: candles of v4 and the vaults (and the derivatives data of their
coins) refuse to load unless `BAAT_TEST_OPEN` names that test set, which only
`test_hypothesis.py` sets. It prevents accidental peeking (charts, studies,
"just a quick look"), not determined access. Importing the vaults shows only
counts and dates (`import_hf_klines.py --sealed`).

Discipline that the tools can't enforce: after a v4 test, use only its
pre-registered summary to design the next idea, not its per-coin or per-year
tables; and write down why a new hypothesis exists.

```bash
python scripts/gate.py experiments/h3_candidates.py --daily <saved -daily.csv> --pick "<name>" --version v3 --symbols-file experiments/universes/research_v3.txt --jobs 8
python scripts/test_hypothesis.py --hypothesis experiments/hypotheses/H3.md --test-set v4 --candidates experiments/h3_candidates.py --pick "<name>" --jobs 8
```

### Validation checklist for every candidate strategy

- [ ] Uses only causal inputs (look-ahead tests pass)
- [ ] Positive after costs (fees, slippage, real funding)
- [ ] Passes `scripts/gate.py` (PBO, CPCV, deflated Sharpe, permutation, neighbours, breadth)
- [ ] Hypothesis file with ```` ```criteria ```` committed before the test
- [ ] Passes one test on v4 (`scripts/test_hypothesis.py`)
- [ ] Confirmed once on a vault of the other kind (other years vs other coins)
- [ ] Short paper-trading run matches the backtest's fills and costs

## What we've learned so far

Train = 2020-2023, validation = 2024-01 to 2025-01, holdout = 2025-12 to
2026-11 (reference set v3, up to 33 coins incl. delisted ones). Details and
numbers per step are in [CHANGELOG.md](CHANGELOG.md); the two hypotheses are
in `experiments/hypotheses/`.

**What the market rewards**
- **Trend, at multi-day horizons.** Pattern and channel breakouts in the
  daily trend's direction beat random entries by about +1.8 to +2.0 points
  after 3 days (33 coins, 21 of 31 beat random), but the first hours after
  entry are flat or negative. Slow trend rules (4h EMA 100-150, i.e. 17-25
  days) were the most robust strategies found; performance tracks the
  trend's length in days, not the candle size (1h and 1d were worse than 4h).
- **Patient exits.** Early profit-taking (TP ladders, trails on 15m
  volatility) wasted the edge; trend exits capture it.
- **Many coins at once.** One account trading the EMA 150 rule on 31 coins
  had a Sharpe of 1.73 on train vs 0.63 for a typical single coin (average
  correlation of the coins' strategy returns 0.30), worst drawdown -16%.

**What didn't work** (each tested against random entries and across coins)
- Chart patterns as the long entry: no better than a plain channel breakout
  (same edge per entry, 5x fewer trades). Pattern **shorts** beat random on
  the entry study, but added nothing as part of a trend system across 31 coins.
- Extra filters on the trend rule: confluence, a 200-day trend filter, and
  "room to the next major daily resistance" all lowered median Sharpe.
- Range trading between major daily S/R: best median Sharpe 0.52, fragile
  to its settings, worst coins -1.4 to -2.3.
- Earlier on BTC only: S/R bounce/sweep/break events and volatility
  compression showed no robust edge.

**Where it works and where it doesn't**
- Weak or failing on DeFi tokens (UNI, AAVE, CRV), old coins (LTC, XMR) and
  coins in long decline (TOMO, BLZ).
- Trend following got out of collapsing coins (LUNA, FIL, AXS) instead of
  riding them down.
- **It earns in bull markets and protects capital in bear markets, but
  doesn't earn in them** (holdout year: +2.8% vs -34% for holding).

**H1b (EMA 150 portfolio): passed validation, failed holdout.**

| | Train | Validation | Holdout (bear year) |
|---|---|---|---|
| Per year | +38.7% | +35.7% | +3.0% |
| Sharpe | 1.73 | 1.59 | 0.27 |
| Worst drawdown | -16.3% | -18.0% | -12.4% |
| Equal-weight hold, per year | +76% | +76% | -35% |

**H2 (EMA 150 portfolio + 15% account volatility target): chosen on all
years of the research coins (Sharpe 1.34), failed on 105 fresh coins chosen
by rule (Sharpe 0.38, +5.3%/yr, worst drawdown -30% vs -93% for holding).**
The edge found on large, well-known coins mostly doesn't carry over to the
broad set of altcoins; the crash protection does. That used v4 once; it
stays usable as a ledger-counted test set with a rising bar, and sealed
vaults remain for confirmation (see "Validation without waiting months").

**H3 exploration (research coins, all years):** funding, open-interest,
taker-flow and expiry vetoes didn't improve EMA 150 (Sharpe 1.08-1.25 vs
1.24; funding vetoes only cut bull-market gains). Choosing the top 10/15/20
coins by trailing volume each month gave 1.11/1.18/1.20 and passed the
gate's edge checks. **H3 (EMA 150 on the top 20 coins by volume) failed on
v4:** Sharpe 0.01, -1.2%/yr, worst drawdown -27% vs -98% for holding. v4
lacks the market leaders by construction, so the trend edge does not hold
on second-tier altcoins.

**H4 exploration (cross-sectional momentum, research coins):** long the
strongest / short the weakest coins did not work: best Sharpe 0.47 (14-day),
the 30-day base 0.08 with a -45% worst drawdown, and every long-short version
lost in bear markets (momentum crashes when shorted losers rebound).

**H5 exploration (funding carry, research coins):** +6.5-8.2%/yr with worst
drawdowns of -0.4% to -2.8% across all settings (always-hedged baseline
+3.1%); mostly earned in 2021, close to zero in 2025-26. Real but small; a
steady component, with exchange and squeeze risks the data can't show. **On v4 (H5 test):**
+9.7%/yr but Sharpe 1.17 and a -16% worst drawdown: failed its "low-risk"
criteria, though the edge itself held (98% of coins profitable).

**H6 (EMA 150 on the 5 most traded coins, vault A 2018-2019):** failed:
+10.8%/yr, Sharpe 0.61, worst drawdown -20% vs -83% for holding; it
sidestepped the 2018 crash and caught 2019, but the edge was too small to
prove on 1.8 years.

**Short-term order flow (BTC futures trades, 1-second bars, 2025-01 to
2025-03):** aggressive buying/selling over the last 10 seconds does predict
the next 10-60 seconds, but by only 0.1-0.25 bps per trade, against 4 bps
(maker) to 10 bps (taker) round-trip costs. Not tradeable at retail fees
(`scripts/flow_study.py`).

**Intraday scan (1m/5m/15m, 31 coins, 2022-2023):** no signal beats taker
costs. Fading extreme moves (big flush candles, 3-candle reversals, VWAP
stretch) earns 15-28 bps per trade before costs on 15m, about what taker
fees and slippage cost; with limit-order entries (honest trade-through fills) they net only +3 to +6 bps per trade (t under 2); best: VWAP stretch on 5m, +17 bps net, t 2.7, 2 trades a day: not significant after 180 configurations.

**ML ranking model (LightGBM, 33 coins, walk-forward):** the first broad
predictive signal found: rank correlation +0.02 to +0.05 with what happened,
stable across two out-of-sample windows and seeds (random about 0). After
costs the long-short portfolio is thin: Sharpe roughly 0.3-0.9 across
settings and windows (best pick 1.28 in one window, 0.11 in the other).
Next: richer data (funding, open interest, flow), seed ensembles,
cost-aware trading.

**ML + trend combination (2022-2024, out-of-sample ML):** a LightGBM ranking
model with derivatives features (funding, premium, open interest, flow),
long-short across 33 coins, combined by risk parity with the EMA 150 trend
system on the 5 most traded coins: +26%/yr, Sharpe 1.46, worst drawdown -21%,
every year positive; with a 20% carry sleeve +22%/yr, Sharpe 1.52, -17%. The
two parts correlate -0.06. It passes cross-validation (28/28 splits
positive), beats random-ranking books (p 0.02) and has a 99.6% probability of
a positive true Sharpe, but fails the deflated Sharpe (31 trials), PBO (0.33)
and monthly breadth (53%). **Tested anyway on 2025-26 (H7, owner's override): failed**, -2.9%/yr, Sharpe -0.19, worst -17%; the ML predictions kept their accuracy (IC +0.035) but the book lost after costs, and trend earned nothing in the bear market.

**Costs** (researched 2026-11): exchange fees about 0.02% maker / 0.05%
taker on the big exchanges; slippage 0.01-0.02% on majors, more on small
coins; funding about 11%/yr of position size at the 0.01%/8h baseline,
often 3x that for longs in bull markets. Funding is the cost that matters
most for a long-only trend strategy; weekly portfolio rebalancing costs
under 0.1%/yr.

## Testing from here on

Design on the 33 research coins (all years), pass `scripts/gate.py`, commit a
hypothesis file, test once on v4 with `scripts/test_hypothesis.py`, confirm
once on a sealed vault, then a short paper-trading run for execution. See
"Validation without waiting months" above.

Vault data (imported once; the import shows only counts and dates):

```bash
python scripts/import_hf_klines.py --symbols-file experiments/universes/vault_a.txt --market spot --timeframe 15m --end 2020-01-01 --version vaultA --split vault=: --no-funding --sealed vaultA
python scripts/import_hf_klines.py --symbols-file experiments/universes/vault_b1.txt --timeframe 15m --version vaultB1 --split vault=: --sealed vaultB1
```

`python scripts/check_data_sources.py` checks which extra data sources answer
from your machine; blocked ones are not used.

## Next steps

1. H3 exploration (`experiments/h3_candidates.py`): positioning vetoes and
   liquidity-ranked coins on the research coins; gate the best; test on v4.
2. A paper-trading runner (another machine, an exchange you can legitimately
   use) for the execution check of whatever passes v4 and a vault.
3. Still open: entry studies per pattern family; a 5m entry check; labelling
   pattern detections; Hyperliquid liquidation data as a feature.
