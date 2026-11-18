# baat

Research toward automated crypto trading, starting from support/resistance
(S/R) levels found in Binance historical candles.

Current state: a clean data pipeline, a frozen reference dataset, S/R level
detection and charts. Signals, backtesting and execution are the next stages.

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
  indicators/   EMA, RSI, ATR, VWAP (plain pandas, tested against pandas-ta)
  levels/       S/R: pivots -> clusters -> scored levels
  viz/          plotly charts (drawing only)
  signals/      (next) strategy rules
  backtest/     (next) event-driven simulator with fees and slippage
  execution/    (later) paper/live trading
scripts/        command-line entry points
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

## Roadmap

Done: data layer, frozen reference set, S/R moved into the package with its
behaviour pinned by tests, look-ahead-free levels. See
[CHANGELOG.md](CHANGELOG.md) for details.

**4. Scoring fixes** (each one switchable, compared with the current version)
- Swing size in ATR units instead of a window-dependent rank.
- A maximum cluster width.
- Count equal neighbouring highs/lows once.
- Weight recent touches more.
- Count breaks through a level.
- Track support turning into resistance and vice versa.

**5. Edge study** (on `train` only)
- Log every time price touches a level and what happens next: bounce by
  X ATR, break by Y ATR, or neither, within N candles.
- Compare with the same measurement at random price points.
- Done when: we know whether levels (and which scoring) beat random. If they
  don't, revisit before building strategies on them.

**6. Backtester and a first strategy**
- An event-driven simulator: fees (~0.1% per side on spot), slippage,
  position size from stop distance.
- First rule: trade at a level, stop beyond it, target the next level.
- Tune with walk-forward testing inside `train`.

**7. Filters**, each added only if it measurably improves step 6:
- trend: EMA slope or ADX;
- volatility regime;
- RSI divergence;
- taker buy/sell flow;
- volume-profile levels;
- previous day/week highs and lows.

**8. Holdout check**
- Run the final candidate once on `holdout`. If it fails, go back; don't
  tune on the holdout.

**9. Paper trading**
- First pick an exchange that's legitimately reachable from your location:
  Binance refuses this network, which likely includes its testnet.
- Then run the strategy live on paper for weeks before using any money.

**10. Live trading** with small size and hard limits: maximum loss per day,
a kill switch, and alerts.
