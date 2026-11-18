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
from baat.levels import build_sr_levels

df = load_ohlcv("BTCUSDT", "1h", split="train")   # frozen reference data
levels, band = build_sr_levels(df.loc["2025-09"])
print(levels.head())
```

Chart levels, pivots and indicators to HTML:

```bash
python scripts/plot_levels.py --tf 1h --start 2025-09-01 --end 2025-10-01 --show
```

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

### Known issues (next milestone)

The current logic is unchanged from the exploration scripts, and pinned by
tests so that fixes show up as deliberate changes. Before levels can drive a
backtest:

- **Look-ahead**: a pivot is only confirmed 8 candles later, and levels,
  ATR and ranks are computed over the whole window. Levels used at time *t*
  must come only from pivots confirmed before *t*.
- **Window-dependent ranking**: `1/rank` changes with the window length;
  measuring swing size in ATR units would make scores comparable.
- **Cluster drift**: clusters grow around a moving mean and can become wider
  than intended.
- **Equal highs/lows** next to each other are both counted as pivots.
- The score ignores recency, breaks through the level, support turning into
  resistance, and volume.

## Roadmap

1. ~~Data layer and frozen reference set~~
2. ~~S/R in a package, behaviour pinned by tests~~
3. Look-ahead-free levels (computed as of each candle)
4. Measure the edge: what happens after price touches a level, compared
   with random price points
5. Signals and a backtester with fees and slippage
6. Paper trading on the Binance testnet
7. Live trading with small size and hard risk limits
