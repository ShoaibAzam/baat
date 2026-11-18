# Changelog

What has been done in this project and why, newest first. Add an entry
whenever a piece of work lands; keep the "Next up" list at the top current.

Tags used below:
- **Behaviour change:** results differ from before.
- **Data:** the reference dataset changed (should be rare; it gets a new version).

---

## Next up

Detailed in the README roadmap. In order:

1. Look-ahead-free S/R levels (plus a clear downloader error message)
2. Scoring fixes, each switchable and compared against the current version
3. Edge study: what happens after price touches a level vs. random points
4. Backtester and a first S/R strategy, tuned on `train` only
5. Filters (trend, volatility, momentum, order flow, objective levels)
6. One evaluation on `holdout`
7. Choose an exchange you can legitimately reach, then paper trading
8. Live trading, small size, hard risk limits

---

## 2026-11-18: Restructure into the `baat` package

Turned two scattered experiments into one installable package with tests.
S/R output is identical to the old `v2_pdta.py`.

### Added
- `pyproject.toml`; install with `pip install -e ".[dev]"`.
- `baat.data`:
  - one standard candle format (UTC index, lowercase columns; keeps quote
    volume, trade count and taker-buy volume);
  - a Binance file parser handling both millisecond and 2025+ microsecond
    timestamps;
  - validation, resampling to any coarser timeframe, and `load_ohlcv()`.
- Downloader for data.binance.vision: caches files and verifies checksums.
  Untested live: Binance refuses connections from the owner's network
  (`TLSV1_ALERT_ACCESS_DENIED`), and we are not working around that.
- **Data:** reference dataset `data/reference/v1/`:
  - BTCUSDT spot, 2025-02-01 to 2025-11-30, at 1m/15m/1h/4h/1d (~26 MB);
  - a sha256 manifest;
  - split: `train` = Feb to Sep 2025, `holdout` = Oct to Nov 2025;
  - checked to match Binance's native 1h candles and the old parquet files
    exactly.
- `baat.levels`: pivots, clustering and scoring moved out of `v2_pdta.py`
  as plain functions. Snapshot tests pin them to the original output.
- `baat.indicators`: EMA, RSI, ATR, VWAP in plain pandas (pandas-ta
  dropped), tested against pandas-ta output.
- `baat.viz` and `scripts/plot_levels.py`: one chart script with candles,
  volume, RSI, EMA/VWAP, pivots and the top levels, written to HTML.
- `scripts/build_reference.py`, `scripts/download_binance.py`.
- 33 pytest tests. README with setup, data rules, layout and roadmap.

### Changed
- **Behaviour change:** RSI is blank for its first 14 candles; pandas-ta
  gave unreliable warm-up values there.
- **Behaviour change (chart only):** pivots on the chart now use the same
  setting as level scoring (8 candles each side). The old chart drew
  5-candle pivots.

### Removed
- Raw monthly CSVs, root-level parquet files, `btc_data.py`,
  `combine_monthly_data.py`, `convert_to_hourly.py`,
  `plot_all_timeframes.py`, `src/pandas-ta/`. Everything they did is now
  in the package. The files remain in git history (commit `c12de89`).
- `requirements.txt` (replaced by `pyproject.toml`).

### Moved
- The Coinbase API scripts went to `archive/coinbase/`. That approach was
  dropped because Coinbase returns at most 300 candles per request.

### Known issues carried forward
- S/R levels use future candles (look-ahead), so they aren't safe for
  backtesting yet.
- Pivot ranking depends on the length of the window.
- Clusters can drift wider than intended.
- Equal neighbouring highs/lows both count as pivots.
- The score ignores recency, breaks, support turning into resistance, and
  volume.

---

## Before 2026-11-18: Exploration (commit `c12de89`)

- First attempt: Coinbase public API for candles and charts. Dropped because
  of the 300-candle limit per request.
- Switched to Binance monthly 1m files (Feb to Nov 2025), combined into
  parquet and resampled to 4h.
- S/R prototype across three scripts: `argrelextrema` pivots, ATR-based
  clustering, composite scoring, plotly charts with EMA/RSI/VWAP.
