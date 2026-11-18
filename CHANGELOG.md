# Changelog

What has been done in this project and why, newest first. Add an entry
whenever a piece of work lands; keep the "Next up" list at the top current.

Tags used below:
- **Behaviour change:** results differ from before.
- **Data:** the reference dataset changed (should be rare; it gets a new version).

---

## Next up

Detailed in the README roadmap. In order:

1. Scoring fixes, each judged by the edge study against placebo; also test
   breakouts (4h hint below)
2. Backtester and a first strategy, on whatever the edge study supports
3. Filters (trend, volatility, momentum, order flow, objective levels)
4. One evaluation on `holdout`
5. Choose an exchange you can legitimately reach, then paper trading
6. Live trading, small size, hard risk limits

---

## 2026-11-18: Edge study and hit/miss chart

Measures whether price reacts to S/R levels more often than to random
lines. It became the measuring stick for every later change. Done before
the scoring fixes, at the owner's request, so those can be judged by
numbers instead of by eye.

### Added
- `baat.edge.find_touches`: candles that trade at a level known before the
  candle opened, approached from one side.
  - Support = from above; resistance = from below.
  - A candle that opens past the level (a gap) doesn't count.
- `baat.edge.resolve_touches`: follows each touch forward.
  - **hit** = 2 ATR in the expected direction; **miss** = 1 ATR through
    the level; **timeout** = neither in 48 candles; **open** = data ran
    out.
  - Conservative rules: a candle reaching both target and stop is a miss,
    and the touch candle can only count as a miss.
  - Repeat touches of the same level, and near-identical levels, merge
    into one event.
- `baat.edge.run_edge_study`: real levels vs 200 placebo runs (the levels
  moved by a random 1 to 4 ATR), with a plain-language verdict.
- `baat.viz.touch_chart` and `scripts/edge_study.py`: results table, CSV of
  every touch, and a chart showing for each touch when the level appeared,
  where price touched it, and whether it hit or missed.
- 12 tests for the touch rules and look-ahead (66 in total).

### Results (train split, Mar to Sep 2025, top 5 causal levels)

| Setting | Touches | Hit rate | Avg R | Placebo hit rate | Placebo avg R | Placebo runs as good or better |
|---|---|---|---|---|---|---|
| 1h, 2:1 | 266 | 30% | -0.11 | 31% | -0.04 | 88% |
| 1h, 1:1 | 341 | 46% | -0.08 | 47% | -0.06 | 62% |
| 4h, 2:1 | 138 | 25% | -0.20 | 32% | +0.02 | 98% |

Break-even hit rate is 33% for 2:1 and 50% for 1:1, before fees.

- **No edge for bounces with the current scoring.** Real levels do no better
  than random lines on 1h, and worse on 4h. Splitting by support vs
  resistance, or by level rank, doesn't change this.
- **On 4h, price broke through real levels more often than through random
  lines.** That's one result among several settings tried, so treat it as a
  lead to test, not a finding.
- **Fees make it worse.** About 0.1% per side is roughly 0.3R per round trip
  on 1h, on top of the negative averages above.
- **Hits do happen** (the Sep 17 top, the Sep 23 support, the Sep 29
  resistance all show as hits), but misses outnumber them about 2 to 1 at
  a 2:1 target.

### Methodology notes
- A first version counted "came within 0.25 ATR" as a touch while measuring
  from the level itself. That assumed fills a real order often wouldn't
  get, and made even random levels look profitable. The default is now
  that price must trade at the level (`touch_atr=0`).

---

## 2026-11-18: Look-ahead-free S/R levels (roadmap step 3)

Levels can now be computed as they were known at each candle, so they are
safe to use in a backtest. The original whole-window method is unchanged and
still pinned by its snapshot tests.

### Added
- `baat.levels.confirmed_pivots(df, order)`: swing highs and lows with the
  candle at which each becomes known (`confirmed_index = index + order`).
  - Pivots in the first or last `order` candles are excluded.
  - `swing` gives the size of the move around each pivot.
- `baat.levels.levels_as_of(df, t, lookback=720)`: levels known after
  candle `t` closed.
  - Built from pivots confirmed by `t` within the last `lookback` candles.
  - Band width from the median ATR over the same candles.
- `baat.levels.rolling_levels(df, ...)`: `levels_as_of` for every candle (or
  every N), as one table. About 5 s for the 8-month 1h train set.
- `baat.levels.score_levels` / `score_level_arrays`: the scoring formula,
  split out so both versions share it.
- No-look-ahead tests:
  - replacing every candle after `t` with random data, or cutting them off,
    leaves the levels at `t` identical;
  - `rolling_levels` matches `levels_as_of` at every checked candle;
  - checked on synthetic and real reference data.
- `plot_levels.py --causal`: draw levels as known at the last candle.
  `--history N` also plots how the top N levels moved over time.
- Downloader: plain-language message when Binance refuses the connection,
  a month isn't published, or a checksum fails.
- 54 tests in total.

### Changed
- `build_sr_levels` now calls the shared `score_levels`; its output is
  unchanged (snapshot tests pass to 1e-12).

### Notes
- Causal levels use the same scoring formula as before. Swing ranks are now
  computed among the pivots inside each lookback window, so a level's score
  depends on which pivots are in that window. Step 4 replaces ranks with
  ATR-scaled swing sizes.
- On the reference data, causal levels as of 2025-09-30 23:00 closely
  match the whole-window levels for September. The look-ahead mostly
  affects the most recent candles, but those are exactly the ones a live
  strategy trades on.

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
  backtesting yet. *(Fixed: see "Look-ahead-free S/R levels" above.)*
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
