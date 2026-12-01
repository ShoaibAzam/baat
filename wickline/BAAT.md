# Wickline + baat

Wickline (this folder, see `UPSTREAM.md`) is a TradingView-style charting app. On
the `viz` branch it is wired to baat, so baat's patterns, strategies and
backtests can be checked visually on real charts, and patterns labelled.

## Run it

1. In baat's folder (Python), export something to look at:

       python scripts/wickline_export.py --patterns-only --pattern all --pattern-tf 4h --start 2025-03-01 --end 2025-06-01
       python scripts/wickline_export.py --strategy multi_pattern --tf 15m --start 2025-03-01 --end 2025-05-01 --zones --ema 50,200
       python scripts/wickline_export.py --strategy trend_finalist --param system=ema150 --tf 4h --version v3 --symbol ETHUSDT --ema 150

   Bundles go to `output/wickline/`. Keep the window to a few months (`--start/--end`)
   for 5m candles; the backtest itself always runs on the whole split.

2. Start Wickline (Node.js 22+), from this folder:

       npm install --omit=dev
       npm start

   then open http://127.0.0.1:5173. If baat's Python isn't `python3` (Windows: `python`),
   set it first, e.g. PowerShell `$env:BAAT_PYTHON="python"`; macOS/Linux
   `BAAT_PYTHON=python3 npm start`. The desktop build (`npm run desktop`) works too.

3. Open the **baat** tab in the right-hand panel, pick a bundle, press **Open**.

## What you see

- **Candles** of the bundle on any timeframe: the ones stored (1d, 4h, 1h, 15m, 5m by
  default) as they are, others (2h, 30m, …) built from finer ones. The symbol is
  `BAAT:<bundle name>`; it isn't live.
- **Patterns**: lines, curves (cup and handle), key points, the neckline, the stop
  (red, dashed) and target (green, dashed), and the name at the signal. Patterns
  from a 4h scan sit at the right place on a 15m or 1D chart too. Click one in the
  list to jump to it; the others are hidden (untick **only selected** to see them faded
  instead). Click it again, or press Esc, to show all patterns.
- **Trades** of the backtest: entry arrows, exit dots with reason and R, and a dashed
  line from entry to exit (green win, red loss). Click a trade in the list to jump.
- **Signals** (off by default): every raw entry signal of the strategy, before the
  risk rules decide which are taken.
- **Zones**: the nearest confluence zone above and below, over time.
- **Lines**: indicator lines from the bundle (e.g. `--ema 50,200`).
- **Backtest summary**: return, trades, win rate, average R, profit factor, max
  drawdown, Sharpe, time in market, fees.

Everything else in Wickline works on top: its 100 indicators, drawing tools,
multi-chart layouts, bar replay.

## Other coins

A bundle holds one coin. Export with `--symbol` and a data set that has that coin
(`v1` has only BTCUSDT; `v3` has the 33 research coins in `experiments/universes/research_v3.txt`):

    python scripts/wickline_export.py --patterns-only --pattern all --pattern-tf 4h --symbol ETHUSDT --version v3 --start 2024-03-01 --end 2024-06-01

Stay on research data: `v4`, `vaultA` and `vaultB*` are sealed test sets (baat refuses
to load them outside a test), and the research coins from 2025-01 on are the
`research-2025` test set, so keep chart windows before 2025.

or fill in **Symbol** and **Data set** in the **Run baat** section. Each coin is its own
bundle in the list.

## Labelling patterns

Select a pattern (click, or **N** / **P** for next / previous) and press **G**ood,
**B**ad or **U**nsure (or the buttons). Labels are saved at once to
`experiments/labels/wickline/<bundle>.json` as `{card id: label}`; the card id
(`<tf>-<pattern>-<signal time>`) is the same one the HTML galleries use, so labels
from both line up. Pressing the same label again removes it.

## Running baat from the app

The **Run baat** section runs `scripts/wickline_export.py` with what you pick
(strategy and its settings as `name=value`, risk preset, symbol, timeframe, data
set, split, dates, pattern timeframe and families, EMAs, zones, or patterns only),
then opens the new bundle. Values are checked against baat's own lists and
patterns before anything runs, and Python is started without a shell.

## How it fits together

| Piece | Where |
|---|---|
| Exporter (Python) | `src/baat/viz/wickline.py`, `scripts/wickline_export.py` |
| Server endpoints (`/api/baat/...`) | `wickline/lib/baat.mjs` (hooked into `server.mjs`) |
| Data source, overlay, panel | `wickline/public/js/baat.js` (hooked into `datafeed.js`, `chart-view.js`, `app.js`, `index.html`, `css/style.css`) |
| Tests | `wickline/test/baat.test.mjs`, `tests/test_wickline_export.py` |

The baat endpoints answer on localhost only, send no CORS header, and accept writes
(labels, runs) only as same-origin JSON requests, so other websites can't use them.
Folders can be changed with `BAAT_ROOT`, `BAAT_BUNDLE_DIR`, `BAAT_LABEL_DIR`.

Wickline's own live data (Binance, Yahoo, …) still works as before for normal
symbols; it needs internet access to those sites from your machine.
