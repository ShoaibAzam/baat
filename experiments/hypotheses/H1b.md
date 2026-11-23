# H1b: (filled in after the finalists, before validation)

Successor to H1 (rejected on train). Drafted 2026-11-23; the system is chosen
from experiments/finalists_4h.py + finalists_15m.py on `train` (v3, 12-coin
core), then this file is completed and committed **before** the validation run.

## What we know from train (v2 and v3, 2020-2023)

- The market's edge here is trend: slow 4h trend rules (EMA 100, about 17 days)
  were profitable on 11 of 12 varied coins, median Sharpe about 1.16, worst coin
  about break-even, and robust to their settings. Slower was better from about 1
  to 8 days of trend, then flat; 1h and 1d candles did worse than 4h.
- Breakout entries in the trend's direction beat random entries on about 21 of 31
  coins (33-coin entry study); they fail on DeFi tokens, old coins (LTC, XMR) and
  coins in long decline.
- Pattern shorts in downtrends beat random entries; channel shorts don't.
- Trend following got out of collapsing coins (LUNA, FIL, AXS) instead of riding
  them down.
- Caveat: 2020-2023 was mostly a bull market; results are split by BTC regime
  (above/below its 200-day average) from now on.

## Selection rule (fixed now, before seeing the finalists)

The system with the highest median Sharpe across the 12-coin core, provided its
worst coin's Sharpe is no lower than -0.3. If two are within 0.1 of each other,
the simpler one wins (fewer rules). Its exact settings go below.

## System

_From the finalists._

## Success on validation (2024-01-01 to 2025-02-01), all of:

1. Profitable on at least 8 of the 12 core coins (with data in the split).
2. Median Sharpe across coins of at least 0.5.
3. Median Sharpe at least that of EMA 100 long-only on the same coins (if H1b is
   not EMA 100 itself); otherwise the extra rules don't earn their place.
4. Results reported by BTC regime; no claim beyond the regimes that occurred.

## Result

_Not run yet._
