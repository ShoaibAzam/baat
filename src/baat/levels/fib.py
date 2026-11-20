"""Fibonacci levels anchored to confirmed ZigZag swings (causal).

On each candle, the most recent completed leg A -> B (two consecutive
swings, both already confirmed) gives:

- **retracements** of the leg: B - r x (B - A) for r in 0.382, 0.5, 0.618, 0.786
  (where a pullback might stop);
- **extensions** measured from A: A + e x (B - A) for e in 1.272, 1.618, 2.0
  (targets beyond B);
- **projections** from the pullback low C (the lowest low since B, for an up
  leg; it updates as the pullback develops): C + p x (B - A) for p in 1.0,
  1.618 (classic A-B-C targets for a continuation).

``retracement`` is how far price has pulled back into the leg (0 = at B,
1 = back at A). Down legs mirror everything. Values change only when a new
swing is confirmed (and C as the pullback extends), so they never use
future candles.
"""

import numpy as np
import pandas as pd

from .swings import zigzag

RETRACEMENTS = (0.382, 0.5, 0.618, 0.786)
EXTENSIONS = (1.272, 1.618, 2.0)
PROJECTIONS = (1.0, 1.618)


def fib_levels(df: pd.DataFrame, k_atr: float = 3.0, swings: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per-candle Fibonacci levels of the latest confirmed leg (see module docs)."""
    s = (zigzag(df, k_atr=k_atr) if swings is None else swings).reset_index(drop=True)
    h, l, c = (df[k].to_numpy(float) for k in ("high", "low", "close"))
    n = len(df)
    cols = (["fib_dir", "fib_a", "fib_b", "fib_c", "retracement"]
            + [f"fib_{int(r * 1000)}" for r in RETRACEMENTS]
            + [f"ext_{int(e * 1000)}" for e in EXTENSIONS]
            + [f"proj_{int(p * 1000)}" for p in PROJECTIONS])
    out = {k: np.full(n, np.nan) for k in cols}
    conf = s["confirmed_index"].to_numpy(int) if len(s) else np.array([], int)
    for j in range(1, len(s)):
        A, B = s.iloc[j - 1], s.iloc[j]
        start = int(conf[j])
        end = int(conf[j + 1]) if j + 1 < len(s) else n
        if start >= n or end <= start:
            continue
        d = 1.0 if B.type == "high" else -1.0
        a, b = float(A.price), float(B.price)
        rng = b - a                                   # positive for up legs, negative for down legs
        seg = slice(start, end)
        bi = int(B["index"])
        # running pullback extreme since B (inclusive of candles between B and its confirmation)
        if d > 0:
            run = np.minimum.accumulate(l[bi + 1: end]) if end > bi + 1 else np.array([])
        else:
            run = np.maximum.accumulate(h[bi + 1: end]) if end > bi + 1 else np.array([])
        cc = run[start - (bi + 1):] if len(run) else np.full(end - start, np.nan)
        out["fib_dir"][seg] = d
        out["fib_a"][seg] = a
        out["fib_b"][seg] = b
        out["fib_c"][seg] = cc
        out["retracement"][seg] = (b - c[seg]) / rng
        for r in RETRACEMENTS:
            out[f"fib_{int(r * 1000)}"][seg] = b - r * rng
        for e in EXTENSIONS:
            out[f"ext_{int(e * 1000)}"][seg] = a + e * rng
        for p in PROJECTIONS:
            out[f"proj_{int(p * 1000)}"][seg] = cc + p * rng
    return pd.DataFrame(out, index=df.index)
