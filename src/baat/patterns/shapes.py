"""Shape patterns: cup and handle, flags and pennants, wedges and triangles.

All detectors are causal: they only use swings after their confirmation
candle and trigger on a candle close. Bearish versions are found by running
the bullish detector on price-negated data (``mirror_df``), so the two are
exact mirror images.

Outputs use the standard pattern columns (see ``detectors.py``), including
an invalidation level (``stop_level``) and a measured-move target.
"""

import numpy as np
import pandas as pd

from ..levels import zigzag
from .detectors import _finish, mirror_df, mirror_swings, unmirror


def dedupe_overlaps(out: pd.DataFrame, gap: int = 10) -> pd.DataFrame:
    """Drop a detection that overlaps an earlier one in the same direction and fires within ``gap`` candles.

    Overlapping swing groups often describe the same shape and break out on
    neighbouring candles; only the first breakout is kept.
    """
    if out.empty:
        return out
    keep, last = [], {}
    for i, r in out.sort_values("signal_pos", kind="stable").iterrows():
        prev = last.get(r.direction)
        if prev is not None and r.start_pos <= prev and r.signal_pos - prev <= gap:
            continue
        keep.append(i)
        last[r.direction] = r.signal_pos
    return out.loc[keep].reset_index(drop=True)


def _line(xs, ys):
    """Least-squares line through points: returns (slope, intercept)."""
    x, y = np.asarray(xs, float), np.asarray(ys, float)
    if len(x) < 2:
        return None
    xm, ym = x.mean(), y.mean()
    var = ((x - xm) ** 2).sum()
    slope = ((x - xm) * (y - ym)).sum() / var if var > 0 else 0.0
    return float(slope), float(ym - slope * xm)


def _at(line, x):
    return line[0] * x + line[1]


# --- cup and handle ----------------------------------------------------------------------

def _cups_bullish(df, swings, rim_tol_atr, min_depth_atr, min_len, max_len, min_r2, min_bottom_frac,
                  max_handle_frac, max_handle_len_frac):
    h, l, c = (df[k].to_numpy(float) for k in ("high", "low", "close"))
    n = len(df)
    highs = swings[swings["type"] == "high"].reset_index(drop=True)
    rows = []
    for j in range(1, len(highs)):
        C = highs.iloc[j]
        ci, atr_c = int(C["index"]), float(C["atr"])
        cup = None
        for i in range(j - 1, -1, -1):
            A = highs.iloc[i]
            ai = int(A["index"])
            length = ci - ai
            if length > max_len:
                break
            if length < min_len or abs(A.price - C.price) > rim_tol_atr * atr_c:
                continue
            rim = min(A.price, C.price)
            inner_h = h[ai + 1: ci]
            if len(inner_h) == 0 or inner_h.max() > rim + 0.25 * atr_c:
                continue                     # a higher bump inside: not a cup
            seg_l = l[ai: ci + 1]
            bi = ai + int(np.argmin(seg_l))
            depth = rim - l[bi]
            if depth < min_depth_atr * atr_c:
                continue
            x = np.arange(ci - ai + 1, dtype=float)
            y = c[ai: ci + 1]
            coef = np.polyfit(x, y, 2)
            fit = np.polyval(coef, x)
            ss_res, ss_tot = ((y - fit) ** 2).sum(), ((y - y.mean()) ** 2).sum()
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
            vertex = -coef[1] / (2 * coef[0]) if coef[0] != 0 else -1
            bottom_frac = float((y <= l[bi] + depth / 3).mean())
            if coef[0] <= 0 or r2 < min_r2 or not (0.2 * length <= vertex <= 0.8 * length) \
                    or bottom_frac < min_bottom_frac:
                continue                     # not round enough (V shape, lopsided, or noisy)
            cup = (A, ai, bi, depth, coef)
            break
        if cup is None:
            continue
        A, ai, bi, depth, coef = cup
        max_handle_len = max(int(max_handle_len_frac * (ci - ai)), 3)
        handle_low = np.inf
        for k in range(ci + 1, min(ci + max_handle_len, n)):
            handle_low = min(handle_low, l[k])
            if C.price - handle_low > max_handle_frac * depth:
                break                        # handle too deep
            if k >= int(C["confirmed_index"]) and c[k] > C.price:
                curve = [(ai + int(t), float(np.polyval(coef, t))) for t in np.linspace(0, ci - ai, 25)]
                rows.append({
                    "pattern": "cup and handle", "signal_pos": k, "direction": 1, "neckline": C.price,
                    "stop_level": float(handle_low), "target_level": C.price + depth, "start_pos": ai,
                    "points": [(ai, A.price), (bi, float(l[bi])), (ci, C.price)],
                    "lines": [((ai, C.price), (k, C.price))], "curve": curve,
                })
                break
    return _finish(df, rows)


def cup_and_handle(df: pd.DataFrame, swings: pd.DataFrame, rim_tol_atr: float = 1.5,
                   min_depth_atr: float = 4.0, min_len: int = 20, max_len: int = 300, min_r2: float = 0.6,
                   min_bottom_frac: float = 0.4, max_handle_frac: float = 0.5,
                   max_handle_len_frac: float = 0.5) -> pd.DataFrame:
    """Cup and handle (bullish) and inverted cup and handle (bearish).

    Cup: two swing highs (rims) within ``rim_tol_atr`` ATR, ``min_len`` to
    ``max_len`` candles apart, no higher high between them, at least
    ``min_depth_atr`` ATR deep, and **round**: a parabola fits the closes
    with R² >= ``min_r2``, its lowest point is in the middle 60%, and at
    least ``min_bottom_frac`` of the cup is spent in its lower third (rules
    out V shapes). Handle: the pullback after the right rim, no deeper than
    ``max_handle_frac`` of the cup and no longer than
    ``max_handle_len_frac`` of its length. Trigger: a close above the right
    rim. Stop: handle low. Target: rim + cup depth.
    """
    args = (rim_tol_atr, min_depth_atr, min_len, max_len, min_r2, min_bottom_frac, max_handle_frac,
            max_handle_len_frac)
    bull = _cups_bullish(df, swings, *args)
    bear = unmirror(_cups_bullish(mirror_df(df), mirror_swings(swings), *args),
                    {"cup and handle": "inverted cup and handle"})
    return pd.concat([bull, bear], ignore_index=True).sort_values("signal_pos", kind="stable").reset_index(drop=True)


# --- flags and pennants ------------------------------------------------------------------

def _flags_bullish(df, swings, pole_atr, pole_max, flag_min, flag_max, max_retrace, max_up_slope):
    h, l, c = (df[k].to_numpy(float) for k in ("high", "low", "close"))
    n = len(df)
    s = swings.reset_index(drop=True)
    rows = []
    for j in range(1, len(s)):
        L, P = s.iloc[j - 1], s.iloc[j]
        if L.type != "low" or P.type != "high":
            continue
        li, pi, atr_p = int(L["index"]), int(P["index"]), float(P["atr"])
        height = P.price - L.price
        if pi - li > pole_max or height < pole_atr * atr_p:
            continue                         # not a fast, strong pole
        first = max(int(P["confirmed_index"]), pi + flag_min)
        for t in range(first, min(pi + flag_max + 1, n)):
            xs = np.arange(pi, t)
            if len(xs) < flag_min:
                continue
            if P.price - l[pi:t].min() > max_retrace * height or c[t] < L.price:
                break                        # gave back too much of the pole
            up = _line(xs - pi, h[pi:t])
            lo = _line(xs - pi, l[pi:t])
            if up[0] / atr_p > max_up_slope:
                continue                     # consolidation climbing: not a flag
            upper_now = _at(up, t - pi)
            if c[t] > upper_now:
                pennant = up[0] < 0 < lo[0]
                rows.append({
                    "pattern": "bull pennant" if pennant else "bull flag", "signal_pos": t, "direction": 1,
                    "neckline": float(upper_now), "stop_level": float(l[pi:t].min()),
                    "target_level": float(c[t] + height), "start_pos": li,
                    "points": [(li, L.price), (pi, P.price)],
                    "lines": [((li, L.price), (pi, P.price)),
                              ((pi, _at(up, 0)), (t, upper_now)),
                              ((pi, _at(lo, 0)), (t, _at(lo, t - pi)))],
                })
                break
    return _finish(df, rows)


def flags(df: pd.DataFrame, swings: pd.DataFrame, pole_atr: float = 4.0, pole_max: int = 15,
          flag_min: int = 4, flag_max: int = 30, max_retrace: float = 0.5,
          max_up_slope: float = 0.05) -> pd.DataFrame:
    """Bull/bear flags and pennants.

    Pole: a swing leg of at least ``pole_atr`` ATR within ``pole_max``
    candles. Flag: ``flag_min`` to ``flag_max`` candles after the pole top
    that give back at most ``max_retrace`` of the pole, with the line through
    their highs flat or sloping against the pole (at most ``max_up_slope``
    ATR per candle). Pennant if the highs fall and the lows rise. Trigger: a
    close above the upper line. Stop: the flag's low. Target: breakout +
    pole height.
    """
    args = (pole_atr, pole_max, flag_min, flag_max, max_retrace, max_up_slope)
    bull = dedupe_overlaps(_flags_bullish(df, swings, *args))
    bear = unmirror(dedupe_overlaps(_flags_bullish(mirror_df(df), mirror_swings(swings), *args)),
                    {"bull flag": "bear flag", "bull pennant": "bear pennant"})
    return pd.concat([bull, bear], ignore_index=True).sort_values("signal_pos", kind="stable").reset_index(drop=True)


# --- wedges and triangles ---------------------------------------------------------------

def converging(df: pd.DataFrame, swings: pd.DataFrame, n_swings: int = 5, flat_tol: float = 0.03,
               min_len: int = 15, max_len: int = 300, max_width_ratio: float = 0.6,
               max_outside: float = 0.1, max_wait: int = 50) -> pd.DataFrame:
    """Wedges and triangles from trend lines through the last ``n_swings`` swings.

    Upper line through the swing highs, lower line through the swing lows
    (at least two each). The lines must converge (width at the last swing at
    most ``max_width_ratio`` of the width at the first) and hold price (at
    most ``max_outside`` of closes beyond them, with 0.25 ATR slack). Slopes
    are compared in ATR per candle; ``flat_tol`` counts as flat:

    - ascending triangle: flat top, rising lows -> expects a break up
    - descending triangle: flat bottom, falling highs -> expects a break down
    - symmetrical triangle: falling highs, rising lows -> trades either break
    - rising wedge: both rising, lows faster -> expects a break down
    - falling wedge: both falling, highs faster -> expects a break up

    Trigger: a close beyond the expected line (either line for symmetrical)
    within ``max_wait`` candles of the last swing's confirmation and before
    the apex; a close through the opposite line first cancels it. Stop: the
    opposite line at the trigger. Target: breakout + the pattern's width at
    its start.
    """
    c = df["close"].to_numpy(float)
    n = len(df)
    s = swings.reset_index(drop=True)
    rows = []
    for j in range(n_swings - 1, len(s)):
        g = s.iloc[j - n_swings + 1: j + 1]
        x0, x1 = int(g["index"].min()), int(g["index"].max())
        if not (min_len <= x1 - x0 <= max_len):
            continue
        hs, ls = g[g["type"] == "high"], g[g["type"] == "low"]
        if len(hs) < 2 or len(ls) < 2:
            continue
        up, lo = _line(hs["index"], hs["price"]), _line(ls["index"], ls["price"])
        atr_j = float(g.iloc[-1]["atr"])
        w0, w1 = _at(up, x0) - _at(lo, x0), _at(up, x1) - _at(lo, x1)
        if w0 <= 0 or w1 <= 0 or w1 > max_width_ratio * w0:
            continue
        xs = np.arange(x0, x1 + 1)
        outside = (c[x0:x1 + 1] > _at(up, xs) + 0.25 * atr_j) | (c[x0:x1 + 1] < _at(lo, xs) - 0.25 * atr_j)
        if outside.mean() > max_outside:
            continue
        su, sl = up[0] / atr_j, lo[0] / atr_j
        flat_u, flat_l = abs(su) <= flat_tol, abs(sl) <= flat_tol
        if flat_u and sl > flat_tol:
            name, d = "ascending triangle", 1
        elif flat_l and su < -flat_tol:
            name, d = "descending triangle", -1
        elif su < -flat_tol and sl > flat_tol:
            name, d = "symmetrical triangle", 0
        elif su > flat_tol and sl > flat_tol and sl > su:
            name, d = "rising wedge", -1
        elif su < -flat_tol and sl < -flat_tol and su < sl:
            name, d = "falling wedge", 1
        else:
            continue
        apex = (lo[1] - up[1]) / (up[0] - lo[0]) if up[0] != lo[0] else np.inf
        start = int(g.iloc[-1]["confirmed_index"])
        end = int(min(start + max_wait, n, apex if np.isfinite(apex) else n))
        for k in range(start, end):
            u, w = _at(up, k), _at(lo, k)
            brk_up, brk_dn = c[k] > u, c[k] < w
            if not (brk_up or brk_dn):
                continue
            dd = 1 if brk_up else -1
            if d != 0 and dd != d:
                break                        # broke the wrong way first: cancelled
            rows.append({
                "pattern": name, "signal_pos": k, "direction": dd, "neckline": float(u if dd > 0 else w),
                "stop_level": float(w if dd > 0 else u), "target_level": float(c[k] + dd * w0),
                "start_pos": x0, "points": [(int(r["index"]), float(r["price"])) for _, r in g.iterrows()],
                "lines": [((x0, _at(up, x0)), (k, u)), ((x0, _at(lo, x0)), (k, w))],
            })
            break
    out = _finish(df, rows)
    return dedupe_overlaps(out.drop_duplicates(subset=["signal_pos"], keep="first"))
