"""Pass/fail criteria written in a hypothesis file before its test.

A hypothesis file contains one fenced block tagged ``criteria``::

    ```criteria
    min_sharpe: 0.7
    max_drawdown: -0.30
    calmar_above_hold: true
    min_positive_years_share: 0.55
    ```

Known keys (all optional; each listed one must pass):

    min_sharpe                  yearly Sharpe at least this
    min_cagr                    yearly growth at least this (fraction)
    max_drawdown                worst drawdown no worse than this (negative fraction)
    calmar_above_hold           true: return per drawdown above the equal-weight hold's
    min_positive_years          at least this many calendar years with a profit
    min_positive_years_share    at least this share of calendar years with a profit
    min_coins_profitable_share  at least this share of coins with a profit

The test set's own statistical bar (probabilistic Sharpe from the ledger) is
always checked on top of these.
"""

import re

KNOWN = {
    "min_sharpe": ("Sharpe", "sharpe", ">="),
    "min_cagr": ("Per year", "cagr", ">="),
    "max_drawdown": ("Worst drawdown", "max_dd", ">="),
    "calmar_above_hold": ("Calmar above equal-weight hold's", None, None),
    "min_positive_years": ("Years with a profit", "positive_years", ">="),
    "min_positive_years_share": ("Share of years with a profit", "positive_years_share", ">="),
    "min_coins_profitable_share": ("Share of coins with a profit", "coins_profitable_share", ">="),
}


def parse_criteria(text: str) -> dict:
    """The ``criteria`` block of a hypothesis file as {key: value}. Raises if missing or unknown keys."""
    m = re.search(r"```criteria\s*\n(.*?)```", text, re.S)
    if not m:
        raise ValueError("no ```criteria block in the hypothesis file")
    out = {}
    for line in m.group(1).splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        key, sep, val = line.partition(":")
        key, val = key.strip(), val.strip()
        if not sep or key not in KNOWN:
            raise ValueError(f"unknown criteria line {line!r}; known keys: {sorted(KNOWN)}")
        out[key] = val.lower() in ("true", "yes", "1") if key == "calmar_above_hold" else float(val)
    if not out:
        raise ValueError("the criteria block is empty")
    return out


def evaluate_criteria(criteria: dict, stats: dict) -> list[dict]:
    """[{criterion, value, required, passed}] for each criterion against ``stats``.

    ``stats`` keys: sharpe, cagr, max_dd, calmar, hold_calmar, positive_years,
    positive_years_share, coins_profitable_share.
    """
    out = []
    for key, req in criteria.items():
        label, stat, _ = KNOWN[key]
        if key == "calmar_above_hold":
            v, h = stats.get("calmar"), stats.get("hold_calmar")
            ok = (v is not None and h is not None and v == v and (h != h or v > h)) if req else True
            out.append({"criterion": label, "value": v, "required": f"> {h:.2f}" if h == h else "> hold",
                        "passed": bool(ok)})
            continue
        v = stats.get(stat, float("nan"))
        ok = v == v and v >= req
        out.append({"criterion": label, "value": v, "required": f">= {req:g}", "passed": bool(ok)})
    return out
