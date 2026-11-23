"""Overfitting checks on a set of candidates' daily returns (rows = days, columns = candidates).

``pbo`` - probability of backtest overfitting by combinatorially symmetric
cross-validation (Bailey, Borwein, Lopez de Prado & Zhu, 2015). History is cut
into ``n_groups`` blocks; for every way of choosing half the blocks as
"in-sample", the candidate with the best in-sample Sharpe is located in the
out-of-sample ranking. PBO is the share of cuts where it lands in the bottom
half. Around 0.5 means choosing the best is no better than choosing at random;
an honest edge that holds across history gives a low value.

``cpcv_selection`` - combinatorial purged cross-validation (Lopez de Prado, 2018)
of the "pick the best candidate" process: history in ``n_groups`` blocks,
every combination of ``k_test`` blocks is a test set, the rest (minus a purge
gap around the test blocks) is the training set. For each split the best
training candidate is scored on the test blocks. The result is a distribution
of out-of-sample Sharpes instead of a single number.
"""

import itertools
import math

import numpy as np
import pandas as pd
from scipy.stats import rankdata

DAYS = 365


def _sharpe_cols(x: np.ndarray) -> np.ndarray:
    """Annualised Sharpe of each column (rows = daily returns)."""
    sd = x.std(axis=0, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = x.mean(axis=0) / sd * math.sqrt(DAYS)
    return np.where(sd > 0, s, np.nan)


def _matrix(returns: pd.DataFrame) -> np.ndarray:
    r = returns.dropna(how="all").fillna(0.0)
    if r.shape[1] < 2:
        raise ValueError("needs at least two candidates (columns)")
    return r.to_numpy(float)


def pbo(returns: pd.DataFrame, n_groups: int = 16) -> dict:
    """Probability of backtest overfitting. ``n_groups`` must be even (16 gives 12,870 cuts)."""
    if n_groups % 2:
        raise ValueError("n_groups must be even")
    x = _matrix(returns)
    if len(x) < n_groups * 5:
        raise ValueError(f"too few days ({len(x)}) for {n_groups} groups")
    blocks = np.array_split(np.arange(len(x)), n_groups)
    n = x.shape[1]
    logits, is_best, oos_best = [], [], []
    for train in itertools.combinations(range(n_groups), n_groups // 2):
        tr = np.concatenate([blocks[g] for g in train])
        te = np.concatenate([blocks[g] for g in range(n_groups) if g not in train])
        s_is, s_oos = _sharpe_cols(x[tr]), _sharpe_cols(x[te])
        if np.isnan(s_is).all():
            continue
        best = int(np.nanargmax(s_is))
        w = rankdata(np.nan_to_num(s_oos, nan=-np.inf))[best] / (n + 1)
        logits.append(math.log(w / (1 - w)))
        is_best.append(s_is[best])
        oos_best.append(s_oos[best])
    logits, oos_best = np.array(logits), np.array(oos_best)
    return {"pbo": float((logits <= 0).mean()), "cuts": len(logits), "candidates": n,
            "median_logit": float(np.median(logits)),
            "oos_sharpe_of_best_median": float(np.nanmedian(oos_best)),
            "oos_loss_share": float((oos_best < 0).mean()),
            "is_sharpe_of_best_median": float(np.nanmedian(is_best))}


def cpcv_splits(n_obs: int, n_groups: int = 8, k_test: int = 2, purge: int = 0):
    """Yield (train positions, test positions, test groups) for every combination of ``k_test`` groups.

    ``purge`` observations on each side of every test block are left out of training, so
    positions open across a boundary don't leak information between the two sets.
    """
    if not 0 < k_test < n_groups:
        raise ValueError("need 0 < k_test < n_groups")
    blocks = np.array_split(np.arange(n_obs), n_groups)
    for test in itertools.combinations(range(n_groups), k_test):
        te = np.concatenate([blocks[g] for g in test])
        banned = np.zeros(n_obs, bool)
        for g in test:
            lo, hi = blocks[g][0], blocks[g][-1]
            banned[max(0, lo - purge):min(n_obs, hi + purge + 1)] = True
        yield np.flatnonzero(~banned), te, test


def cpcv_selection(returns: pd.DataFrame, n_groups: int = 8, k_test: int = 2, purge: int = 5,
                   pick: str | None = None) -> pd.DataFrame:
    """Out-of-sample Sharpe of "choose the best training candidate", for every CPCV split.

    Columns: test_groups, selected, train_sharpe, test_sharpe (of the selected one),
    and ``pick_test_sharpe`` (a fixed candidate's test Sharpe) when ``pick`` is given.
    """
    r = returns.dropna(how="all").fillna(0.0)
    x = r.to_numpy(float)
    cols = list(r.columns)
    rows = []
    for tr, te, groups in cpcv_splits(len(x), n_groups, k_test, purge):
        s_tr, s_te = _sharpe_cols(x[tr]), _sharpe_cols(x[te])
        best = int(np.nanargmax(s_tr)) if not np.isnan(s_tr).all() else 0
        row = {"test_groups": groups, "selected": cols[best], "train_sharpe": float(s_tr[best]),
               "test_sharpe": float(s_te[best])}
        if pick is not None:
            row["pick_test_sharpe"] = float(s_te[cols.index(pick)])
        rows.append(row)
    return pd.DataFrame(rows)
