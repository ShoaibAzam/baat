import numpy as np


def cluster_levels(prices: np.ndarray, tolerance: float) -> list[list[float]]:
    """Group sorted prices into clusters.

    Walks prices in ascending order and adds each to the current cluster if
    it is within ``tolerance`` (price units) of that cluster's running mean,
    otherwise starts a new cluster. Because the mean moves as prices are
    added, a cluster can end up wider than ``2 * tolerance``.
    """
    if len(prices) == 0:
        return []
    prices = np.sort(prices)
    clusters = [[prices[0]]]
    for p in prices[1:]:
        if abs(p - np.mean(clusters[-1])) <= tolerance:
            clusters[-1].append(p)
        else:
            clusters.append([p])
    return clusters
