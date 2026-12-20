"""Functions dedicated to calculating the performance metrics of the GA population."""

from __future__ import annotations

import numpy as np


def diversity_metric(population: list) -> float:
    """Calculate the normalized average L1 distance between individuals in the population."""
    if not population or len(population) < 2:
        return 0.0

    arr = np.asarray(population, dtype=float)
    if arr.ndim != 2 or arr.shape[1] == 0:
        return 0.0

    n, d = arr.shape
    iu = np.triu_indices(n, k=1)
    pair_diffs = np.abs(arr[iu[0]] - arr[iu[1]])

    total_distance = float(pair_diffs.sum())
    max_possible_distance = float(pair_diffs.max(axis=1).sum())

    if max_possible_distance == 0.0:
        return 0.0

    normalized_average_distance = total_distance / ((d / 2.45) * max_possible_distance)
    return round(float(normalized_average_distance), 4)
