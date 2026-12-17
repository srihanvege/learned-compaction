"""Task-level (cluster) bootstrap confidence intervals (ARCHITECTURE.md §10).

Repeat runs of one task are correlated, so resampling draws whole tasks with
replacement and keeps all of a task's runs together. The statistic is the mean
over all runs in the resample. Percentile intervals; seeded RNG (hard rule 3).
"""

from __future__ import annotations

import random
import statistics
from collections.abc import Hashable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Interval:
    mean: float
    low: float
    high: float


def _quantile(sorted_xs: Sequence[float], q: float) -> float:
    """Linear-interpolation quantile of already sorted values."""
    pos = q * (len(sorted_xs) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_xs) - 1)
    return sorted_xs[lo] + (sorted_xs[hi] - sorted_xs[lo]) * (pos - lo)


def group_by_task(values: Sequence[float], tasks: Sequence[Hashable]) -> list[list[float]]:
    """Group per-episode values by task, in first-seen task order."""
    if len(values) != len(tasks):
        raise ValueError("values and tasks must align")
    groups: dict[Hashable, list[float]] = {}
    for v, t in zip(values, tasks, strict=True):
        groups.setdefault(t, []).append(v)
    return list(groups.values())


def bootstrap_mean(
    groups: Sequence[Sequence[float]], n_resamples: int, confidence: float, seed: int
) -> Interval:
    """Mean over all values, with a percentile CI from resampling ``groups``."""
    if not groups or any(not g for g in groups):
        raise ValueError("need at least one non-empty group")
    flat = [v for g in groups for v in g]
    sums = [sum(g) for g in groups]
    sizes = [len(g) for g in groups]
    rng = random.Random(seed)
    n = len(groups)
    stats = []
    for _ in range(n_resamples):
        picks = [rng.randrange(n) for _ in range(n)]
        stats.append(sum(sums[i] for i in picks) / sum(sizes[i] for i in picks))
    stats.sort()
    tail = (1 - confidence) / 2
    return Interval(statistics.fmean(flat), _quantile(stats, tail), _quantile(stats, 1 - tail))
