"""Success-vs-compute Pareto frontiers (ARCHITECTURE.md §10 headline figures).

Each sweep cell is one point: x = mean total compute per episode (actor +
summarizer + compactor tokens), y = success rate, both with bootstrap CIs.
Each compactor traces a curve over budgets; the frontier is the set of points
no other point beats on both axes.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from lcomp.eval.bootstrap import Interval
from lcomp.eval.report import CellResult


@dataclass(frozen=True)
class ParetoPoint:
    compactor: str
    budget: int
    compute: float  # mean total tokens per episode
    success: float
    compute_ci: Interval | None = None
    success_ci: Interval | None = None


def to_points(cells: Sequence[CellResult]) -> list[ParetoPoint]:
    return [
        ParetoPoint(
            c.compactor,
            c.budget,
            c.metrics.mean_total_tokens,
            c.metrics.success_rate,
            c.total_tokens_ci,
            c.success_ci,
        )
        for c in cells
    ]


def dominates(a: ParetoPoint, b: ParetoPoint) -> bool:
    """``a`` is no worse on both axes and strictly better on one."""
    no_worse = a.compute <= b.compute and a.success >= b.success
    return no_worse and (a.compute < b.compute or a.success > b.success)


def frontier(points: Sequence[ParetoPoint]) -> list[ParetoPoint]:
    """Non-dominated points, by ascending compute (ties: compactor, budget)."""
    keep = [p for p in points if not any(dominates(q, p) for q in points)]
    return sorted(keep, key=lambda p: (p.compute, -p.success, p.compactor, p.budget))


def curves(points: Sequence[ParetoPoint]) -> dict[str, list[ParetoPoint]]:
    """Each compactor's points by ascending budget, compactors in name order."""
    out: dict[str, list[ParetoPoint]] = {}
    for p in sorted(points, key=lambda p: (p.compactor, p.budget)):
        out.setdefault(p.compactor, []).append(p)
    return out
