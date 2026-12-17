"""T3.2: Pareto frontier over (compute, success) points."""

import itertools
import random

from lcomp.eval.pareto import ParetoPoint, curves, dominates, frontier


def _p(name: str, budget: int, compute: float, success: float) -> ParetoPoint:
    return ParetoPoint(name, budget, compute, success)


def test_dominance() -> None:
    a, b = _p("a", 1, 10, 0.9), _p("b", 1, 20, 0.5)
    assert dominates(a, b) and not dominates(b, a)
    assert not dominates(a, a)  # equal points do not dominate each other


def test_frontier_example() -> None:
    pts = [
        _p("fifo", 2048, 100, 0.0),
        _p("oracle", 2048, 80, 0.9),
        _p("summary", 2048, 90, 0.8),
        _p("full", 8192, 300, 1.0),
        _p("paging", 4096, 200, 0.5),
    ]
    assert [(p.compactor) for p in frontier(pts)] == ["oracle", "full"]


def test_frontier_properties_random() -> None:
    rng = random.Random(0)
    for _ in range(200):
        pts = [_p(str(i), 1, rng.randint(0, 20), rng.randint(0, 5) / 5) for i in range(12)]
        front = frontier(pts)
        assert front
        for p, q in itertools.permutations(front, 2):
            assert not dominates(p, q)
        for p in pts:
            assert p in front or any(dominates(q, p) for q in front)
        assert [p.compute for p in front] == sorted(p.compute for p in front)


def test_curves_group_by_compactor_and_sort_budgets() -> None:
    pts = [_p("b", 8, 3, 1), _p("a", 4, 1, 0), _p("b", 2, 1, 0), _p("a", 2, 0, 0)]
    c = curves(pts)
    assert list(c) == ["a", "b"]
    assert [p.budget for p in c["b"]] == [2, 8]
