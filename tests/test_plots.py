"""T3.2: Pareto figure renders headless and deterministically."""

from pathlib import Path

import pytest

pytest.importorskip("matplotlib")

from lcomp.eval.bootstrap import Interval
from lcomp.eval.pareto import ParetoPoint
from lcomp.eval.plots import plot_pareto

POINTS = [
    ParetoPoint("fifo", 2048, 2.8e5, 0.0, Interval(2.8e5, 2.7e5, 2.9e5), Interval(0, 0, 0)),
    ParetoPoint("fifo", 4096, 4.7e5, 0.65, None, Interval(0.65, 0.45, 0.85)),
    ParetoPoint("oracle", 2048, 1.8e5, 1.0),
    ParetoPoint("mystery", 512, 1e5, 0.2),
]


def test_writes_png(tmp_path: Path) -> None:
    out = plot_pareto(POINTS, tmp_path / "fig" / "pareto.png", "test")
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_deterministic(tmp_path: Path) -> None:
    a = plot_pareto(POINTS, tmp_path / "a.png", "t").read_bytes()
    b = plot_pareto(POINTS, tmp_path / "b.png", "t").read_bytes()
    assert a == b
