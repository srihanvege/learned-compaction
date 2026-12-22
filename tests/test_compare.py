"""Paired, task-level comparison of two compactors (week-8 go/no-go, ROADMAP M5)."""

from pathlib import Path

import pytest

from lcomp.core.config import EvalConfig
from lcomp.eval.compare import PAIRED_METRICS, compare_cells, paired_differences
from lcomp.eval.metrics import EpisodeMetrics
from lcomp.eval.report import load_cell
from lcomp.runner.sweep import run_sweep
from tests_support_sweep import TINY_SWEEP


def _ep(task: int, success: bool, reward: float, violations: int = 0) -> EpisodeMetrics:
    return EpisodeMetrics(
        episode_id=f"e{task}", env_id="synthetic", seed=task, success=success, reward=reward,
        n_constraints=1, n_violations=violations, n_steps=1, mean_context_tokens=0.0,
        peak_context_tokens=0, actor_tokens=10, summarizer_tokens=0, compactor_tokens=0,
        n_events=0, n_decisions=0, n_forced=0, recall_calls=0, recalled_items=0,
        recalled_needed=0,
    )  # fmt: skip


def test_identical_runs_differ_by_exactly_zero() -> None:
    eps = [_ep(t, t % 2 == 0, float(t)) for t in range(6)]
    for d in paired_differences(eps, eps, 200, 0.95, seed=0):
        assert (d.diff.mean, d.diff.low, d.diff.high) == (0.0, 0.0, 0.0)
    assert [d.metric for d in paired_differences(eps, eps, 10, 0.95, 0)] == list(PAIRED_METRICS)


def test_difference_is_a_minus_b_per_task() -> None:
    a = [_ep(t, True, 1.0) for t in range(8)]
    b = [_ep(t, True, 0.0, violations=1) if t < 4 else _ep(t, False, -1.0) for t in range(8)]
    by = {d.metric: d for d in paired_differences(a, b, 500, 0.95, seed=1)}
    assert by["success"].diff.mean == pytest.approx(0.5)
    assert by["clean_success"].diff.mean == pytest.approx(1.0)
    assert by["clean_success"].diff.low == pytest.approx(1.0)  # every task: 1 - 0
    assert by["reward"].diff.mean == pytest.approx(1.5)
    assert by["violations"].diff.mean == pytest.approx(-0.5)
    assert (by["reward"].a, by["reward"].b) == (pytest.approx(1.0), pytest.approx(-0.5))


def test_repeats_are_averaged_within_a_task() -> None:
    a = [_ep(0, True, 1.0), _ep(0, False, 0.0), _ep(1, True, 1.0)]
    b = [_ep(0, False, 0.0), _ep(1, False, 0.0)]
    by = {d.metric: d for d in paired_differences(a, b, 100, 0.95, seed=0)}
    assert by["success"].diff.mean == pytest.approx((0.5 + 1.0) / 2)
    assert by["success"].n_tasks == 2


def test_tasks_must_match() -> None:
    with pytest.raises(ValueError, match="same tasks"):
        paired_differences([_ep(0, True, 1.0)], [_ep(1, True, 1.0)], 10, 0.95, seed=0)


@pytest.fixture(scope="module")
def sweep_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("sweep")
    run_sweep(TINY_SWEEP, out, lambda _: None)
    return out


def test_compare_cells_reads_a_sweep_and_is_seeded(sweep_dir: Path) -> None:
    cfg = EvalConfig(n_bootstrap=300)
    diffs = compare_cells(sweep_dir, "oracle", "fifo", 140, cfg)
    assert diffs == compare_cells(sweep_dir, "oracle", "fifo", 140, cfg)
    by = {d.metric: d for d in diffs}
    assert by["success"].diff.low <= by["success"].diff.mean <= by["success"].diff.high
    fifo = load_cell(sweep_dir / "cells" / "fifo-b140")
    assert by["success"].n_tasks == len({(e.env_id, e.seed) for e in fifo.episodes}) > 0
    with pytest.raises(FileNotFoundError):
        compare_cells(sweep_dir, "oracle", "missing", 140, cfg)
