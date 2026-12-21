"""Results table over a sweep run directory (ROADMAP T2.4)."""

from pathlib import Path

import pytest

from lcomp.core.config import EvalConfig, LabelingConfig
from lcomp.core.logio import read_episode_logs
from lcomp.eval.metrics import run_metrics
from lcomp.eval.report import COLUMNS, cost_table, load_sweep_results, results_table
from lcomp.runner.sweep import cells, run_sweep
from tests_support_sweep import TINY_SWEEP


@pytest.fixture(scope="module")
def sweep_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("sweep")
    run_sweep(TINY_SWEEP, out, lambda _: None)
    return out


def test_one_result_per_cell(sweep_dir: Path) -> None:
    results = load_sweep_results(sweep_dir)
    assert sorted((r.compactor, r.budget) for r in results) == sorted(
        (c.compactor, c.budget) for c in cells(TINY_SWEEP)
    )
    for r in results:
        logs = read_episode_logs(
            sweep_dir / "cells" / f"{r.compactor}-b{r.budget}" / "logs" / "episodes.jsonl"
        )
        assert r.metrics == run_metrics(logs)
        assert r.seconds_per_episode is not None and r.seconds_per_episode >= 0


def test_table_shape(sweep_dir: Path) -> None:
    table = results_table(load_sweep_results(sweep_dir)).splitlines()
    assert len(table) == 2 + len(cells(TINY_SWEEP))
    assert all(line.count("|") == len(COLUMNS) + 1 for line in table)
    assert table[2].startswith("| fifo | 140 |")
    assert COLUMNS[3:6] == ("success", "clean success", "reward")


def test_cost_table_has_a_row_per_cell(sweep_dir: Path) -> None:
    text = cost_table(sweep_dir, LabelingConfig(gpu_hours_budget=10))
    rows = [line for line in text.splitlines() if line.startswith("| ")]
    assert len(rows) == 1 + len(cells(TINY_SWEEP))
    assert "K=4" in text and "Budget: 10 GPU-hours" in text


def test_cis_bracket_the_mean_and_are_seeded(sweep_dir: Path) -> None:
    eval_cfg = EvalConfig(n_bootstrap=300)
    a = load_sweep_results(sweep_dir, eval_cfg)
    assert a == load_sweep_results(sweep_dir, eval_cfg)
    for r in a:
        assert r.success_ci is not None and r.total_tokens_ci is not None
        assert r.success_ci.low <= r.metrics.success_rate <= r.success_ci.high
        assert r.clean_success_ci is not None and r.reward_ci is not None
        assert r.clean_success_ci.mean == pytest.approx(r.metrics.clean_success_rate)
        assert r.reward_ci.mean == pytest.approx(r.metrics.mean_reward)
        assert r.total_tokens_ci.mean == pytest.approx(r.metrics.mean_total_tokens)
    assert "[" in results_table(a)
