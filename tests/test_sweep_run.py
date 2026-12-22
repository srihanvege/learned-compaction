"""Running a small sweep end to end on CPU (ROADMAP T2.4)."""

import json
from pathlib import Path

import pytest

from lcomp.core.config import config_hash, load_config
from lcomp.core.logio import read_episode_logs
from lcomp.runner.sweep import cells, read_timings, run_sweep
from tests_support_sweep import TINY_SWEEP

SWEEP = TINY_SWEEP


def _run(out: Path) -> tuple[dict[str, Path], list[str]]:
    messages: list[str] = []
    return run_sweep(SWEEP, out, messages.append), messages


def test_layout_and_filter(tmp_path: Path) -> None:
    dirs, _ = _run(tmp_path)
    assert set(dirs) == {"filter-full", "filter-fifo", *(c.key for c in cells(SWEEP))}
    report = json.loads((tmp_path / "filter" / "report.json").read_text())
    kept = report["kept_indices"]
    assert 0 < len(kept) <= SWEEP.n_tasks and kept == sorted(kept)
    full = read_episode_logs(dirs["filter-full"] / "logs" / "episodes.jsonl")
    assert len(full) == SWEEP.n_candidates * SWEEP.filter.n_full_runs

    for cell in cells(SWEEP):
        d = dirs[cell.key]
        logs = read_episode_logs(d / "logs" / "episodes.jsonl")
        assert len(logs) == len(kept) * SWEEP.repeats
        assert {log.config_hash for log in logs} == {config_hash(cell.config)}
        assert load_config(d / "config.yaml") == cell.config
        timings = read_timings(d)
        assert [t.episode_id for t in timings] == [log.episode_id for log in logs]
        assert all(t.seconds >= 0 for t in timings)


def test_kept_tasks_fail_under_tight_fifo(tmp_path: Path) -> None:
    dirs, _ = _run(tmp_path)
    kept_seeds = {
        log.seed for log in read_episode_logs(dirs["fifo-b140"] / "logs" / "episodes.jsonl")
    }
    fifo = read_episode_logs(dirs["filter-fifo"] / "logs" / "episodes.jsonl")
    assert not any(log.outcome and log.outcome.success for log in fifo if log.seed in kept_seeds)


def test_resume_reuses_existing_stages(tmp_path: Path) -> None:
    dirs, _ = _run(tmp_path)
    before = {k: (d / "logs" / "episodes.jsonl").read_bytes() for k, d in dirs.items()}
    _, messages = _run(tmp_path)
    assert sum("reusing" in m for m in messages) == len(dirs)
    after = {k: (d / "logs" / "episodes.jsonl").read_bytes() for k, d in dirs.items()}
    assert before == after


def test_sweep_is_deterministic(tmp_path: Path) -> None:
    a, _ = _run(tmp_path / "a")
    b, _ = _run(tmp_path / "b")
    for key in a:
        assert (a[key] / "logs" / "episodes.jsonl").read_bytes() == (
            b[key] / "logs" / "episodes.jsonl"
        ).read_bytes()


def test_resume_refuses_logs_from_another_config(tmp_path: Path) -> None:
    """A changed sweep must not silently reuse a stage run under the old config,
    e.g. the FIFO filter after the tightest budget changed."""
    _run(tmp_path)
    tighter = SWEEP.model_copy(update={"budgets": [120, *SWEEP.budgets]})
    with pytest.raises(ValueError, match="another config"):
        run_sweep(tighter, tmp_path, lambda _: None)
