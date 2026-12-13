"""Task filter (ARCHITECTURE.md §9.3; ROADMAP T2.4)."""

import pytest
from pydantic import ValidationError

from lcomp.core.config import ExperimentConfig, TaskFilterConfig
from lcomp.core.types import SCHEMA_VERSION, EpisodeLog, Observation, Outcome
from lcomp.eval.filter import Reason, filter_tasks
from lcomp.runner.build import build_runtime, run_configured_episode


def _log(seed: int, success: bool, env_id: str = "synthetic") -> EpisodeLog:
    return EpisodeLog(
        schema_version=SCHEMA_VERSION,
        episode_id=f"e{seed}",
        env_id=env_id,
        seed=seed,
        config_hash="h",
        system_prompt="s",
        goal="g",
        initial_observation=Observation("o", 0),
        outcome=Outcome(success, float(success)),
    )


CFG = TaskFilterConfig()  # 2 of 3 full-context successes, FIFO must always fail


def test_reasons() -> None:
    full = [
        *[_log(0, s) for s in (True, True, False)],  # kept (fifo fails)
        *[_log(1, s) for s in (True, False, False)],  # full context fails
        *[_log(2, s) for s in (True, True, True)],  # fifo solves
        *[_log(3, s) for s in (True, True)],  # only 2 full runs
        *[_log(4, s) for s in (True, True, True)],  # no fifo runs
    ]
    fifo = [_log(0, False), _log(1, False), _log(2, True), _log(3, False), _log(5, False)]
    report = filter_tasks(full, fifo, CFG)
    assert report.reasons == {
        ("synthetic", 0): Reason.KEPT,
        ("synthetic", 1): Reason.FULL_CONTEXT_FAILS,
        ("synthetic", 2): Reason.FIFO_SOLVES,
        ("synthetic", 3): Reason.MISSING_FULL_RUNS,
        ("synthetic", 4): Reason.MISSING_FIFO_RUNS,
        ("synthetic", 5): Reason.MISSING_FULL_RUNS,
    }
    assert report.kept == [("synthetic", 0)]
    assert report.summary().startswith("1/6 tasks kept")


def test_fifo_tolerance() -> None:
    full = [_log(0, True)] * 3
    fifo = [_log(0, True), _log(0, False), _log(0, False)]
    assert filter_tasks(full, fifo, CFG).kept == []
    loose = TaskFilterConfig(max_fifo_success_rate=0.5)
    assert filter_tasks(full, fifo, loose).kept == [("synthetic", 0)]


def test_tasks_are_keyed_by_env_and_seed() -> None:
    full = [_log(0, True, "a")] * 3 + [_log(0, True, "b")] * 3
    fifo = [_log(0, False, "a"), _log(0, True, "b")]
    assert filter_tasks(full, fifo, CFG).kept == [("a", 0)]


def test_config_validation() -> None:
    with pytest.raises(ValidationError):
        TaskFilterConfig(min_full_successes=4, n_full_runs=3)


def test_on_real_synthetic_logs() -> None:
    """Mock actor: full context always solves, so survivors are exactly the tasks
    FIFO fails at a tight budget."""
    base = {
        "name": "f",
        "master_seed": 0,
        "max_steps": 60,
        "env": {"n_targets": 2, "n_fact_updates": 2, "n_constraints": 1, "n_rooms": 8},
    }

    def logs(kind: str, budget: int) -> list[EpisodeLog]:
        cfg = ExperimentConfig.model_validate(
            {**base, "budget": budget, "compactor": {"kind": kind}}
        )
        rt = build_runtime(cfg)
        return [run_configured_episode(cfg, i, rt) for i in range(30)]

    full = logs("full", 10_000)
    fifo = logs("fifo", 180)  # fifo solves about half here
    report = filter_tasks(full * 3, fifo, CFG)  # mock actor is deterministic: 3 equal runs
    fifo_failed = sorted((lg.env_id, lg.seed) for lg in fifo if not lg.outcome.success)
    assert report.kept == fifo_failed and 0 < len(report.kept) < 30
