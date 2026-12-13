"""Task filter: keep only compaction-sensitive tasks (ARCHITECTURE.md §9.3).

A task is ``(env_id, seed)``. Keep it when the actor solves it with full context in
at least ``min_full_successes`` of ``n_full_runs`` runs, and FIFO at the tightest
budget succeeds on at most ``max_fifo_success_rate`` of its runs. Tasks without
enough logs are excluded and counted, never silently kept.

Reads logs only (CLAUDE.md rule 8). The report says how many tasks survive and
why the others did not.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

from lcomp.core.config import TaskFilterConfig
from lcomp.core.types import EpisodeLog

Task = tuple[str, int]  # (env_id, seed)


class Reason(StrEnum):
    KEPT = "kept"
    MISSING_FULL_RUNS = "missing_full_runs"
    MISSING_FIFO_RUNS = "missing_fifo_runs"
    FULL_CONTEXT_FAILS = "full_context_fails"  # actor too weak for this task
    FIFO_SOLVES = "fifo_solves"  # not compaction-sensitive


@dataclass(frozen=True)
class FilterReport:
    reasons: dict[Task, Reason]  # every task seen, sorted

    @property
    def kept(self) -> list[Task]:
        return [t for t, r in self.reasons.items() if r is Reason.KEPT]

    def counts(self) -> dict[Reason, int]:
        return {r: sum(1 for x in self.reasons.values() if x is r) for r in Reason}

    def summary(self) -> str:
        c = self.counts()
        parts = ", ".join(f"{r.value}={c[r]}" for r in Reason if r is not Reason.KEPT)
        return f"{c[Reason.KEPT]}/{len(self.reasons)} tasks kept ({parts})"


def _by_task(logs: Iterable[EpisodeLog]) -> dict[Task, list[bool]]:
    out: dict[Task, list[bool]] = {}
    for log in logs:
        if log.outcome is None:
            raise ValueError(f"episode {log.episode_id} has no outcome")
        out.setdefault((log.env_id, log.seed), []).append(log.outcome.success)
    return out


def filter_tasks(
    full_logs: Iterable[EpisodeLog],
    fifo_tight_logs: Iterable[EpisodeLog],
    config: TaskFilterConfig,
) -> FilterReport:
    full, fifo = _by_task(full_logs), _by_task(fifo_tight_logs)
    reasons: dict[Task, Reason] = {}
    for task in sorted(full.keys() | fifo.keys()):
        full_runs, fifo_runs = full.get(task, []), fifo.get(task, [])
        if len(full_runs) < config.n_full_runs:
            reasons[task] = Reason.MISSING_FULL_RUNS
        elif not fifo_runs:
            reasons[task] = Reason.MISSING_FIFO_RUNS
        elif sum(full_runs[: config.n_full_runs]) < config.min_full_successes:
            reasons[task] = Reason.FULL_CONTEXT_FAILS
        elif sum(fifo_runs) / len(fifo_runs) > config.max_fifo_success_rate:
            reasons[task] = Reason.FIFO_SOLVES
        else:
            reasons[task] = Reason.KEPT
    return FilterReport(reasons)
