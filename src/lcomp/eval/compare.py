"""Paired comparison of two compactors on the same tasks (ROADMAP week-8 go/no-go).

"Beat recursive_summary" is a claim about a difference, so the interval belongs on
the difference, not on each mean. Per task, average each compactor's runs, take
a - b, and bootstrap over tasks (``eval.bootstrap``). Pairing removes the task
difficulty both compactors share, which unpaired intervals count twice.
"""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from lcomp.core.config import EvalConfig, load_config
from lcomp.core.seeding import derive_seed
from lcomp.eval.bootstrap import Interval, bootstrap_mean
from lcomp.eval.metrics import EpisodeMetrics
from lcomp.eval.report import load_cell

PAIRED_METRICS: tuple[str, ...] = (
    "success",
    "clean_success",
    "reward",
    "violations",
    "total_tokens",
)


def _value(e: EpisodeMetrics, metric: str) -> float:
    match metric:
        case "success":
            return float(e.success)
        case "clean_success":
            return float(e.clean_success)
        case "reward":
            return e.reward
        case "violations":
            return float(e.n_violations)
        case "total_tokens":
            return float(e.total_tokens)
    raise ValueError(f"unknown metric {metric!r}")


@dataclass(frozen=True)
class PairedDiff:
    metric: str
    n_tasks: int
    a: float  # mean over tasks of compactor a's per-task mean
    b: float
    diff: Interval  # a - b


def _task_means(episodes: Sequence[EpisodeMetrics], metric: str) -> dict[tuple[str, int], float]:
    by_task: dict[tuple[str, int], list[float]] = {}
    for e in episodes:
        by_task.setdefault((e.env_id, e.seed), []).append(_value(e, metric))
    return {t: statistics.fmean(vs) for t, vs in by_task.items()}


def paired_differences(
    a: Sequence[EpisodeMetrics],
    b: Sequence[EpisodeMetrics],
    n_resamples: int,
    confidence: float,
    seed: int,
) -> list[PairedDiff]:
    """a - b for every metric in ``PAIRED_METRICS``, over tasks in sorted order."""
    out = []
    for metric in PAIRED_METRICS:
        ma, mb = _task_means(a, metric), _task_means(b, metric)
        if set(ma) != set(mb):
            raise ValueError("paired comparison needs the same tasks on both sides")
        tasks = sorted(ma)
        groups = [[ma[t] - mb[t]] for t in tasks]
        diff = bootstrap_mean(groups, n_resamples, confidence, derive_seed(seed, metric))
        out.append(
            PairedDiff(
                metric,
                len(tasks),
                statistics.fmean(ma[t] for t in tasks),
                statistics.fmean(mb[t] for t in tasks),
                diff,
            )
        )
    return out


def compare_cells(
    sweep_dir: Path, a: str, b: str, budget: int, eval_cfg: EvalConfig
) -> list[PairedDiff]:
    """Compactor ``a`` minus ``b`` at ``budget`` in a sweep run directory (logs only)."""
    dirs = [sweep_dir / "cells" / f"{kind}-b{budget}" for kind in (a, b)]
    for d in dirs:
        if not (d / "logs" / "episodes.jsonl").exists():
            raise FileNotFoundError(f"no cell logs under {d}")
    cell_a, cell_b = (load_cell(d) for d in dirs)
    master_seed = load_config(dirs[0] / "config.yaml").master_seed
    seed = derive_seed(master_seed, eval_cfg.seed_tag, "paired", a, b, budget)
    return paired_differences(
        cell_a.episodes, cell_b.episodes, eval_cfg.n_bootstrap, eval_cfg.confidence, seed
    )


_RATES = ("success", "clean_success")  # printed in percentage points


def paired_table(diffs: Sequence[PairedDiff], a: str, b: str) -> str:
    lines = [f"| metric | {a} | {b} | {a} - {b} [CI over tasks] |", "|---|---|---|---|"]
    for d in diffs:
        scale, unit = (100, " pts") if d.metric in _RATES else (1, "")
        lines.append(
            f"| {d.metric} | {scale * d.a:,.2f} | {scale * d.b:,.2f} "
            f"| {scale * d.diff.mean:+,.2f}{unit} "
            f"[{scale * d.diff.low:+,.2f}, {scale * d.diff.high:+,.2f}] |"
        )
    return "\n".join(lines) + "\n"
