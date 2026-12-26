"""Expand and run a ``SweepConfig`` (ROADMAP T2.4).

Layout under the sweep's run directory::

    filter/{full,fifo}/{config.yaml, logs/episodes.jsonl, logs/timings.jsonl}
    filter/report.json          # filter summary and the kept task indices
    cells/<name>-b<budget>/{config.yaml, logs/episodes.jsonl, logs/timings.jsonl}

Every config here shares the base's ``master_seed``, so task index ``i`` is the
same env seed in the filter runs and in every cell (``build.episode_seed``).
"""

from __future__ import annotations

import dataclasses
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import yaml

from lcomp.core.config import CompactorConfig, ExperimentConfig, SweepConfig, config_hash
from lcomp.core.logio import read_episode_logs, write_episode_logs
from lcomp.core.types import EpisodeLog
from lcomp.eval.filter import FilterReport, filter_tasks
from lcomp.runner.build import Runtime, build_runtime, episode_seed, run_configured_episode


@dataclass(frozen=True)
class Cell:
    compactor: str  # display name (label or kind), the row label in results tables
    budget: int
    config: ExperimentConfig

    @property
    def key(self) -> str:
        return f"{self.compactor}-b{self.budget}"


def _variant(
    sweep: SweepConfig, name: str, compactor: CompactorConfig, budget: int
) -> ExperimentConfig:
    data = sweep.base.model_dump()
    data.update(name=f"{sweep.name}-{name}", compactor=compactor.model_dump(), budget=budget)
    return ExperimentConfig.model_validate(data)  # re-run cross-field validators


def filter_full_config(sweep: SweepConfig) -> ExperimentConfig:
    """Full context for the filter's "solves it in 2 of 3 runs" check."""
    return _variant(sweep, "filter-full", CompactorConfig(kind="full"), sweep.full_budget)


def filter_fifo_config(sweep: SweepConfig) -> ExperimentConfig:
    """FIFO at the tightest budget for the filter's "fails under FIFO" check."""
    return _variant(sweep, "filter-fifo", CompactorConfig(kind="fifo"), sweep.budgets[0])


def cells(sweep: SweepConfig) -> list[Cell]:
    """Grid cells in config order: compactors outer, budgets inner."""
    out = []
    for comp in sweep.compactors:
        for budget in sweep.budgets:
            cfg = _variant(sweep, f"{comp.display_name}-b{budget}", comp, budget)
            out.append(Cell(comp.display_name, budget, cfg))
    return out


# --------------------------------------------------------------------------- running


@dataclass(frozen=True)
class EpisodeTiming:
    """Wall-clock seconds for one episode. Kept beside the logs, not in them: timing is
    not deterministic, logs are."""

    episode_id: str
    seconds: float


def run_tasks(
    config: ExperimentConfig, indices: list[int], repeats: int, runtime: Runtime
) -> tuple[list[EpisodeLog], list[EpisodeTiming]]:
    logs, timings = [], []
    for i in indices:
        for run in range(repeats):
            start = time.perf_counter()
            log = run_configured_episode(config, i, runtime, run=run)
            timings.append(EpisodeTiming(log.episode_id, time.perf_counter() - start))
            logs.append(log)
    return logs, timings


def write_run(
    run_dir: Path, config: ExperimentConfig, logs: list[EpisodeLog], timings: list[EpisodeTiming]
) -> None:
    """``run_dir/{config.yaml, logs/episodes.jsonl, logs/timings.jsonl}``."""
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    dump = yaml.safe_dump(config.model_dump(mode="json"), sort_keys=True)
    (run_dir / "config.yaml").write_text(dump, encoding="utf-8")
    write_episode_logs(run_dir / "logs" / "episodes.jsonl", logs)
    lines = [json.dumps(dataclasses.asdict(t), sort_keys=True) for t in timings]
    (run_dir / "logs" / "timings.jsonl").write_text("".join(f"{x}\n" for x in lines), "utf-8")


def read_timings(run_dir: Path) -> list[EpisodeTiming]:
    path = run_dir / "logs" / "timings.jsonl"
    with path.open(encoding="utf-8") as f:
        return [EpisodeTiming(**json.loads(line)) for line in f if line.strip()]


def kept_indices(sweep: SweepConfig, report: FilterReport) -> list[int]:
    """Task indices the filter kept, in index order, capped at ``n_tasks``."""
    base = filter_full_config(sweep)
    by_seed = {episode_seed(base, i): i for i in range(sweep.n_candidates)}
    kept = sorted(by_seed[seed] for _, seed in report.kept)
    return kept[: sweep.n_tasks]


def run_sweep(
    sweep: SweepConfig, out_dir: Path, log: Callable[[str], None] = print
) -> dict[str, Path]:
    """Filter, then every cell on the kept tasks. A stage whose logs already exist
    under ``out_dir`` is read back instead of rerun, so an interrupted sweep resumes.
    Returns the run directory of every stage, keyed ``filter-full``, ``filter-fifo``,
    and each cell key.
    """
    candidates = list(range(sweep.n_candidates))
    n_runs = sweep.filter.n_full_runs
    shared: Runtime | None = None
    dirs: dict[str, Path] = {}

    def stage(
        key: str, run_dir: Path, cfg: ExperimentConfig, idx: list[int], reps: int
    ) -> list[EpisodeLog]:
        nonlocal shared
        dirs[key] = run_dir
        path = run_dir / "logs" / "episodes.jsonl"
        if path.exists():
            logs = read_episode_logs(path)
            want = config_hash(cfg)
            stale = sorted({x.config_hash for x in logs} - {want})
            if stale:
                raise ValueError(
                    f"{key}: {path} was run under another config (hash {stale[0]}, the "
                    f"sweep now asks for {want}); use a new --out, or move that stage aside"
                )
            log(f"{key}: reusing {path}")
            return logs
        rt = build_runtime(cfg, shared)
        shared = shared or rt
        logs, timings = run_tasks(cfg, idx, reps, rt)
        write_run(run_dir, cfg, logs, timings)
        log(f"{key}: {len(logs)} episodes -> {run_dir}")
        return logs

    fdir = out_dir / "filter"
    full = stage("filter-full", fdir / "full", filter_full_config(sweep), candidates, n_runs)
    fifo = stage("filter-fifo", fdir / "fifo", filter_fifo_config(sweep), candidates, n_runs)
    report = filter_tasks(full, fifo, sweep.filter)
    tasks = kept_indices(sweep, report)
    summary = {"summary": report.summary(), "kept_indices": tasks}
    (fdir / "report.json").write_text(json.dumps(summary, indent=1), "utf-8")
    log(f"filter: {report.summary()}; evaluating {len(tasks)} tasks")
    if len(tasks) < sweep.n_tasks:
        log(f"warning: only {len(tasks)} of n_tasks={sweep.n_tasks} tasks survived the filter")

    for cell in cells(sweep):
        stage(cell.key, out_dir / "cells" / cell.key, cell.config, tasks, sweep.repeats)
    return dirs
