"""Regenerate every table and figure from ``runs/`` (ROADMAP T3.2 acceptance).

A sweep run directory is any directory holding ``sweep.yaml`` and ``cells/``.
For each, from logs only, this writes:

    results.md          results table with bootstrap CIs
    cost.md             per-episode cost and labeling estimate
    plots/pareto.png    success vs total compute, all budgets
"""

from __future__ import annotations

from pathlib import Path

from lcomp.core.config import load_sweep
from lcomp.eval.pareto import to_points
from lcomp.eval.report import cost_table, load_sweep_results, results_table


def sweep_dirs(runs_dir: Path) -> list[Path]:
    return sorted(p.parent for p in runs_dir.glob("*/sweep.yaml") if (p.parent / "cells").is_dir())


def regenerate_run(run_dir: Path) -> list[Path]:
    sweep = load_sweep(run_dir / "sweep.yaml")
    cells = load_sweep_results(run_dir, sweep.eval)
    results = run_dir / "results.md"
    results.write_text(results_table(cells), encoding="utf-8")
    cost = run_dir / "cost.md"
    cost.write_text(cost_table(run_dir, sweep.labeling), encoding="utf-8")
    written = [results, cost]
    try:
        from lcomp.eval.plots import plot_pareto
    except ImportError:  # the plots extra is not installed
        return written
    written.append(plot_pareto(to_points(cells), run_dir / "plots" / "pareto.png", sweep.name))
    return written


def regenerate_all(runs_dir: Path) -> dict[Path, list[Path]]:
    return {d: regenerate_run(d) for d in sweep_dirs(runs_dir)}
