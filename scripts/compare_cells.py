"""Paired difference between two compactors of a sweep run, per metric.

    uv run python scripts/compare_cells.py runs/t5-1-heldout-mock features recursive_summary

Same tasks on both sides; the CI is a task-level bootstrap of the per-task
differences, seeded from the run's master seed and its sweep.yaml eval section.
Reads logs only.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from lcomp.core.config import load_sweep
from lcomp.eval.compare import compare_cells, paired_table


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("run_dir", type=Path)
    p.add_argument("a", help="compactor name (label or kind), e.g. features")
    p.add_argument("b", help="compactor to subtract, e.g. recursive_summary")
    p.add_argument("--budget", type=int, help="needed when the sweep has several budgets")
    args = p.parse_args()
    sweep = load_sweep(args.run_dir / "sweep.yaml")
    budgets = [args.budget] if args.budget is not None else sweep.budgets
    if len(budgets) != 1:
        p.error(f"the sweep has budgets {sweep.budgets}; pass --budget")
    diffs = compare_cells(args.run_dir, args.a, args.b, budgets[0], sweep.eval)
    print(f"{args.run_dir}, budget {budgets[0]}, {diffs[0].n_tasks} tasks")
    print(paired_table(diffs, args.a, args.b), end="")


if __name__ == "__main__":
    main()
