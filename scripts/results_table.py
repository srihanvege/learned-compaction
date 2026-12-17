"""Print (and save) the results table of a sweep run directory.

    uv run python scripts/results_table.py runs/2026-12-16-m2-synthetic-mock

Writes <run>/results.md, success with task-level bootstrap CIs per the run's
sweep.yaml eval section. Reads logs only.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from lcomp.core.config import load_sweep
from lcomp.eval.report import load_sweep_results, results_table


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("run_dir", type=Path)
    args = p.parse_args()
    sweep = load_sweep(args.run_dir / "sweep.yaml")
    table = results_table(load_sweep_results(args.run_dir, sweep.eval))
    (args.run_dir / "results.md").write_text(table, encoding="utf-8")
    print(table, end="")


if __name__ == "__main__":
    main()
