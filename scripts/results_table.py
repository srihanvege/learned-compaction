"""Print (and save) the results table of a sweep run directory.

    uv run python scripts/results_table.py runs/2026-12-16-m2-synthetic-mock

Writes <run>/results.md. Reads logs only.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from lcomp.eval.report import load_sweep_results, results_table


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("run_dir", type=Path)
    args = p.parse_args()
    table = results_table(load_sweep_results(args.run_dir))
    (args.run_dir / "results.md").write_text(table, encoding="utf-8")
    print(table, end="")


if __name__ == "__main__":
    main()
