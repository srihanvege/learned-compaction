"""Regenerate every table and figure under runs/ from logs (ROADMAP T3.2).

uv run python scripts/make_figures.py            # all sweep runs in runs/
uv run python scripts/make_figures.py --runs-dir somewhere/else
uv run python scripts/make_figures.py runs/t5-1-heldout-mock   # only these runs
"""

from __future__ import annotations

import argparse
from pathlib import Path

from lcomp.eval.figures import regenerate_all, regenerate_runs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("run_dirs", nargs="*", type=Path, help="only these sweep runs")
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = p.parse_args()
    done = regenerate_runs(args.run_dirs) if args.run_dirs else regenerate_all(args.runs_dir)
    if not done:
        print(f"no sweep runs (sweep.yaml + cells/) under {args.runs_dir}")
    for run_dir, files in done.items():
        print(f"{run_dir}: " + ", ".join(str(f.relative_to(run_dir)) for f in files))


if __name__ == "__main__":
    main()
