"""Run a sweep: task filter, then every (compactor, budget) cell on the kept tasks.

    uv run python scripts/run_sweep.py configs/sweeps/m2_synthetic_mock.yaml

Writes runs/<YYYY-MM-DD>-<name>/ (layout in lcomp.runner.sweep). Rerunning with the
same --out resumes: stages whose logs exist are read back, not rerun.
"""

from __future__ import annotations

import argparse
import datetime as dt
import shutil
from pathlib import Path

from lcomp.core.config import load_sweep
from lcomp.runner.sweep import run_sweep


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("sweep", type=Path)
    p.add_argument("--out", type=Path, help="run directory (default runs/<date>-<name>)")
    args = p.parse_args()

    sweep = load_sweep(args.sweep)
    out = args.out or Path("runs") / f"{dt.date.today().isoformat()}-{sweep.name}"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.sweep, out / "sweep.yaml")
    run_sweep(sweep, out)


if __name__ == "__main__":
    main()
