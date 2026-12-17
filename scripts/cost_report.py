"""Cost per episode and the counterfactual labeling estimate for a sweep run.

    uv run python scripts/cost_report.py runs/2026-12-16-m2-synthetic-qwen3

Uses the labeling plan in <run>/sweep.yaml and writes <run>/cost.md. Reads logs
and timings only. Timings from a CPU mock run say nothing about GPU time.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from lcomp.core.config import load_sweep
from lcomp.eval.report import cost_table


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("run_dir", type=Path)
    args = p.parse_args()
    sweep = load_sweep(args.run_dir / "sweep.yaml")
    text = cost_table(args.run_dir, sweep.labeling)
    (args.run_dir / "cost.md").write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
