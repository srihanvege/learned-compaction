"""Counterfactual labels for a logged run, and their AUROC against the oracle.

    uv run python scripts/label.py configs/labeling/mock_fifo_2k.yaml
    uv run python scripts/label.py configs/labeling/mock_fifo_2k.yaml --workers 8

Writes <run_dir>/labels/<name>/{labels.jsonl, agreement.json} (lcomp.credit.job).
Rerun the same command to resume an interrupted job.
Price the job first with scripts/cost_report.py; set labeling.max_job_tokens to
refuse episodes over budget.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from lcomp.core.config import load_label_job
from lcomp.credit.job import run_label_job


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("job", type=Path)
    p.add_argument(
        "--workers", type=int, default=1, help="processes; same labels, less waiting (mock only)"
    )
    args = p.parse_args()
    out = run_label_job(load_label_job(args.job), workers=args.workers)
    print((out / "agreement.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
