"""A small CPU sweep shared by sweep tests."""

from lcomp.core.config import SweepConfig

TINY_SWEEP = SweepConfig.model_validate(
    {
        "name": "tiny",
        "base": {"master_seed": 0, "budget": 1, "max_steps": 60},
        "budgets": [140, 180],
        "compactors": [{"kind": "fifo"}, {"kind": "oracle"}],
        "full_budget": 2000,
        "n_candidates": 12,
        "n_tasks": 5,
        "repeats": 2,
    }
)
