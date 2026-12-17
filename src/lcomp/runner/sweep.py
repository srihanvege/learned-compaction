"""Expand a ``SweepConfig`` into the experiment configs it runs (ROADMAP T2.4).

Every config here shares the base's ``master_seed``, so task index ``i`` is the
same env seed in the filter runs and in every cell (``build.episode_seed``).
"""

from __future__ import annotations

from dataclasses import dataclass

from lcomp.core.config import CompactorConfig, ExperimentConfig, SweepConfig


@dataclass(frozen=True)
class Cell:
    compactor: str  # compactor kind, the row label in results tables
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
            cfg = _variant(sweep, f"{comp.kind}-b{budget}", comp, budget)
            out.append(Cell(comp.kind, budget, cfg))
    return out
