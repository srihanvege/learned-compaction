"""SweepConfig validation and expansion into cells (ROADMAP T2.4)."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from lcomp.core.config import SweepConfig, config_hash, load_sweep
from lcomp.runner.build import episode_seed
from lcomp.runner.sweep import cells, filter_fifo_config, filter_full_config

SWEEP_DIR = Path(__file__).resolve().parents[1] / "configs" / "sweeps"


def _sweep(**kw: object) -> SweepConfig:
    data: dict[str, object] = {
        "name": "s",
        "base": {"master_seed": 3, "budget": 1},
        "budgets": [200, 400],
        "compactors": [{"kind": "fifo"}, {"kind": "oracle"}],
        "full_budget": 1000,
        "n_candidates": 10,
        "n_tasks": 4,
    }
    data.update(kw)
    return SweepConfig.model_validate(data)


def test_cells_cover_the_grid_in_order() -> None:
    got = [(c.compactor, c.budget, c.key) for c in cells(_sweep())]
    assert got == [
        ("fifo", 200, "fifo-b200"),
        ("fifo", 400, "fifo-b400"),
        ("oracle", 200, "oracle-b200"),
        ("oracle", 400, "oracle-b400"),
    ]


def test_cells_override_only_budget_and_compactor() -> None:
    sw = _sweep()
    for c in cells(sw):
        assert c.config.budget == c.budget and c.config.compactor.kind == c.compactor
        assert c.config.env == sw.base.env and c.config.actor == sw.base.actor
        assert c.config.name == f"s-{c.key}"
    assert len({config_hash(c.config) for c in cells(sw)}) == 4


def test_all_configs_share_task_seeds() -> None:
    sw = _sweep()
    configs = [filter_full_config(sw), filter_fifo_config(sw), *(c.config for c in cells(sw))]
    assert len({episode_seed(cfg, 7) for cfg in configs}) == 1


def test_filter_configs() -> None:
    sw = _sweep()
    full, fifo = filter_full_config(sw), filter_fifo_config(sw)
    assert (full.compactor.kind, full.budget) == ("full", 1000)
    assert (fifo.compactor.kind, fifo.budget) == ("fifo", 200)


def test_base_takes_the_sweep_name() -> None:
    assert _sweep().base.name == "s"


@pytest.mark.parametrize(
    "bad",
    [
        {"budgets": [400, 200]},
        {"budgets": [200, 200]},
        {"budgets": []},
        {"full_budget": 300},
        {"compactors": [{"kind": "fifo"}, {"kind": "fifo"}]},
        {"n_tasks": 11},
        {"unknown": 1},
    ],
)
def test_invalid_sweeps_rejected(bad: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        _sweep(**bad)


@pytest.mark.parametrize("path", sorted(SWEEP_DIR.glob("*.yaml")), ids=lambda p: p.name)
def test_sweep_files_validate(path: Path) -> None:
    sw = load_sweep(path)
    assert cells(sw)


@pytest.mark.parametrize("path", sorted(SWEEP_DIR.glob("*.yaml")), ids=lambda p: p.name)
def test_sweep_horizon_leaves_little_slack(path: Path) -> None:
    """Slack lets the actor recover from a few bad turns, not search every room."""
    env = load_sweep(path).base.env
    assert 0 < env.horizon - env.solution_length <= 10
