"""Building episodes from config (ROADMAP T1.4, CLAUDE.md rule 7)."""

import pytest

from lcomp.core.config import CompactorConfig, ExperimentConfig, config_hash
from lcomp.core.types import episode_log_to_json
from lcomp.runner.build import (
    build_compactor,
    episode_seed,
    episode_settings,
    run_configured_episode,
)


def _cfg(**kw: object) -> ExperimentConfig:
    return ExperimentConfig.model_validate({"name": "t", "master_seed": 5, "budget": 400, **kw})


@pytest.mark.parametrize("kind", ["full", "fifo", "oracle"])
def test_build_compactor(kind: str) -> None:
    assert build_compactor(CompactorConfig(kind=kind)).name == kind  # type: ignore[arg-type]


def test_settings_come_from_config() -> None:
    cfg = _cfg(memory={"archive": {"top_k": 7}})
    s = episode_settings(cfg)
    assert s.budget == 400 and s.recall_top_k == 7 and s.config_hash == config_hash(cfg)


def test_episode_seeds_derive_from_master_seed() -> None:
    a, b = _cfg(), _cfg(master_seed=6)
    assert episode_seed(a, 0) != episode_seed(a, 1)
    assert episode_seed(a, 0) != episode_seed(b, 0)


def test_configured_episode_is_deterministic_and_tagged() -> None:
    cfg = _cfg(compactor={"kind": "oracle"})
    log = run_configured_episode(cfg, 2)
    assert log.config_hash == config_hash(cfg)
    assert log.seed == episode_seed(cfg, 2) and log.episode_id == "synthetic-00002"
    assert episode_log_to_json(log) == episode_log_to_json(run_configured_episode(cfg, 2))
