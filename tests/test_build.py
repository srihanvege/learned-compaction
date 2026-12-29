"""Building episodes from config (ROADMAP T1.4, CLAUDE.md rule 7)."""

import pytest

from lcomp.core.config import CompactorConfig, ExperimentConfig, config_hash
from lcomp.core.types import episode_log_to_json
from lcomp.runner.build import (
    build_compactor,
    build_runtime,
    episode_seed,
    episode_settings,
    run_configured_episode,
)


def _cfg(**kw: object) -> ExperimentConfig:
    return ExperimentConfig.model_validate({"name": "t", "master_seed": 5, "budget": 400, **kw})


@pytest.mark.parametrize("kind", ["full", "fifo", "oracle", "recursive_summary", "memgpt_paging"])
def test_build_compactor(kind: str) -> None:
    assert build_compactor(CompactorConfig(kind=kind), 16, 14).name == kind  # type: ignore[arg-type]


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


def test_runtime_reuse_gives_identical_logs() -> None:
    cfg = _cfg(budget=140, compactor={"kind": "fifo"})
    rt = build_runtime(cfg)
    reused = [episode_log_to_json(run_configured_episode(cfg, i, rt)) for i in range(5)]
    fresh = [episode_log_to_json(run_configured_episode(cfg, i)) for i in reversed(range(5))]
    assert reused == list(reversed(fresh))  # order and shared caches do not matter


def test_vllm_engine_derive_shares_model_without_vllm() -> None:
    from lcomp.actor.vllm_actor import VLLMEngine
    from lcomp.core.config import ActorConfig

    llm = object()  # stands in for a loaded vllm.LLM; nothing is imported or loaded
    engine = VLLMEngine(ActorConfig(kind="vllm", model="m", temperature=0.7), llm=llm)
    greedy = engine.derive(temperature=0.0, max_tokens=48)
    assert greedy._llm is llm
    assert (greedy.config.temperature, greedy.config.max_tokens) == (0.0, 48)
    assert engine.config.temperature == 0.7  # original untouched


def test_repeat_runs_share_the_task_but_not_actor_samples() -> None:
    cfg = _cfg(compactor={"kind": "full"})
    r0 = run_configured_episode(cfg, 3)
    r1 = run_configured_episode(cfg, 3, run=1)
    assert r0.seed == r1.seed and r0.env_id == r1.env_id  # same task for the filter
    assert r0.episode_id == "synthetic-00003" and r1.episode_id == "synthetic-00003-r1"
    assert [s.sample_seed for s in r0.steps] != [s.sample_seed for s in r1.steps]
    again = run_configured_episode(cfg, 3, run=1)
    assert episode_log_to_json(again) == episode_log_to_json(r1)


def test_build_features_compactor(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from lcomp.compactors.features import FEATURE_NAMES, FeatureCompactor, LogisticModel

    path = tmp_path / "m.json"
    LogisticModel(tuple([0.0] * len(FEATURE_NAMES))).save(path)
    comp = build_compactor(CompactorConfig(kind="features", model=str(path)), 16, 14)
    assert isinstance(comp, FeatureCompactor) and comp.name == "features"
    with pytest.raises(ValueError):
        CompactorConfig(kind="features")


def test_config_hash_golden() -> None:
    """Replay checks logs against config_hash, so a change to the hash (e.g. adding a
    config field, even with a default) makes every existing run in runs/ unreplayable.
    If this fails on purpose, note it in NOTES-daily.md: old runs must be regenerated."""
    assert config_hash(_cfg()) == "db15532a4c08338d"
