from pathlib import Path

import pytest
from pydantic import ValidationError

from lcomp.core.config import CompactorConfig, ExperimentConfig, config_hash, load_config

YAML_A = """
name: smoke
master_seed: 3
budget: 4096
tokenizer:
  kind: regex
"""

YAML_A_REORDERED = """
tokenizer:
  kind: regex
budget: 4096
master_seed: 3
name: smoke
"""


def _write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text)
    return path


def test_identical_configs_hash_identically(tmp_path: Path) -> None:
    a = load_config(_write(tmp_path, "a.yaml", YAML_A))
    b = load_config(_write(tmp_path, "b.yaml", YAML_A))
    assert config_hash(a) == config_hash(b)


def test_reordered_yaml_keys_hash_identically(tmp_path: Path) -> None:
    a = load_config(_write(tmp_path, "a.yaml", YAML_A))
    b = load_config(_write(tmp_path, "b.yaml", YAML_A_REORDERED))
    assert config_hash(a) == config_hash(b)


def test_explicit_default_hashes_like_omitted(tmp_path: Path) -> None:
    a = load_config(_write(tmp_path, "a.yaml", YAML_A))
    b = load_config(_write(tmp_path, "b.yaml", YAML_A + "max_steps: 50\n"))
    assert a.max_steps == 50
    assert config_hash(a) == config_hash(b)


def test_different_values_hash_differently(tmp_path: Path) -> None:
    a = load_config(_write(tmp_path, "a.yaml", YAML_A))
    b = load_config(_write(tmp_path, "b.yaml", YAML_A.replace("4096", "2048")))
    assert config_hash(a) != config_hash(b)


def test_name_does_not_affect_hash() -> None:
    a = ExperimentConfig(name="x", master_seed=0, budget=10)
    b = ExperimentConfig(name="y", master_seed=0, budget=10)
    assert config_hash(a) == config_hash(b)


def test_unknown_keys_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        load_config(_write(tmp_path, "a.yaml", YAML_A + "budgt: 1\n"))


def test_hf_tokenizer_requires_name() -> None:
    with pytest.raises(ValidationError):
        ExperimentConfig(name="x", master_seed=0, budget=10, tokenizer={"kind": "hf"})


def test_synthetic_env_defaults_are_valid() -> None:
    from lcomp.core.config import SyntheticEnvConfig

    cfg = SyntheticEnvConfig()
    assert cfg.briefing_length == 2 + 2 + 2 + 10
    assert cfg.solution_length == cfg.briefing_length + 5


@pytest.mark.parametrize(
    "overrides",
    [
        {"n_rooms": 2, "n_constraints": 2},  # no allowed room
        {"n_rooms": 2, "n_constraints": 1, "n_fact_updates": 1},  # moves need 2 rooms
        {"n_targets": 15, "n_decoys": 6},  # too many objects
        {"horizon": 5},  # solution does not fit
        {"constraint_delay": 999},  # rule cannot be planted that early
    ],
)
def test_synthetic_env_rejects_inconsistent(overrides: dict) -> None:
    from lcomp.core.config import SyntheticEnvConfig

    with pytest.raises(ValidationError):
        SyntheticEnvConfig(**overrides)


def test_memory_section_defaults_and_hashing() -> None:
    base = ExperimentConfig(name="a", master_seed=0, budget=100)
    assert base.memory.summarizer.kind == "truncate"
    assert base.memory.archive.kind == "bm25"
    changed = ExperimentConfig.model_validate(
        {"name": "a", "master_seed": 0, "budget": 100, "memory": {"summarizer": {"max_tokens": 4}}}
    )
    assert config_hash(base) != config_hash(changed)


def test_memory_section_rejects_bad_values() -> None:
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(
            {"name": "a", "master_seed": 0, "budget": 100, "memory": {"archive": {"top_k": 0}}}
        )


def test_compactor_kind_is_validated() -> None:
    base = {"name": "a", "master_seed": 0, "budget": 100}
    assert ExperimentConfig.model_validate(base).compactor.kind == "full"
    assert ExperimentConfig.model_validate({**base, "compactor": {"kind": "fifo"}})
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate({**base, "compactor": {"kind": "magic"}})


def test_target_fraction_only_where_it_does_something() -> None:
    assert CompactorConfig(kind="memgpt_paging", target_fraction=0.5).target_fraction == 0.5
    with pytest.raises(ValidationError, match="no effect for fifo"):
        CompactorConfig(kind="fifo", target_fraction=0.5)
