"""Pydantic config models, YAML loading, and ``config_hash`` (ARCHITECTURE.md §11).

Sections are added here as the milestones that need them land.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class TokenizerConfig(_Strict):
    """``regex`` is a deterministic offline tokenizer for tests and the mock actor;
    ``hf`` wraps a Hugging Face ``tokenizers`` tokenizer by name or local path."""

    kind: Literal["regex", "hf"] = "regex"
    name: str | None = None

    @model_validator(mode="after")
    def _hf_needs_name(self) -> TokenizerConfig:
        if self.kind == "hf" and not self.name:
            raise ValueError("tokenizer.kind=hf requires tokenizer.name")
        return self


class ExperimentConfig(_Strict):
    name: str  # cosmetic; excluded from config_hash
    master_seed: int
    budget: int = Field(gt=0)  # actor context budget in tokens
    max_steps: int = Field(default=50, gt=0)
    tokenizer: TokenizerConfig = TokenizerConfig()


_HASH_EXCLUDE = {"name"}


def config_hash(config: BaseModel) -> str:
    """Stable 16-hex-char hash of a config's values, independent of key order.

    Defaults are included, so an omitted field and an explicit default hash alike.
    """
    data = config.model_dump(mode="json", exclude=_HASH_EXCLUDE)
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def load_config(path: Path) -> ExperimentConfig:
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a YAML mapping at the top level")
    return ExperimentConfig.model_validate(data)
