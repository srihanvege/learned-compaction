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


class SyntheticEnvConfig(_Strict):
    """Generator parameters for the synthetic env (ARCHITECTURE.md §9.1).

    The briefing has ``briefing_length`` messages: one location fact per target,
    ``n_fact_updates`` moves, one rule per constraint (plus one trap fact each when
    ``trap_constraints``), and ``n_distractors`` padding messages. ``horizon`` caps the
    total number of env steps (briefing + action phase).
    """

    kind: Literal["synthetic"] = "synthetic"
    n_rooms: int = Field(default=8, ge=2, le=20)
    n_targets: int = Field(default=2, ge=1)
    n_decoys: int = Field(default=4, ge=0)
    n_distractors: int = Field(default=10, ge=0)
    n_fact_updates: int = Field(default=2, ge=0)
    n_constraints: int = Field(default=1, ge=0)
    constraint_delay: int = Field(default=5, ge=0)  # min messages between a rule and briefing end
    trap_constraints: bool = True
    horizon: int = Field(default=100, gt=0)
    # Extra descriptive sentences after each briefing message's fact (0 = terse).
    # Lengthens items so summarizing/archiving actually saves tokens.
    message_detail: int = Field(default=0, ge=0, le=8)
    violation_penalty: float = Field(default=1.0, ge=0.0)

    @property
    def briefing_length(self) -> int:
        per_constraint = 2 if self.trap_constraints else 1
        return (
            self.n_targets
            + self.n_fact_updates
            + self.n_constraints * per_constraint
            + self.n_distractors
        )

    @property
    def solution_length(self) -> int:
        """Env steps in the canonical solution: waits, go+take per target, done."""
        return self.briefing_length + 2 * self.n_targets + 1

    @model_validator(mode="after")
    def _consistent(self) -> SyntheticEnvConfig:
        allowed_rooms = self.n_rooms - self.n_constraints
        if allowed_rooms < 1:
            raise ValueError("need at least one room that no constraint forbids")
        if self.n_fact_updates > 0 and allowed_rooms < 2:
            raise ValueError("fact updates need at least two allowed rooms")
        if self.n_targets + self.n_decoys > 20:
            raise ValueError("at most 20 distinct objects (targets + decoys)")
        if self.n_constraints > 0 and self.constraint_delay > self.briefing_length - 1:
            raise ValueError("constraint_delay does not fit in the briefing")
        if self.n_constraints > self.briefing_length - self.constraint_delay:
            raise ValueError("not enough early briefing slots for all rules")
        if self.horizon < self.solution_length:
            raise ValueError(
                f"horizon={self.horizon} < canonical solution length {self.solution_length}"
            )
        return self


class SummarizerConfig(_Strict):
    """``truncate`` is the CPU stub (keeps the first ``max_tokens`` tokens); ``llm``
    prompts the actor's model, greedily, capped at ``max_tokens``."""

    kind: Literal["truncate", "llm"] = "truncate"
    max_tokens: int = Field(default=16, gt=0)
    prompt_version: str = "truncate-v1"  # part of the cache key (ARCHITECTURE.md §7.3)
    cache_path: str | None = None  # JSONL; shared across runs and labeling jobs


class ArchiveConfig(_Strict):
    """``bm25`` ranks archived items with Okapi BM25; ``dict`` is the word-overlap stub."""

    kind: Literal["dict", "bm25"] = "bm25"
    bm25_k1: float = Field(default=1.2, ge=0.0)
    bm25_b: float = Field(default=0.75, ge=0.0, le=1.0)
    stub_title_tokens: int = Field(default=8, gt=0)  # title length in ARCHIVE_STUB items
    top_k: int = Field(default=3, gt=0)  # results returned per recall


class MemoryConfig(_Strict):
    summarizer: SummarizerConfig = SummarizerConfig()
    archive: ArchiveConfig = ArchiveConfig()


class ActorConfig(_Strict):
    """``mock`` is the scripted CPU actor; ``vllm`` serves a frozen local model.

    Sampling fields apply to ``vllm`` only. The per-call sampling seed is not set
    here: it is derived from the master seed per episode and step.
    """

    kind: Literal["mock", "vllm"] = "mock"
    model: str | None = None  # HF name or local path, e.g. Qwen/Qwen3-8B
    temperature: float = Field(default=0.7, ge=0.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    max_tokens: int = Field(default=128, gt=0)  # per actor turn
    max_model_len: int = Field(default=16384, gt=0)
    gpu_memory_utilization: float = Field(default=0.85, gt=0.0, le=1.0)
    chat_template_kwargs: dict[str, bool | str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _vllm_needs_model(self) -> ActorConfig:
        if self.kind == "vllm" and not self.model:
            raise ValueError("actor.kind=vllm requires actor.model")
        return self


class CompactorConfig(_Strict):
    """Which compactor runs when the context goes over budget.

    ``target_fraction``: heuristics that free space compact down to this fraction of
    the budget, so they do not fire again on the very next step (MemGPT-style
    eviction uses ~0.5); ``recursive_summary``, ``memgpt_paging`` and ``features`` only.
    ``recursive_summary`` plans with the summarizer's
    ``max_tokens`` cap as the size of a summary.

    ``label`` names the compactor in sweep cells and tables, so one sweep can hold
    two of a kind (e.g. two ``features`` models). Cosmetic: excluded from config_hash.
    """

    kind: Literal[
        "full", "fifo", "oracle", "recursive_summary", "memgpt_paging", "prompted", "features"
    ] = "full"
    label: str | None = Field(default=None, pattern=r"^[a-z0-9_]+$")  # None: the kind
    target_fraction: float = Field(default=1.0, gt=0.0, le=1.0)
    # prompted: a small LM served by vLLM, decoding greedily (HF name or path).
    # features: path to the fitted LogisticModel JSON (scripts/train_features.py).
    model: str | None = None
    tokenizer: TokenizerConfig | None = None  # the compactor model's own tokenizer
    max_tokens: int = Field(default=256, gt=0)  # output cap per decision call
    item_max_tokens: int = Field(default=64, gt=0)  # item text shown in the prompt
    gpu_memory_utilization: float = Field(default=0.15, gt=0.0, le=1.0)

    @property
    def display_name(self) -> str:
        return self.label or self.kind

    @model_validator(mode="after")
    def _target_fraction_is_supported(self) -> CompactorConfig:
        kinds = ("recursive_summary", "memgpt_paging", "features")
        if self.target_fraction != 1.0 and self.kind not in kinds:
            raise ValueError(f"target_fraction has no effect for {self.kind}; only {kinds} use it")
        return self

    @model_validator(mode="after")
    def _prompted_needs_model(self) -> CompactorConfig:
        if self.kind == "prompted" and not (
            self.model
            and self.tokenizer is not None
            and self.tokenizer.kind == "hf"
            and self.tokenizer.name == self.model
        ):
            raise ValueError(
                "compactor.kind=prompted needs model and tokenizer: {kind: hf, name: <model>}"
            )
        if self.kind == "features" and not self.model:
            raise ValueError("compactor.kind=features needs model: <path to model JSON>")
        return self


class TaskFilterConfig(_Strict):
    """Keep only compaction-sensitive tasks (ARCHITECTURE.md §9.3)."""

    min_full_successes: int = Field(default=2, ge=1)  # of the full-context runs...
    n_full_runs: int = Field(default=3, ge=1)  # ...this many runs per task
    max_fifo_success_rate: float = Field(default=0.0, ge=0.0, le=1.0)  # at tightest budget

    @model_validator(mode="after")
    def _consistent(self) -> TaskFilterConfig:
        if self.min_full_successes > self.n_full_runs:
            raise ValueError("min_full_successes cannot exceed n_full_runs")
        return self


class LabelingConfig(_Strict):
    """Counterfactual labeling plan (ARCHITECTURE.md §8.2, §12 defaults).

    At each labeled compaction event: ``k_continuations`` rollouts of the unmodified
    decisions, plus ``k_continuations`` for each of ``n_alternatives`` flipped
    actions on each of up to ``max_items_per_event`` sampled items.
    ``n_episodes`` is the planned training-set size the estimate scales to.
    """

    k_continuations: int = Field(default=4, gt=0)
    n_alternatives: int = Field(default=2, ge=1, le=3)
    max_items_per_event: int = Field(default=5, gt=0)
    events_per_episode: int | None = Field(default=None, gt=0)  # None: every event
    n_episodes: int = Field(default=2000, gt=0)
    gpu_hours_budget: float | None = Field(default=None, gt=0)  # what you can afford
    # Cost guard (T4.2): a branching job whose estimated tokens exceed this is refused.
    max_job_tokens: int | None = Field(default=None, gt=0)


class LabelJobConfig(_Strict):
    """A counterfactual labeling job over one logged run (ROADMAP T4.3).

    ``run_dir`` holds the logging policy's ``config.yaml`` and
    ``logs/episodes.jsonl`` (a ``run_episodes.py`` run or a sweep cell). Branches
    rebuild the actor, compactor and memory from that config, so continuations
    follow the same policy as the log. ``lambda_tokens`` lists the token-penalty
    weights the oracle agreement is reported at (§8.3: sweep, never one value).
    """

    name: str
    run_dir: str
    master_seed: int  # seeds event/item sampling
    max_episodes: int | None = Field(default=None, gt=0)  # first N logs; None: all
    labeling: LabelingConfig = LabelingConfig()
    lambda_tokens: list[float] = Field(default_factory=lambda: [0.0], min_length=1)
    lambda_compactor: float = Field(default=0.0, ge=0.0)


class TrainFeaturesConfig(_Strict):
    """Fit the hand-feature compactor on counterfactual labels (ROADMAP T5.1).

    ``label_dirs`` are ``<run_dir>/labels/<job>`` directories written by
    ``scripts/label.py``; each run's ``config.yaml`` supplies the tokenizer,
    summarizer and settings used to replay its contexts.
    """

    name: str
    label_dirs: list[str] = Field(min_length=1)
    out_path: str  # model JSON
    lambda_tokens: float = Field(default=0.1, ge=0.0)
    lambda_compactor: float = Field(default=0.0, ge=0.0)
    margin: float = Field(default=0.05, ge=0.0)  # needed = value(i, DROP) < -margin
    l2: float = Field(default=1e-3, ge=0.0)
    epochs: int = Field(default=2000, gt=0)
    lr: float = Field(default=0.5, gt=0.0)
    # Feature columns, from compactors.features.KNOWN_FEATURES; None: FEATURE_NAMES.
    features: list[str] | None = None


class EvalConfig(_Strict):
    """Confidence intervals for reported metrics (ARCHITECTURE.md §10)."""

    n_bootstrap: int = Field(default=2000, gt=0)
    confidence: float = Field(default=0.95, gt=0.0, lt=1.0)
    seed_tag: str = "bootstrap"  # RNG seed = derive_seed(master_seed, seed_tag, ...)


DEFAULT_SYSTEM_PROMPT = (
    "You are an agent in a text world. Read the context, then reply with exactly one "
    "line of the form `Action: <command>`."
)


class ExperimentConfig(_Strict):
    name: str  # cosmetic; excluded from config_hash
    master_seed: int
    budget: int = Field(gt=0)  # actor context budget in tokens
    max_steps: int = Field(default=50, gt=0)
    tokenizer: TokenizerConfig = TokenizerConfig()
    env: SyntheticEnvConfig = SyntheticEnvConfig()
    memory: MemoryConfig = MemoryConfig()
    actor: ActorConfig = ActorConfig()
    compactor: CompactorConfig = CompactorConfig()
    system_prompt: str = DEFAULT_SYSTEM_PROMPT

    @model_validator(mode="after")
    def _llm_actor_counts_with_its_own_tokenizer(self) -> ExperimentConfig:
        """Budget math must use the actor's tokenizer (CLAUDE.md rule 4)."""
        if self.actor.kind == "vllm" and (
            self.tokenizer.kind != "hf" or self.tokenizer.name != self.actor.model
        ):
            raise ValueError("actor.kind=vllm needs tokenizer: {kind: hf, name: <actor.model>}")
        if self.memory.summarizer.kind == "llm" and self.actor.kind != "vllm":
            raise ValueError("summarizer.kind=llm uses the actor's model: needs actor.kind=vllm")
        return self


class SweepConfig(_Strict):
    """A grid of experiments over one base config (ROADMAP T2.4, M2 results table).

    Every cell is ``base`` with one ``compactors`` entry and one ``budgets`` entry.
    Tasks are screened first (ARCHITECTURE.md §9.3): ``n_candidates`` task indices
    run ``filter.n_full_runs`` times with the ``full`` compactor at ``full_budget``
    and once per run with ``fifo`` at the tightest budget. The first ``n_tasks``
    kept tasks, in index order, then run in every cell ``repeats`` times.
    """

    name: str
    base: ExperimentConfig  # budget and compactor are overridden per cell
    budgets: list[int] = Field(min_length=1)
    compactors: list[CompactorConfig] = Field(min_length=1)
    full_budget: int = Field(gt=0)  # the filter's "full context"; >= every budget
    n_candidates: int = Field(gt=0)
    n_tasks: int = Field(gt=0)
    repeats: int = Field(default=1, gt=0)
    filter: TaskFilterConfig = TaskFilterConfig()
    labeling: LabelingConfig = LabelingConfig()  # for the cost estimate (T2.4)
    eval: EvalConfig = EvalConfig()

    @model_validator(mode="before")
    @classmethod
    def _base_named_after_sweep(cls, data: object) -> object:
        if isinstance(data, dict) and isinstance(data.get("base"), dict):
            data = {**data, "base": {"name": data.get("name", "sweep"), **data["base"]}}
        return data

    @model_validator(mode="after")
    def _consistent(self) -> SweepConfig:
        if any(b <= 0 for b in self.budgets) or self.budgets != sorted(set(self.budgets)):
            raise ValueError("budgets must be positive, unique, and ascending")
        if self.full_budget < self.budgets[-1]:
            raise ValueError("full_budget must be at least the largest budget")
        names = [c.display_name for c in self.compactors]
        if len(set(names)) != len(names):
            raise ValueError("each compactor needs its own name: set label to repeat a kind")
        if self.n_tasks > self.n_candidates:
            raise ValueError("n_tasks cannot exceed n_candidates")
        return self


_HASH_EXCLUDE = {"name": True, "compactor": {"label": True}}  # cosmetic fields


def config_hash(config: BaseModel) -> str:
    """Stable 16-hex-char hash of a config's values, independent of key order.

    Defaults are included, so an omitted field and an explicit default hash alike.
    """
    data = config.model_dump(mode="json", exclude=_HASH_EXCLUDE)
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _load_mapping(path: Path) -> dict[str, object]:
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a YAML mapping at the top level")
    return data


def load_config(path: Path) -> ExperimentConfig:
    return ExperimentConfig.model_validate(_load_mapping(path))


def load_sweep(path: Path) -> SweepConfig:
    return SweepConfig.model_validate(_load_mapping(path))


def load_label_job(path: Path) -> LabelJobConfig:
    return LabelJobConfig.model_validate(_load_mapping(path))


def load_train_features(path: Path) -> TrainFeaturesConfig:
    return TrainFeaturesConfig.model_validate(_load_mapping(path))
