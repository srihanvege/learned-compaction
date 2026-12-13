"""Core types: the contract between components (ARCHITECTURE.md §5).

Changing anything in this file changes the log schema. Propose the change first,
update ARCHITECTURE.md §5, and bump ``SCHEMA_VERSION``.
"""

from __future__ import annotations

import dataclasses
import json
import types
import typing
from dataclasses import dataclass, field
from enum import Enum, StrEnum
from typing import Any

SCHEMA_VERSION = 2  # v2: EpisodeLog.initial_observation


class ItemKind(StrEnum):
    SYSTEM = "system"  # pinned, never compacted
    GOAL = "goal"  # task statement; compactable in ablations only
    OBSERVATION = "observation"
    ACTOR_TURN = "actor_turn"  # actor reasoning + action
    TOOL_RESULT = "tool_result"
    SUMMARY = "summary"  # produced by SUMMARIZE
    ARCHIVE_STUB = "archive_stub"  # "[archived #17: kitchen inventory]"


class Action(StrEnum):
    KEEP = "keep"
    SUMMARIZE = "summarize"
    ARCHIVE = "archive"
    DROP = "drop"


@dataclass(frozen=True)
class OracleInfo:
    """Ground-truth relevance. Synthetic env only; visible to ``compactors/oracle.py`` only."""

    needed_later: bool
    needed_at_step: int | None = None  # first later step that needs this item
    superseded: bool = False  # a later fact update made this item stale
    is_constraint: bool = False
    fact_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class ContextItem:
    item_id: str  # stable, e.g. f"{episode_id}:{step}:{idx}"
    kind: ItemKind
    text: str
    step_created: int
    n_tokens: int  # computed with core.tokens, never ad hoc
    pinned: bool = False
    meta: dict[str, Any] = field(default_factory=dict)
    oracle: OracleInfo | None = None


@dataclass(frozen=True)
class Decision:
    item_id: str
    action: Action
    logprob: float | None = None  # set by learned policies, needed for RL


@dataclass(frozen=True)
class CostRecord:
    """Compute spent by one component. Token counts come from ``core.tokens``."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def __add__(self, other: CostRecord) -> CostRecord:
        return CostRecord(
            calls=self.calls + other.calls,
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
        )


@dataclass(frozen=True)
class Ledger:
    """Per-episode compute totals for every component (design principle 4)."""

    actor: CostRecord = field(default_factory=CostRecord)
    summarizer: CostRecord = field(default_factory=CostRecord)
    compactor: CostRecord = field(default_factory=CostRecord)

    @property
    def total_tokens(self) -> int:
        return self.actor.total_tokens + self.summarizer.total_tokens + self.compactor.total_tokens


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str


@dataclass(frozen=True)
class Observation:
    text: str
    step: int
    oracle: OracleInfo | None = None


@dataclass(frozen=True)
class StepInfo:
    """Side information from ``Env.step``. Not shown to the actor."""

    constraint_violations: tuple[str, ...] = ()
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ActorOutput:
    text: str  # full raw generation
    action: str | None = None  # parsed env action, if any
    recall_query: str | None = None  # parsed recall(query), if any
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def is_recall(self) -> bool:
        return self.recall_query is not None


@dataclass(frozen=True)
class StepRecord:
    step: int
    sample_seed: int
    context_tokens: int  # rendered context size fed to the actor
    actor_output: ActorOutput
    observation: Observation | None = None  # None for recall steps
    recalled_item_ids: tuple[str, ...] = ()  # archive hits for recall steps
    done: bool = False


@dataclass(frozen=True)
class CompactionEvent:
    step: int
    budget: int
    items_before: tuple[str, ...]  # item_ids
    decisions: tuple[Decision, ...]
    forced: tuple[Decision, ...]  # budget fallback applied AFTER policy (§7.2)
    tokens_before: int
    tokens_after: int
    compactor_cost: CostRecord = field(default_factory=CostRecord)


@dataclass(frozen=True)
class Outcome:
    success: bool
    reward: float
    constraint_violations: tuple[str, ...] = ()  # ids of violated constraints
    n_constraints: int = 0  # constraints present in the episode


@dataclass
class EpisodeLog:
    schema_version: int
    episode_id: str
    env_id: str
    seed: int
    config_hash: str
    system_prompt: str
    goal: str
    initial_observation: Observation  # from env.reset(); replay starts here
    steps: list[StepRecord] = field(default_factory=list)
    compaction_events: list[CompactionEvent] = field(default_factory=list)
    outcome: Outcome | None = None  # None until the episode finishes
    ledger: Ledger = field(default_factory=Ledger)


# --------------------------------------------------------------------------- JSON codec


class SchemaVersionError(ValueError):
    """A log was written with a different ``schema_version`` than this code reads."""


def _encode(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _encode(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, list | tuple):
        return [_encode(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _encode(v) for k, v in value.items()}
    return value


def _decode(tp: Any, value: Any) -> Any:
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)
    if tp is Any:
        return value
    if origin in (types.UnionType, typing.Union):
        if value is None:
            return None
        (inner,) = [a for a in args if a is not type(None)]
        return _decode(inner, value)
    if origin is list:
        return [_decode(args[0], v) for v in value]
    if origin is tuple:
        return tuple(_decode(args[0], v) for v in value)
    if origin is dict:
        return {k: _decode(args[1], v) for k, v in value.items()}
    if isinstance(tp, type) and issubclass(tp, Enum):
        return tp(value)
    if isinstance(tp, type) and dataclasses.is_dataclass(tp):
        hints = typing.get_type_hints(tp)
        return tp(**{name: _decode(hints[name], v) for name, v in value.items()})
    if tp is float and isinstance(value, int):
        return float(value)
    return value


def episode_log_to_json(log: EpisodeLog) -> str:
    """Serialize to a single deterministic JSON line (one JSONL record)."""
    return json.dumps(_encode(log), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def episode_log_from_json(line: str) -> EpisodeLog:
    data = json.loads(line)
    version = data.get("schema_version")
    if version != SCHEMA_VERSION:
        raise SchemaVersionError(
            f"log schema_version={version!r}, this code reads {SCHEMA_VERSION}; "
            "migrate the log or check out the matching code version"
        )
    return _decode(EpisodeLog, data)
