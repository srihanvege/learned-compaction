"""Episode runner end to end with the mock actor (ROADMAP T1.4)."""

from lcomp.actor.base import Actor
from lcomp.actor.mock import MockActor
from lcomp.compactors.base import Compactor
from lcomp.compactors.heuristics import FifoCompactor, FullCompactor
from lcomp.compactors.oracle import OracleCompactor
from lcomp.core.config import DEFAULT_SYSTEM_PROMPT, SyntheticEnvConfig
from lcomp.core.tokens import RegexTokenizer
from lcomp.core.types import (
    Action,
    ActorOutput,
    ContextItem,
    CostRecord,
    Decision,
    EpisodeLog,
    ItemKind,
    ToolSpec,
    episode_log_from_json,
    episode_log_to_json,
)
from lcomp.envs.synthetic.env import SyntheticEnv
from lcomp.memory.summarizer import TruncateSummarizer
from lcomp.runner.episode import RECALL_TOOL, EpisodeSettings, run_episode

TOK = RegexTokenizer()
ENV_CFG = SyntheticEnvConfig(n_targets=2, n_fact_updates=2, n_constraints=1, n_rooms=8)


def _settings(budget: int, max_steps: int = 60) -> EpisodeSettings:
    return EpisodeSettings(
        budget=budget,
        max_steps=max_steps,
        stub_title_tokens=6,
        recall_top_k=2,
        system_prompt=DEFAULT_SYSTEM_PROMPT,
        config_hash="test",
    )


def _run(
    compactor: Compactor, budget: int, seed: int = 0, actor: Actor | None = None
) -> EpisodeLog:
    return run_episode(
        SyntheticEnv(ENV_CFG),
        actor or MockActor(TOK),
        compactor,
        TruncateSummarizer(TOK, 4, "v1"),
        TOK,
        _settings(budget),
        seed,
    )


def test_full_context_solves_and_never_compacts() -> None:
    log = _run(FullCompactor(), budget=10_000)
    assert log.outcome is not None and log.outcome.success
    assert log.outcome.constraint_violations == ()
    assert log.compaction_events == []
    assert log.steps[-1].done


def test_same_inputs_same_log() -> None:
    a = episode_log_to_json(_run(FifoCompactor(), budget=140, seed=3))
    b = episode_log_to_json(_run(FifoCompactor(), budget=140, seed=3))
    assert a == b


def test_log_round_trips() -> None:
    log = _run(OracleCompactor(), budget=140, seed=1)
    assert episode_log_from_json(episode_log_to_json(log)) == log


def test_ledger_matches_steps() -> None:
    log = _run(FifoCompactor(), budget=140)
    assert log.ledger.actor.calls == len(log.steps)
    assert log.ledger.actor.input_tokens == sum(s.actor_output.input_tokens for s in log.steps)


def test_tight_budget_records_compaction_events() -> None:
    log = _run(FifoCompactor(), budget=140)
    assert log.compaction_events
    for ev in log.compaction_events:
        assert ev.tokens_before > ev.budget >= ev.tokens_after
        assert {d.item_id for d in ev.decisions} <= set(ev.items_before)
    assert max(s.context_tokens for s in log.steps) <= 140 + 20  # one turn's growth past budget


def test_full_at_tight_budget_relies_on_fallback() -> None:
    log = _run(FullCompactor(), budget=140)
    assert any(ev.forced for ev in log.compaction_events)
    assert all(d.action is Action.KEEP for ev in log.compaction_events for d in ev.decisions)


# ------------------------------------------------------------------ recall path


class _ArchiveAll:
    name = "archive_all"
    uses_archive = True

    def decide(self, items: list[ContextItem], goal: str, budget: int) -> list[Decision]:
        return [
            Decision(i.item_id, Action.ARCHIVE if i.kind is ItemKind.OBSERVATION else Action.KEEP)
            for i in items
            if not i.pinned
        ]

    def last_cost(self) -> CostRecord:
        return CostRecord(calls=1, input_tokens=5)


class _RecallingActor:
    """Recalls once at turn 20, otherwise waits; records the tools it was offered."""

    def __init__(self) -> None:
        self.tools_seen: list[list[ToolSpec]] = []

    def act(self, context: str, tools: list[ToolSpec], sample_seed: int) -> ActorOutput:
        self.tools_seen.append(tools)
        if len(self.tools_seen) == 20:
            return ActorOutput(text="recall(key)", recall_query="key")
        return ActorOutput(text="Action: wait", action="wait")


def test_recall_offered_only_with_archive_and_logged() -> None:
    actor = _RecallingActor()
    log = _run(_ArchiveAll(), budget=140, actor=actor)
    assert all(t == [RECALL_TOOL] for t in actor.tools_seen)
    recall_steps = [s for s in log.steps if s.actor_output.is_recall]
    assert len(recall_steps) == 1 and recall_steps[0].observation is None
    assert log.ledger.compactor == CostRecord(
        calls=len(log.compaction_events), input_tokens=5 * len(log.compaction_events)
    )

    plain = _RecallingActor()
    _run(FifoCompactor(), budget=140, actor=plain)
    assert all(t == [] for t in plain.tools_seen)


def test_log_records_initial_observation() -> None:
    log = _run(FullCompactor(), budget=10_000, seed=4)
    env = SyntheticEnv(ENV_CFG)
    assert log.initial_observation == env.reset(4)
