"""The single-episode loop (ARCHITECTURE.md §6). Writes one ``EpisodeLog``.

Everything that shapes the episode is an argument: env, actor, compactor, memory
components, budget, step cap, and the episode seed. Actor sample seeds are
derived from the episode seed (``core.seeding.actor_seed``), so the same inputs
always produce the same log.

Step numbering: ``t`` counts actor turns. Items created during turn ``t`` (the actor
turn, then the tool result or observation it caused) carry ``step_created = t``;
the system prompt, goal, and first observation are created at step 0.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from lcomp.actor.base import Actor
from lcomp.compactors.base import Compactor
from lcomp.core.ledger import LedgerBuilder
from lcomp.core.seeding import actor_seed
from lcomp.core.tokens import Tokenizer
from lcomp.core.types import (
    SCHEMA_VERSION,
    ActorOutput,
    CompactionEvent,
    ContextItem,
    CostRecord,
    Decision,
    EpisodeLog,
    ItemKind,
    Observation,
    StepRecord,
    ToolSpec,
)
from lcomp.envs.base import Env
from lcomp.memory.archive import Archive, DictArchive
from lcomp.memory.context_manager import ContextManager
from lcomp.memory.summarizer import Summarizer

RECALL_TOOL = ToolSpec(
    name="recall",
    description="recall(query): search archived context items and show the best matches.",
)


@dataclass(frozen=True)
class EpisodeSettings:
    budget: int
    max_steps: int
    stub_title_tokens: int
    recall_top_k: int
    system_prompt: str
    config_hash: str
    make_archive: Callable[[], Archive] = field(default=DictArchive, compare=False)


@dataclass(frozen=True)
class CompactionSnapshot:
    """Context state around one compaction event; live runs and replay both emit it."""

    event_index: int
    step: int
    items_before: tuple[ContextItem, ...]
    items_after: tuple[ContextItem, ...]
    archive_ids: tuple[str, ...]  # archive contents after the event, in insertion order


CompactionObserver = Callable[[CompactionSnapshot], None]


def render_recall(hits: list[ContextItem]) -> str:
    if not hits:
        return "[recall: no matches]"
    return "\n".join(f"[recalled {h.item_id}] {h.text}" for h in hits)


# Item construction shared by the live loop and replay (runner/replay.py), so the
# two can never disagree about what goes into the context.


def add_initial_items(cm: ContextManager, system_prompt: str, goal: str, obs: Observation) -> None:
    cm.add(ItemKind.SYSTEM, system_prompt, 0, pinned=True)
    cm.add(ItemKind.GOAL, goal, 0, pinned=True)
    cm.add(ItemKind.OBSERVATION, obs.text, 0, oracle=obs.oracle)


def add_actor_turn(cm: ContextManager, out: ActorOutput, t: int) -> None:
    cm.add(ItemKind.ACTOR_TURN, out.text, t)


def add_recall_result(cm: ContextManager, hits: list[ContextItem], t: int) -> None:
    cm.add(ItemKind.TOOL_RESULT, render_recall(hits), t, meta={"tool": "recall"})


def add_observation(cm: ContextManager, obs: Observation, t: int) -> None:
    cm.add(ItemKind.OBSERVATION, obs.text, t, oracle=obs.oracle)


def run_episode(
    env: Env,
    actor: Actor,
    compactor: Compactor,
    summarizer: Summarizer,
    tokenizer: Tokenizer,
    settings: EpisodeSettings,
    seed: int,
    episode_id: str | None = None,
    on_compaction: CompactionObserver | None = None,
    run: int = 0,
) -> EpisodeLog:
    """``run`` > 0 replays the same task with fresh actor samples (``actor_seed``)."""
    episode_id = episode_id or f"{env.env_id}-s{seed}" + (f"-r{run}" if run else "")
    ledger = LedgerBuilder()
    archive = settings.make_archive()
    cm = ContextManager(episode_id, settings.budget, tokenizer)

    first_obs = env.reset(seed)
    goal = env.goal()
    add_initial_items(cm, settings.system_prompt, goal, first_obs)

    steps: list[StepRecord] = []
    events: list[CompactionEvent] = []
    run_loop(
        LoopState(env, cm, archive, goal, steps, events, ledger),
        actor,
        compactor,
        summarizer,
        tokenizer,
        settings,
        start=0,
        sample_seed=lambda t: actor_seed(seed, t, run),
        on_compaction=on_compaction,
    )
    return EpisodeLog(
        schema_version=SCHEMA_VERSION,
        episode_id=episode_id,
        env_id=env.env_id,
        seed=seed,
        config_hash=settings.config_hash,
        system_prompt=settings.system_prompt,
        goal=goal,
        initial_observation=first_obs,
        steps=steps,
        compaction_events=events,
        outcome=env.outcome(),
        ledger=ledger.freeze(),
    )


@dataclass
class LoopState:
    """Mutable state of an episode in progress. ``run_loop`` appends to it."""

    env: Env
    cm: ContextManager
    archive: Archive
    goal: str
    steps: list[StepRecord]
    events: list[CompactionEvent]
    ledger: LedgerBuilder


def run_loop(
    state: LoopState,
    actor: Actor,
    compactor: Compactor,
    summarizer: Summarizer,
    tokenizer: Tokenizer,
    settings: EpisodeSettings,
    start: int,
    sample_seed: Callable[[int], int],
    on_compaction: CompactionObserver | None = None,
    first_decisions: tuple[Decision, ...] | None = None,
) -> None:
    """The §6 loop from step ``start`` until done or ``settings.max_steps``.

    ``first_decisions``, used by branching, replaces the compactor's decisions at a
    compaction event at step ``start`` (the context must be over budget there). No
    compactor call is made for that event, so it costs no compactor compute.
    """
    env, cm, archive, goal, ledger = state.env, state.cm, state.archive, state.goal, state.ledger
    steps, events = state.steps, state.events
    tools = [RECALL_TOOL] if compactor.uses_archive else []
    if first_decisions is not None and not cm.over_budget():
        raise ValueError(f"first_decisions given but the context fits at step {start}")
    for t in range(start, settings.max_steps):
        if cm.over_budget():
            items_before = cm.items()
            if t == start and first_decisions is not None:
                decisions = list(first_decisions)
                compactor_cost = CostRecord()
            else:
                decisions = compactor.decide(items_before, goal, settings.budget)
                compactor_cost = compactor.last_cost()
            result = cm.apply(decisions, summarizer, archive, settings.stub_title_tokens)
            ledger.add("compactor", compactor_cost)
            ledger.add("summarizer", result.summarizer_cost)
            events.append(
                CompactionEvent(
                    step=t,
                    budget=settings.budget,
                    items_before=tuple(i.item_id for i in items_before),
                    decisions=tuple(decisions),
                    forced=result.forced,
                    tokens_before=result.tokens_before,
                    tokens_after=result.tokens_after,
                    compactor_cost=compactor_cost,
                )
            )
            if on_compaction is not None:
                on_compaction(
                    CompactionSnapshot(
                        event_index=len(events) - 1,
                        step=t,
                        items_before=tuple(items_before),
                        items_after=result.items,
                        archive_ids=tuple(archive.item_ids()),
                    )
                )

        context = cm.render()
        seed_t = sample_seed(t)
        out = actor.act(context, tools, seed_t)
        ledger.record("actor", out.input_tokens, out.output_tokens)
        add_actor_turn(cm, out, t)
        context_tokens = tokenizer.count(context)

        if out.is_recall and tools:
            assert out.recall_query is not None
            hits = archive.search(out.recall_query, settings.recall_top_k)
            add_recall_result(cm, hits, t)
            steps.append(
                StepRecord(
                    step=t,
                    sample_seed=seed_t,
                    context_tokens=context_tokens,
                    actor_output=out,
                    recalled_item_ids=tuple(h.item_id for h in hits),
                )
            )
            continue

        obs, done, _ = env.step(out.action or "")
        add_observation(cm, obs, t)
        steps.append(
            StepRecord(
                step=t,
                sample_seed=seed_t,
                context_tokens=context_tokens,
                actor_output=out,
                observation=obs,
                done=done,
            )
        )
        if done:
            break
