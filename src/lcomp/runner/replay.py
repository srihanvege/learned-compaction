"""Rebuild the exact ContextManager state at any compaction event from a log
(ARCHITECTURE.md §2, §8.2; ROADMAP T1.5).

Replay never calls the env, the actor, or the compactor. It re-adds the logged
items in order (with the same helpers the live loop uses) and re-applies the logged
decisions with ``apply_decisions``, which is pure. The budget fallback is recomputed
and must reproduce the logged ``forced`` drops.

Every logged quantity that replay can recompute is checked: config hash, item ids
at each event, forced drops, token counts, rendered context size, recall hits. Any
mismatch raises ``ReplayError``; replay never silently diverges from the log.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from lcomp.core.tokens import Tokenizer
from lcomp.core.types import EpisodeLog
from lcomp.memory.archive import Archive
from lcomp.memory.context_manager import ContextManager
from lcomp.memory.summarizer import Summarizer
from lcomp.runner.episode import (
    CompactionSnapshot,
    EpisodeSettings,
    add_actor_turn,
    add_initial_items,
    add_observation,
    add_recall_result,
)


class ReplayError(ValueError):
    """The log cannot be reproduced with the given components and settings."""


@dataclass
class ReplayCursor:
    """Live state just before compaction event ``event_index`` is applied."""

    event_index: int
    step: int
    cm: ContextManager
    archive: Archive


def iter_replay(
    log: EpisodeLog, tokenizer: Tokenizer, summarizer: Summarizer, settings: EpisodeSettings
) -> Iterator[CompactionSnapshot]:
    """One snapshot per compaction event, in order, checked against the log."""
    for cursor in _walk(log, tokenizer, summarizer, settings):
        yield _apply_event(log, cursor, summarizer, settings)


def state_at_event(
    log: EpisodeLog,
    event_index: int,
    tokenizer: Tokenizer,
    summarizer: Summarizer,
    settings: EpisodeSettings,
) -> CompactionSnapshot:
    for snap in iter_replay(log, tokenizer, summarizer, settings):
        if snap.event_index == event_index:
            return snap
    raise IndexError(f"log has {len(log.compaction_events)} events, asked for {event_index}")


def cursor_before_event(
    log: EpisodeLog,
    event_index: int,
    tokenizer: Tokenizer,
    summarizer: Summarizer,
    settings: EpisodeSettings,
) -> ReplayCursor:
    """The ContextManager and archive just before event ``event_index``, for branching."""
    if not 0 <= event_index < len(log.compaction_events):
        raise IndexError(f"log has {len(log.compaction_events)} events, asked for {event_index}")
    for cursor in _walk(log, tokenizer, summarizer, settings):
        if cursor.event_index == event_index:
            return cursor
        _apply_event(log, cursor, summarizer, settings)
    raise AssertionError("unreachable: every event yields a cursor")


def _walk(
    log: EpisodeLog, tokenizer: Tokenizer, summarizer: Summarizer, settings: EpisodeSettings
) -> Iterator[ReplayCursor]:
    """Rebuild the context step by step, yielding before each compaction event.

    The consumer must apply the event to ``cursor.cm`` before resuming the walk.
    """
    if log.config_hash != settings.config_hash:
        raise ReplayError(
            f"log config_hash {log.config_hash} != settings config_hash {settings.config_hash}"
        )
    events_at = {}
    for k, ev in enumerate(log.compaction_events):
        if ev.step in events_at:
            raise ReplayError(f"two compaction events at step {ev.step}")
        events_at[ev.step] = k

    cm = ContextManager(log.episode_id, settings.budget, tokenizer)
    archive = settings.make_archive()
    add_initial_items(cm, log.system_prompt, log.goal, log.initial_observation)

    for record in log.steps:
        t = record.step
        if t in events_at:
            if not cm.over_budget():
                raise ReplayError(f"event at step {t} but context is within budget")
            yield ReplayCursor(events_at[t], t, cm, archive)
        elif cm.over_budget():
            raise ReplayError(f"context over budget at step {t} but the log has no event")

        context_tokens = tokenizer.count(cm.render())
        if context_tokens != record.context_tokens:
            raise ReplayError(
                f"step {t}: rendered context has {context_tokens} tokens, "
                f"log says {record.context_tokens}"
            )
        add_actor_turn(cm, record.actor_output, t)
        if record.observation is None:  # a recall step
            try:
                hits = [archive.get(i) for i in record.recalled_item_ids]
            except KeyError as e:
                raise ReplayError(f"step {t}: recalled item {e} is not in the archive") from e
            add_recall_result(cm, hits, t)
        else:
            add_observation(cm, record.observation, t)


def _apply_event(
    log: EpisodeLog, cursor: ReplayCursor, summarizer: Summarizer, settings: EpisodeSettings
) -> CompactionSnapshot:
    ev = log.compaction_events[cursor.event_index]
    items_before = tuple(cursor.cm.items())
    ids_before = tuple(i.item_id for i in items_before)
    if ids_before != ev.items_before:
        raise ReplayError(f"event {cursor.event_index}: items before differ from the log")
    if ev.budget != settings.budget:
        raise ReplayError(f"event {cursor.event_index}: budget {ev.budget} != {settings.budget}")
    try:
        result = cursor.cm.apply(
            ev.decisions, summarizer, cursor.archive, settings.stub_title_tokens
        )
    except ValueError as e:
        raise ReplayError(f"event {cursor.event_index}: {e}") from e
    if result.forced != ev.forced:
        raise ReplayError(f"event {cursor.event_index}: fallback drops differ from the log")
    if (result.tokens_before, result.tokens_after) != (ev.tokens_before, ev.tokens_after):
        raise ReplayError(f"event {cursor.event_index}: token counts differ from the log")
    return CompactionSnapshot(
        event_index=cursor.event_index,
        step=cursor.step,
        items_before=items_before,
        items_after=result.items,
        archive_ids=tuple(cursor.archive.item_ids()),
    )
