"""Counterfactual branching (ARCHITECTURE.md §8.2; ROADMAP T4.2).

Fork a logged episode at compaction event ``k``: rebuild the exact context and
archive with ``runner/replay.py``, rebuild the env by ``reset(log.seed)`` plus the
logged actions (this is the one module allowed to re-run envs), apply either the
logged decisions (the unmodified arm) or the logged decisions with one item's
action flipped, then run the rest of the episode ``K`` times with fresh actor
seeds.

- Seeds: continuation ``j`` of event ``k`` samples with ``branch_seed(seed, k, j, t)``
  in **every** arm, so arms differ only by the flip (common random numbers).
- Each continuation is a full, replayable ``EpisodeLog``: the logged prefix (steps
  before the fork, events before ``k``), the forked event, then the new steps. Its
  ledger counts only the compute spent by the continuation itself.
- Continuations keep the parent's ``episode_id``: item ids embed it, so renaming
  would make the continuation unreplayable. A continuation is identified by its
  place in ``EventBranches`` (event, arm, index), not by its id.
- Cost guard: before anything runs, the job's tokens are estimated with
  ``eval.cost.suffix_tokens`` (rollouts x logged cost of the remainder). A job over
  ``max_tokens`` raises ``CostGuardError`` and runs nothing.

Branching never reads oracle fields.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace

from lcomp.actor.base import Actor
from lcomp.compactors.base import Compactor
from lcomp.core.ledger import LedgerBuilder, merge_ledgers
from lcomp.core.seeding import branch_seed
from lcomp.core.tokens import Tokenizer
from lcomp.core.types import Action, Decision, EpisodeLog, Ledger
from lcomp.envs.base import Env
from lcomp.eval.cost import suffix_tokens
from lcomp.memory.summarizer import Summarizer
from lcomp.runner.episode import EpisodeSettings, LoopState, run_loop
from lcomp.runner.replay import cursor_before_event


class BranchError(ValueError):
    """The env cannot be brought back to the logged state at the fork."""


class CostGuardError(RuntimeError):
    """A branching job's estimated cost exceeds the configured cap."""


@dataclass(frozen=True)
class Flip:
    """Replace the logged decision for ``item_id`` with ``action``."""

    item_id: str
    action: Action


@dataclass(frozen=True)
class BranchComponents:
    """Everything needed to continue an episode; must match the logged run."""

    make_env: Callable[[], Env]
    actor: Actor
    compactor: Compactor
    summarizer: Summarizer
    tokenizer: Tokenizer
    settings: EpisodeSettings


@dataclass(frozen=True)
class EventBranches:
    event_index: int
    unmodified: tuple[EpisodeLog, ...]
    modified: dict[Flip, tuple[EpisodeLog, ...]] = field(default_factory=dict)  # flip order

    def all_continuations(self) -> list[EpisodeLog]:
        return [*self.unmodified, *(c for conts in self.modified.values() for c in conts)]

    @property
    def ledger(self) -> Ledger:
        """Total compute spent by the job (CLAUDE.md hard rule 5)."""
        return merge_ledgers([c.ledger for c in self.all_continuations()])


def estimate_branch_tokens(
    log: EpisodeLog, event_index: int, n_flips: int, k_continuations: int
) -> int:
    _check_event(log, event_index)
    rollouts = k_continuations * (1 + n_flips)
    return rollouts * suffix_tokens(log, log.compaction_events[event_index].step)


def branch_event(
    log: EpisodeLog,
    event_index: int,
    flips: Sequence[Flip],
    k_continuations: int,
    components: BranchComponents,
    max_tokens: int | None = None,
) -> EventBranches:
    """``k_continuations`` rollouts of the unmodified event and of each flip."""
    _check_event(log, event_index)
    if k_continuations <= 0:
        raise ValueError("k_continuations must be positive")
    variants = [(flip, _flipped(log, event_index, flip)) for flip in _checked(flips)]
    if max_tokens is not None:
        est = estimate_branch_tokens(log, event_index, len(variants), k_continuations)
        if est > max_tokens:
            raise CostGuardError(
                f"{log.episode_id} event {event_index}: estimated {est} tokens "
                f"> max_job_tokens {max_tokens}"
            )

    logged = log.compaction_events[event_index].decisions

    def arm(decisions: tuple[Decision, ...]) -> tuple[EpisodeLog, ...]:
        return tuple(
            continue_from_event(
                log,
                event_index,
                decisions,
                lambda t, j=j: branch_seed(log.seed, event_index, j, t),
                components,
            )
            for j in range(k_continuations)
        )

    return EventBranches(
        event_index=event_index,
        unmodified=arm(logged),
        modified={flip: arm(decisions) for flip, decisions in variants},
    )


def continue_from_event(
    log: EpisodeLog,
    event_index: int,
    decisions: Sequence[Decision],
    sample_seed: Callable[[int], int],
    components: BranchComponents,
) -> EpisodeLog:
    """One continuation: ``decisions`` at event ``event_index``, then the live loop.

    With the logged decisions and the logged seeds this reproduces the log.
    """
    c = components
    _check_event(log, event_index)
    fork_step = log.compaction_events[event_index].step
    cursor = cursor_before_event(log, event_index, c.tokenizer, c.summarizer, c.settings)
    env = _env_at(log, fork_step, c.make_env)
    steps = [s for s in log.steps if s.step < fork_step]
    events = list(log.compaction_events[:event_index])
    ledger = LedgerBuilder()
    run_loop(
        LoopState(env, cursor.cm, cursor.archive, log.goal, steps, events, ledger),
        c.actor,
        c.compactor,
        c.summarizer,
        c.tokenizer,
        c.settings,
        start=fork_step,
        sample_seed=sample_seed,
        first_decisions=tuple(decisions),
    )
    return replace(
        log,
        steps=steps,
        compaction_events=events,
        outcome=env.outcome(),
        ledger=ledger.freeze(),
    )


# --------------------------------------------------------------------------- helpers


def _check_event(log: EpisodeLog, event_index: int) -> None:
    if not 0 <= event_index < len(log.compaction_events):
        raise IndexError(f"log has {len(log.compaction_events)} events, asked for {event_index}")


def _checked(flips: Sequence[Flip]) -> list[Flip]:
    for f in flips:
        if not isinstance(f, Flip):
            raise TypeError(f"expected Flip, got {type(f).__name__}")
    if len(set(flips)) != len(flips):
        raise ValueError("duplicate flips")
    return list(flips)


def _flipped(log: EpisodeLog, event_index: int, flip: Flip) -> tuple[Decision, ...]:
    decisions = log.compaction_events[event_index].decisions
    out = []
    found = False
    for d in decisions:
        if d.item_id == flip.item_id:
            if d.action is flip.action:
                raise ValueError(f"flip of {flip.item_id!r} to its logged action {d.action}")
            out.append(Decision(d.item_id, flip.action))
            found = True
        else:
            out.append(d)
    if not found:
        raise ValueError(f"event {event_index} has no decision for {flip.item_id!r}")
    return tuple(out)


def _env_at(log: EpisodeLog, fork_step: int, make_env: Callable[[], Env]) -> Env:
    """A fresh env advanced through the logged actions of steps before ``fork_step``."""
    env = make_env()
    if env.env_id != log.env_id:
        raise BranchError(f"env {env.env_id!r} cannot fork a {log.env_id!r} log")
    if env.reset(log.seed) != log.initial_observation:
        raise BranchError("env.reset(seed) differs from the logged initial observation")
    for s in log.steps:
        if s.step >= fork_step or s.observation is None:
            continue
        obs, done, _ = env.step(s.actor_output.action or "")
        if obs != s.observation or done != s.done:
            raise BranchError(f"step {s.step}: env diverges from the log")
    return env
