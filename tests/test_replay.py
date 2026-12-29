"""T1.5 acceptance: replayed state equals live state at every compaction event,
across 200 episodes. Replay reads the log after a JSON round trip, so it works
from what is on disk."""

import dataclasses
import random
from collections.abc import Callable
from functools import partial

import pytest

from lcomp.actor.mock import MockActor
from lcomp.compactors.base import Compactor
from lcomp.compactors.heuristics import (
    FifoCompactor,
    FullCompactor,
    MemGPTPagingCompactor,
    RecursiveSummaryCompactor,
)
from lcomp.compactors.oracle import OracleCompactor
from lcomp.core.config import DEFAULT_SYSTEM_PROMPT, SyntheticEnvConfig
from lcomp.core.seeding import derive_seed
from lcomp.core.tokens import RegexTokenizer
from lcomp.core.types import (
    Action,
    ActorOutput,
    ContextItem,
    CostRecord,
    Decision,
    EpisodeLog,
    ToolSpec,
    episode_log_from_json,
    episode_log_to_json,
)
from lcomp.envs.synthetic.env import SyntheticEnv
from lcomp.memory.summarizer import TruncateSummarizer
from lcomp.runner.episode import CompactionSnapshot, EpisodeSettings, run_episode
from lcomp.runner.replay import ReplayError, cursor_before_event, iter_replay, state_at_event

TOK = RegexTokenizer()
ENV_CFG = SyntheticEnvConfig(n_targets=2, n_fact_updates=2, n_constraints=1, n_rooms=8)
SETTINGS = EpisodeSettings(
    budget=140,
    max_steps=60,
    stub_title_tokens=6,
    recall_top_k=2,
    system_prompt=DEFAULT_SYSTEM_PROMPT,
    config_hash="replay-test",
)


class _RandomCompactor:
    """Uses all four actions, seeded by item id, so replay sees every code path."""

    name = "random"
    uses_archive = True

    def decide(self, items: list[ContextItem], goal: str, budget: int) -> list[Decision]:
        actions = list(Action)
        return [
            Decision(i.item_id, random.Random(derive_seed(0, i.item_id)).choice(actions), -1.0)
            for i in items
            if not i.pinned
        ]

    def last_cost(self) -> CostRecord:
        return CostRecord(calls=1, input_tokens=3)


class _SometimesRecalls:
    """Mock actor that issues a recall on some turns when the tool is offered."""

    def __init__(self) -> None:
        self.inner = MockActor(TOK)

    def act(self, context: str, tools: list[ToolSpec], sample_seed: int) -> ActorOutput:
        if tools and sample_seed % 5 == 0:
            return ActorOutput(text="recall(key attic)", recall_query="key attic")
        return self.inner.act(context, tools, sample_seed)


COMPACTORS: list[Callable[[], Compactor]] = [
    FullCompactor,
    FifoCompactor,
    OracleCompactor,
    partial(RecursiveSummaryCompactor, summary_max_tokens=4),  # matches the summarizer cap
    partial(MemGPTPagingCompactor, 0.5, stub_tokens=0),
    _RandomCompactor,
]
N_EPISODES = 200


def _live(compactor: Compactor, seed: int) -> tuple[EpisodeLog, list[CompactionSnapshot]]:
    snaps: list[CompactionSnapshot] = []
    actor = _SometimesRecalls() if compactor.uses_archive else MockActor(TOK)
    log = run_episode(
        SyntheticEnv(ENV_CFG),
        actor,
        compactor,
        TruncateSummarizer(TOK, 4, "v1"),
        TOK,
        SETTINGS,
        seed,
        on_compaction=snaps.append,
    )
    return episode_log_from_json(episode_log_to_json(log)), snaps


def _replay(log: EpisodeLog) -> list[CompactionSnapshot]:
    return list(iter_replay(log, TOK, TruncateSummarizer(TOK, 4, "v1"), SETTINGS))


def test_replay_equals_live_across_200_episodes() -> None:
    n_events = n_recalls = 0
    for i in range(N_EPISODES):
        make = COMPACTORS[i % len(COMPACTORS)]
        compactor = make()
        log, live = _live(compactor, seed=i)
        assert _replay(log) == live, f"episode {i} ({compactor.name})"
        n_events += len(live)
        n_recalls += sum(s.observation is None for s in log.steps)
    assert n_events > 1000 and n_recalls > 50  # the test exercised real work


def test_replay_with_bm25_archive() -> None:
    from lcomp.memory.archive import BM25Archive

    bm25 = dataclasses.replace(SETTINGS, make_archive=BM25Archive)
    for seed in range(20):
        snaps: list[CompactionSnapshot] = []
        log = run_episode(
            SyntheticEnv(ENV_CFG),
            _SometimesRecalls(),
            _RandomCompactor(),
            TruncateSummarizer(TOK, 4, "v1"),
            TOK,
            bm25,
            seed,
            on_compaction=snaps.append,
        )
        replayed = list(iter_replay(log, TOK, TruncateSummarizer(TOK, 4, "v1"), bm25))
        assert replayed == snaps


def test_state_at_event_and_cursor() -> None:
    log, live = _live(_RandomCompactor(), seed=7)
    k = len(live) // 2
    assert state_at_event(log, k, TOK, TruncateSummarizer(TOK, 4, "v1"), SETTINGS) == live[k]
    cursor = cursor_before_event(log, k, TOK, TruncateSummarizer(TOK, 4, "v1"), SETTINGS)
    assert tuple(cursor.cm.items()) == live[k].items_before
    assert cursor.step == live[k].step
    with pytest.raises(IndexError):
        cursor_before_event(log, len(live), TOK, TruncateSummarizer(TOK, 4, "v1"), SETTINGS)


def _tamper(log: EpisodeLog, **changes: object) -> EpisodeLog:
    return dataclasses.replace(log, **changes)


def test_config_hash_mismatch_raises() -> None:
    log, _ = _live(FifoCompactor(), seed=1)
    with pytest.raises(ReplayError, match="config_hash"):
        _replay(_tamper(log, config_hash="other"))


def test_tampered_decision_raises() -> None:
    log, _ = _live(_RandomCompactor(), seed=2)
    ev = log.compaction_events[0]
    flipped = tuple(
        dataclasses.replace(d, action=Action.KEEP if d.action is not Action.KEEP else Action.DROP)
        for d in ev.decisions
    )
    events = [dataclasses.replace(ev, decisions=flipped), *log.compaction_events[1:]]
    with pytest.raises(ReplayError):
        _replay(_tamper(log, compaction_events=events))


def test_tampered_observation_raises() -> None:
    log, _ = _live(FifoCompactor(), seed=3)
    s0 = log.steps[0]
    assert s0.observation is not None
    bad_obs = dataclasses.replace(s0.observation, text=s0.observation.text + " extra words")
    steps = [dataclasses.replace(s0, observation=bad_obs), *log.steps[1:]]
    with pytest.raises(ReplayError):
        _replay(_tamper(log, steps=steps))


def test_missing_event_raises() -> None:
    log, _ = _live(FifoCompactor(), seed=4)
    with pytest.raises(ReplayError):
        _replay(_tamper(log, compaction_events=log.compaction_events[1:]))
