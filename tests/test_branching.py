"""T4.2: branching. Fork at event k, flip decisions, K continuations per arm, cost guard."""

import dataclasses
import statistics

import pytest

from lcomp.actor.mock import MockActor
from lcomp.compactors.heuristics import FifoCompactor, RecursiveSummaryCompactor
from lcomp.compactors.oracle import OracleCompactor
from lcomp.core.config import LabelingConfig, SyntheticEnvConfig
from lcomp.core.ledger import merge_ledgers
from lcomp.core.seeding import actor_seed, branch_seed
from lcomp.core.types import Action, ActorOutput, EpisodeLog, ToolSpec
from lcomp.credit.branching import (
    BranchComponents,
    BranchError,
    CostGuardError,
    Flip,
    branch_event,
    continue_from_event,
    estimate_branch_tokens,
)
from lcomp.envs.synthetic.env import SyntheticEnv
from lcomp.eval.cost import suffix_tokens
from lcomp.eval.metrics import item_oracles
from lcomp.memory.summarizer import TruncateSummarizer
from lcomp.runner.replay import iter_replay
from test_metrics import ENV_CFG, SETTINGS, TOK, _log

SUMMARIZER = TruncateSummarizer(TOK, 4, "v1")


class _CountingActor:
    def __init__(self) -> None:
        self.inner = MockActor(TOK)
        self.calls = 0

    def act(self, context: str, tools: list[ToolSpec], sample_seed: int) -> ActorOutput:
        self.calls += 1
        return self.inner.act(context, tools, sample_seed)


def _components(compactor=None, actor=None, env_cfg=ENV_CFG) -> BranchComponents:  # type: ignore[no-untyped-def]
    return BranchComponents(
        make_env=lambda: SyntheticEnv(env_cfg),
        actor=actor or MockActor(TOK),
        compactor=compactor or FifoCompactor(),
        summarizer=SUMMARIZER,
        tokenizer=TOK,
        settings=SETTINGS,
    )


def _flip(log: EpisodeLog, k: int, action: Action = Action.DROP) -> Flip:
    """A flip of the first decision at event k whose logged action differs."""
    for d in log.compaction_events[k].decisions:
        if d.action is not action:
            return Flip(d.item_id, action)
    raise AssertionError("no flippable decision")


def test_original_seeds_reproduce_the_logged_episode() -> None:
    for comp in (FifoCompactor(), RecursiveSummaryCompactor(4)):
        for seed in range(3):
            log = _log(comp, seed)
            for k in (0, len(log.compaction_events) // 2, len(log.compaction_events) - 1):
                ev = log.compaction_events[k]
                cont = continue_from_event(
                    log,
                    k,
                    ev.decisions,
                    lambda t, s=seed: actor_seed(s, t),
                    _components(comp),
                )
                assert cont.steps == log.steps
                assert cont.outcome == log.outcome
                # The forked event costs no compactor call; everything else matches.
                assert [
                    dataclasses.replace(e, compactor_cost=ev.compactor_cost)
                    for e in cont.compaction_events
                ] == [
                    dataclasses.replace(e, compactor_cost=ev.compactor_cost)
                    for e in log.compaction_events
                ]


def test_continuations_replay_cleanly() -> None:
    log = _log(FifoCompactor(), 1)
    k = 2
    branches = branch_event(log, k, [_flip(log, k)], 2, _components())
    for cont in [*branches.unmodified, *branches.modified[_flip(log, k)]]:
        assert len(list(iter_replay(cont, TOK, SUMMARIZER, SETTINGS))) == len(
            cont.compaction_events
        )


def test_flip_is_applied_only_in_modified_arm() -> None:
    log = _log(FifoCompactor(), 2)
    k = 1
    flip = _flip(log, k)
    branches = branch_event(log, k, [flip], 3, _components())
    assert len(branches.unmodified) == 3 and len(branches.modified[flip]) == 3
    for cont in branches.unmodified:
        assert cont.compaction_events[k].decisions == log.compaction_events[k].decisions
        assert cont.compaction_events[:k] == log.compaction_events[:k]
    for cont in branches.modified[flip]:
        acts = {d.item_id: d.action for d in cont.compaction_events[k].decisions}
        assert acts[flip.item_id] is flip.action
        logged = {d.item_id: d.action for d in log.compaction_events[k].decisions}
        assert {i: a for i, a in acts.items() if i != flip.item_id} == {
            i: a for i, a in logged.items() if i != flip.item_id
        }


def test_seeds_are_fresh_shared_across_arms_and_deterministic() -> None:
    log = _log(FifoCompactor(), 3)
    k = 1
    flips = [_flip(log, k, Action.DROP), _flip(log, k, Action.ARCHIVE)]
    a = branch_event(log, k, flips, 2, _components())
    b = branch_event(log, k, flips, 2, _components())
    assert a == b
    t = log.compaction_events[k].step
    for j, cont in enumerate(a.unmodified):
        first = next(s for s in cont.steps if s.step == t)
        assert first.sample_seed == branch_seed(log.seed, k, j, t)
        assert first.sample_seed != actor_seed(log.seed, t)
        for flip in flips:
            mod = next(s for s in a.modified[flip][j].steps if s.step == t)
            assert mod.sample_seed == first.sample_seed  # common random numbers
    assert a.unmodified[0].steps[-1].sample_seed != a.unmodified[1].steps[-1].sample_seed
    # Item ids embed the episode id, so continuations keep the parent's to stay replayable.
    assert {c.episode_id for c in a.all_continuations()} == {log.episode_id}


def test_ledger_counts_only_branch_compute() -> None:
    log = _log(FifoCompactor(), 4)
    k = 3
    actor = _CountingActor()
    branches = branch_event(log, k, [_flip(log, k)], 2, _components(actor=actor))
    conts = branches.all_continuations()
    assert len(conts) == 4
    t = log.compaction_events[k].step
    assert actor.calls == sum(sum(1 for s in c.steps if s.step >= t) for c in conts)
    assert sum(c.ledger.actor.calls for c in conts) == actor.calls
    assert branches.ledger == merge_ledgers([c.ledger for c in conts])


def test_cost_guard_refuses_before_running() -> None:
    log = _log(FifoCompactor(), 5)
    k = 2
    flips = [_flip(log, k)]
    est = estimate_branch_tokens(log, k, n_flips=1, k_continuations=4)
    assert est == 4 * 2 * suffix_tokens(log, log.compaction_events[k].step)
    actor = _CountingActor()
    with pytest.raises(CostGuardError):
        branch_event(log, k, flips, 4, _components(actor=actor), max_tokens=est - 1)
    assert actor.calls == 0
    branch_event(log, k, flips, 4, _components(actor=actor), max_tokens=est)
    assert actor.calls > 0


def test_labeling_config_has_a_job_token_cap() -> None:
    assert LabelingConfig().max_job_tokens is None
    assert LabelingConfig(max_job_tokens=10).max_job_tokens == 10
    with pytest.raises(ValueError):
        LabelingConfig(max_job_tokens=0)


@pytest.mark.parametrize(
    "flip_of",
    [
        lambda log, k: Flip("nope", Action.DROP),  # not in the event
        lambda log, k: Flip(  # same as the logged action
            log.compaction_events[k].decisions[0].item_id,
            log.compaction_events[k].decisions[0].action,
        ),
        lambda log, k: log.compaction_events[k].items_before[0],  # not a Flip
    ],
)
def test_invalid_flips_rejected(flip_of) -> None:  # type: ignore[no-untyped-def]
    log = _log(FifoCompactor(), 0)
    with pytest.raises((ValueError, TypeError)):
        branch_event(log, 0, [flip_of(log, 0)], 1, _components())


def test_duplicate_flips_rejected() -> None:
    log = _log(FifoCompactor(), 0)
    f = _flip(log, 0)
    with pytest.raises(ValueError):
        branch_event(log, 0, [f, f], 1, _components())


def test_bad_event_index_and_k() -> None:
    log = _log(FifoCompactor(), 0)
    with pytest.raises(IndexError):
        branch_event(log, len(log.compaction_events), [], 1, _components())
    with pytest.raises(ValueError):
        branch_event(log, 0, [], 0, _components())


def test_env_divergence_is_detected() -> None:
    log = _log(FifoCompactor(), 0)
    other = SyntheticEnvConfig(n_targets=3, n_fact_updates=2, n_constraints=1, n_rooms=8)
    with pytest.raises(BranchError):
        branch_event(log, 1, [], 1, _components(env_cfg=other))


def test_dropping_needed_items_hurts_on_average() -> None:
    """End to end: under the oracle policy, dropping items the oracle marks as
    needed (one flip each, mid-episode) lowers mean success across continuations.
    (The test may read oracle labels; branching itself never does.)"""
    drop_needed: list[float] = []
    base: list[float] = []
    for seed in range(4):
        log = _log(OracleCompactor(), seed)
        oracles = item_oracles(log)
        k = len(log.compaction_events) // 2
        ev = log.compaction_events[k]
        kept = [d.item_id for d in ev.decisions if d.action is Action.KEEP]
        flips = [Flip(i, Action.DROP) for i in kept if (o := oracles.get(i)) and o.needed_later]
        br = branch_event(log, k, flips, 2, _components(OracleCompactor()))
        arms = [(br.unmodified, base)] + [(br.modified[f], drop_needed) for f in flips]
        for arm, out in arms:
            for c in arm:
                assert c.outcome is not None
                out.append(float(c.outcome.success))
    assert drop_needed, "no event kept a needed item"
    assert statistics.fmean(drop_needed) < statistics.fmean(base)
