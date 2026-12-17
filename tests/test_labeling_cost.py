"""T2.4: counterfactual labeling cost estimate from logs (§12 defaults)."""

import pytest

from lcomp.actor.mock import MockActor
from lcomp.compactors.heuristics import FifoCompactor, FullCompactor
from lcomp.core.config import DEFAULT_SYSTEM_PROMPT, LabelingConfig, SyntheticEnvConfig
from lcomp.core.tokens import RegexTokenizer
from lcomp.core.types import EpisodeLog
from lcomp.envs.synthetic.env import SyntheticEnv
from lcomp.eval.cost import _suffix_tokens, continuations_per_event, estimate_labeling
from lcomp.memory.summarizer import TruncateSummarizer
from lcomp.runner.episode import EpisodeSettings, run_episode

TOK = RegexTokenizer()
ENV_CFG = SyntheticEnvConfig(n_targets=2, n_fact_updates=2, n_constraints=1, n_rooms=8)
DEFAULTS = LabelingConfig()


def _log(compactor: object, seed: int, budget: int = 140) -> EpisodeLog:
    return run_episode(
        SyntheticEnv(ENV_CFG),
        MockActor(TOK),
        compactor,  # type: ignore[arg-type]
        TruncateSummarizer(TOK, 4, "v1"),
        TOK,
        EpisodeSettings(budget, 60, 6, 2, DEFAULT_SYSTEM_PROMPT, "cost"),
        seed,
    )


def test_section_12_defaults() -> None:
    assert (DEFAULTS.k_continuations, DEFAULTS.n_alternatives, DEFAULTS.max_items_per_event) == (
        4,
        2,
        5,
    )


@pytest.mark.parametrize(("n", "expected"), [(0, 4), (1, 12), (5, 44), (40, 44)])
def test_continuations_per_event(n: int, expected: int) -> None:
    assert continuations_per_event(n, DEFAULTS) == expected


def test_branch_from_step_zero_costs_the_whole_episode() -> None:
    log = _log(FifoCompactor(), 1)
    assert _suffix_tokens(log, 0) == log.ledger.total_tokens


def test_branch_cost_shrinks_with_later_forks() -> None:
    log = _log(FifoCompactor(), 2)
    costs = [_suffix_tokens(log, e.step) for e in log.compaction_events]
    assert costs == sorted(costs, reverse=True) and costs[-1] > 0


def test_no_compaction_means_nothing_to_label() -> None:
    est = estimate_labeling([_log(FullCompactor(), 0, budget=10_000)], DEFAULTS)
    assert est.continuations_per_episode == 0 and est.tokens_per_episode == 0


def test_estimate_scales_with_k_and_events() -> None:
    logs = [_log(FifoCompactor(), s) for s in range(5)]
    base = estimate_labeling(logs, DEFAULTS)
    double_k = estimate_labeling(logs, DEFAULTS.model_copy(update={"k_continuations": 8}))
    assert double_k.tokens_per_episode == pytest.approx(2 * base.tokens_per_episode)
    capped = estimate_labeling(logs, DEFAULTS.model_copy(update={"events_per_episode": 1}))
    assert capped.labeled_events_per_episode == 1
    assert capped.tokens_per_episode < base.tokens_per_episode
    assert base.total_tokens == base.tokens_per_episode * DEFAULTS.n_episodes


def test_seconds_follow_token_share() -> None:
    logs = [_log(FifoCompactor(), s) for s in range(3)]
    one = estimate_labeling(logs, DEFAULTS, {log.episode_id: 1.0 for log in logs})
    two = estimate_labeling(logs, DEFAULTS, {log.episode_id: 2.0 for log in logs})
    assert one.seconds_per_episode is not None and two.seconds_per_episode is not None
    assert two.seconds_per_episode == pytest.approx(2 * one.seconds_per_episode)
    assert one.total_gpu_hours == pytest.approx(one.seconds_per_episode * 2000 / 3600)
    assert estimate_labeling(logs, DEFAULTS).total_gpu_hours is None
