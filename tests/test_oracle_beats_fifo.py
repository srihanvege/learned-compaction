"""T1.4 acceptance: oracle >= fifo success at a tight budget, end to end with the
mock actor. Pinned items (system prompt + goal) take 82 tokens and a full episode
about 280, so 140 and 180 are tight."""

import pytest

from lcomp.actor.mock import MockActor
from lcomp.compactors.base import Compactor
from lcomp.compactors.heuristics import FifoCompactor
from lcomp.compactors.oracle import OracleCompactor
from lcomp.core.config import DEFAULT_SYSTEM_PROMPT, SyntheticEnvConfig
from lcomp.core.tokens import RegexTokenizer
from lcomp.core.types import Outcome
from lcomp.envs.synthetic.env import SyntheticEnv
from lcomp.memory.summarizer import TruncateSummarizer
from lcomp.runner.episode import EpisodeSettings, run_episode

TOK = RegexTokenizer()
ENV_CFG = SyntheticEnvConfig(n_targets=2, n_fact_updates=2, n_constraints=1, n_rooms=8)
N_SEEDS = 100


def _outcomes(compactor: Compactor, budget: int) -> list[Outcome]:
    settings = EpisodeSettings(budget, 60, 6, 2, DEFAULT_SYSTEM_PROMPT, "t14")
    outs = []
    for seed in range(N_SEEDS):
        log = run_episode(
            SyntheticEnv(ENV_CFG),
            MockActor(TOK),
            compactor,
            TruncateSummarizer(TOK, 4, "v1"),
            TOK,
            settings,
            seed,
        )
        assert log.outcome is not None
        outs.append(log.outcome)
    return outs


def _success(outs: list[Outcome]) -> float:
    return sum(o.success for o in outs) / len(outs)


def _violation(outs: list[Outcome]) -> float:
    return sum(bool(o.constraint_violations) for o in outs) / len(outs)


@pytest.mark.parametrize("budget", [140, 180])
def test_oracle_at_least_fifo(budget: int) -> None:
    oracle, fifo = _outcomes(OracleCompactor(), budget), _outcomes(FifoCompactor(), budget)
    assert _success(oracle) >= _success(fifo)
    assert _violation(oracle) <= _violation(fifo)


def test_oracle_strictly_better_at_tight_budget() -> None:
    oracle, fifo = _outcomes(OracleCompactor(), 140), _outcomes(FifoCompactor(), 140)
    assert _success(oracle) == 1.0 and _violation(oracle) == 0.0
    assert _success(fifo) < 0.5  # fifo loses early facts and rules
