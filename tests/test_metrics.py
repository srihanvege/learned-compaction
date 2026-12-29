"""T3.1: metrics per ARCHITECTURE §10, computed from logs only."""

import dataclasses

import pytest

from lcomp.actor.mock import MockActor
from lcomp.compactors.base import Compactor
from lcomp.compactors.heuristics import FifoCompactor, FullCompactor, MemGPTPagingCompactor
from lcomp.compactors.oracle import OracleCompactor
from lcomp.core.config import DEFAULT_SYSTEM_PROMPT, SyntheticEnvConfig
from lcomp.core.tokens import RegexTokenizer
from lcomp.core.types import (
    ActorOutput,
    CostRecord,
    EpisodeLog,
    Ledger,
    Outcome,
    ToolSpec,
)
from lcomp.envs.synthetic.env import SyntheticEnv
from lcomp.eval.metrics import aggregate, episode_metrics, item_oracles, run_metrics
from lcomp.memory.summarizer import TruncateSummarizer
from lcomp.runner.episode import EpisodeSettings, run_episode

TOK = RegexTokenizer()
ENV_CFG = SyntheticEnvConfig(n_targets=2, n_fact_updates=2, n_constraints=1, n_rooms=8)
SETTINGS = EpisodeSettings(140, 60, 6, 2, DEFAULT_SYSTEM_PROMPT, "metrics")


class _RecallsTargets:
    """Mock actor that recalls each goal object once when the tool is offered."""

    def __init__(self) -> None:
        self.inner = MockActor(TOK)
        self.asked: set[str] = set()

    def act(self, context: str, tools: list[ToolSpec], sample_seed: int) -> ActorOutput:
        out = self.inner.act(context, tools, sample_seed)
        if tools and out.action and out.action.startswith("go "):
            for word in context.split("Collect these objects: ", 1)[-1].split(".")[0].split(", "):
                if word not in self.asked:
                    self.asked.add(word)
                    return ActorOutput(text=f"recall({word})", recall_query=word)
        return out


def _log(compactor: Compactor, seed: int, actor: object | None = None) -> EpisodeLog:
    return run_episode(
        SyntheticEnv(ENV_CFG),
        actor or MockActor(TOK),  # type: ignore[arg-type]
        compactor,
        TruncateSummarizer(TOK, 4, "v1"),
        TOK,
        SETTINGS,
        seed,
    )


def test_item_ids_match_the_log() -> None:
    for seed in range(10):
        for comp in (FifoCompactor(), MemGPTPagingCompactor(0.5, stub_tokens=0)):
            log = _log(comp, seed, _RecallsTargets() if comp.uses_archive else None)
            ids = item_oracles(log)
            for ev in log.compaction_events:
                for item_id in ev.items_before:
                    assert item_id.split("~")[0] in ids


def test_episode_metrics_match_log_fields() -> None:
    log = _log(FifoCompactor(), 3)
    m = episode_metrics(log)
    assert log.outcome is not None
    assert m.success == log.outcome.success
    assert m.n_steps == len(log.steps)
    assert m.peak_context_tokens == max(s.context_tokens for s in log.steps)
    assert m.total_tokens == log.ledger.total_tokens
    assert m.n_events == len(log.compaction_events) > 0
    assert m.n_forced == sum(len(e.forced) for e in log.compaction_events)


def test_full_context_has_no_compaction() -> None:
    settings = dataclasses.replace(SETTINGS, budget=10_000)
    log = run_episode(
        SyntheticEnv(ENV_CFG),
        MockActor(TOK),
        FullCompactor(),
        TruncateSummarizer(TOK, 4, "v1"),
        TOK,
        settings,
        0,
    )
    r = run_metrics([log])
    assert r.success_rate == 1.0 and r.fallback_rate is None and r.violation_rate == 0.0
    assert r.mean_summarizer_tokens == 0 and r.mean_compactor_tokens == 0


def test_oracle_beats_fifo_on_metrics() -> None:
    oracle = run_metrics([_log(OracleCompactor(), s) for s in range(30)])
    fifo = run_metrics([_log(FifoCompactor(), s) for s in range(30)])
    assert oracle.success_rate > fifo.success_rate
    assert oracle.violation_rate is not None and fifo.violation_rate is not None
    assert oracle.violation_rate < fifo.violation_rate


def test_recall_precision_uses_oracle_labels() -> None:
    logs = [
        _log(MemGPTPagingCompactor(0.5, stub_tokens=0), s, _RecallsTargets()) for s in range(20)
    ]
    r = run_metrics(logs)
    assert r.recall_per_episode > 0
    assert r.recall_precision is not None and 0.0 <= r.recall_precision <= 1.0
    eps = [episode_metrics(log) for log in logs]
    assert sum(e.recalled_needed for e in eps) <= sum(e.recalled_items for e in eps)


def test_violation_rate_counts_violations_per_constrained_episode(episode_log: EpisodeLog) -> None:
    base = episode_log
    logs = []
    for violated, n_c in [(("rule:0", "rule:1"), 2), ((), 2), ((), 0)]:
        log = dataclasses.replace(
            base,
            outcome=Outcome(
                success=False, reward=0.0, constraint_violations=violated, n_constraints=n_c
            ),
        )
        logs.append(log)
    assert run_metrics(logs).violation_rate == pytest.approx(1.0)  # 2 violations / 2 episodes


def test_compute_breakdown(episode_log: EpisodeLog) -> None:
    led = Ledger(
        actor=CostRecord(1, 100, 10), summarizer=CostRecord(1, 5, 5), compactor=CostRecord(1, 7, 3)
    )
    m = episode_metrics(dataclasses.replace(episode_log, ledger=led))
    assert (m.actor_tokens, m.summarizer_tokens, m.compactor_tokens, m.total_tokens) == (
        110,
        10,
        10,
        130,
    )


def test_aggregate_rejects_empty() -> None:
    with pytest.raises(ValueError):
        aggregate([])


def test_clean_success_and_reward(episode_log: EpisodeLog) -> None:
    """Clean success = solved with no violated constraint; reward is the env's own."""
    v = ("rule:0",)
    cases = [(True, 1.0, ()), (True, 0.5, v), (False, -0.5, v), (False, 0.0, ())]
    logs = [
        dataclasses.replace(
            episode_log,
            outcome=Outcome(success=s, reward=r, constraint_violations=v, n_constraints=1),
        )
        for s, r, v in cases
    ]
    eps = [episode_metrics(log) for log in logs]
    assert [e.clean_success for e in eps] == [True, False, False, False]
    assert [e.reward for e in eps] == [1.0, 0.5, -0.5, 0.0]
    m = aggregate(eps)
    assert m.success_rate == pytest.approx(0.5)
    assert m.clean_success_rate == pytest.approx(0.25)
    assert m.mean_reward == pytest.approx(0.25)
