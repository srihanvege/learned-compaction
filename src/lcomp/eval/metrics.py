"""Per-episode and per-run metrics (ARCHITECTURE.md §10), computed from logs only.

- success rate: fraction of episodes with ``outcome.success``.
- clean success rate: fraction solved with no violated constraint. Success alone
  counts an episode solved while breaking rules, so a policy that forgets the
  rules can score higher on it (docs/t5_1_features_results.md).
- reward: mean ``outcome.reward`` (the env's reward, violation penalties included).
- context tokens: rendered actor context per step (``StepRecord.context_tokens``);
  per episode, the mean over steps and the peak.
- total compute: actor + summarizer + compactor tokens from the ledger.
- violation rate: violated constraints / episodes that have constraints.
- fallback rate: forced decisions / policy decisions, over all compaction events.
- recall usage: recall calls per episode; precision = recalled items the oracle
  marks ``needed_later`` / all recalled items (unlabeled items, such as actor
  turns, count as not needed).

Recall precision reads oracle labels, which is fine for evaluation: hard rule 6
only bars compactors from them. It is ``None`` when nothing was recalled.
"""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from dataclasses import dataclass

from lcomp.core.tokens import RegexTokenizer
from lcomp.core.types import ContextItem, EpisodeLog, OracleInfo
from lcomp.memory.context_manager import ContextManager, source_id
from lcomp.runner.episode import (
    add_actor_turn,
    add_initial_items,
    add_observation,
    add_recall_result,
)


def episode_items(log: EpisodeLog) -> list[ContextItem]:
    """Every item the episode created, uncompacted, in creation order.

    Rebuilds the item sequence with the live loop's own helpers, so ids match the
    log exactly. Token counts are irrelevant here, hence any tokenizer.
    """
    cm = ContextManager(log.episode_id, budget=1 << 62, tokenizer=RegexTokenizer())
    add_initial_items(cm, log.system_prompt, log.goal, log.initial_observation)
    for s in log.steps:
        add_actor_turn(cm, s.actor_output, s.step)
        if s.observation is None:
            add_recall_result(cm, [], s.step)
        else:
            add_observation(cm, s.observation, s.step)
    return list(cm.items())


def item_oracles(log: EpisodeLog) -> dict[str, OracleInfo | None]:
    """Oracle label of every item the episode created, by item id."""
    return {item.item_id: item.oracle for item in episode_items(log)}


@dataclass(frozen=True)
class EpisodeMetrics:
    episode_id: str
    env_id: str
    seed: int
    success: bool
    reward: float
    n_constraints: int
    n_violations: int
    n_steps: int
    mean_context_tokens: float
    peak_context_tokens: int
    actor_tokens: int
    summarizer_tokens: int
    compactor_tokens: int
    n_events: int
    n_decisions: int
    n_forced: int
    recall_calls: int
    recalled_items: int
    recalled_needed: int

    @property
    def clean_success(self) -> bool:
        return self.success and self.n_violations == 0

    @property
    def total_tokens(self) -> int:
        return self.actor_tokens + self.summarizer_tokens + self.compactor_tokens


def episode_metrics(log: EpisodeLog) -> EpisodeMetrics:
    if log.outcome is None:
        raise ValueError(f"episode {log.episode_id} has no outcome")
    ctx = [s.context_tokens for s in log.steps]
    recall_steps = [s for s in log.steps if s.observation is None]
    recalled = [i for s in recall_steps for i in s.recalled_item_ids]
    needed = 0
    if recalled:
        oracles = item_oracles(log)
        for item_id in recalled:
            oracle = oracles.get(source_id(item_id))
            needed += bool(oracle and oracle.needed_later)
    return EpisodeMetrics(
        episode_id=log.episode_id,
        env_id=log.env_id,
        seed=log.seed,
        success=log.outcome.success,
        reward=log.outcome.reward,
        n_constraints=log.outcome.n_constraints,
        n_violations=len(log.outcome.constraint_violations),
        n_steps=len(log.steps),
        mean_context_tokens=statistics.fmean(ctx) if ctx else 0.0,
        peak_context_tokens=max(ctx, default=0),
        actor_tokens=log.ledger.actor.total_tokens,
        summarizer_tokens=log.ledger.summarizer.total_tokens,
        compactor_tokens=log.ledger.compactor.total_tokens,
        n_events=len(log.compaction_events),
        n_decisions=sum(len(e.decisions) for e in log.compaction_events),
        n_forced=sum(len(e.forced) for e in log.compaction_events),
        recall_calls=len(recall_steps),
        recalled_items=len(recalled),
        recalled_needed=needed,
    )


@dataclass(frozen=True)
class RunMetrics:
    n_episodes: int
    success_rate: float
    clean_success_rate: float  # solved with zero violations
    mean_reward: float
    mean_context_tokens: float  # mean over episodes of the per-episode step mean
    peak_context_tokens: float  # mean over episodes of the per-episode peak
    max_context_tokens: int  # largest context any step saw
    mean_total_tokens: float
    mean_actor_tokens: float
    mean_summarizer_tokens: float
    mean_compactor_tokens: float
    violation_rate: float | None  # None when no episode had constraints
    fallback_rate: float | None  # None when no compaction event happened
    recall_per_episode: float
    recall_precision: float | None


def _ratio(num: int, den: int) -> float | None:
    return num / den if den else None


def aggregate(episodes: Sequence[EpisodeMetrics]) -> RunMetrics:
    if not episodes:
        raise ValueError("no episodes to aggregate")

    def mean(xs: Sequence[float]) -> float:
        return statistics.fmean(xs)

    with_constraints = [e for e in episodes if e.n_constraints > 0]
    return RunMetrics(
        n_episodes=len(episodes),
        success_rate=mean([float(e.success) for e in episodes]),
        clean_success_rate=mean([float(e.clean_success) for e in episodes]),
        mean_reward=mean([e.reward for e in episodes]),
        mean_context_tokens=mean([e.mean_context_tokens for e in episodes]),
        peak_context_tokens=mean([e.peak_context_tokens for e in episodes]),
        max_context_tokens=max(e.peak_context_tokens for e in episodes),
        mean_total_tokens=mean([e.total_tokens for e in episodes]),
        mean_actor_tokens=mean([e.actor_tokens for e in episodes]),
        mean_summarizer_tokens=mean([e.summarizer_tokens for e in episodes]),
        mean_compactor_tokens=mean([e.compactor_tokens for e in episodes]),
        violation_rate=_ratio(sum(e.n_violations for e in with_constraints), len(with_constraints)),
        fallback_rate=_ratio(
            sum(e.n_forced for e in episodes), sum(e.n_decisions for e in episodes)
        ),
        recall_per_episode=mean([e.recall_calls for e in episodes]),
        recall_precision=_ratio(
            sum(e.recalled_needed for e in episodes), sum(e.recalled_items for e in episodes)
        ),
    )


def run_metrics(logs: Sequence[EpisodeLog]) -> RunMetrics:
    return aggregate([episode_metrics(log) for log in logs])
