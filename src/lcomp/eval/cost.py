"""Cost per episode and the counterfactual labeling estimate (ROADMAP T2.4, §12).

Reads logs and their timings only. A counterfactual continuation forked at a
compaction event at step ``s`` re-runs the rest of the episode, so its cost is
estimated as the logged cost of steps ``>= s``:

- actor tokens of those steps (exact per step in the log),
- compactor tokens of events at ``>= s`` (exact per event),
- summarizer tokens, which the ledger only has per episode, split evenly over events.

Wall time scales the episode's seconds by the same token fraction. Continuations
after a flipped decision diverge from the log, so this is an estimate of the
typical branch, not of any particular one. Seconds are sequential; vLLM batching
of the K continuations is not modeled and would cut wall time.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from lcomp.core.config import LabelingConfig
from lcomp.core.types import EpisodeLog


def suffix_tokens(log: EpisodeLog, step: int) -> int:
    """Estimated tokens of one continuation forked at ``step`` (module docstring)."""
    actor = sum(
        s.actor_output.input_tokens + s.actor_output.output_tokens
        for s in log.steps
        if s.step >= step
    )
    events = log.compaction_events
    compactor = sum(e.compactor_cost.total_tokens for e in events if e.step >= step)
    summarizer = 0
    if events:
        later = sum(1 for e in events if e.step >= step)
        summarizer = log.ledger.summarizer.total_tokens * later // len(events)
    return actor + compactor + summarizer


def continuations_per_event(n_decisions: int, cfg: LabelingConfig) -> int:
    items = min(n_decisions, cfg.max_items_per_event)
    return cfg.k_continuations * (1 + items * cfg.n_alternatives)


@dataclass(frozen=True)
class LabelingEstimate:
    n_logged_episodes: int
    labeled_events_per_episode: float
    continuations_per_episode: float
    tokens_per_episode: float  # all continuations of one labeled episode
    seconds_per_episode: float | None  # sequential; None without timings
    n_episodes: int  # LabelingConfig.n_episodes

    @property
    def total_tokens(self) -> float:
        return self.tokens_per_episode * self.n_episodes

    @property
    def total_gpu_hours(self) -> float | None:
        if self.seconds_per_episode is None:
            return None
        return self.seconds_per_episode * self.n_episodes / 3600


def estimate_labeling(
    logs: Sequence[EpisodeLog],
    cfg: LabelingConfig,
    seconds: dict[str, float] | None = None,
) -> LabelingEstimate:
    """``seconds`` maps episode_id to its wall time (``runner.sweep.read_timings``)."""
    if not logs:
        raise ValueError("no logs to estimate from")
    n_events = n_conts = 0
    tokens = secs = 0.0
    for log in logs:
        events = log.compaction_events
        if cfg.events_per_episode is not None and len(events) > cfg.events_per_episode:
            # Evenly spaced, deterministic choice of events to label.
            stride = len(events) / cfg.events_per_episode
            events = [events[int(i * stride)] for i in range(cfg.events_per_episode)]
        total = max(log.ledger.total_tokens, 1)
        for ev in events:
            c = continuations_per_event(len(ev.decisions), cfg)
            branch = suffix_tokens(log, ev.step)
            n_events += 1
            n_conts += c
            tokens += c * branch
            if seconds is not None:
                secs += c * seconds[log.episode_id] * branch / total
    n = len(logs)
    return LabelingEstimate(
        n_logged_episodes=n,
        labeled_events_per_episode=n_events / n,
        continuations_per_episode=n_conts / n,
        tokens_per_episode=tokens / n,
        seconds_per_episode=secs / n if seconds is not None else None,
        n_episodes=cfg.n_episodes,
    )
