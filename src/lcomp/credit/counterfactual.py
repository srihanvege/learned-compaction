"""Counterfactual labels (ARCHITECTURE.md §8.2; ROADMAP T4.3).

For each labeled compaction event of a logged episode:

1. **Events:** every event, or ``events_per_episode`` of them sampled without
   replacement (seeded by the master seed and episode id).
2. **Flips:** up to ``max_items_per_event`` decisions, sampled the same way, each
   with ``n_alternatives`` actions other than the logged one. DROP is always the
   first alternative when the logged action is not DROP: the oracle check scores
   ``value(i, DROP)``.
3. **Rollouts:** ``credit.branching.branch_event`` runs ``k_continuations`` of the
   unmodified decisions and of each flip, with common random numbers across arms.

Each label stores the **raw** per-continuation results (reward, success,
violations, post-fork context tokens, compactor tokens), so return weights (§8.3,
λ) are applied afterwards and can be swept without relabeling. The env's reward
already subtracts the violation penalty, so dropping a rule that leads to a
violation has negative value even when the task still succeeds.

The whole job is priced before anything runs; over ``max_job_tokens`` raises
``CostGuardError``. Labels never read oracle fields (a test enforces it):
``credit/validation.py`` compares them with the oracle afterwards.
"""

from __future__ import annotations

import json
import math
import random
import statistics
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from lcomp.core.config import LabelingConfig
from lcomp.core.seeding import derive_seed
from lcomp.core.types import Action, EpisodeLog
from lcomp.credit.branching import (
    BranchComponents,
    CostGuardError,
    Flip,
    branch_event,
    estimate_branch_tokens,
)

# Alternatives are drawn in this fixed order (never from a set: hard rule 3).
_ACTIONS: tuple[Action, ...] = (Action.KEEP, Action.SUMMARIZE, Action.ARCHIVE, Action.DROP)


@dataclass(frozen=True)
class ContinuationResult:
    """What one continuation achieved, measured after the fork only."""

    success: bool
    reward: float  # env reward: success minus the violation penalty
    n_violations: int
    mean_context_tokens: float  # over the continuation's own steps
    compactor_tokens: int
    total_tokens: int  # all compute the continuation spent (hard rule 5)

    @staticmethod
    def from_log(cont: EpisodeLog, fork_step: int) -> ContinuationResult:
        if cont.outcome is None:
            raise ValueError("continuation has no outcome")
        ctx = [s.context_tokens for s in cont.steps if s.step >= fork_step]
        return ContinuationResult(
            success=cont.outcome.success,
            reward=cont.outcome.reward,
            n_violations=len(cont.outcome.constraint_violations),
            mean_context_tokens=statistics.fmean(ctx) if ctx else 0.0,
            compactor_tokens=cont.ledger.compactor.total_tokens,
            total_tokens=cont.ledger.total_tokens,
        )


@dataclass(frozen=True)
class ReturnWeights:
    """§8.3 return: ``reward - λ·avg_context_tokens/B - λ₂·compactor_tokens/B``.

    Compactor cost is measured in tokens and normalized by the budget like the
    context term, so both λs are unitless.
    """

    lambda_tokens: float = 0.0
    lambda_compactor: float = 0.0
    budget: int = 1

    def episode_return(self, r: ContinuationResult) -> float:
        return (
            r.reward
            - self.lambda_tokens * r.mean_context_tokens / self.budget
            - self.lambda_compactor * r.compactor_tokens / self.budget
        )


def _std(xs: list[float]) -> float:
    return statistics.stdev(xs) if len(xs) >= 2 else math.nan


@dataclass(frozen=True)
class CounterfactualLabel:
    episode_id: str
    event_index: int
    step: int  # step of the compaction event
    item_id: str
    logged_action: Action
    action: Action  # the flipped-to action
    modified: tuple[ContinuationResult, ...]
    unmodified: tuple[ContinuationResult, ...]  # shared by every flip of the event

    def _returns(self, w: ReturnWeights, arm: tuple[ContinuationResult, ...]) -> list[float]:
        return [w.episode_return(r) for r in arm]

    def value(self, w: ReturnWeights) -> float:
        """``mean_return(modified) - mean_return(unmodified)``."""
        mod, unmod = self._returns(w, self.modified), self._returns(w, self.unmodified)
        return statistics.fmean(mod) - statistics.fmean(unmod)

    def modified_std(self, w: ReturnWeights) -> float:
        return _std(self._returns(w, self.modified))

    def unmodified_std(self, w: ReturnWeights) -> float:
        return _std(self._returns(w, self.unmodified))

    def value_stderr(self, w: ReturnWeights) -> float:
        """Standard error of ``value``; NaN with fewer than 2 continuations per arm."""
        sm, su = self.modified_std(w), self.unmodified_std(w)
        return math.sqrt(sm**2 / len(self.modified) + su**2 / len(self.unmodified))


# --------------------------------------------------------------------------- sampling


def select_events(log: EpisodeLog, cfg: LabelingConfig, master_seed: int) -> list[int]:
    """Indices of the events to label, ascending."""
    n = len(log.compaction_events)
    if cfg.events_per_episode is None or n <= cfg.events_per_episode:
        return list(range(n))
    rng = random.Random(derive_seed(master_seed, "label-events", log.episode_id))
    return sorted(rng.sample(range(n), cfg.events_per_episode))


def sample_flips(
    log: EpisodeLog, event_index: int, cfg: LabelingConfig, master_seed: int
) -> list[Flip]:
    """Flips for one event: items in decision order, each item's alternatives
    together, DROP first when it is an alternative."""
    decisions = log.compaction_events[event_index].decisions
    rng = random.Random(derive_seed(master_seed, "label-flips", log.episode_id, event_index))
    n_items = min(len(decisions), cfg.max_items_per_event)
    picked = sorted(rng.sample(range(len(decisions)), n_items))
    flips = []
    for idx in picked:
        d = decisions[idx]
        others = [a for a in _ACTIONS if a is not d.action]
        if Action.DROP in others:
            others.remove(Action.DROP)
            alts = [Action.DROP, *rng.sample(others, cfg.n_alternatives - 1)]
        else:
            alts = rng.sample(others, cfg.n_alternatives)
        flips += [Flip(d.item_id, a) for a in alts]
    return flips


LabelKey = tuple[int, int, str, Action, Action]  # event, step, item, logged, flipped-to


def label_key(lab: CounterfactualLabel) -> LabelKey:
    return (lab.event_index, lab.step, lab.item_id, lab.logged_action, lab.action)


def planned_labels(log: EpisodeLog, cfg: LabelingConfig, master_seed: int) -> list[LabelKey]:
    """The labels ``label_episode`` would produce, in its order, without running
    anything. Tells a finished episode from an interrupted or a stale one."""
    plan: list[LabelKey] = []
    for k in select_events(log, cfg, master_seed):
        ev = log.compaction_events[k]
        logged = {d.item_id: d.action for d in ev.decisions}
        for f in sample_flips(log, k, cfg, master_seed):
            plan.append((k, ev.step, f.item_id, logged[f.item_id], f.action))
    return plan


# --------------------------------------------------------------------------- job


def estimate_episode_tokens(log: EpisodeLog, cfg: LabelingConfig, master_seed: int) -> int:
    return sum(
        estimate_branch_tokens(
            log, k, len(sample_flips(log, k, cfg, master_seed)), cfg.k_continuations
        )
        for k in select_events(log, cfg, master_seed)
    )


def label_episode(
    log: EpisodeLog, cfg: LabelingConfig, components: BranchComponents, master_seed: int
) -> list[CounterfactualLabel]:
    """Counterfactual labels for one logged episode, in event then flip order."""
    events = select_events(log, cfg, master_seed)
    if cfg.max_job_tokens is not None:
        est = estimate_episode_tokens(log, cfg, master_seed)
        if est > cfg.max_job_tokens:
            raise CostGuardError(
                f"{log.episode_id}: estimated {est} tokens > max_job_tokens {cfg.max_job_tokens}"
            )
    labels = []
    for k in events:
        ev = log.compaction_events[k]
        logged = {d.item_id: d.action for d in ev.decisions}
        flips = sample_flips(log, k, cfg, master_seed)
        branches = branch_event(log, k, flips, cfg.k_continuations, components)
        unmodified = tuple(ContinuationResult.from_log(c, ev.step) for c in branches.unmodified)
        for flip in flips:
            labels.append(
                CounterfactualLabel(
                    episode_id=log.episode_id,
                    event_index=k,
                    step=ev.step,
                    item_id=flip.item_id,
                    logged_action=logged[flip.item_id],
                    action=flip.action,
                    modified=tuple(
                        ContinuationResult.from_log(c, ev.step) for c in branches.modified[flip]
                    ),
                    unmodified=unmodified,
                )
            )
    return labels


# --------------------------------------------------------------------------- JSONL


def labels_to_json(labels: Sequence[CounterfactualLabel]) -> str:
    """One deterministic JSON object per line."""
    return "".join(
        json.dumps(asdict(lab), sort_keys=True, separators=(",", ":")) + "\n" for lab in labels
    )


def labels_from_json(text: str) -> list[CounterfactualLabel]:
    out = []
    for line in text.splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        out.append(
            CounterfactualLabel(
                episode_id=d["episode_id"],
                event_index=d["event_index"],
                step=d["step"],
                item_id=d["item_id"],
                logged_action=Action(d["logged_action"]),
                action=Action(d["action"]),
                modified=tuple(ContinuationResult(**r) for r in d["modified"]),
                unmodified=tuple(ContinuationResult(**r) for r in d["unmodified"]),
            )
        )
    return out
