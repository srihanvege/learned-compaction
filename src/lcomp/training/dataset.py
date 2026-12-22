"""Training examples from counterfactual labels (ROADMAP T5.1, T5.2).

An example is one item at one labeled compaction event: the features the policy
would see there (the context is rebuilt by replay, so it is exactly what the
logged compactor saw) and a target from the label's DROP value. Reads logs and
labels only (CLAUDE.md rule 8); never oracle fields.

Target: ``needed = value(i, DROP) < -margin``, i.e. dropping the item lowers the
return by more than ``margin``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from lcomp.compactors.features import FEATURE_NAMES, item_features
from lcomp.core.tokens import Tokenizer
from lcomp.core.types import Action, EpisodeLog
from lcomp.credit.counterfactual import CounterfactualLabel, ReturnWeights
from lcomp.memory.summarizer import Summarizer
from lcomp.runner.episode import EpisodeSettings
from lcomp.runner.replay import cursor_before_event


@dataclass(frozen=True)
class Example:
    episode_id: str
    event_index: int
    item_id: str
    features: tuple[float, ...]
    value: float  # value(i, DROP) under the given return weights
    needed: bool


def drop_examples(
    logs: Sequence[EpisodeLog],
    labels: Sequence[CounterfactualLabel],
    tokenizer: Tokenizer,
    summarizer: Summarizer,
    settings: EpisodeSettings,
    weights: ReturnWeights,
    margin: float,
    names: Sequence[str] = FEATURE_NAMES,
) -> list[Example]:
    """Examples for every DROP label, in log order then label order; feature
    columns ``names``."""
    by_event: dict[tuple[str, int], list[CounterfactualLabel]] = {}
    for lab in labels:
        if lab.action is Action.DROP:
            by_event.setdefault((lab.episode_id, lab.event_index), []).append(lab)
    out = []
    for log in logs:
        events = sorted(k for (ep, k) in by_event if ep == log.episode_id)
        for k in events:
            cursor = cursor_before_event(log, k, tokenizer, summarizer, settings)
            items = cursor.cm.items()
            rows = item_features(items, log.goal, settings.budget, names)
            unpinned = [i.item_id for i in items if not i.pinned]
            row_of = dict(zip(unpinned, rows, strict=True))
            for lab in by_event[(log.episode_id, k)]:
                v = lab.value(weights)
                out.append(
                    Example(
                        log.episode_id, k, lab.item_id, tuple(row_of[lab.item_id]), v, v < -margin
                    )
                )
    return out
