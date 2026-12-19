"""Hindsight labels: cheap per-item retention labels read from logs (ARCHITECTURE.md §8.2).

One label per policy decision at every compaction event. An item is **positive**
(should have been retained) if the actor recalled it at or after that event's step.
Compaction at step ``t`` runs before the actor acts at ``t``, so a recall at ``t``
counts. Items are matched by source id, so a summary or archive stub of ``x`` and
an archived ``x~sum`` all stand for ``x``.

Not implemented yet: the second half of §8.2, "the episode failed on a fact or
constraint the item held". Logs don't link a violated constraint or a missing fact
to an item without oracle fields, and how to make that link is an open design
question (NOTES-daily.md). Until it is settled, labels ignore the outcome.

These labels never read oracle fields: T4.3 scores them against the oracle, so
deriving them from it would make that comparison meaningless. A test enforces this.
"""

from __future__ import annotations

from dataclasses import dataclass

from lcomp.core.types import Action, EpisodeLog
from lcomp.memory.context_manager import source_id


@dataclass(frozen=True)
class HindsightLabel:
    episode_id: str
    event_index: int  # position in ``log.compaction_events``
    step: int  # step of that compaction event
    item_id: str
    action: Action  # the policy's decision for this item at this event
    forced: bool  # the budget fallback dropped the item afterwards (§7.2)
    recalled_at_step: int | None  # first recall of the item at or after ``step``

    @property
    def positive(self) -> bool:
        return self.recalled_at_step is not None


def hindsight_labels(log: EpisodeLog) -> list[HindsightLabel]:
    """Labels for every policy decision, in event order then decision order."""
    recall_steps: dict[str, list[int]] = {}
    for s in log.steps:
        for item_id in s.recalled_item_ids:
            recall_steps.setdefault(source_id(item_id), []).append(s.step)

    labels = []
    for k, ev in enumerate(log.compaction_events):
        forced = {d.item_id for d in ev.forced}
        for d in ev.decisions:
            later = [t for t in recall_steps.get(source_id(d.item_id), []) if t >= ev.step]
            labels.append(
                HindsightLabel(
                    episode_id=log.episode_id,
                    event_index=k,
                    step=ev.step,
                    item_id=d.item_id,
                    action=d.action,
                    forced=d.item_id in forced,
                    recalled_at_step=min(later) if later else None,
                )
            )
    return labels
