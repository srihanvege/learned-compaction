"""Heuristic compactors (ARCHITECTURE.md §10 baselines).

None of these read ``item.oracle`` (CLAUDE.md hard rule 6; enforced by
``tests/test_oracle_access.py``).
"""

from __future__ import annotations

from lcomp.core.types import Action, ContextItem, CostRecord, Decision, ItemKind


def _unpinned(items: list[ContextItem]) -> list[ContextItem]:
    return [i for i in items if not i.pinned]


class FullCompactor:
    """Keeps everything. The upper bound when the context fits; otherwise the
    budget fallback does all the work, and the forced-decision metric shows it."""

    name = "full"
    uses_archive = False

    def decide(self, items: list[ContextItem], goal: str, budget: int) -> list[Decision]:
        return [Decision(i.item_id, Action.KEEP) for i in _unpinned(items)]

    def last_cost(self) -> CostRecord:
        return CostRecord()


class FifoCompactor:
    """Drops the oldest unpinned items until the context fits the budget."""

    name = "fifo"
    uses_archive = False

    def decide(self, items: list[ContextItem], goal: str, budget: int) -> list[Decision]:
        excess = sum(i.n_tokens for i in items) - budget
        decisions = []
        for item in _unpinned(items):
            if excess > 0:
                decisions.append(Decision(item.item_id, Action.DROP))
                excess -= item.n_tokens
            else:
                decisions.append(Decision(item.item_id, Action.KEEP))
        return decisions

    def last_cost(self) -> CostRecord:
        return CostRecord()


def _target(budget: int, fraction: float) -> int:
    return max(1, int(budget * fraction))


class RecursiveSummaryCompactor:
    """Summarize the oldest raw items until the context fits; if that is not enough,
    drop the oldest items, summaries and short raw items alike (a raw item at or
    under the summary cap cannot be shortened). The newest item, which the actor has
    not read yet, is touched last: summarized only when nothing else is left.

    Deviation from the textbook baseline: a true recursive summary merges old items
    into one running summary, but the action space is per item (no MERGE). This
    is the closest per-item equivalent: old content survives only in summarized
    form, newest content stays verbatim.
    """

    name = "recursive_summary"
    uses_archive = False

    def __init__(self, summary_max_tokens: int, target_fraction: float = 1.0) -> None:
        self.summary_max_tokens = summary_max_tokens  # the summarizer's hard cap
        self.target_fraction = target_fraction

    def decide(self, items: list[ContextItem], goal: str, budget: int) -> list[Decision]:
        target = _target(budget, self.target_fraction)
        total = sum(i.n_tokens for i in items)
        unpinned = _unpinned(items)
        action = {i.item_id: Action.KEEP for i in unpinned}
        size = {i.item_id: i.n_tokens for i in unpinned}  # under the action chosen so far
        older, newest = unpinned[:-1], unpinned[-1:]

        def summarize(group: list[ContextItem]) -> None:
            nonlocal total
            for item in group:
                saved = item.n_tokens - self.summary_max_tokens
                if total > target and item.kind is not ItemKind.SUMMARY and saved > 0:
                    action[item.item_id] = Action.SUMMARIZE
                    size[item.item_id] = self.summary_max_tokens
                    total -= saved

        summarize(older)  # oldest first
        for item in older:
            if total <= target:
                break
            action[item.item_id] = Action.DROP
            total -= size[item.item_id]
        summarize(newest)
        return [Decision(i, a) for i, a in action.items()]

    def last_cost(self) -> CostRecord:
        return CostRecord()


class MemGPTPagingCompactor:
    """MemGPT-style paging: on overflow, evict the oldest items to the archive until
    the context is down to ``target_fraction`` of the budget. The actor can page
    them back with ``recall``.

    An archived item leaves a stub of about ``stub_tokens`` behind, so items no larger
    than that stay in context: archiving them would make it bigger."""

    name = "memgpt_paging"
    uses_archive = True

    def __init__(self, target_fraction: float, stub_tokens: int) -> None:
        self.target_fraction = target_fraction
        self.stub_tokens = stub_tokens

    def decide(self, items: list[ContextItem], goal: str, budget: int) -> list[Decision]:
        excess = sum(i.n_tokens for i in items) - _target(budget, self.target_fraction)
        decisions = []
        for item in _unpinned(items):
            action = Action.KEEP
            if excess > 0 and item.kind is ItemKind.ARCHIVE_STUB:
                action = Action.DROP  # archiving a stub would only nest stubs
                excess -= item.n_tokens
            elif excess > 0 and item.n_tokens > self.stub_tokens:
                action = Action.ARCHIVE
                excess -= item.n_tokens - self.stub_tokens
            decisions.append(Decision(item.item_id, action))
        return decisions

    def last_cost(self) -> CostRecord:
        return CostRecord()
