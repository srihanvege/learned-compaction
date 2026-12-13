"""Heuristic compactors (ARCHITECTURE.md §10 baselines).

None of these read ``item.oracle`` (CLAUDE.md hard rule 6; enforced by
``tests/test_oracle_access.py``). ``recursive_summary`` and ``memgpt_paging`` land
in T2.3.
"""

from __future__ import annotations

from lcomp.core.types import Action, ContextItem, CostRecord, Decision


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
