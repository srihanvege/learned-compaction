"""Oracle compactor: synthetic env only, an upper bound (ARCHITECTURE.md §10).

The only compactor allowed to read ``item.oracle`` (CLAUDE.md hard rule 6).

Rule: DROP every item the oracle marks not needed; KEEP every needed item. Items
with no oracle label (actor turns, archive stubs) are kept while they fit, and the
oldest of them are dropped first if the context is still over budget. Needed items
are never dropped here; if they alone overflow, the budget fallback handles it.
"""

from __future__ import annotations

from lcomp.core.types import Action, ContextItem, CostRecord, Decision


class OracleCompactor:
    name = "oracle"
    uses_archive = False

    def decide(self, items: list[ContextItem], goal: str, budget: int) -> list[Decision]:
        action: dict[str, Action] = {}
        for item in items:
            if item.pinned:
                continue
            if item.oracle is not None and not item.oracle.needed_later:
                action[item.item_id] = Action.DROP
            else:
                action[item.item_id] = Action.KEEP
        kept = sum(i.n_tokens for i in items if i.pinned or action[i.item_id] is Action.KEEP)
        for item in items:
            if kept <= budget:
                break
            if item.pinned or item.oracle is not None or action[item.item_id] is Action.DROP:
                continue
            action[item.item_id] = Action.DROP
            kept -= item.n_tokens
        return [Decision(i.item_id, action[i.item_id]) for i in items if not i.pinned]

    def last_cost(self) -> CostRecord:
        return CostRecord()
