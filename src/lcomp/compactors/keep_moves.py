"""Wrap a KEEP/DROP compactor so that it can never remove the actor's own moves.

``features`` was trained on the scripted actor, which does not need its past turns, so it
drops them first. A real model may lose track of what it was doing without them. Turns that
only say ``Action: wait`` carry no plan and stay removable.

If the kept moves alone exceed the budget, the budget fallback (§7.2) still applies.
"""

from __future__ import annotations

from lcomp.compactors.base import Compactor
from lcomp.core.types import Action, ContextItem, CostRecord, Decision, ItemKind

SUFFIX = "_keepmoves"
WAIT_TURN = "Action: wait"


def _is_move(item: ContextItem) -> bool:
    return not item.pinned and item.kind is ItemKind.ACTOR_TURN and item.text != WAIT_TURN


def _as_pinned(item: ContextItem) -> ContextItem:
    return ContextItem(
        item.item_id, item.kind, item.text, item.step_created, item.n_tokens, pinned=True
    )


class KeepMovesCompactor:
    def __init__(self, inner: Compactor) -> None:
        self.inner = inner
        self.name = inner.name + SUFFIX
        self.uses_archive = inner.uses_archive

    def decide(self, items: list[ContextItem], goal: str, budget: int) -> list[Decision]:
        shown = [_as_pinned(i) if _is_move(i) else i for i in items]
        chosen = {d.item_id: d for d in self.inner.decide(shown, goal, budget)}
        return [
            chosen.get(i.item_id) or Decision(i.item_id, Action.KEEP) for i in items if not i.pinned
        ]

    def last_cost(self) -> CostRecord:
        return self.inner.last_cost()
