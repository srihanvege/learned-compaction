"""ContextManager: the ordered item list the actor sees (ARCHITECTURE.md §7.1).

``render()`` is deterministic: the same items always produce the same string.
Budget math uses the sum of ``item.n_tokens``, each counted with ``core.tokens``.
"""

from __future__ import annotations

from typing import Any

from lcomp.core.tokens import Tokenizer
from lcomp.core.types import ContextItem, ItemKind, OracleInfo

SEPARATOR = "\n"


def total_tokens(items: tuple[ContextItem, ...] | list[ContextItem]) -> int:
    return sum(item.n_tokens for item in items)


def render_items(items: tuple[ContextItem, ...] | list[ContextItem]) -> str:
    return SEPARATOR.join(item.text for item in items)


class ContextManager:
    def __init__(self, episode_id: str, budget: int, tokenizer: Tokenizer) -> None:
        if budget <= 0:
            raise ValueError("budget must be positive")
        self.episode_id = episode_id
        self.budget = budget
        self.tokenizer = tokenizer
        self._items: tuple[ContextItem, ...] = ()
        self._next_idx: dict[int, int] = {}  # step -> next item index at that step

    def add(
        self,
        kind: ItemKind,
        text: str,
        step: int,
        *,
        pinned: bool = False,
        meta: dict[str, Any] | None = None,
        oracle: OracleInfo | None = None,
    ) -> ContextItem:
        if kind is ItemKind.SYSTEM and not pinned:
            raise ValueError("SYSTEM items are always pinned")
        idx = self._next_idx.get(step, 0)
        self._next_idx[step] = idx + 1
        item = ContextItem(
            item_id=f"{self.episode_id}:{step}:{idx}",
            kind=kind,
            text=text,
            step_created=step,
            n_tokens=self.tokenizer.count(text),
            pinned=pinned,
            meta=dict(meta or {}),
            oracle=oracle,
        )
        self._items = (*self._items, item)
        return item

    def items(self) -> list[ContextItem]:
        return list(self._items)

    def tokens(self) -> int:
        return total_tokens(self._items)

    def over_budget(self) -> bool:
        return self.tokens() > self.budget

    def render(self) -> str:
        return render_items(self._items)
