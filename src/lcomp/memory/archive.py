"""Archive of items moved out of context (ARCHITECTURE.md §7.4).

``DictArchive`` is the CPU stub: an insertion-ordered store with word-overlap
search. BM25 replaces the search in T2.2; the interface stays the same.

An archived item leaves an ``ARCHIVE_STUB`` in context (see ``stub_text``), so the
actor knows something exists to recall.
"""

from __future__ import annotations

import re

from lcomp.core.types import ContextItem

_WORD = re.compile(r"\w+")


def stub_text(item_id: str, title: str) -> str:
    return f"[archived {item_id}: {title}]"


def _words(text: str) -> set[str]:
    return {w.lower() for w in _WORD.findall(text)}


class DictArchive:
    def __init__(self) -> None:
        self._items: dict[str, ContextItem] = {}  # insertion order is the tie-break

    def put(self, item: ContextItem) -> None:
        existing = self._items.get(item.item_id)
        if existing is not None and existing != item:
            raise ValueError(f"archive already holds a different item {item.item_id!r}")
        self._items[item.item_id] = item

    def get(self, item_id: str) -> ContextItem:
        return self._items[item_id]

    def __contains__(self, item_id: object) -> bool:
        return item_id in self._items

    def __len__(self) -> int:
        return len(self._items)

    def item_ids(self) -> list[str]:
        return list(self._items)

    def search(self, query: str, k: int) -> list[ContextItem]:
        """Up to ``k`` items sharing the most distinct words with ``query``.

        Ties go to the earlier-archived item; items with no overlap are never returned.
        """
        q = _words(query)
        scored = [
            (-len(q & _words(item.text)), pos, item)
            for pos, item in enumerate(self._items.values())
        ]
        scored = [s for s in scored if s[0] < 0]
        scored.sort(key=lambda s: (s[0], s[1]))
        return [item for _, _, item in scored[:k]]
