r"""Archive of items moved out of context (ARCHITECTURE.md §7.4).

Two implementations share the ``Archive`` protocol:
- ``DictArchive``: insertion-ordered store with word-overlap search (CPU stub).
- ``BM25Archive``: same store, Okapi BM25 ranking (the default from T2.2 on).

Search terms are lowercase ``\w+`` words. That is the retrieval analyzer, not a
token count: budget math still goes only through ``core.tokens``.

An archived item leaves an ``ARCHIVE_STUB`` in context (see ``stub_text``), so the
actor knows something exists to recall.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Protocol, runtime_checkable

from lcomp.core.config import ArchiveConfig
from lcomp.core.tokens import Tokenizer
from lcomp.core.types import ContextItem

_WORD = re.compile(r"\w+")


def stub_text(item_id: str, title: str) -> str:
    return f"[archived {item_id}: {title}]"


def stub_size(tokenizer: Tokenizer, title_tokens: int) -> int:
    """Tokens a stub costs in context, for planning: a typical handle plus a full title."""
    return tokenizer.count(stub_text("100:0~sum", "")) + title_tokens


def _terms(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text)]


def _words(text: str) -> set[str]:
    return set(_terms(text))


@runtime_checkable
class Archive(Protocol):
    def put(self, item: ContextItem) -> None: ...
    def get(self, item_id: str) -> ContextItem: ...
    def __contains__(self, item_id: object) -> bool: ...
    def __len__(self) -> int: ...
    def item_ids(self) -> list[str]: ...
    def search(self, query: str, k: int) -> list[ContextItem]: ...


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


class BM25Archive(DictArchive):
    """Okapi BM25 over archived items. Ties go to the earlier-archived item; items
    sharing no term with the query are never returned. Query terms are scored in
    sorted order, so float sums are reproducible."""

    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        super().__init__()
        self.k1 = k1
        self.b = b
        self._tf: dict[str, Counter[str]] = {}
        self._len: dict[str, int] = {}
        self._df: Counter[str] = Counter()

    def put(self, item: ContextItem) -> None:
        is_new = item.item_id not in self
        super().put(item)
        if is_new:
            tf = Counter(_terms(item.text))
            self._tf[item.item_id] = tf
            self._len[item.item_id] = sum(tf.values())
            self._df.update(tf.keys())

    def idf(self, term: str) -> float:
        n, df = len(self), self._df.get(term, 0)
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def score(self, query: str, item_id: str) -> float:
        tf = self._tf[item_id]
        avgdl = sum(self._len.values()) / len(self) or 1.0
        norm = self.k1 * (1.0 - self.b + self.b * self._len[item_id] / avgdl)
        total = 0.0
        for term in sorted(_words(query)):
            f = tf.get(term, 0)
            if f:
                total += self.idf(term) * f * (self.k1 + 1.0) / (f + norm)
        return total

    def search(self, query: str, k: int) -> list[ContextItem]:
        q = _words(query)
        scored = []
        for pos, item_id in enumerate(self.item_ids()):
            if q & self._tf[item_id].keys():
                scored.append((-self.score(query, item_id), pos, item_id))
        scored.sort()
        return [self.get(item_id) for _, _, item_id in scored[:k]]


def make_archive(config: ArchiveConfig) -> Archive:
    if config.kind == "bm25":
        return BM25Archive(config.bm25_k1, config.bm25_b)
    return DictArchive()
