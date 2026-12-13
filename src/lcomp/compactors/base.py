"""Compactor protocol (ARCHITECTURE.md §5)."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from lcomp.core.types import ContextItem, CostRecord, Decision


@runtime_checkable
class Compactor(Protocol):
    name: str
    uses_archive: bool  # True if it may ARCHIVE; only then is `recall` offered (§6)

    def decide(self, items: list[ContextItem], goal: str, budget: int) -> list[Decision]:
        """Return one decision per unpinned item. Must not read ``item.oracle``
        unless this is the oracle compactor."""
        ...

    def last_cost(self) -> CostRecord:
        """Compute spent by the most recent ``decide`` call, for the ledger."""
        ...
