"""Compute accounting for one episode (CLAUDE.md hard rule 5).

``LedgerBuilder`` accumulates during an episode; ``freeze()`` returns the immutable
``Ledger`` that goes into the ``EpisodeLog``.
"""

from __future__ import annotations

from typing import Literal

from lcomp.core.types import CostRecord, Ledger

Component = Literal["actor", "summarizer", "compactor"]
_COMPONENTS: tuple[Component, ...] = ("actor", "summarizer", "compactor")


class LedgerBuilder:
    def __init__(self) -> None:
        self._costs: dict[Component, CostRecord] = {c: CostRecord() for c in _COMPONENTS}

    def record(
        self, component: Component, input_tokens: int, output_tokens: int, calls: int = 1
    ) -> None:
        if component not in self._costs:
            raise ValueError(f"unknown ledger component {component!r}")
        if min(input_tokens, output_tokens, calls) < 0:
            raise ValueError("ledger entries must be non-negative")
        self._costs[component] = self._costs[component] + CostRecord(
            calls=calls, input_tokens=input_tokens, output_tokens=output_tokens
        )

    def add(self, component: Component, cost: CostRecord) -> None:
        self.record(component, cost.input_tokens, cost.output_tokens, cost.calls)

    def get(self, component: Component) -> CostRecord:
        return self._costs[component]

    def freeze(self) -> Ledger:
        return Ledger(
            actor=self._costs["actor"],
            summarizer=self._costs["summarizer"],
            compactor=self._costs["compactor"],
        )


def merge_ledgers(ledgers: list[Ledger]) -> Ledger:
    """Sum ledgers across episodes, e.g. for per-run totals."""
    total = Ledger()
    for led in ledgers:
        total = Ledger(
            actor=total.actor + led.actor,
            summarizer=total.summarizer + led.summarizer,
            compactor=total.compactor + led.compactor,
        )
    return total
