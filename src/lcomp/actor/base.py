"""Actor protocol (ARCHITECTURE.md §5)."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from lcomp.core.types import ActorOutput, ToolSpec


@runtime_checkable
class Actor(Protocol):
    def act(self, context: str, tools: list[ToolSpec], sample_seed: int) -> ActorOutput:
        """Produce the next turn from the rendered context only."""
        ...
