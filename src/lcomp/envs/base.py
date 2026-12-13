"""Environment protocol (ARCHITECTURE.md §5)."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from lcomp.core.types import Observation, Outcome, StepInfo


@runtime_checkable
class Env(Protocol):
    env_id: str

    def reset(self, seed: int) -> Observation:
        """Start a new episode. The same seed must yield the same episode."""
        ...

    def goal(self) -> str:
        """Task statement for the current episode."""
        ...

    def step(self, action: str) -> tuple[Observation, bool, StepInfo]:
        """Apply an action; return (observation, done, info)."""
        ...

    def outcome(self) -> Outcome:
        """Final result, including constraint violations."""
        ...
