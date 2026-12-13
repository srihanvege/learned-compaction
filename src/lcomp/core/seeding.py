"""Seed derivation (CLAUDE.md hard rule 3, ARCHITECTURE.md §11).

Every RNG in the project is seeded from ``derive_seed(master, *path)``. Derivation
hashes the path, so seeds for different purposes never collide by accident and do
not depend on call order.
"""

from __future__ import annotations

import hashlib

_MASK = (1 << 63) - 1


def derive_seed(master: int, *path: str | int) -> int:
    """A non-negative 63-bit seed for the purpose named by ``path``."""
    key = "/".join([str(master), *(str(p) for p in path)])
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & _MASK


def actor_seed(episode_seed: int, step: int) -> int:
    """``actor_seed(t)`` from §11: the sample seed for the actor's turn at ``step``."""
    return derive_seed(episode_seed, "actor", step)
