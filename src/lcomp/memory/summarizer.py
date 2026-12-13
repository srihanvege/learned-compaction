"""Fixed summarizer with a content-hash cache (ARCHITECTURE.md §7.3).

The summarizer is never learned. Outputs are cached by ``hash(prompt_version, text)``,
so replay and branching never re-summarize. Only a cache miss costs compute.

``TruncateSummarizer`` is the CPU stub: it keeps the first ``max_tokens`` tokens. A
real model call replaces it in T2.2. The stub reports the input and output tokens a
model call would have seen, so the ledger plumbing is exercised end to end.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from lcomp.core.config import SummarizerConfig
from lcomp.core.tokens import Tokenizer
from lcomp.core.types import CostRecord


@dataclass(frozen=True)
class SummaryResult:
    text: str
    cost: CostRecord  # zero on a cache hit
    cached: bool


@runtime_checkable
class Summarizer(Protocol):
    prompt_version: str

    def summarize(self, text: str) -> SummaryResult: ...


def cache_key(prompt_version: str, text: str) -> str:
    return hashlib.sha256(f"{prompt_version}\x00{text}".encode()).hexdigest()


class TruncateSummarizer:
    def __init__(self, tokenizer: Tokenizer, max_tokens: int, prompt_version: str) -> None:
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens
        self.prompt_version = prompt_version
        self._cache: dict[str, str] = {}

    @classmethod
    def from_config(cls, config: SummarizerConfig, tokenizer: Tokenizer) -> TruncateSummarizer:
        return cls(tokenizer, config.max_tokens, config.prompt_version)

    def summarize(self, text: str) -> SummaryResult:
        key = cache_key(self.prompt_version, text)
        if key in self._cache:
            return SummaryResult(self._cache[key], CostRecord(), cached=True)
        summary = self.tokenizer.truncate(text, self.max_tokens)
        self._cache[key] = summary
        cost = CostRecord(
            calls=1,
            input_tokens=self.tokenizer.count(text),
            output_tokens=self.tokenizer.count(summary),
        )
        return SummaryResult(summary, cost, cached=False)

    def cache_size(self) -> int:
        return len(self._cache)
