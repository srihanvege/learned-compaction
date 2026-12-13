"""Fixed summarizer with a content-hash cache (ARCHITECTURE.md §7.3).

The summarizer is never learned. Outputs are cached by ``hash(prompt_version, text)``
so replay and branching never re-summarize; the cache can persist to a JSONL file
so separate processes (labeling jobs) share it.

Accounting: every summary request is charged the compute it took to produce that
summary, whether or not the cache answered it. An episode's ledger therefore does
not depend on which episodes ran before it, and logs stay reproducible in any order.
``SummaryResult.cached`` says whether compute actually ran.

Implementations:
- ``TruncateSummarizer``: CPU stub, keeps the first ``max_tokens`` tokens. It reports
  the tokens a model call would have seen, so ledger plumbing is exercised.
- ``LLMSummarizer``: a fixed prompt to a generation engine (the actor model by
  default), greedy and with a fixed seed, so a summary depends only on its input.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

from lcomp.core.config import SummarizerConfig
from lcomp.core.tokens import Tokenizer
from lcomp.core.types import CostRecord


@dataclass(frozen=True)
class SummaryResult:
    text: str
    cost: CostRecord  # compute to produce this summary; charged on hits too
    cached: bool


@runtime_checkable
class Summarizer(Protocol):
    prompt_version: str

    def summarize(self, text: str) -> SummaryResult: ...


def cache_key(prompt_version: str, text: str) -> str:
    return hashlib.sha256(f"{prompt_version}\x00{text}".encode()).hexdigest()


@dataclass(frozen=True)
class _Entry:
    text: str
    cost: CostRecord


class SummaryCache:
    """Content-hash cache, optionally backed by an append-only JSONL file."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self._entries: dict[str, _Entry] = {}
        if path is not None and path.exists():
            with path.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        row = json.loads(line)
                        self._entries[row["key"]] = _Entry(row["text"], CostRecord(**row["cost"]))

    def get(self, key: str) -> _Entry | None:
        return self._entries.get(key)

    def put(self, key: str, entry: _Entry) -> None:
        if key in self._entries:
            return
        self._entries[key] = entry
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            row = {
                "key": key,
                "text": entry.text,
                "cost": {
                    "calls": entry.cost.calls,
                    "input_tokens": entry.cost.input_tokens,
                    "output_tokens": entry.cost.output_tokens,
                },
            }
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")

    def __len__(self) -> int:
        return len(self._entries)


class _CachedSummarizer:
    prompt_version: str

    def __init__(self, prompt_version: str, cache: SummaryCache | None) -> None:
        self.prompt_version = prompt_version
        self.cache = cache if cache is not None else SummaryCache()

    def summarize(self, text: str) -> SummaryResult:
        key = cache_key(self.prompt_version, text)
        hit = self.cache.get(key)
        if hit is not None:
            return SummaryResult(hit.text, hit.cost, cached=True)
        summary, cost = self._produce(text)
        self.cache.put(key, _Entry(summary, cost))
        return SummaryResult(summary, cost, cached=False)

    def cache_size(self) -> int:
        return len(self.cache)

    def _produce(self, text: str) -> tuple[str, CostRecord]:
        raise NotImplementedError


class TruncateSummarizer(_CachedSummarizer):
    def __init__(
        self,
        tokenizer: Tokenizer,
        max_tokens: int,
        prompt_version: str,
        cache: SummaryCache | None = None,
    ) -> None:
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        super().__init__(prompt_version, cache)
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens

    @classmethod
    def from_config(cls, config: SummarizerConfig, tokenizer: Tokenizer) -> TruncateSummarizer:
        return cls(tokenizer, config.max_tokens, config.prompt_version, _cache_for(config))

    def _produce(self, text: str) -> tuple[str, CostRecord]:
        summary = self.tokenizer.truncate(text, self.max_tokens)
        cost = CostRecord(
            calls=1,
            input_tokens=self.tokenizer.count(text),
            output_tokens=self.tokenizer.count(summary),
        )
        return summary, cost


class GenerationEngine(Protocol):
    def generate(self, prompt: str, seed: int) -> str: ...


SUMMARY_PROMPT = (
    "Summarize the following context item for an agent that must finish a task later. "
    "Keep every concrete fact: names, locations, numbers, and especially any rule, "
    "constraint, or prohibition. Drop filler. Reply with the summary only.\n\n"
    "Item:\n{text}\n\nSummary:"
)
SUMMARIZER_SEED = 0  # fixed: a summary depends only on (prompt_version, text)


class LLMSummarizer(_CachedSummarizer):
    """``engine`` must already be configured for greedy decoding with the summary
    length cap (see ``VLLMEngine.derive``). The output is also hard-capped at
    ``max_tokens`` with the tokenizer, so a summary never exceeds its budget."""

    def __init__(
        self,
        engine: GenerationEngine,
        tokenizer: Tokenizer,
        max_tokens: int,
        prompt_version: str,
        cache: SummaryCache | None = None,
    ) -> None:
        super().__init__(prompt_version, cache)
        self.engine = engine
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens

    def _produce(self, text: str) -> tuple[str, CostRecord]:
        prompt = SUMMARY_PROMPT.format(text=text)
        raw = self.engine.generate(prompt, SUMMARIZER_SEED)
        summary = self.tokenizer.truncate(_clean(raw), self.max_tokens)
        cost = CostRecord(
            calls=1,
            input_tokens=self.tokenizer.count(prompt),
            output_tokens=self.tokenizer.count(raw),
        )
        return summary, cost


def _clean(raw: str) -> str:
    text = raw.strip()
    if text.lower().startswith("summary:"):
        text = text[len("summary:") :].strip()
    return " ".join(text.split())


def _cache_for(config: SummarizerConfig) -> SummaryCache:
    return SummaryCache(Path(config.cache_path) if config.cache_path else None)


def make_summarizer(
    config: SummarizerConfig, tokenizer: Tokenizer, engine: GenerationEngine | None = None
) -> TruncateSummarizer | LLMSummarizer:
    if config.kind == "truncate":
        return TruncateSummarizer.from_config(config, tokenizer)
    if engine is None:
        raise ValueError("summarizer.kind=llm needs a generation engine")
    return LLMSummarizer(
        engine, tokenizer, config.max_tokens, config.prompt_version, _cache_for(config)
    )
