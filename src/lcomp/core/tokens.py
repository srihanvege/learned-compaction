"""The one place token counts come from (CLAUDE.md hard rule 4).

Two backends share the ``Tokenizer`` interface:
- ``RegexTokenizer``: deterministic and offline; used by tests and the mock actor.
- ``HFTokenizer``: wraps a Hugging Face ``tokenizers`` tokenizer (the actor's own).

Never estimate token counts any other way.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Protocol

from lcomp.core.config import TokenizerConfig

_CACHE_SIZE = 1 << 16


class Tokenizer(Protocol):
    name: str

    def count(self, text: str) -> int: ...

    def truncate(self, text: str, max_tokens: int) -> str:
        """Longest prefix of ``text`` that has at most ``max_tokens`` tokens."""
        ...


class RegexTokenizer:
    """Words and individual punctuation marks are tokens; whitespace is free."""

    name = "regex"
    _pattern = re.compile(r"\w+|[^\w\s]")

    def __init__(self) -> None:
        self._cached_count = lru_cache(maxsize=_CACHE_SIZE)(self._count)

    def _count(self, text: str) -> int:
        return sum(1 for _ in self._pattern.finditer(text))

    def count(self, text: str) -> int:
        return self._cached_count(text)

    def truncate(self, text: str, max_tokens: int) -> str:
        if max_tokens <= 0:
            return ""
        end = 0
        for i, m in enumerate(self._pattern.finditer(text)):
            if i == max_tokens:
                break
            end = m.end()
        else:
            return text
        return text[:end]


class HFTokenizer:
    def __init__(self, name_or_path: str) -> None:
        try:
            from tokenizers import Tokenizer as _HFTok
        except ImportError as e:  # pragma: no cover
            raise ImportError("install the 'hf' extra: uv sync --extra hf") from e
        path = Path(name_or_path)
        self._tok = (
            _HFTok.from_file(str(path)) if path.is_file() else _HFTok.from_pretrained(name_or_path)
        )
        self.name = name_or_path
        self._cached_count = lru_cache(maxsize=_CACHE_SIZE)(self._count)

    def _count(self, text: str) -> int:
        return len(self._tok.encode(text, add_special_tokens=False).ids)

    def count(self, text: str) -> int:
        return self._cached_count(text)

    def truncate(self, text: str, max_tokens: int) -> str:
        if max_tokens <= 0:
            return ""
        enc = self._tok.encode(text, add_special_tokens=False)
        if len(enc.ids) <= max_tokens:
            return text
        return text[: enc.offsets[max_tokens - 1][1]]


def make_tokenizer(config: TokenizerConfig) -> Tokenizer:
    if config.kind == "regex":
        return RegexTokenizer()
    assert config.name is not None  # enforced by TokenizerConfig
    return HFTokenizer(config.name)
