"""Truncating summarizer stub and its content-hash cache (ROADMAP T1.3)."""

from lcomp.core.config import SummarizerConfig
from lcomp.core.tokens import RegexTokenizer
from lcomp.core.types import CostRecord
from lcomp.memory.summarizer import Summarizer, TruncateSummarizer, cache_key

TEXT = "The key was moved from the attic to the study."


def _make(max_tokens: int = 4, version: str = "v1") -> TruncateSummarizer:
    return TruncateSummarizer(RegexTokenizer(), max_tokens, version)


def test_conforms_to_protocol() -> None:
    assert isinstance(_make(), Summarizer)


def test_truncates_to_max_tokens() -> None:
    s = _make(4)
    out = s.summarize(TEXT)
    assert out.text == "The key was moved"
    assert RegexTokenizer().count(out.text) == 4


def test_short_text_is_unchanged() -> None:
    assert _make(50).summarize(TEXT).text == TEXT


def test_miss_costs_compute_hit_is_free() -> None:
    s = _make(4)
    first = s.summarize(TEXT)
    second = s.summarize(TEXT)
    assert not first.cached and second.cached
    assert first.cost == CostRecord(calls=1, input_tokens=11, output_tokens=4)
    assert second.cost == CostRecord()
    assert second.text == first.text
    assert s.cache_size() == 1


def test_cache_key_depends_on_prompt_version() -> None:
    assert cache_key("v1", TEXT) != cache_key("v2", TEXT)
    assert cache_key("v1", TEXT) == cache_key("v1", TEXT)


def test_from_config() -> None:
    cfg = SummarizerConfig(max_tokens=3, prompt_version="x")
    s = TruncateSummarizer.from_config(cfg, RegexTokenizer())
    assert (s.max_tokens, s.prompt_version) == (3, "x")
