"""Summarizers and their content-hash cache (ROADMAP T1.3, T2.2)."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from lcomp.core.config import ExperimentConfig, SummarizerConfig
from lcomp.core.tokens import RegexTokenizer
from lcomp.core.types import CostRecord
from lcomp.memory.summarizer import (
    SUMMARIZER_SEED,
    LLMSummarizer,
    Summarizer,
    SummaryCache,
    TruncateSummarizer,
    cache_key,
    make_summarizer,
)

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


def test_hit_is_charged_the_production_cost() -> None:
    s = _make(4)
    first = s.summarize(TEXT)
    second = s.summarize(TEXT)
    assert not first.cached and second.cached
    assert first.cost == CostRecord(calls=1, input_tokens=11, output_tokens=4)
    assert second.cost == first.cost  # ledger does not depend on cache state
    assert second.text == first.text
    assert s.cache_size() == 1


def test_cache_key_depends_on_prompt_version() -> None:
    assert cache_key("v1", TEXT) != cache_key("v2", TEXT)
    assert cache_key("v1", TEXT) == cache_key("v1", TEXT)


def test_from_config() -> None:
    cfg = SummarizerConfig(max_tokens=3, prompt_version="x")
    s = TruncateSummarizer.from_config(cfg, RegexTokenizer())
    assert (s.max_tokens, s.prompt_version) == (3, "x")


# ------------------------------------------------------------------ cache persistence


def test_cache_persists_across_instances(tmp_path: Path) -> None:
    path = tmp_path / "cache" / "summaries.jsonl"
    first = TruncateSummarizer(RegexTokenizer(), 4, "v1", SummaryCache(path))
    produced = first.summarize(TEXT)
    second = TruncateSummarizer(RegexTokenizer(), 4, "v1", SummaryCache(path))
    hit = second.summarize(TEXT)
    assert hit.cached and hit.text == produced.text and hit.cost == produced.cost
    assert len(path.read_text().splitlines()) == 1


def test_cache_file_is_append_only_without_duplicates(tmp_path: Path) -> None:
    path = tmp_path / "s.jsonl"
    s = TruncateSummarizer(RegexTokenizer(), 4, "v1", SummaryCache(path))
    for _ in range(3):
        s.summarize(TEXT)
    s.summarize("another item entirely here")
    assert len(path.read_text().splitlines()) == 2


def test_from_config_uses_cache_path(tmp_path: Path) -> None:
    cfg = SummarizerConfig(max_tokens=3, cache_path=str(tmp_path / "c.jsonl"))
    TruncateSummarizer.from_config(cfg, RegexTokenizer()).summarize(TEXT)
    assert (tmp_path / "c.jsonl").exists()


# ------------------------------------------------------------------ LLM summarizer


class _FakeEngine:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[tuple[str, int]] = []

    def generate(self, prompt: str, seed: int) -> str:
        self.calls.append((prompt, seed))
        return self.reply


def test_llm_summarizer_prompts_once_with_fixed_seed() -> None:
    engine = _FakeEngine("Summary:  The key is   in the study.")
    s = LLMSummarizer(engine, RegexTokenizer(), max_tokens=50, prompt_version="p1")
    out = s.summarize(TEXT)
    s.summarize(TEXT)
    assert len(engine.calls) == 1  # second request served by the cache
    prompt, seed = engine.calls[0]
    assert TEXT in prompt and seed == SUMMARIZER_SEED
    assert out.text == "The key is in the study."
    tok = RegexTokenizer()
    assert out.cost.input_tokens == tok.count(prompt)
    assert out.cost.output_tokens == tok.count(engine.reply)


def test_llm_summary_is_hard_capped() -> None:
    s = LLMSummarizer(_FakeEngine("one two three four five six"), RegexTokenizer(), 3, "p")
    assert s.summarize("x").text == "one two three"


def test_make_summarizer() -> None:
    tok = RegexTokenizer()
    assert isinstance(make_summarizer(SummarizerConfig(), tok), TruncateSummarizer)
    llm_cfg = SummarizerConfig(kind="llm", prompt_version="llm-v1")
    assert isinstance(make_summarizer(llm_cfg, tok, _FakeEngine("s")), LLMSummarizer)
    with pytest.raises(ValueError):
        make_summarizer(llm_cfg, tok)


def test_llm_summarizer_requires_llm_actor() -> None:
    with pytest.raises(ValidationError, match="summarizer"):
        ExperimentConfig.model_validate(
            {
                "name": "x",
                "master_seed": 0,
                "budget": 100,
                "memory": {"summarizer": {"kind": "llm"}},
            }
        )
