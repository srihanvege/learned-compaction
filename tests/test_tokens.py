from pathlib import Path

import pytest

from lcomp.core.config import TokenizerConfig
from lcomp.core.tokens import HFTokenizer, RegexTokenizer, make_tokenizer


def test_regex_count() -> None:
    tok = RegexTokenizer()
    assert tok.count("") == 0
    assert tok.count("the key is in the attic.") == 7
    assert tok.count("  never   enter\nthe greenhouse!") == 5


@pytest.mark.parametrize("n", [0, 1, 3, 7, 100])
def test_regex_truncate_respects_budget(n: int) -> None:
    tok = RegexTokenizer()
    text = "the key is in the attic. go north."
    cut = tok.truncate(text, n)
    assert text.startswith(cut)
    assert tok.count(cut) == min(n, tok.count(text))


def test_make_tokenizer_regex() -> None:
    assert isinstance(make_tokenizer(TokenizerConfig()), RegexTokenizer)


@pytest.fixture
def tiny_hf_tokenizer_file(tmp_path: Path) -> Path:
    """A WordLevel tokenizer built in memory: no network, no download."""
    from tokenizers import Tokenizer, models, pre_tokenizers

    words = ["[UNK]", "the", "key", "is", "in", "attic", "."]
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    path = tmp_path / "tokenizer.json"
    tok.save(str(path))
    return path


def test_hf_count_and_truncate(tiny_hf_tokenizer_file: Path) -> None:
    tok = make_tokenizer(TokenizerConfig(kind="hf", name=str(tiny_hf_tokenizer_file)))
    assert isinstance(tok, HFTokenizer)
    text = "the key is in the attic."
    assert tok.count(text) == 7
    assert tok.truncate(text, 3) == "the key is"
    assert tok.truncate(text, 99) == text
    assert tok.truncate(text, 0) == ""
