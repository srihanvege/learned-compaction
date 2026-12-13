"""Dict archive stub (ROADMAP T1.3)."""

import math

import pytest

from lcomp.core.config import ArchiveConfig
from lcomp.core.types import ContextItem, ItemKind
from lcomp.memory.archive import Archive, BM25Archive, DictArchive, make_archive, stub_text


def _item(item_id: str, text: str) -> ContextItem:
    return ContextItem(item_id, ItemKind.OBSERVATION, text, step_created=0, n_tokens=1)


def test_put_get_contains() -> None:
    a = DictArchive()
    it = _item("e:0:0", "The key is in the attic.")
    a.put(it)
    assert "e:0:0" in a and len(a) == 1
    assert a.get("e:0:0") is it


def test_put_same_item_twice_is_idempotent() -> None:
    a = DictArchive()
    a.put(_item("x", "same"))
    a.put(_item("x", "same"))
    assert len(a) == 1


def test_put_conflicting_item_raises() -> None:
    a = DictArchive()
    a.put(_item("x", "one"))
    with pytest.raises(ValueError):
        a.put(_item("x", "two"))


def test_search_ranks_by_overlap_then_insertion_order() -> None:
    a = DictArchive()
    a.put(_item("a", "The key is in the attic."))
    a.put(_item("b", "The map is in the study."))
    a.put(_item("c", "The key was moved from the attic to the study."))
    a.put(_item("d", "Rain taps softly."))
    hits = [i.item_id for i in a.search("where is the key attic", k=3)]
    assert hits == ["a", "c", "b"]
    assert [i.item_id for i in a.search("KEY", k=5)] == ["a", "c"]  # case-insensitive


def test_search_never_returns_non_matches() -> None:
    a = DictArchive()
    a.put(_item("a", "alpha"))
    assert a.search("beta", k=5) == []


def test_stub_text() -> None:
    assert stub_text("e:3:0", "The key is") == "[archived e:3:0: The key is]"


# ------------------------------------------------------------------ BM25


def _bm25(*texts: str) -> BM25Archive:
    a = BM25Archive()
    for k, t in enumerate(texts):
        a.put(_item(f"i{k}", t))
    return a


def test_both_archives_conform_to_protocol() -> None:
    assert isinstance(DictArchive(), Archive) and isinstance(BM25Archive(), Archive)


def test_make_archive_from_config() -> None:
    assert isinstance(make_archive(ArchiveConfig()), BM25Archive)
    dict_archive = make_archive(ArchiveConfig(kind="dict"))
    assert type(dict_archive) is DictArchive


def test_bm25_rare_term_beats_common_term() -> None:
    a = _bm25(
        "The key is in the attic.",
        "The map is in the attic.",
        "The lantern is in the attic.",
        "The key was moved to the vault.",
    )
    # 'vault' is rare, 'attic' is common: the vault fact should rank first.
    assert [i.item_id for i in a.search("key vault attic", k=2)] == ["i3", "i0"]


def test_bm25_score_matches_formula() -> None:
    a = _bm25("key key attic", "map study")
    n, k1, b = 2, 1.2, 0.75
    avgdl = (3 + 2) / 2
    idf_key = math.log(1 + (n - 1 + 0.5) / (1 + 0.5))
    expected = idf_key * 2 * (k1 + 1) / (2 + k1 * (1 - b + b * 3 / avgdl))
    assert a.score("key", "i0") == pytest.approx(expected)


def test_bm25_ties_break_by_insertion_and_no_match_excluded() -> None:
    a = _bm25("alpha beta", "alpha beta", "gamma")
    assert [i.item_id for i in a.search("alpha", k=5)] == ["i0", "i1"]
    assert a.search("delta", k=5) == []


def test_bm25_reput_same_item_does_not_double_count() -> None:
    a = _bm25("alpha beta")
    before = a.score("alpha", "i0")
    a.put(_item("i0", "alpha beta"))
    assert a.score("alpha", "i0") == before and len(a) == 1
