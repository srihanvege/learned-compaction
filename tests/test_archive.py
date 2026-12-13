"""Dict archive stub (ROADMAP T1.3)."""

import pytest

from lcomp.core.types import ContextItem, ItemKind
from lcomp.memory.archive import DictArchive, stub_text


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
