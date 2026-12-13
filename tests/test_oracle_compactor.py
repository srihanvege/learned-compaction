"""Oracle compactor (ROADMAP T1.4)."""

from lcomp.compactors.base import Compactor
from lcomp.compactors.oracle import OracleCompactor
from lcomp.core.types import Action, ContextItem, ItemKind, OracleInfo

NEEDED = OracleInfo(needed_later=True)
STALE = OracleInfo(needed_later=False, superseded=True)


def _item(item_id: str, oracle: OracleInfo | None, n: int = 3) -> ContextItem:
    kind = ItemKind.ACTOR_TURN if oracle is None else ItemKind.OBSERVATION
    return ContextItem(item_id, kind, "x", 0, n_tokens=n, oracle=oracle)


def _actions(items: list[ContextItem], budget: int) -> dict[str, Action]:
    return {d.item_id: d.action for d in OracleCompactor().decide(items, "g", budget)}


def test_conforms_to_protocol() -> None:
    assert isinstance(OracleCompactor(), Compactor)


def test_drops_unneeded_keeps_needed() -> None:
    items = [_item("a", NEEDED), _item("b", STALE), _item("c", NEEDED)]
    assert _actions(items, budget=100) == {"a": Action.KEEP, "b": Action.DROP, "c": Action.KEEP}


def test_unlabeled_items_kept_while_they_fit() -> None:
    items = [_item("t1", None), _item("a", NEEDED), _item("t2", None)]
    assert _actions(items, budget=9) == {"t1": Action.KEEP, "a": Action.KEEP, "t2": Action.KEEP}


def test_oldest_unlabeled_dropped_first_when_over() -> None:
    items = [_item("t1", None), _item("a", NEEDED), _item("t2", None), _item("t3", None)]
    acts = _actions(items, budget=7)  # 12 tokens -> shed two unlabeled
    assert acts == {"t1": Action.DROP, "a": Action.KEEP, "t2": Action.DROP, "t3": Action.KEEP}


def test_needed_items_never_dropped_by_policy() -> None:
    items = [_item("a", NEEDED), _item("b", NEEDED)]
    assert set(_actions(items, budget=1).values()) == {Action.KEEP}


def test_pinned_items_get_no_decision() -> None:
    pinned = ContextItem("g", ItemKind.GOAL, "goal", 0, n_tokens=2, pinned=True)
    assert "g" not in _actions([pinned, _item("a", NEEDED)], budget=100)
