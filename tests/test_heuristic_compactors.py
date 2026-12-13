"""full and fifo compactors (ROADMAP T1.4)."""

from lcomp.compactors.base import Compactor
from lcomp.compactors.heuristics import FifoCompactor, FullCompactor
from lcomp.core.types import Action, ContextItem, CostRecord, Decision, ItemKind


def _items() -> list[ContextItem]:
    goal = ContextItem("g", ItemKind.GOAL, "goal", 0, n_tokens=5, pinned=True)
    obs = [ContextItem(f"o{k}", ItemKind.OBSERVATION, "x", k, n_tokens=4) for k in range(1, 5)]
    return [goal, *obs]  # 5 + 16 = 21 tokens


def test_conform_to_protocol() -> None:
    assert isinstance(FullCompactor(), Compactor)
    assert isinstance(FifoCompactor(), Compactor)


def test_full_keeps_every_unpinned_item() -> None:
    ds = FullCompactor().decide(_items(), "goal", budget=1)
    assert ds == [Decision(f"o{k}", Action.KEEP) for k in range(1, 5)]
    assert FullCompactor().last_cost() == CostRecord()


def test_fifo_drops_oldest_until_fits() -> None:
    ds = FifoCompactor().decide(_items(), "goal", budget=13)  # shed 8 -> two items
    assert [d.action for d in ds] == [Action.DROP, Action.DROP, Action.KEEP, Action.KEEP]
    assert [d.item_id for d in ds] == ["o1", "o2", "o3", "o4"]


def test_fifo_under_budget_keeps_all() -> None:
    ds = FifoCompactor().decide(_items(), "goal", budget=100)
    assert all(d.action is Action.KEEP for d in ds)


def test_neither_uses_archive() -> None:
    assert not FullCompactor().uses_archive and not FifoCompactor().uses_archive
