"""KeepMovesCompactor: the wrapped policy decides everything except the actor's moves."""

from lcomp.compactors.base import Compactor
from lcomp.compactors.heuristics import FifoCompactor
from lcomp.compactors.keep_moves import KeepMovesCompactor
from lcomp.core.types import Action, ContextItem, ItemKind


def _items() -> list[ContextItem]:
    turn, obs = ItemKind.ACTOR_TURN, ItemKind.OBSERVATION
    return [
        ContextItem("g", ItemKind.GOAL, "goal", 0, n_tokens=5, pinned=True),
        ContextItem("w", turn, "Action: wait", 0, n_tokens=10),
        ContextItem("m", turn, "Thought: next, the key.\nAction: go attic", 1, n_tokens=10),
        ContextItem("o1", obs, "x", 1, n_tokens=10),
        ContextItem("o2", obs, "y", 2, n_tokens=10),
    ]


def test_moves_are_kept_and_the_rest_is_the_inner_policy() -> None:
    comp = KeepMovesCompactor(FifoCompactor())
    assert isinstance(comp, Compactor) and comp.name == "fifo_keepmoves"
    decisions = comp.decide(_items(), "goal", budget=25)
    assert [d.item_id for d in decisions] == ["w", "m", "o1", "o2"]  # one each, in item order
    # FIFO alone would drop w and m; now it drops w and o1, the oldest it may touch.
    drop, keep = Action.DROP, Action.KEEP
    assert [d.action for d in decisions] == [drop, keep, drop, keep]


def test_scripted_waits_are_not_moves() -> None:
    decisions = KeepMovesCompactor(FifoCompactor()).decide(_items(), "goal", budget=35)
    assert [d.item_id for d in decisions if d.action is Action.DROP] == ["w"]
