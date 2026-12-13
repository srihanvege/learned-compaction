"""ContextManager item store, rendering, and budget math (ROADMAP T1.3)."""

import pytest

from lcomp.core.tokens import RegexTokenizer
from lcomp.core.types import ItemKind
from lcomp.memory.context_manager import ContextManager

TOK = RegexTokenizer()


def _cm(budget: int = 100) -> ContextManager:
    return ContextManager("ep", budget, TOK)


def test_ids_are_stable_per_step() -> None:
    cm = _cm()
    a = cm.add(ItemKind.SYSTEM, "You are an agent.", 0, pinned=True)
    b = cm.add(ItemKind.GOAL, "Collect the key.", 0, pinned=True)
    c = cm.add(ItemKind.OBSERVATION, "The key is in the attic.", 1)
    d = cm.add(ItemKind.ACTOR_TURN, "Action: wait", 1)
    assert [x.item_id for x in (a, b, c, d)] == ["ep:0:0", "ep:0:1", "ep:1:0", "ep:1:1"]


def test_token_counts_come_from_tokenizer() -> None:
    cm = _cm()
    item = cm.add(ItemKind.OBSERVATION, "The key is in the attic.", 0)
    assert item.n_tokens == TOK.count("The key is in the attic.")
    assert cm.tokens() == item.n_tokens


def test_render_is_deterministic_and_ordered() -> None:
    def build() -> str:
        cm = _cm()
        cm.add(ItemKind.GOAL, "goal", 0, pinned=True)
        cm.add(ItemKind.OBSERVATION, "first", 1)
        cm.add(ItemKind.OBSERVATION, "second", 2)
        return cm.render()

    assert build() == build() == "goal\nfirst\nsecond"


def test_over_budget() -> None:
    cm = _cm(budget=3)
    cm.add(ItemKind.OBSERVATION, "one two three", 0)
    assert not cm.over_budget()
    cm.add(ItemKind.OBSERVATION, "four", 1)
    assert cm.over_budget()


def test_system_items_must_be_pinned() -> None:
    with pytest.raises(ValueError):
        _cm().add(ItemKind.SYSTEM, "sys", 0)


def test_items_returns_a_copy() -> None:
    cm = _cm()
    cm.add(ItemKind.OBSERVATION, "x", 0)
    cm.items().clear()
    assert len(cm.items()) == 1


def test_meta_and_oracle_are_stored() -> None:
    from lcomp.core.types import OracleInfo

    oracle = OracleInfo(needed_later=True)
    item = _cm().add(ItemKind.OBSERVATION, "x", 0, meta={"src": "env"}, oracle=oracle)
    assert item.meta == {"src": "env"} and item.oracle is oracle


def test_episode_id_must_not_contain_colon() -> None:
    with pytest.raises(ValueError):
        ContextManager("ep:1", 10, TOK)


def test_short_handle_strips_episode_prefix() -> None:
    from lcomp.memory.context_manager import short_handle

    assert short_handle("ep-7:12:0") == "12:0"
    assert short_handle("ep-7:12:0~sum") == "12:0~sum"
