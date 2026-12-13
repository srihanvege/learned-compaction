"""ContextManager.apply / apply_decisions semantics (ROADMAP T1.3)."""

import pytest

from lcomp.core.tokens import RegexTokenizer
from lcomp.core.types import Action, CostRecord, Decision, ItemKind, OracleInfo
from lcomp.memory.archive import DictArchive
from lcomp.memory.context_manager import ContextManager
from lcomp.memory.summarizer import TruncateSummarizer

TOK = RegexTokenizer()
NEEDED = OracleInfo(needed_later=True)


def _setup() -> tuple[ContextManager, TruncateSummarizer, DictArchive]:
    cm = ContextManager("ep", 1000, TOK)  # roomy: no fallback
    cm.add(ItemKind.GOAL, "Collect the key.", 0, pinned=True)
    cm.add(ItemKind.OBSERVATION, "The key is in the attic.", 1, oracle=NEEDED)  # ep:1:0
    cm.add(ItemKind.OBSERVATION, "Rain taps softly against the glass.", 2)  # ep:2:0
    cm.add(ItemKind.OBSERVATION, "The map is in the study near the window.", 3)  # ep:3:0
    cm.add(ItemKind.ACTOR_TURN, "Action: wait", 3)  # ep:3:1
    return cm, TruncateSummarizer(TOK, 3, "v1"), DictArchive()


def _d(**actions: Action) -> list[Decision]:
    return [Decision(k.replace("_", ":"), a) for k, a in actions.items()]


def test_all_keep_is_identity() -> None:
    cm, s, a = _setup()
    before = cm.items()
    r = cm.apply(
        _d(ep_1_0=Action.KEEP, ep_2_0=Action.KEEP, ep_3_0=Action.KEEP, ep_3_1=Action.KEEP), s, a, 4
    )
    assert cm.items() == before
    assert r.tokens_before == r.tokens_after
    assert r.summarizer_cost == CostRecord() and len(a) == 0


def test_each_action_in_place() -> None:
    cm, s, a = _setup()
    r = cm.apply(
        _d(ep_1_0=Action.SUMMARIZE, ep_2_0=Action.DROP, ep_3_0=Action.ARCHIVE, ep_3_1=Action.KEEP),
        s,
        a,
        4,
    )
    ids = [i.item_id for i in cm.items()]
    assert ids == ["ep:0:0", "ep:1:0~sum", "ep:3:0~arc", "ep:3:1"]
    summary, stub = cm.items()[1], cm.items()[2]
    assert summary.kind is ItemKind.SUMMARY and summary.text == "The key is"
    assert summary.oracle == NEEDED and summary.meta == {"source_id": "ep:1:0"}
    assert stub.kind is ItemKind.ARCHIVE_STUB and stub.oracle is None
    assert stub.text == "[archived ep:3:0: The map is in]"
    assert stub.n_tokens == TOK.count(stub.text)
    assert a.item_ids() == ["ep:3:0"]
    assert r.summarizer_cost.calls == 1
    assert r.tokens_after == cm.tokens() < r.tokens_before


@pytest.mark.parametrize(
    "decisions",
    [
        _d(ep_1_0=Action.KEEP, ep_2_0=Action.KEEP, ep_3_0=Action.KEEP),  # missing ep:3:1
        _d(
            ep_0_0=Action.DROP,
            ep_1_0=Action.KEEP,
            ep_2_0=Action.KEEP,
            ep_3_0=Action.KEEP,
            ep_3_1=Action.KEEP,
        ),  # pinned
        _d(
            ep_9_9=Action.DROP,
            ep_1_0=Action.KEEP,
            ep_2_0=Action.KEEP,
            ep_3_0=Action.KEEP,
            ep_3_1=Action.KEEP,
        ),  # unknown
    ],
)
def test_invalid_decisions_raise_and_change_nothing(decisions: list[Decision]) -> None:
    cm, s, a = _setup()
    before = cm.items()
    with pytest.raises(ValueError):
        cm.apply(decisions, s, a, 4)
    assert cm.items() == before and len(a) == 0


def test_duplicate_decision_raises() -> None:
    cm, s, a = _setup()
    ds = _d(ep_1_0=Action.KEEP, ep_2_0=Action.KEEP, ep_3_0=Action.KEEP, ep_3_1=Action.KEEP)
    with pytest.raises(ValueError, match="duplicate"):
        cm.apply([*ds, Decision("ep:1:0", Action.DROP)], s, a, 4)


def test_summarize_order_follows_fixed_phase_order() -> None:
    """Summaries are computed after drops and archives; their cost is deterministic."""
    cm1, s1, a1 = _setup()
    cm2, s2, a2 = _setup()
    ds = _d(
        ep_1_0=Action.SUMMARIZE, ep_2_0=Action.SUMMARIZE, ep_3_0=Action.DROP, ep_3_1=Action.ARCHIVE
    )
    r1 = cm1.apply(ds, s1, a1, 4)
    r2 = cm2.apply(list(reversed(ds)), s2, a2, 4)
    assert r1 == r2
