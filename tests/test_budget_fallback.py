"""Budget fallback (ARCHITECTURE.md §7.2): forced drops logged separately (ROADMAP T1.3)."""

from lcomp.core.tokens import RegexTokenizer
from lcomp.core.types import Action, Decision, ItemKind
from lcomp.memory.archive import DictArchive
from lcomp.memory.context_manager import ApplyResult, ContextManager, budget_fallback
from lcomp.memory.summarizer import TruncateSummarizer

TOK = RegexTokenizer()


def _cm(budget: int) -> ContextManager:
    cm = ContextManager("ep", budget, TOK)
    cm.add(ItemKind.GOAL, "goal goal", 0, pinned=True)  # 2 tokens
    for step in range(1, 5):
        cm.add(ItemKind.OBSERVATION, "a b c", step)  # 3 tokens each, ep:<step>:0
    return cm


def _keep_all(cm: ContextManager) -> list[Decision]:
    return [Decision(i.item_id, Action.KEEP) for i in cm.items() if not i.pinned]


def _apply(cm: ContextManager, decisions: list[Decision]) -> ApplyResult:
    return cm.apply(decisions, TruncateSummarizer(TOK, 1, "v1"), DictArchive(), 4)


def test_no_fallback_when_policy_fits() -> None:
    cm = _cm(budget=14)
    r = _apply(cm, _keep_all(cm))
    assert r.forced == () and r.fits
    assert r.tokens_after_policy == r.tokens_after == 14


def test_fallback_drops_oldest_unpinned_first() -> None:
    cm = _cm(budget=9)  # 14 tokens; must shed 5 -> two oldest observations
    r = _apply(cm, _keep_all(cm))
    assert r.forced == (Decision("ep:1:0", Action.DROP), Decision("ep:2:0", Action.DROP))
    assert [i.item_id for i in cm.items()] == ["ep:0:0", "ep:3:0", "ep:4:0"]
    assert r.tokens_after_policy == 14 and r.tokens_after == 8 and r.fits


def test_forced_decisions_are_separate_from_policy_decisions() -> None:
    cm = _cm(budget=6)
    policy = _keep_all(cm)
    policy[3] = Decision("ep:4:0", Action.DROP)  # policy drops the newest
    r = _apply(cm, policy)
    forced_ids = {d.item_id for d in r.forced}
    assert "ep:4:0" not in forced_ids  # the policy's own drop is not counted as forced
    assert forced_ids == {"ep:1:0", "ep:2:0"}


def test_fallback_acts_on_derived_items() -> None:
    cm = _cm(budget=6)
    policy = [Decision(i.item_id, Action.SUMMARIZE) for i in cm.items() if not i.pinned]
    r = _apply(cm, policy)  # each summary is 1 token: 2 + 4 = 6 fits
    assert r.forced == ()
    cm2 = _cm(budget=4)
    r2 = _apply(cm2, [Decision(i.item_id, Action.SUMMARIZE) for i in cm2.items() if not i.pinned])
    assert [d.item_id for d in r2.forced] == ["ep:1:0~sum", "ep:2:0~sum"]


def test_pinned_alone_over_budget_does_not_fit() -> None:
    cm = _cm(budget=1)
    r = _apply(cm, _keep_all(cm))
    assert [i.item_id for i in cm.items()] == ["ep:0:0"]
    assert len(r.forced) == 4 and not r.fits


def test_budget_fallback_noop_under_budget() -> None:
    cm = _cm(budget=100)
    items = tuple(cm.items())
    assert budget_fallback(items, 100) == (items, ())
