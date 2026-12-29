"""full and fifo compactors (ROADMAP T1.4)."""

from lcomp.compactors.base import Compactor
from lcomp.compactors.heuristics import (
    FifoCompactor,
    FullCompactor,
    MemGPTPagingCompactor,
    RecursiveSummaryCompactor,
)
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


# ------------------------------------------------------------------ recursive_summary


def _mixed() -> list[ContextItem]:
    goal = ContextItem("g", ItemKind.GOAL, "goal", 0, n_tokens=5, pinned=True)
    return [
        goal,
        ContextItem("s0", ItemKind.SUMMARY, "old summary", 0, n_tokens=4),
        ContextItem("o1", ItemKind.OBSERVATION, "x", 1, n_tokens=20),
        ContextItem("o2", ItemKind.OBSERVATION, "x", 2, n_tokens=20),
        ContextItem("o3", ItemKind.OBSERVATION, "x", 3, n_tokens=3),
    ]  # 52 tokens


def _acts(compactor: Compactor, items: list[ContextItem], budget: int) -> dict[str, Action]:
    return {d.item_id: d.action for d in compactor.decide(items, "goal", budget)}


def test_recursive_summary_summarizes_oldest_raw_items_first() -> None:
    c = RecursiveSummaryCompactor(summary_max_tokens=5)
    assert _acts(c, _mixed(), budget=40) == {
        "s0": Action.KEEP,
        "o1": Action.SUMMARIZE,
        "o2": Action.KEEP,
        "o3": Action.KEEP,
    }  # summarizing o1 saves 15: 52 -> 37


def test_recursive_summary_drops_oldest_first_when_summaries_do_not_fit() -> None:
    """Everything old may go, whatever its form, and the newest item goes last."""
    c = RecursiveSummaryCompactor(summary_max_tokens=5)
    assert _acts(c, _mixed(), budget=10) == {
        "s0": Action.DROP,
        "o1": Action.DROP,
        "o2": Action.DROP,
        "o3": Action.KEEP,
    }  # 52 - 4 - 20 - 20 = 8


def test_recursive_summary_drops_short_raw_items() -> None:
    """Items at or under the summary cap cannot be summarized; they used to be stuck
    in context until the budget fallback dropped them."""
    goal = ContextItem("g", ItemKind.GOAL, "goal", 0, n_tokens=5, pinned=True)
    short = [ContextItem(f"o{k}", ItemKind.OBSERVATION, "x", k, n_tokens=4) for k in range(1, 5)]
    acts = _acts(RecursiveSummaryCompactor(summary_max_tokens=5), [goal, *short], budget=13)
    assert list(acts.values()) == [Action.DROP, Action.DROP, Action.KEEP, Action.KEEP]


def _newest_is_long() -> list[ContextItem]:
    return [
        ContextItem("g", ItemKind.GOAL, "goal", 0, n_tokens=5, pinned=True),
        ContextItem("s0", ItemKind.SUMMARY, "x", 0, n_tokens=5),
        ContextItem("s1", ItemKind.SUMMARY, "x", 1, n_tokens=5),
        ContextItem("new", ItemKind.OBSERVATION, "x", 2, n_tokens=20),
    ]  # 35 tokens


def test_recursive_summary_keeps_the_item_the_actor_has_not_seen() -> None:
    c = RecursiveSummaryCompactor(summary_max_tokens=5)
    acts = _acts(c, _newest_is_long(), budget=30)
    assert acts == {"s0": Action.DROP, "s1": Action.KEEP, "new": Action.KEEP}
    # Only when nothing else is left does the newest item get summarized.
    acts = _acts(c, _newest_is_long(), budget=12)
    assert acts == {"s0": Action.DROP, "s1": Action.DROP, "new": Action.SUMMARIZE}


def test_recursive_summary_drops_oldest_summaries_last() -> None:
    c = RecursiveSummaryCompactor(summary_max_tokens=5)
    acts = _acts(c, _mixed(), budget=20)  # 52 - 15 - 15 = 22 > 20 -> drop summary s0
    assert acts == {
        "s0": Action.DROP,
        "o1": Action.SUMMARIZE,
        "o2": Action.SUMMARIZE,
        "o3": Action.KEEP,
    }


def test_target_fraction_compacts_below_budget() -> None:
    c = RecursiveSummaryCompactor(summary_max_tokens=5, target_fraction=0.5)
    acts = _acts(c, _mixed(), budget=60)  # target 30 although 52 < 60
    assert acts["o1"] is Action.SUMMARIZE and acts["o2"] is Action.SUMMARIZE


# ------------------------------------------------------------------ memgpt_paging


def test_memgpt_archives_oldest_down_to_target_counting_stubs() -> None:
    c = MemGPTPagingCompactor(target_fraction=0.5, stub_tokens=6)
    # Target 30: shed 22. o1 leaves a 6-token stub behind, so it frees 14, not 20, and o2
    # has to go too. s0 (4 tokens) is smaller than a stub: archiving it would add tokens.
    assert _acts(c, _mixed(), budget=60) == {
        "s0": Action.KEEP,
        "o1": Action.ARCHIVE,
        "o2": Action.ARCHIVE,
        "o3": Action.KEEP,
    }
    assert c.uses_archive


def test_memgpt_drops_stale_stubs_instead_of_nesting() -> None:
    stub = ContextItem("a~arc", ItemKind.ARCHIVE_STUB, "[archived a: x]", 0, n_tokens=6)
    obs = ContextItem("o", ItemKind.OBSERVATION, "x", 1, n_tokens=20)
    acts = _acts(MemGPTPagingCompactor(0.5, stub_tokens=6), [stub, obs], budget=10)
    assert acts == {"a~arc": Action.DROP, "o": Action.ARCHIVE}


def test_new_heuristics_conform_to_protocol() -> None:
    assert isinstance(RecursiveSummaryCompactor(16), Compactor)
    assert isinstance(MemGPTPagingCompactor(0.5, stub_tokens=6), Compactor)
