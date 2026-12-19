"""ContextManager: the ordered item list the actor sees (ARCHITECTURE.md §7.1).

``render()`` is deterministic: the same items always produce the same string.
Budget math uses the sum of ``item.n_tokens``, each counted with ``core.tokens``.

``apply_decisions`` is a pure function of ``(items, decisions, summarizer cache)``:
it returns the new item list and the items to archive, and changes nothing else
(the summarizer cache only memoizes). ``ContextManager.apply`` commits its result.
Replay (T1.5) depends on this.

Decisions run in a fixed order: DROP, ARCHIVE, SUMMARIZE, KEEP. Each item keeps
its position: a SUMMARIZE or ARCHIVE replaces the item in place with a SUMMARY or
ARCHIVE_STUB whose id is derived from the source id.

Budget fallback (§7.2): if the policy's result is still over budget, the oldest
unpinned items are dropped until it fits. Those drops are returned separately in
``forced`` and never mixed into the policy's decisions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from lcomp.core.tokens import Tokenizer
from lcomp.core.types import Action, ContextItem, CostRecord, Decision, ItemKind, OracleInfo
from lcomp.memory.archive import Archive, stub_text
from lcomp.memory.summarizer import Summarizer

APPLY_ORDER: tuple[Action, ...] = (Action.DROP, Action.ARCHIVE, Action.SUMMARIZE, Action.KEEP)
SUMMARY_SUFFIX = "~sum"
STUB_SUFFIX = "~arc"

SEPARATOR = "\n"


def total_tokens(items: tuple[ContextItem, ...] | list[ContextItem]) -> int:
    return sum(item.n_tokens for item in items)


def render_items(items: tuple[ContextItem, ...] | list[ContextItem]) -> str:
    return SEPARATOR.join(item.text for item in items)


@dataclass(frozen=True)
class ApplyResult:
    items: tuple[ContextItem, ...]  # the new context, in order
    archived: tuple[ContextItem, ...]  # originals to store in the archive
    summarizer_cost: CostRecord
    forced: tuple[Decision, ...]  # budget-fallback drops, applied after the policy
    budget: int
    tokens_before: int
    tokens_after_policy: int  # before the fallback ran
    tokens_after: int

    @property
    def fits(self) -> bool:
        """False only when pinned items alone exceed the budget."""
        return self.tokens_after <= self.budget


def short_handle(item_id: str) -> str:
    """Within-episode handle for an item: its id without the episode prefix
    (``ep-7:12:0~sum`` -> ``12:0~sum``). Keeps archive stubs short."""
    return item_id.split(":", 1)[-1]


def source_id(item_id: str) -> str:
    """The original item a derived item stands for: ``x~sum``, ``x~arc`` and their
    nestings (``x~sum~arc``) all derive from ``x``."""
    while item_id.endswith((SUMMARY_SUFFIX, STUB_SUFFIX)):
        item_id = item_id.rsplit("~", 1)[0]
    return item_id


def validate_decisions(items: tuple[ContextItem, ...], decisions: tuple[Decision, ...]) -> None:
    """Exactly one decision per unpinned item, none for pinned or unknown items."""
    by_id = {item.item_id: item for item in items}
    seen: set[str] = set()
    for d in decisions:
        if d.item_id in seen:
            raise ValueError(f"duplicate decision for {d.item_id!r}")
        seen.add(d.item_id)
        item = by_id.get(d.item_id)
        if item is None:
            raise ValueError(f"decision for unknown item {d.item_id!r}")
        if item.pinned:
            raise ValueError(f"decision for pinned item {d.item_id!r}")
    missing = [i.item_id for i in items if not i.pinned and i.item_id not in seen]
    if missing:
        raise ValueError(f"no decision for unpinned items {missing}")


def apply_decisions(
    items: tuple[ContextItem, ...],
    decisions: tuple[Decision, ...],
    summarizer: Summarizer,
    tokenizer: Tokenizer,
    stub_title_tokens: int,
    budget: int,
) -> ApplyResult:
    validate_decisions(items, decisions)
    action = {d.item_id: d.action for d in decisions}
    slots: list[ContextItem | None] = list(items)
    archived: list[ContextItem] = []
    cost = CostRecord()

    for phase in APPLY_ORDER:
        for pos, item in enumerate(items):
            if item.pinned or action[item.item_id] is not phase:
                continue
            if phase is Action.DROP:
                slots[pos] = None
            elif phase is Action.ARCHIVE:
                archived.append(item)
                title = tokenizer.truncate(item.text, stub_title_tokens)
                slots[pos] = _derived(
                    item,
                    ItemKind.ARCHIVE_STUB,
                    stub_text(short_handle(item.item_id), title),
                    STUB_SUFFIX,
                    tokenizer,
                    oracle=None,
                )
            elif phase is Action.SUMMARIZE:
                result = summarizer.summarize(item.text)
                cost = cost + result.cost
                slots[pos] = _derived(
                    item,
                    ItemKind.SUMMARY,
                    result.text,
                    SUMMARY_SUFFIX,
                    tokenizer,
                    oracle=item.oracle,
                )

    after_policy = tuple(s for s in slots if s is not None)
    final, forced = budget_fallback(after_policy, budget)
    return ApplyResult(
        items=final,
        archived=tuple(archived),
        summarizer_cost=cost,
        forced=forced,
        budget=budget,
        tokens_before=total_tokens(items),
        tokens_after_policy=total_tokens(after_policy),
        tokens_after=total_tokens(final),
    )


def budget_fallback(
    items: tuple[ContextItem, ...], budget: int
) -> tuple[tuple[ContextItem, ...], tuple[Decision, ...]]:
    """Drop the oldest unpinned items (list order) until the context fits."""
    excess = total_tokens(items) - budget
    dropped: set[str] = set()
    forced: list[Decision] = []
    for item in items:
        if excess <= 0:
            break
        if item.pinned:
            continue
        dropped.add(item.item_id)
        forced.append(Decision(item.item_id, Action.DROP))
        excess -= item.n_tokens
    return tuple(i for i in items if i.item_id not in dropped), tuple(forced)


def _derived(
    source: ContextItem,
    kind: ItemKind,
    text: str,
    suffix: str,
    tokenizer: Tokenizer,
    oracle: OracleInfo | None,
) -> ContextItem:
    """A SUMMARY or ARCHIVE_STUB standing in for ``source`` at the same position.

    A summary inherits the source's oracle: ground truth about the source, not a
    claim that the summary kept the needed fact. A stub holds no fact itself.
    """
    return ContextItem(
        item_id=source.item_id + suffix,
        kind=kind,
        text=text,
        step_created=source.step_created,
        n_tokens=tokenizer.count(text),
        meta={"source_id": source.item_id},
        oracle=oracle,
    )


class ContextManager:
    def __init__(self, episode_id: str, budget: int, tokenizer: Tokenizer) -> None:
        if budget <= 0:
            raise ValueError("budget must be positive")
        if ":" in episode_id:
            raise ValueError("episode_id must not contain ':' (item ids use it as separator)")
        self.episode_id = episode_id
        self.budget = budget
        self.tokenizer = tokenizer
        self._items: tuple[ContextItem, ...] = ()
        self._next_idx: dict[int, int] = {}  # step -> next item index at that step

    def add(
        self,
        kind: ItemKind,
        text: str,
        step: int,
        *,
        pinned: bool = False,
        meta: dict[str, Any] | None = None,
        oracle: OracleInfo | None = None,
    ) -> ContextItem:
        if kind is ItemKind.SYSTEM and not pinned:
            raise ValueError("SYSTEM items are always pinned")
        idx = self._next_idx.get(step, 0)
        self._next_idx[step] = idx + 1
        item = ContextItem(
            item_id=f"{self.episode_id}:{step}:{idx}",
            kind=kind,
            text=text,
            step_created=step,
            n_tokens=self.tokenizer.count(text),
            pinned=pinned,
            meta=dict(meta or {}),
            oracle=oracle,
        )
        self._items = (*self._items, item)
        return item

    def items(self) -> list[ContextItem]:
        return list(self._items)

    def tokens(self) -> int:
        return total_tokens(self._items)

    def over_budget(self) -> bool:
        return self.tokens() > self.budget

    def render(self) -> str:
        return render_items(self._items)

    def apply(
        self,
        decisions: list[Decision] | tuple[Decision, ...],
        summarizer: Summarizer,
        archive: Archive,
        stub_title_tokens: int,
    ) -> ApplyResult:
        result = apply_decisions(
            self._items,
            tuple(decisions),
            summarizer,
            self.tokenizer,
            stub_title_tokens,
            self.budget,
        )
        for item in result.archived:
            archive.put(item)
        self._items = result.items
        return result
