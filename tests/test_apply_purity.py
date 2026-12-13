"""T1.3 acceptance: ``apply()`` is pure (same inputs, same output), checked on
seeded random contexts and decision sets."""

import random

import pytest

from lcomp.core.tokens import RegexTokenizer
from lcomp.core.types import Action, ContextItem, Decision, ItemKind
from lcomp.memory.context_manager import ApplyResult, apply_decisions
from lcomp.memory.summarizer import TruncateSummarizer

TOK = RegexTokenizer()
WORDS = ("key", "attic", "map", "study", "rule", "never", "enter", "vault", "rain", "the")
N_CASES = 300


def _random_case(seed: int) -> tuple[tuple[ContextItem, ...], tuple[Decision, ...], int]:
    rng = random.Random(f"apply-purity:{seed}")
    items: list[ContextItem] = []
    for step in range(rng.randint(1, 25)):
        text = " ".join(rng.choice(WORDS) for _ in range(rng.randint(1, 12))) + "."
        pinned = step == 0 or rng.random() < 0.05
        kind = ItemKind.GOAL if step == 0 else ItemKind.OBSERVATION
        items.append(ContextItem(f"e:{step}:0", kind, text, step, TOK.count(text), pinned))
    actions = list(Action)
    decisions = [Decision(i.item_id, rng.choice(actions)) for i in items if not i.pinned]
    rng.shuffle(decisions)  # order of the decision list must not matter
    budget = rng.randint(1, sum(i.n_tokens for i in items) + 5)
    return tuple(items), tuple(decisions), budget


@pytest.mark.parametrize("seed", range(N_CASES))
def test_apply_is_pure(seed: int) -> None:
    items, decisions, budget = _random_case(seed)
    snapshot = (items, decisions)

    def run(summarizer: TruncateSummarizer, ds: tuple[Decision, ...] = decisions) -> ApplyResult:
        return apply_decisions(items, ds, summarizer, TOK, 3, budget)

    cold = run(TruncateSummarizer(TOK, 4, "v1"))
    again = run(TruncateSummarizer(TOK, 4, "v1"))
    assert cold == again
    assert (items, decisions) == snapshot  # inputs untouched

    warm_summarizer = TruncateSummarizer(TOK, 4, "v1")
    run(warm_summarizer)
    warm = run(warm_summarizer)
    assert warm.items == cold.items and warm.forced == cold.forced
    assert warm.archived == cold.archived
    assert warm.summarizer_cost.calls == 0  # all cached the second time

    reordered = run(TruncateSummarizer(TOK, 4, "v1"), tuple(reversed(decisions)))
    assert reordered == cold

    assert cold.tokens_after == sum(i.n_tokens for i in cold.items)
    pinned_tokens = sum(i.n_tokens for i in items if i.pinned)
    assert cold.fits or pinned_tokens > budget
