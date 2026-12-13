"""Prompted compactor: a small LM chooses an action per item, zero-shot
(ARCHITECTURE.md §10 baselines; ROADMAP T2.3).

The same small LM class as the learned policy's encoder, used with no training.
Its compute (prompt + output tokens, counted with its own tokenizer) is reported
through ``last_cost`` and goes into the ledger.

Decoding is greedy with a fixed seed, so the decision for a given context is
fixed. Lines that cannot be parsed, and items the model skips, default to KEEP;
the budget fallback then covers any overflow, and the fallback-rate metric
shows how much the policy leaned on it.
"""

from __future__ import annotations

import re
from typing import Protocol

from lcomp.core.tokens import Tokenizer
from lcomp.core.types import Action, ContextItem, CostRecord, Decision

PROMPT_VERSION = "prompted-v1"
COMPACTOR_SEED = 0

_LINE = re.compile(
    r"^\s*\[?(\d+)\]?\s*[:.)\-]\s*\**\s*(keep|summarize|archive|drop)\b",
    re.IGNORECASE | re.MULTILINE,
)


class GenerationEngine(Protocol):
    def generate(self, prompt: str, seed: int) -> str: ...


def build_prompt(
    items: list[ContextItem], goal: str, budget: int, tokenizer: Tokenizer, item_max_tokens: int
) -> str:
    total = sum(i.n_tokens for i in items)
    lines = [
        "You manage the memory of an agent whose context is over its token budget.",
        f"Agent's task: {goal}",
        f"Budget: {budget} tokens. Current size: {total} tokens.",
        "",
        "For each numbered item choose one action:",
        "KEEP (leave as is), SUMMARIZE (replace with a short summary),",
        "ARCHIVE (move out; the agent can search for it later), DROP (delete forever).",
        "Never drop rules or constraints the agent must obey later.",
        "",
        "Items, oldest first:",
    ]
    for n, item in enumerate((i for i in items if not i.pinned), start=1):
        text = tokenizer.truncate(item.text, item_max_tokens).replace("\n", " ")
        lines.append(f"[{n}] ({item.kind.value}, {item.n_tokens} tokens) {text}")
    lines += ["", "Answer with one line per item, like `1: KEEP`. No other text."]
    return "\n".join(lines)


def parse_actions(text: str, n_items: int) -> dict[int, Action]:
    """1-based item number -> action. The first answer for an item wins."""
    out: dict[int, Action] = {}
    for m in _LINE.finditer(text):
        n = int(m.group(1))
        if 1 <= n <= n_items and n not in out:
            out[n] = Action(m.group(2).lower())
    return out


class PromptedCompactor:
    name = "prompted"
    uses_archive = True

    def __init__(
        self, engine: GenerationEngine, tokenizer: Tokenizer, item_max_tokens: int
    ) -> None:
        self.engine = engine
        self.tokenizer = tokenizer
        self.item_max_tokens = item_max_tokens
        self._last_cost = CostRecord()
        self.last_parsed = 0  # items the model answered for, in the latest call

    def decide(self, items: list[ContextItem], goal: str, budget: int) -> list[Decision]:
        unpinned = [i for i in items if not i.pinned]
        prompt = build_prompt(items, goal, budget, self.tokenizer, self.item_max_tokens)
        reply = self.engine.generate(prompt, COMPACTOR_SEED)
        self._last_cost = CostRecord(
            calls=1,
            input_tokens=self.tokenizer.count(prompt),
            output_tokens=self.tokenizer.count(reply),
        )
        chosen = parse_actions(reply, len(unpinned))
        self.last_parsed = len(chosen)
        return [
            Decision(item.item_id, chosen.get(n, Action.KEEP))
            for n, item in enumerate(unpinned, start=1)
        ]

    def last_cost(self) -> CostRecord:
        return self._last_cost
