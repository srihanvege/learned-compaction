"""ReAct-style prompt format and output parsing for LLM actors (ROADMAP T2.1).

The actor sees the rendered context, then a fixed instruction block listing the
tools it may use. It must answer with::

    Thought: <one short sentence>
    Action: <env command>            # e.g. go attic / take key / done
    Action: recall(<query>)          # only when the recall tool is offered

Parsing is lenient about formatting (case, backticks, quotes, trailing period) but
never guesses an action that the model did not write.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from lcomp.core.types import ToolSpec

PROMPT_VERSION = "react-v1"
STOP_SEQUENCES: tuple[str, ...] = ("\nObservation:", "\nThought:")

_ACTION_LINE = re.compile(r"^\s*\**action\**\s*:\**\s*(.*?)\s*$", re.IGNORECASE | re.MULTILINE)
_RECALL = re.compile(r"^recall\s*\(\s*(.*?)\s*\)$", re.IGNORECASE | re.DOTALL)
_STRIP = "`'\" "


def instruction_block(tools: list[ToolSpec]) -> str:
    lines = ["", "---", "Reply in exactly this format:", "Thought: <one short sentence>"]
    lines.append("Action: <command>")
    if tools:
        lines.append("")
        lines.append("You may instead use one tool, written as the action:")
        lines += [f"- {t.description}" for t in tools]
    return "\n".join(lines)


def build_prompt(context: str, tools: list[ToolSpec]) -> str:
    """The exact text sent to the model (inside one user turn of its chat template)."""
    return context + "\n" + instruction_block(tools)


@dataclass(frozen=True)
class ParsedTurn:
    action: str | None
    recall_query: str | None

    @property
    def ok(self) -> bool:
        return self.action is not None or self.recall_query is not None


def parse_turn(text: str, recall_allowed: bool) -> ParsedTurn:
    """Take the first ``Action:`` line. ``recall(...)`` counts only when offered;
    otherwise it is passed to the env verbatim, as any unknown command would be."""
    m = _ACTION_LINE.search(text)
    if m is None:
        return ParsedTurn(None, None)
    raw = m.group(1).strip(_STRIP).rstrip(".").strip(_STRIP)
    if not raw:
        return ParsedTurn(None, None)
    if recall_allowed and (r := _RECALL.match(raw)):
        query = r.group(1).strip(_STRIP)
        return ParsedTurn(None, query) if query else ParsedTurn(None, None)
    return ParsedTurn(raw, None)
