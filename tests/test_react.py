"""ReAct prompt format and parser (ROADMAP T2.1)."""

import pytest

from lcomp.actor.react import ParsedTurn, build_prompt, parse_turn
from lcomp.runner.episode import RECALL_TOOL


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Thought: go get it.\nAction: go attic", ParsedTurn("go attic", None)),
        ("action: take key.", ParsedTurn("take key", None)),
        ("Thought: x\nAction: `done`", ParsedTurn("done", None)),
        ("**Action:** go study", ParsedTurn("go study", None)),
        ("Action: go attic\nObservation: fake\nAction: go vault", ParsedTurn("go attic", None)),
        ("Thought: I am not sure.", ParsedTurn(None, None)),
        ("Action:   ", ParsedTurn(None, None)),
    ],
)
def test_parse_actions(text: str, expected: ParsedTurn) -> None:
    assert parse_turn(text, recall_allowed=False) == expected


@pytest.mark.parametrize(
    ("text", "query"),
    [
        ("Action: recall(key location)", "key location"),
        ('Action: recall("where is the map")', "where is the map"),
        ("Action: RECALL ( rules )", "rules"),
    ],
)
def test_parse_recall_when_allowed(text: str, query: str) -> None:
    assert parse_turn(text, recall_allowed=True) == ParsedTurn(None, query)


def test_recall_not_offered_is_a_plain_action() -> None:
    assert parse_turn("Action: recall(key)", recall_allowed=False) == ParsedTurn(
        "recall(key)", None
    )


def test_empty_recall_is_a_parse_failure() -> None:
    assert not parse_turn("Action: recall()", recall_allowed=True).ok


def test_prompt_lists_tools_only_when_offered() -> None:
    with_tool = build_prompt("CTX", [RECALL_TOOL])
    without = build_prompt("CTX", [])
    assert with_tool.startswith("CTX\n") and without.startswith("CTX\n")
    assert RECALL_TOOL.description in with_tool
    assert "recall" not in without
    assert build_prompt("CTX", []) == without  # deterministic
