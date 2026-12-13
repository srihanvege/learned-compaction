import dataclasses

import pytest

from lcomp.core.types import (
    Action,
    ActorOutput,
    ContextItem,
    CostRecord,
    Decision,
    ItemKind,
    Ledger,
)


def test_enums_have_string_values() -> None:
    assert Action("drop") is Action.DROP
    assert ItemKind("archive_stub") is ItemKind.ARCHIVE_STUB


def test_context_item_is_frozen() -> None:
    item = ContextItem(
        item_id="e:0:0", kind=ItemKind.OBSERVATION, text="hi", step_created=0, n_tokens=1
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        item.text = "changed"  # type: ignore[misc]
    assert item.oracle is None
    assert item.meta == {}


def test_decision_defaults_to_no_logprob() -> None:
    assert Decision("e:0:0", Action.KEEP).logprob is None


def test_cost_record_addition_and_ledger_total() -> None:
    a = CostRecord(calls=1, input_tokens=10, output_tokens=2)
    b = CostRecord(calls=2, input_tokens=5, output_tokens=3)
    assert a + b == CostRecord(calls=3, input_tokens=15, output_tokens=5)
    ledger = Ledger(actor=a, summarizer=b, compactor=CostRecord())
    assert ledger.total_tokens == 20


def test_actor_output_is_recall() -> None:
    assert ActorOutput(text="recall(key)", recall_query="key").is_recall
    assert not ActorOutput(text="go north", action="go north").is_recall
