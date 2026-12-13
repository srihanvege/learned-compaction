import pytest

from lcomp.core.ledger import LedgerBuilder, merge_ledgers
from lcomp.core.types import CostRecord, Ledger


def test_records_each_component_separately() -> None:
    b = LedgerBuilder()
    b.record("actor", 100, 10)
    b.record("actor", 50, 5)
    b.record("summarizer", 20, 8)
    b.add("compactor", CostRecord(calls=2, input_tokens=30))
    led = b.freeze()
    assert led.actor == CostRecord(calls=2, input_tokens=150, output_tokens=15)
    assert led.summarizer == CostRecord(calls=1, input_tokens=20, output_tokens=8)
    assert led.compactor == CostRecord(calls=2, input_tokens=30, output_tokens=0)
    assert led.total_tokens == 165 + 28 + 30


def test_freeze_is_a_snapshot() -> None:
    b = LedgerBuilder()
    first = b.freeze()
    b.record("actor", 1, 1)
    assert first == Ledger()


def test_rejects_bad_entries() -> None:
    b = LedgerBuilder()
    with pytest.raises(ValueError):
        b.record("actor", -1, 0)
    with pytest.raises(ValueError):
        b.record("critic", 1, 1)  # type: ignore[arg-type]


def test_merge_ledgers() -> None:
    a = Ledger(actor=CostRecord(1, 10, 1))
    b = Ledger(actor=CostRecord(1, 5, 2), compactor=CostRecord(1, 3, 0))
    assert merge_ledgers([a, b]) == Ledger(
        actor=CostRecord(2, 15, 3), compactor=CostRecord(1, 3, 0)
    )
    assert merge_ledgers([]) == Ledger()
