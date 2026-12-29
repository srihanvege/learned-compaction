"""T4.1: hindsight labels from logs (ARCHITECTURE.md §8.2, recall half)."""

import ast
import dataclasses
from pathlib import Path

import lcomp.credit.hindsight as hindsight_module
from lcomp.compactors.heuristics import FifoCompactor, MemGPTPagingCompactor
from lcomp.core.types import (
    SCHEMA_VERSION,
    Action,
    ActorOutput,
    CompactionEvent,
    Decision,
    EpisodeLog,
    Observation,
    Outcome,
    StepRecord,
)
from lcomp.credit.hindsight import HindsightLabel, hindsight_labels
from lcomp.memory.context_manager import source_id
from test_metrics import _log, _RecallsTargets


def _act(step: int) -> StepRecord:
    return StepRecord(
        step=step,
        sample_seed=step,
        context_tokens=10,
        actor_output=ActorOutput(text="wait", action="wait"),
        observation=Observation(text="ok", step=step),
    )


def _recall(step: int, *ids: str) -> StepRecord:
    return StepRecord(
        step=step,
        sample_seed=step,
        context_tokens=10,
        actor_output=ActorOutput(text="recall(x)", recall_query="x"),
        recalled_item_ids=ids,
    )


def _event(
    step: int, decisions: list[Decision], forced: tuple[Decision, ...] = ()
) -> CompactionEvent:
    return CompactionEvent(
        step=step,
        budget=10,
        items_before=tuple(d.item_id for d in decisions),
        decisions=tuple(decisions),
        forced=forced,
        tokens_before=20,
        tokens_after=10,
    )


def _episode(steps: list[StepRecord], events: list[CompactionEvent]) -> EpisodeLog:
    return EpisodeLog(
        schema_version=SCHEMA_VERSION,
        episode_id="ep",
        env_id="synthetic",
        seed=0,
        config_hash="h",
        system_prompt="sys",
        goal="goal",
        initial_observation=Observation(text="start", step=0),
        steps=steps,
        compaction_events=events,
        outcome=Outcome(success=False, reward=0.0),
    )


def test_item_recalled_after_the_event_is_positive() -> None:
    ev = _event(
        2,
        [
            Decision("ep:0:2", Action.ARCHIVE),
            Decision("ep:1:0", Action.DROP),
            Decision("ep:1:1", Action.KEEP),
        ],
    )
    log = _episode([_act(0), _act(1), _act(2), _act(3), _recall(4, "ep:0:2")], [ev])
    labels = hindsight_labels(log)
    assert [lab.item_id for lab in labels] == ["ep:0:2", "ep:1:0", "ep:1:1"]
    assert [lab.positive for lab in labels] == [True, False, False]
    assert labels[0].recalled_at_step == 4
    assert labels[1].recalled_at_step is None


def test_recall_before_the_event_does_not_count() -> None:
    ev = _event(3, [Decision("ep:0:2", Action.KEEP)])
    log = _episode([_act(0), _recall(1, "ep:0:2"), _act(2), _act(3)], [ev])
    assert [lab.positive for lab in hindsight_labels(log)] == [False]


def test_recall_in_the_event_step_counts() -> None:
    # Compaction at step t runs before the actor acts at t, so a recall at t is later.
    ev = _event(3, [Decision("ep:0:2", Action.ARCHIVE)])
    log = _episode([_act(0), _act(1), _act(2), _recall(3, "ep:0:2")], [ev])
    assert hindsight_labels(log)[0].recalled_at_step == 3


def test_derived_items_match_by_source() -> None:
    # A summary in context and an archived summary both stand for the same source item.
    ev = _event(2, [Decision("ep:0:2~sum", Action.ARCHIVE), Decision("ep:1:0", Action.KEEP)])
    log = _episode([_act(0), _act(1), _act(2), _recall(3, "ep:0:2")], [ev])
    assert [lab.positive for lab in hindsight_labels(log)] == [True, False]
    log2 = _episode([_act(0), _act(1), _act(2), _recall(3, "ep:1:0~sum")], [ev])
    assert [lab.positive for lab in hindsight_labels(log2)] == [False, True]


def test_first_later_recall_is_reported() -> None:
    ev = _event(1, [Decision("ep:0:0", Action.ARCHIVE)])
    log = _episode([_act(0), _act(1), _recall(2, "ep:0:0"), _recall(3, "ep:0:0")], [ev])
    assert hindsight_labels(log)[0].recalled_at_step == 2


def test_labels_carry_event_policy_action_and_forced_flag() -> None:
    ev0 = _event(1, [Decision("ep:0:0", Action.KEEP), Decision("ep:0:1", Action.SUMMARIZE)])
    ev1 = _event(
        2,
        [Decision("ep:0:0", Action.KEEP), Decision("ep:0:1~sum", Action.KEEP)],
        forced=(Decision("ep:0:0", Action.DROP),),
    )
    log = _episode([_act(0), _act(1), _act(2)], [ev0, ev1])
    labels = hindsight_labels(log)
    assert [(lab.event_index, lab.step, lab.item_id, lab.action, lab.forced) for lab in labels] == [
        (0, 1, "ep:0:0", Action.KEEP, False),
        (0, 1, "ep:0:1", Action.SUMMARIZE, False),
        (1, 2, "ep:0:0", Action.KEEP, True),
        (1, 2, "ep:0:1~sum", Action.KEEP, False),
    ]
    assert all(isinstance(lab, HindsightLabel) and lab.episode_id == "ep" for lab in labels)


def test_no_events_no_labels() -> None:
    assert hindsight_labels(_episode([_act(0), _recall(1, "ep:0:0")], [])) == []


def test_one_label_per_policy_decision_on_real_logs() -> None:
    for seed in range(5):
        log = _log(MemGPTPagingCompactor(0.5, stub_tokens=0), seed, _RecallsTargets())
        labels = hindsight_labels(log)
        expected = [
            (k, d.item_id) for k, ev in enumerate(log.compaction_events) for d in ev.decisions
        ]
        assert [(lab.event_index, lab.item_id) for lab in labels] == expected
        assert labels == hindsight_labels(log)  # deterministic


def test_recalls_produce_positives_on_real_logs() -> None:
    n_pos = 0
    for seed in range(10):
        log = _log(MemGPTPagingCompactor(0.5, stub_tokens=0), seed, _RecallsTargets())
        recalls = [(s.step, source_id(i)) for s in log.steps for i in s.recalled_item_ids]
        for lab in hindsight_labels(log):
            src = source_id(lab.item_id)
            later = [t for t, r in recalls if r == src and t >= lab.step]
            assert lab.positive == bool(later)
            assert lab.recalled_at_step == (min(later) if later else None)
            n_pos += lab.positive
    assert n_pos > 0


def test_fifo_without_recall_is_all_negative() -> None:
    log = _log(FifoCompactor(), 0)
    labels = hindsight_labels(log)
    assert labels and not any(lab.positive for lab in labels)


def test_labels_ignore_the_outcome() -> None:
    # The failure half of §8.2 is not implemented yet (see NOTES-daily.md); until it is,
    # the outcome must not change any label.
    log = _log(MemGPTPagingCompactor(0.5, stub_tokens=0), 1, _RecallsTargets())
    flipped = dataclasses.replace(
        log, outcome=Outcome(success=False, reward=-1.0, constraint_violations=("rule:0",))
    )
    assert hindsight_labels(log) == hindsight_labels(flipped)


def test_hindsight_never_reads_oracle_fields() -> None:
    # Hindsight labels are compared against oracle.needed_later in T4.3, so they must
    # not be derived from it.
    tree = ast.parse(Path(hindsight_module.__file__).read_text(encoding="utf-8"))
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    names |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    strings = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)}
    assert "oracle" not in names | strings
    assert not {"item_oracles", "OracleInfo"} & names
