"""Label breakdown by item category: where the counterfactual signal lands (T5.1)."""

from pathlib import Path

import pytest

from lcomp.core.config import ExperimentConfig, LabelJobConfig
from lcomp.core.logio import read_episode_logs
from lcomp.core.types import Action, ContextItem, ItemKind, OracleInfo
from lcomp.credit.counterfactual import ReturnWeights, labels_from_json
from lcomp.credit.job import run_label_job
from lcomp.credit.validation import breakdown_table, label_breakdown, label_category
from lcomp.runner.build import build_runtime
from lcomp.runner.sweep import run_tasks, write_run

CFG = ExperimentConfig.model_validate(
    {"name": "rs", "master_seed": 0, "budget": 140, "max_steps": 60,
     "compactor": {"kind": "recursive_summary"}, "memory": {"summarizer": {"max_tokens": 4}}}
)  # fmt: skip


def _item(kind: ItemKind, oracle: OracleInfo | None) -> ContextItem:
    return ContextItem("e:1:0", kind, "text", 1, 1, oracle=oracle)


@pytest.mark.parametrize(
    ("oracle", "step", "expected"),
    [
        (OracleInfo(True, 50, is_constraint=True, fact_ids=("rule:0",)), 10, "rule:needed"),
        (OracleInfo(True, 50, fact_ids=("move:key:1",)), 50, "move:needed"),
        (OracleInfo(True, 50, fact_ids=("loc:key",)), 51, "loc:used"),
        (OracleInfo(False, superseded=True, fact_ids=("loc:key",)), 10, "loc:stale"),
        (OracleInfo(False, fact_ids=("distractor:3",)), 10, "distractor:unneeded"),
        (OracleInfo(True), 10, "observation:needed"),  # no fact ids: the item kind
    ],
)
def test_category_of_labeled_items(oracle: OracleInfo, step: int, expected: str) -> None:
    assert label_category(_item(ItemKind.OBSERVATION, oracle), step) == expected


def test_items_without_oracle_fall_back_to_their_kind() -> None:
    assert label_category(_item(ItemKind.ACTOR_TURN, None), 10) == "actor_turn"


@pytest.fixture(scope="module")
def labeled(tmp_path_factory: pytest.TempPathFactory) -> Path:
    run = tmp_path_factory.mktemp("run")
    logs, timings = run_tasks(CFG, [0, 1, 2], 1, build_runtime(CFG))
    write_run(run, CFG, logs, timings)
    job = LabelJobConfig.model_validate(
        {"name": "j", "run_dir": str(run), "master_seed": 0,
         "labeling": {"k_continuations": 2, "n_alternatives": 1, "max_items_per_event": 4,
                      "events_per_episode": 2}}
    )  # fmt: skip
    return run_label_job(job, lambda _: None)


def test_breakdown_partitions_the_drop_labels(labeled: Path) -> None:
    logs = read_episode_logs(labeled.parents[1] / "logs" / "episodes.jsonl")
    labels = labels_from_json((labeled / "labels.jsonl").read_text())
    w = ReturnWeights(0.1, 0.0, CFG.budget)
    stats = label_breakdown(logs, labels, w, margin=0.05)
    drops = [lab for lab in labels if lab.action is Action.DROP]
    assert sum(s.n for s in stats) == len(drops) > 0
    assert sum(s.n_needed for s in stats) == sum(lab.value(w) < -0.05 for lab in drops)
    assert [s.category for s in stats] == sorted(s.category for s in stats)
    assert all(s.min_value <= s.mean_value for s in stats)
    table = breakdown_table(stats).splitlines()
    assert len(table) == 2 + len(stats) and table[0].startswith("| category |")
