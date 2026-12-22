"""T5.1: examples from labels, and the config-driven training job."""

import json
from pathlib import Path

import pytest

from lcomp.compactors.features import FEATURE_NAMES, LogisticModel, item_features
from lcomp.core.config import (
    ExperimentConfig,
    LabelJobConfig,
    TrainFeaturesConfig,
    load_train_features,
)
from lcomp.core.types import Action
from lcomp.credit.counterfactual import ReturnWeights
from lcomp.credit.job import run_label_job
from lcomp.runner.build import build_runtime, episode_settings
from lcomp.runner.sweep import run_tasks, write_run
from lcomp.training.dataset import drop_examples
from lcomp.training.features_job import collect_examples, train_features

TRAIN_DIR = Path(__file__).resolve().parents[1] / "configs" / "train"
CFG = ExperimentConfig.model_validate(
    {"name": "rs", "master_seed": 0, "budget": 140, "max_steps": 60,
     "compactor": {"kind": "recursive_summary"}, "memory": {"summarizer": {"max_tokens": 4}}}
)  # fmt: skip


@pytest.fixture(scope="module")
def label_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    run = tmp_path_factory.mktemp("run")
    logs, timings = run_tasks(CFG, [0, 1, 2], 1, build_runtime(CFG))
    write_run(run, CFG, logs, timings)
    job = LabelJobConfig.model_validate(
        {"name": "j", "run_dir": str(run), "master_seed": 0,
         "labeling": {"k_continuations": 2, "n_alternatives": 1, "max_items_per_event": 3,
                      "events_per_episode": 2}}
    )  # fmt: skip
    return run_label_job(job, lambda _: None)


def test_examples_match_replayed_contexts(label_dir: Path) -> None:
    from lcomp.core.logio import read_episode_logs
    from lcomp.credit.counterfactual import labels_from_json

    run = label_dir.parents[1]
    logs = read_episode_logs(run / "logs" / "episodes.jsonl")
    labels = labels_from_json((label_dir / "labels.jsonl").read_text())
    rt = build_runtime(CFG)
    w = ReturnWeights(0.1, 0.0, CFG.budget)
    ex = drop_examples(logs, labels, rt.tokenizer, rt.summarizer, episode_settings(CFG), w, 0.05)
    drop_labels = [lab for lab in labels if lab.action is Action.DROP]
    assert len(ex) == len(drop_labels) > 0
    by_id = {log.episode_id: log for log in logs}
    for e, lab in zip(ex, drop_labels, strict=True):
        assert (e.episode_id, e.event_index, e.item_id) == (
            lab.episode_id,
            lab.event_index,
            lab.item_id,
        )
        assert e.needed == (e.value < -0.05) and e.value == lab.value(w)
        assert len(e.features) == len(FEATURE_NAMES)
        ev = by_id[e.episode_id].compaction_events[e.event_index]
        assert e.item_id in ev.items_before


def test_training_job_writes_model_and_report(label_dir: Path, tmp_path: Path) -> None:
    cfg = TrainFeaturesConfig(
        name="t", label_dirs=[str(label_dir)], out_path=str(tmp_path / "m.json"), epochs=200
    )
    model = train_features(cfg, lambda _: None)
    assert LogisticModel.load(tmp_path / "m.json") == model
    report = json.loads((tmp_path / "m.report.json").read_text())
    assert report["n_examples"] == len(collect_examples(cfg))
    assert set(report["weights"]) == set(FEATURE_NAMES)
    assert train_features(cfg, lambda _: None) == model  # deterministic


def test_training_on_a_named_feature_set(label_dir: Path, tmp_path: Path) -> None:
    names = ["goal_overlap_idf", "rule_like", "bias"]
    cfg = TrainFeaturesConfig(
        name="t", label_dirs=[str(label_dir)], out_path=str(tmp_path / "m.json"),
        features=names, epochs=50,
    )  # fmt: skip
    model = train_features(cfg, lambda _: None)
    assert model.feature_names == tuple(names) and len(model.weights) == 3
    assert all(len(e.features) == 3 for e in collect_examples(cfg))
    report = json.loads((tmp_path / "m.report.json").read_text())
    assert list(report["weights"]) == names
    with pytest.raises(ValueError, match="unknown feature"):
        collect_examples(cfg.model_copy(update={"features": ["nope"]}))


def test_overlapping_label_dirs_are_refused(label_dir: Path, tmp_path: Path) -> None:
    """A run labeled twice (e.g. a subset run listed beside its superset) would count
    its episodes twice. Episodes are keyed by (config_hash, episode_id)."""
    cfg = TrainFeaturesConfig(
        name="t", label_dirs=[str(label_dir), str(label_dir)], out_path=str(tmp_path / "m.json")
    )
    with pytest.raises(ValueError, match="already labeled"):
        collect_examples(cfg)


def test_same_tasks_under_another_config_are_not_duplicates(
    label_dir: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    other = CFG.model_copy(update={"budget": 150})
    run = tmp_path_factory.mktemp("run150")
    logs, timings = run_tasks(other, [0, 1], 1, build_runtime(other))
    write_run(run, other, logs, timings)
    job = LabelJobConfig.model_validate(
        {"name": "j", "run_dir": str(run), "master_seed": 0,
         "labeling": {"k_continuations": 1, "n_alternatives": 1, "max_items_per_event": 2,
                      "events_per_episode": 1}}
    )  # fmt: skip
    other_dir = run_label_job(job, lambda _: None)
    cfg = TrainFeaturesConfig(
        name="t", label_dirs=[str(label_dir), str(other_dir)], out_path="unused.json"
    )
    ids = {e.episode_id for e in collect_examples(cfg)}
    assert {log.episode_id for log in logs} <= ids  # same episode ids, different runs


def test_feature_rows_cover_unpinned_items_only() -> None:
    assert item_features([], "goal", 10) == []


@pytest.mark.parametrize("path", sorted(TRAIN_DIR.glob("*.yaml")), ids=lambda p: p.name)
def test_train_configs_validate(path: Path) -> None:
    load_train_features(path)
