"""T4.3: config-driven labeling job over a logged run."""

import json
from pathlib import Path

import pytest

from lcomp.core.config import ExperimentConfig, LabelJobConfig, load_label_job
from lcomp.core.types import EpisodeLog
from lcomp.credit import job as job_module
from lcomp.credit.counterfactual import CounterfactualLabel, labels_from_json
from lcomp.credit.job import run_label_job
from lcomp.runner.build import build_runtime
from lcomp.runner.sweep import run_tasks, write_run

LABEL_DIR = Path(__file__).resolve().parents[1] / "configs" / "labeling"


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cfg = ExperimentConfig.model_validate(
        {"name": "fifo", "master_seed": 0, "budget": 140, "max_steps": 60,
         "compactor": {"kind": "fifo"}}
    )  # fmt: skip
    out = tmp_path_factory.mktemp("run")
    logs, timings = run_tasks(cfg, [0, 1, 2], 1, build_runtime(cfg))
    write_run(out, cfg, logs, timings)
    return out


def _job(run_dir: Path, **kw: object) -> LabelJobConfig:
    data: dict[str, object] = {
        "name": "j",
        "run_dir": str(run_dir),
        "master_seed": 1,
        "max_episodes": 2,
        "labeling": {"k_continuations": 2, "n_alternatives": 1, "max_items_per_event": 2,
                     "events_per_episode": 2},
        "lambda_tokens": [0.0, 0.5],
    }  # fmt: skip
    data.update(kw)
    return LabelJobConfig.model_validate(data)


def test_writes_labels_and_agreement(run_dir: Path) -> None:
    out = run_label_job(_job(run_dir), lambda _: None)
    labels = labels_from_json((out / "labels.jsonl").read_text())
    assert {lab.episode_id for lab in labels} == {"synthetic-00000", "synthetic-00001"}
    report = json.loads((out / "agreement.json").read_text())
    assert report["n_episodes"] == 2 and report["n_labels"] == len(labels)
    assert [a["lambda_tokens"] for a in report["agreement"]] == [0.0, 0.5]
    # 2 events x 2 episodes x (2 unmodified + 2 items x 1 alt x 2) rollouts
    assert report["n_rollouts"] == 2 * 2 * (2 + 2 * 1 * 2)
    assert report["rollout_tokens"] > 0


def test_rerun_reuses_labels(run_dir: Path) -> None:
    job = _job(run_dir, name="reuse")
    out = run_label_job(job, lambda _: None)
    first = (out / "labels.jsonl").read_bytes()
    msgs: list[str] = []
    run_label_job(job.model_copy(update={"lambda_tokens": [1.0]}), msgs.append)
    assert any("reusing" in m for m in msgs)
    assert (out / "labels.jsonl").read_bytes() == first
    report = json.loads((out / "agreement.json").read_text())
    assert [a["lambda_tokens"] for a in report["agreement"]] == [1.0]


def _labels(run_dir: Path, name: str, **kw: object) -> bytes:
    return (
        run_label_job(_job(run_dir, name=name, **kw), lambda _: None) / "labels.jsonl"
    ).read_bytes()


def test_interrupted_job_resumes_without_relabeling(
    run_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A job that dies partway keeps its finished episodes, never leaves a
    ``labels.jsonl`` that looks complete, and ends with the same bytes."""
    want = _labels(run_dir, "whole", max_episodes=3)
    real, calls = job_module.label_episode, []

    def dies_on_third(ep: EpisodeLog, *a: object) -> list[CounterfactualLabel]:
        if len(calls) == 2:
            raise OSError("No space left on device")
        calls.append(ep.episode_id)
        return real(ep, *a)

    job = _job(run_dir, name="crash", max_episodes=3)
    out = run_dir / "labels" / "crash"
    monkeypatch.setattr(job_module, "label_episode", dies_on_third)
    with pytest.raises(OSError, match="No space"):
        run_label_job(job, lambda _: None)
    assert not (out / "labels.jsonl").exists()
    partial = out / "labels.partial.jsonl"
    partial.write_bytes(partial.read_bytes()[:-40])  # the last write was cut short too

    redone: list[str] = []

    def record(ep: EpisodeLog, *a: object) -> list[CounterfactualLabel]:
        redone.append(ep.episode_id)
        return real(ep, *a)

    monkeypatch.setattr(job_module, "label_episode", record)
    run_label_job(job, lambda _: None)
    assert redone == ["synthetic-00001", "synthetic-00002"]  # 00000 was kept
    assert (out / "labels.jsonl").read_bytes() == want
    assert not partial.exists()


def test_empty_labels_file_is_relabeled_not_reused(run_dir: Path) -> None:
    """A full disk used to leave a 0-byte labels.jsonl, which a rerun then reused."""
    out = run_dir / "labels" / "empty"
    out.mkdir(parents=True)
    (out / "labels.jsonl").touch()
    assert _labels(run_dir, "empty") == _labels(run_dir, "not-empty")


def test_raising_max_episodes_labels_only_the_new_ones(run_dir: Path) -> None:
    _labels(run_dir, "grow", max_episodes=1)
    assert _labels(run_dir, "grow", max_episodes=3) == _labels(run_dir, "all", max_episodes=3)
    # Lowering it again keeps the file and reports on the first episode only.
    out = run_label_job(_job(run_dir, name="grow", max_episodes=1), lambda _: None)
    labels = labels_from_json((out / "labels.jsonl").read_text())
    report = json.loads((out / "agreement.json").read_text())
    assert len({lab.episode_id for lab in labels}) == 3
    assert report["n_labels"] == sum(lab.episode_id == "synthetic-00000" for lab in labels)


@pytest.mark.parametrize(
    "change",
    [
        {"master_seed": 2},
        {"labeling": {"k_continuations": 1, "n_alternatives": 1, "max_items_per_event": 2,
                      "events_per_episode": 2}},
        {"labeling": {"k_continuations": 2, "n_alternatives": 1, "max_items_per_event": 1,
                      "events_per_episode": 2}},
    ],
    ids=["master_seed", "k_continuations", "max_items_per_event"],
)  # fmt: skip
def test_labels_from_other_settings_are_refused(run_dir: Path, change: dict[str, object]) -> None:
    name = "stale-" + "-".join(str(v) for v in change.values() if isinstance(v, int))
    before = _labels(run_dir, name)
    with pytest.raises(ValueError, match="other settings"):
        run_label_job(_job(run_dir, name=name, **change), lambda _: None)
    assert (run_dir / "labels" / name / "labels.jsonl").read_bytes() == before


def test_workers_do_not_change_the_labels(run_dir: Path) -> None:
    out = run_label_job(_job(run_dir, name="par", max_episodes=3), lambda _: None, workers=2)
    assert (out / "labels.jsonl").read_bytes() == _labels(run_dir, "ser", max_episodes=3)


@pytest.mark.parametrize("path", sorted(LABEL_DIR.glob("*.yaml")), ids=lambda p: p.name)
def test_label_job_files_validate(path: Path) -> None:
    load_label_job(path)
