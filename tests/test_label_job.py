"""T4.3: config-driven labeling job over a logged run."""

import json
from pathlib import Path

import pytest

from lcomp.core.config import ExperimentConfig, LabelJobConfig, load_label_job
from lcomp.credit.counterfactual import labels_from_json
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


@pytest.mark.parametrize("path", sorted(LABEL_DIR.glob("*.yaml")), ids=lambda p: p.name)
def test_label_job_files_validate(path: Path) -> None:
    load_label_job(path)
