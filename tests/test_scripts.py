"""The documented command chain, run as a user would: every CPU script, in order, at toy
scale, in an empty directory. Catches breaks between scripts that unit tests miss."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
BASE = {"master_seed": 0, "budget": 140, "max_steps": 60,
        "memory": {"summarizer": {"max_tokens": 4}}}  # fmt: skip


def _run(cwd: Path, script: str, *args: str) -> str:
    done = subprocess.run(
        [sys.executable, str(SCRIPTS / script), *args], cwd=cwd, capture_output=True, text=True
    )
    assert done.returncode == 0, f"{script} {args}\n{done.stdout}\n{done.stderr}"
    return done.stdout


def _yaml(path: Path, data: dict[str, object]) -> str:
    path.write_text(yaml.safe_dump(data))
    return str(path)


@pytest.fixture(scope="module")
def work(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """run_episodes -> label -> train_features -> run_sweep with the trained model."""
    cwd = tmp_path_factory.mktemp("work")
    exp = {**BASE, "name": "rs", "compactor": {"kind": "recursive_summary"}}
    _run(cwd, "run_episodes.py", _yaml(cwd / "exp.yaml", exp), "--episodes", "3",
         "--out", "runs/train")  # fmt: skip
    job = {"name": "j", "run_dir": "runs/train", "master_seed": 0,
           "labeling": {"k_continuations": 2, "n_alternatives": 1, "max_items_per_event": 3,
                        "events_per_episode": 2}}  # fmt: skip
    _run(cwd, "label.py", _yaml(cwd / "job.yaml", job))
    train = {"name": "t", "label_dirs": ["runs/train/labels/j"], "out_path": "runs/m.json",
             "epochs": 50}  # fmt: skip
    _run(cwd, "train_features.py", _yaml(cwd / "train.yaml", train))
    sweep = {"name": "s", "budgets": [140], "full_budget": 4000, "n_candidates": 6, "n_tasks": 3,
             "filter": {"n_full_runs": 1, "min_full_successes": 1, "max_fifo_success_rate": 1.0},
             "base": BASE,
             "compactors": [{"kind": "fifo"},
                            {"kind": "features", "model": "runs/m.json"}]}  # fmt: skip
    _run(cwd, "run_sweep.py", _yaml(cwd / "sweep.yaml", sweep), "--out", "runs/sweep")
    return cwd


def test_chain_writes_every_artifact(work: Path) -> None:
    runs = work / "runs"
    for rel in ("train/config.yaml", "train/logs/episodes.jsonl", "train/labels/j/labels.jsonl",
                "train/labels/j/agreement.json", "m.json", "m.report.json",
                "sweep/sweep.yaml", "sweep/filter/report.json",
                "sweep/cells/features-b140/logs/episodes.jsonl"):  # fmt: skip
        assert (runs / rel).stat().st_size > 0, rel
    assert json.loads((runs / "m.report.json").read_text())["n_examples"] > 0


def test_reports_on_a_finished_sweep(work: Path) -> None:
    pytest.importorskip("matplotlib")
    assert "features" in _run(work, "results_table.py", "runs/sweep")
    _run(work, "cost_report.py", "runs/sweep")
    assert "pareto.png" in _run(work, "make_figures.py")
    out = _run(work, "compare_cells.py", "runs/sweep", "features", "fifo")
    assert "success" in out
    assert "labels" in _run(work, "label_breakdown.py", "train.yaml")


def test_rerunning_the_sweep_resumes(work: Path) -> None:
    out = _run(work, "run_sweep.py", "sweep.yaml", "--out", "runs/sweep")
    assert out.count("reusing") == 4  # both filter stages and both cells


def test_failed_run_leaves_no_run_dir(work: Path) -> None:
    exp = {**BASE, "name": "bad", "compactor": {"kind": "features", "model": "missing.json"}}
    done = subprocess.run(
        [sys.executable, str(SCRIPTS / "run_episodes.py"), _yaml(work / "bad.yaml", exp),
         "--out", "runs/bad"], cwd=work, capture_output=True, text=True,
    )  # fmt: skip
    assert done.returncode != 0 and "missing.json" in done.stderr
    assert not (work / "runs" / "bad").exists()
