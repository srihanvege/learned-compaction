"""T3.2 acceptance: one command regenerates every figure from runs/."""

from pathlib import Path

import pytest
import yaml

from lcomp.eval.figures import regenerate_all, regenerate_runs, sweep_dirs
from lcomp.runner.sweep import run_sweep
from tests_support_sweep import TINY_SWEEP


@pytest.fixture(scope="module")
def runs_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    runs = tmp_path_factory.mktemp("runs")
    run = runs / "2026-01-01-tiny"
    run_sweep(TINY_SWEEP, run, lambda _: None)
    dump = TINY_SWEEP.model_dump(mode="json")
    (run / "sweep.yaml").write_text(yaml.safe_dump(dump), encoding="utf-8")
    (runs / "not-a-sweep").mkdir()
    return runs


def test_finds_only_sweep_runs(runs_dir: Path) -> None:
    assert [d.name for d in sweep_dirs(runs_dir)] == ["2026-01-01-tiny"]


def test_regenerates_everything_deterministically(runs_dir: Path) -> None:
    first = regenerate_all(runs_dir)
    (files,) = first.values()
    assert {f.name for f in files} >= {"cost.md", "results.md"}
    # cost.md has wall-clock seconds; tables and plots from logs must not change
    snapshot = {f: f.read_bytes() for f in files if f.name != "cost.md"}
    regenerate_all(runs_dir)
    assert snapshot == {f: f.read_bytes() for f in snapshot}


def test_regenerates_only_the_named_runs(runs_dir: Path) -> None:
    run = runs_dir / "2026-01-01-tiny"
    done = regenerate_runs([run])
    assert list(done) == [run] and (run / "results.md").exists()
    with pytest.raises(ValueError, match="not a sweep run"):
        regenerate_runs([runs_dir / "not-a-sweep"])
