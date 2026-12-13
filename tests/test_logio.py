import dataclasses
from pathlib import Path

import pytest

from lcomp.core.logio import append_episode_log, read_episode_logs, write_episode_logs
from lcomp.core.types import EpisodeLog


def test_write_then_read(tmp_path: Path, episode_log: EpisodeLog) -> None:
    other = dataclasses.replace(episode_log, episode_id="ep2", seed=8)
    path = tmp_path / "logs" / "episodes.jsonl"
    write_episode_logs(path, [episode_log, other])
    assert read_episode_logs(path) == [episode_log, other]


def test_append(tmp_path: Path, episode_log: EpisodeLog) -> None:
    path = tmp_path / "episodes.jsonl"
    append_episode_log(path, episode_log)
    append_episode_log(path, episode_log)
    assert len(read_episode_logs(path)) == 2


def test_bad_line_reports_location(tmp_path: Path, episode_log: EpisodeLog) -> None:
    path = tmp_path / "episodes.jsonl"
    write_episode_logs(path, [episode_log])
    with path.open("a") as f:
        f.write('{"schema_version": 0}\n')
    with pytest.raises(ValueError, match=r"episodes.jsonl:2"):
        read_episode_logs(path)
