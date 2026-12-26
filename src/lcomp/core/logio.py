"""Read and write episode logs as JSONL: one ``EpisodeLog`` per line."""

from __future__ import annotations

import os
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TextIO

from lcomp.core.types import EpisodeLog, episode_log_from_json, episode_log_to_json


@contextmanager
def _atomic(path: Path) -> Iterator[TextIO]:
    """Write to a temp file beside ``path``, then rename it into place. Finished files
    are reused by resumed jobs, so a write cut short (a full disk) must not leave a
    truncated file under the final name."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as f:
            yield f
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def write_text_atomic(path: Path, text: str) -> None:
    with _atomic(path) as f:
        f.write(text)


def append_episode_log(path: Path, log: EpisodeLog) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(episode_log_to_json(log) + "\n")


def write_episode_logs(path: Path, logs: Iterable[EpisodeLog]) -> None:
    """Write ``logs`` to ``path``, replacing any existing file in one step."""
    with _atomic(path) as f:
        for log in logs:
            f.write(episode_log_to_json(log) + "\n")


def iter_episode_logs(path: Path) -> Iterator[EpisodeLog]:
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                yield episode_log_from_json(line)
            except Exception as e:
                raise ValueError(f"{path}:{line_no}: {e}") from e


def read_episode_logs(path: Path) -> list[EpisodeLog]:
    return list(iter_episode_logs(path))
