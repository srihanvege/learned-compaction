import json

import pytest

from lcomp.core.types import (
    EpisodeLog,
    SchemaVersionError,
    episode_log_from_json,
    episode_log_to_json,
)


def test_round_trip_is_equal(episode_log: EpisodeLog) -> None:
    restored = episode_log_from_json(episode_log_to_json(episode_log))
    assert restored == episode_log


def test_round_trip_preserves_nested_types(episode_log: EpisodeLog) -> None:
    restored = episode_log_from_json(episode_log_to_json(episode_log))
    assert type(restored.steps[0].observation.oracle.fact_ids) is tuple
    assert type(restored.compaction_events[0].decisions) is tuple
    assert restored.compaction_events[0].decisions[1].action.value == "archive"


def test_json_is_deterministic(episode_log: EpisodeLog) -> None:
    assert episode_log_to_json(episode_log) == episode_log_to_json(episode_log)
    assert "\n" not in episode_log_to_json(episode_log)  # one JSONL line


def test_schema_version_mismatch_raises(episode_log: EpisodeLog) -> None:
    data = json.loads(episode_log_to_json(episode_log))
    data["schema_version"] = 999
    with pytest.raises(SchemaVersionError):
        episode_log_from_json(json.dumps(data))


def test_missing_schema_version_raises(episode_log: EpisodeLog) -> None:
    data = json.loads(episode_log_to_json(episode_log))
    del data["schema_version"]
    with pytest.raises(SchemaVersionError):
        episode_log_from_json(json.dumps(data))
