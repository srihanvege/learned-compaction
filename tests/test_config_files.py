"""Every YAML file under configs/ must validate."""

from pathlib import Path

import pytest

from lcomp.core.config import load_config

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
CONFIG_FILES = sorted(p for p in CONFIG_DIR.glob("*.yaml"))


@pytest.mark.parametrize("path", CONFIG_FILES, ids=lambda p: p.name)
def test_config_file_validates(path: Path) -> None:
    load_config(path)


def test_there_is_at_least_one_config() -> None:
    assert CONFIG_FILES
