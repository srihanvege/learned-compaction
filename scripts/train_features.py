"""Fit the hand-feature compactor on counterfactual labels (ROADMAP T5.1).

    uv run python scripts/train_features.py configs/train/features_mock.yaml

Writes the model JSON and <model>.report.json (train AUROC, weights).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from lcomp.core.config import load_train_features
from lcomp.training.features_job import train_features


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("config", type=Path)
    train_features(load_train_features(p.parse_args().config))


if __name__ == "__main__":
    main()
