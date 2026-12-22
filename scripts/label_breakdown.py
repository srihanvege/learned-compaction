"""Break a training config's labels down by item category (oracle-side diagnostic).

    uv run python scripts/label_breakdown.py configs/train/features_mock.yaml

For each label dir, groups the DROP labels by what the item is (rule, a target's
final location fact, a stale one, a distractor, an actor turn, ...) under the
config's return weights and margin. Writes ``<label_dir>/breakdown.md``. Synthetic
env only: it reads oracle fields, which no compactor may do (CLAUDE.md rule 6).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from lcomp.core.config import load_config, load_train_features
from lcomp.core.logio import read_episode_logs
from lcomp.credit.counterfactual import ReturnWeights, labels_from_json
from lcomp.credit.validation import breakdown_table, label_breakdown


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("train_config", type=Path)
    args = p.parse_args()
    cfg = load_train_features(args.train_config)
    for label_dir in map(Path, cfg.label_dirs):
        run_dir = label_dir.parents[1]
        config = load_config(run_dir / "config.yaml")
        logs = read_episode_logs(run_dir / "logs" / "episodes.jsonl")
        labels = labels_from_json((label_dir / "labels.jsonl").read_text(encoding="utf-8"))
        weights = ReturnWeights(cfg.lambda_tokens, cfg.lambda_compactor, config.budget)
        table = breakdown_table(label_breakdown(logs, labels, weights, cfg.margin))
        (label_dir / "breakdown.md").write_text(table, encoding="utf-8")
        print(f"{label_dir} (policy: {config.compactor.kind}, budget {config.budget})")
        print(table)


if __name__ == "__main__":
    main()
