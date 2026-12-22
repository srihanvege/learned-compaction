"""Train the hand-feature compactor from labeled runs (ROADMAP T5.1)."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from lcomp.compactors.features import (
    FEATURE_NAMES,
    LogisticModel,
    check_feature_names,
    fit_logistic,
)
from lcomp.core.config import TrainFeaturesConfig, load_config
from lcomp.core.logio import read_episode_logs
from lcomp.credit.counterfactual import ReturnWeights, labels_from_json
from lcomp.credit.validation import auroc
from lcomp.runner.build import build_runtime, episode_settings
from lcomp.training.dataset import Example, drop_examples


def feature_names(cfg: TrainFeaturesConfig) -> tuple[str, ...]:
    names = FEATURE_NAMES if cfg.features is None else tuple(cfg.features)
    check_feature_names(names)
    return names


def collect_examples(cfg: TrainFeaturesConfig) -> list[Example]:
    """Examples from every label dir. An episode is (config_hash, episode_id): the same
    task under another config is another episode, but the same episode labeled in two
    dirs (a subset run listed beside its superset) is refused, not counted twice."""
    names = feature_names(cfg)
    examples: list[Example] = []
    seen: dict[tuple[str, str], Path] = {}
    for label_dir in map(Path, cfg.label_dirs):
        run_dir = label_dir.parents[1]
        config = load_config(run_dir / "config.yaml")
        rt = build_runtime(config)
        labels = labels_from_json((label_dir / "labels.jsonl").read_text(encoding="utf-8"))
        logs = read_episode_logs(run_dir / "logs" / "episodes.jsonl")
        hash_of = {log.episode_id: log.config_hash for log in logs}
        keys = sorted({(hash_of[lab.episode_id], lab.episode_id) for lab in labels})
        clash = [k for k in keys if k in seen]
        if clash:
            raise ValueError(
                f"{label_dir}: {len(clash)} episodes already labeled in {seen[clash[0]]} "
                f"(first: {clash[0][1]}); list each labeled episode once"
            )
        seen.update(dict.fromkeys(keys, label_dir))
        weights = ReturnWeights(cfg.lambda_tokens, cfg.lambda_compactor, config.budget)
        examples += drop_examples(
            logs,
            labels,
            rt.tokenizer,
            rt.summarizer,
            episode_settings(config),
            weights,
            cfg.margin,
            names,
        )
    return examples


def train_features(cfg: TrainFeaturesConfig, log: Callable[[str], None] = print) -> LogisticModel:
    examples = collect_examples(cfg)
    xs = [list(e.features) for e in examples]
    ys = [e.needed for e in examples]
    log(f"{len(examples)} examples, {sum(ys)} needed")
    names = feature_names(cfg)
    model = fit_logistic(xs, ys, l2=cfg.l2, epochs=cfg.epochs, lr=cfg.lr, feature_names=names)
    out = Path(cfg.out_path)
    model.save(out)
    report = {
        "n_examples": len(examples),
        "n_needed": sum(ys),
        "train_auroc_vs_labels": auroc([model.prob(x) for x in xs], ys),
        "weights": dict(zip(names, model.weights, strict=True)),
    }
    out.with_suffix(".report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    log(json.dumps(report, indent=1))
    return model
