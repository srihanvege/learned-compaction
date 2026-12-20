"""Run a ``LabelJobConfig``: counterfactual labels plus their oracle agreement.

Writes under ``<run_dir>/labels/<job name>/``:

    labels.jsonl      one CounterfactualLabel per line (raw continuation results)
    agreement.json    oracle agreement at every lambda_tokens, plus job compute

An existing ``labels.jsonl`` is read back instead of relabeled, so agreement can
be recomputed at new λs for free.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from lcomp.core.config import LabelJobConfig, load_config
from lcomp.core.logio import read_episode_logs
from lcomp.credit.counterfactual import (
    CounterfactualLabel,
    ReturnWeights,
    label_episode,
    labels_from_json,
    labels_to_json,
)
from lcomp.credit.validation import oracle_agreement
from lcomp.runner.build import branch_components


def run_label_job(job: LabelJobConfig, log: Callable[[str], None] = print) -> Path:
    run_dir = Path(job.run_dir)
    config = load_config(run_dir / "config.yaml")
    logs = read_episode_logs(run_dir / "logs" / "episodes.jsonl")
    if job.max_episodes is not None:
        logs = logs[: job.max_episodes]
    out = run_dir / "labels" / job.name
    out.mkdir(parents=True, exist_ok=True)
    path = out / "labels.jsonl"

    if path.exists():
        labels = labels_from_json(path.read_text(encoding="utf-8"))
        log(f"reusing {len(labels)} labels from {path}")
    else:
        components = branch_components(config)
        labels: list[CounterfactualLabel] = []
        for i, ep in enumerate(logs):
            labels += label_episode(ep, job.labeling, components, job.master_seed)
            log(f"[{i + 1}/{len(logs)}] {ep.episode_id}: {len(labels)} labels so far")
        path.write_text(labels_to_json(labels), encoding="utf-8")

    # Every label of an event shares one unmodified arm: count it once per event.
    unmodified = {(lab.episode_id, lab.event_index): lab.unmodified for lab in labels}
    rollouts = [r for arm in unmodified.values() for r in arm]
    rollouts += [r for lab in labels for r in lab.modified]
    report = {
        "n_episodes": len(logs),
        "n_labels": len(labels),
        "n_rollouts": len(rollouts),
        "rollout_tokens": sum(r.total_tokens for r in rollouts),
        "agreement": [
            {
                "lambda_tokens": lam,
                "lambda_compactor": job.lambda_compactor,
                **oracle_agreement(
                    logs,
                    labels,
                    ReturnWeights(lam, job.lambda_compactor, config.budget),
                ).to_dict(),
            }
            for lam in job.lambda_tokens
        ],
    }
    (out / "agreement.json").write_text(json.dumps(report, indent=1, sort_keys=True), "utf-8")
    return out
