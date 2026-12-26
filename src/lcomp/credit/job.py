"""Run a ``LabelJobConfig``: counterfactual labels plus their oracle agreement.

Writes under ``<run_dir>/labels/<job name>/``:

    labels.partial.jsonl  finished episodes, while the job runs
    labels.jsonl          one CounterfactualLabel per line (raw continuation results);
                          exists only once every requested episode is labeled
    agreement.json        oracle agreement at every lambda_tokens, plus job compute

Labels are saved after each episode, so an interrupted job resumes where it
stopped. Finished labels are read back instead of relabeled, so agreement can be
recomputed at new λs for free. An episode counts as finished only if its labels
are exactly the ones this job would sample (``planned_labels``); labels sampled
under other settings are refused, never mixed in or overwritten.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from lcomp.core.config import ExperimentConfig, LabelingConfig, LabelJobConfig, load_config
from lcomp.core.logio import read_episode_logs, write_text_atomic
from lcomp.core.types import EpisodeLog
from lcomp.credit.branching import BranchComponents
from lcomp.credit.counterfactual import (
    CounterfactualLabel,
    ReturnWeights,
    label_episode,
    label_key,
    labels_from_json,
    labels_to_json,
    planned_labels,
)
from lcomp.credit.validation import oracle_agreement
from lcomp.runner.build import branch_components

Labels = list[CounterfactualLabel]


def run_label_job(
    job: LabelJobConfig, log: Callable[[str], None] = print, workers: int = 1
) -> Path:
    """``workers`` processes label episodes in parallel (mock actor only). It changes
    the wall-clock time, never the labels: every seed derives from the episode."""
    run_dir = Path(job.run_dir)
    config = load_config(run_dir / "config.yaml")
    all_logs = read_episode_logs(run_dir / "logs" / "episodes.jsonl")
    logs = all_logs if job.max_episodes is None else all_logs[: job.max_episodes]
    out = run_dir / "labels" / job.name
    out.mkdir(parents=True, exist_ok=True)
    path, partial = out / "labels.jsonl", out / "labels.partial.jsonl"

    done: dict[str, Labels] = {}
    for p in (path, partial):
        if p.exists():
            done.update(_finished(p, all_logs, job))
    if done:
        log(f"reusing {sum(map(len, done.values()))} labels of {len(done)} episodes from {out}")
    pending = [ep for ep in logs if ep.episode_id not in done]
    if pending:
        write_text_atomic(partial, "".join(labels_to_json(labs) for labs in done.values()))
        with partial.open("a", encoding="utf-8") as f:
            for i, (ep, labs) in enumerate(_label_all(pending, config, job, workers)):
                f.write(labels_to_json(labs))
                f.flush()
                os.fsync(f.fileno())
                done[ep.episode_id] = labs
                log(f"[{i + 1}/{len(pending)}] {ep.episode_id}: {len(labs)} labels")
        partial.replace(path)

    labels = [lab for ep in logs for lab in done[ep.episode_id]]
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
    write_text_atomic(out / "agreement.json", json.dumps(report, indent=1, sort_keys=True))
    return out


# --------------------------------------------------------------------------- resuming


def _finished(path: Path, logs: Sequence[EpisodeLog], job: LabelJobConfig) -> dict[str, Labels]:
    """Fully labeled episodes in ``path``, in log order. An episode whose labels stop
    partway (a write cut short) is left out, to be labeled again."""
    text = path.read_text(encoding="utf-8")
    text = text[: text.rfind("\n") + 1]  # every label ends its line: drop a cut-off one
    found: dict[str, Labels] = {}
    for lab in labels_from_json(text):
        found.setdefault(lab.episode_id, []).append(lab)

    out: dict[str, Labels] = {}
    for ep in logs:
        labs = found.pop(ep.episode_id, None)
        if labs is None:
            continue
        plan = planned_labels(ep, job.labeling, job.master_seed)
        same_k = all(
            len(arm) == job.labeling.k_continuations
            for lab in labs
            for arm in (lab.modified, lab.unmodified)
        )
        if not same_k or [label_key(lab) for lab in labs] != plan[: len(labs)]:
            raise ValueError(
                f"{path}: {ep.episode_id} was labeled under other settings (master_seed, "
                "labeling, or the run's logs changed); use a new job name, or move that file aside"
            )
        if len(labs) == len(plan):
            out[ep.episode_id] = labs
    if found:
        raise ValueError(f"{path}: labels for episodes the run does not have: {sorted(found)[:3]}")
    return out


# --------------------------------------------------------------------------- running


def _label_all(
    logs: Sequence[EpisodeLog], config: ExperimentConfig, job: LabelJobConfig, workers: int
) -> Iterator[tuple[EpisodeLog, Labels]]:
    """Each episode with its labels, in log order whatever ``workers`` is."""
    if workers < 1:
        raise ValueError("workers must be positive")
    if workers == 1:
        components = branch_components(config)
        for ep in logs:
            yield ep, label_episode(ep, job.labeling, components, job.master_seed)
        return
    if config.actor.kind != "mock":
        raise ValueError("workers > 1 needs the mock actor: each process would load the model")
    pool = ProcessPoolExecutor(
        workers,
        mp_context=get_context("spawn"),
        initializer=_init_worker,
        initargs=(config, job.labeling, job.master_seed),
    )
    try:
        yield from zip(logs, pool.map(_label_in_worker, logs), strict=True)
    finally:
        pool.shutdown(cancel_futures=True)


_worker: tuple[LabelingConfig, BranchComponents, int] | None = None


def _init_worker(config: ExperimentConfig, labeling: LabelingConfig, master_seed: int) -> None:
    global _worker
    _worker = (labeling, branch_components(config), master_seed)


def _label_in_worker(ep: EpisodeLog) -> Labels:
    assert _worker is not None  # set by _init_worker
    labeling, components, master_seed = _worker
    return label_episode(ep, labeling, components, master_seed)
