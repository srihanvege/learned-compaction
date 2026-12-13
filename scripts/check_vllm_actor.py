"""GPU check for the vLLM actor and LLM summarizer (ROADMAP T2.1-T2.2). Not a test:
needs a GPU and a model.

    uv run python scripts/check_vllm_actor.py configs/synthetic_vllm_check.yaml --episodes 5

Runs a few episodes with one loaded model and prints success, violation rate, the
fraction of turns whose action could not be parsed, and tokens per episode.
A high parse-failure rate means the prompt format needs work before M2 baselines.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from lcomp.core.config import load_config
from lcomp.core.types import StepRecord
from lcomp.runner.build import build_runtime, run_configured_episode


def _unparsed(step: StepRecord) -> bool:
    return step.actor_output.action is None and not step.actor_output.is_recall


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("config", type=Path)
    p.add_argument("--episodes", type=int, default=5)
    args = p.parse_args()

    cfg = load_config(args.config)
    if cfg.actor.kind != "vllm":
        raise SystemExit("config must use actor.kind=vllm")
    runtime = build_runtime(cfg)  # loads the model once

    logs = []
    for i in range(args.episodes):
        log = run_configured_episode(cfg, i, runtime)
        logs.append(log)
        ok = bool(log.outcome and log.outcome.success)
        unparsed = sum(_unparsed(s) for s in log.steps)
        print(f"episode {i}: success={ok} turns={len(log.steps)} unparsed={unparsed}")
        print("  last turn:", log.steps[-1].actor_output.text.replace("\n", " | ")[:200])

    n = len(logs)
    turns = [s for lg in logs for s in lg.steps]
    success = sum(bool(lg.outcome and lg.outcome.success) for lg in logs) / n
    violated = sum(bool(lg.outcome and lg.outcome.constraint_violations) for lg in logs) / n
    tokens = sum(lg.ledger.total_tokens for lg in logs) / n
    print(
        f"success={success:.2f} violations={violated:.2f} "
        f"unparsed_rate={sum(map(_unparsed, turns)) / max(len(turns), 1):.3f} "
        f"total_tokens/episode={tokens:.0f}"
    )


if __name__ == "__main__":
    main()
