"""GPU check for the vLLM actor (ROADMAP T2.1). Not a test: needs a GPU and a model.

    uv run python scripts/check_vllm_actor.py configs/synthetic_vllm_check.yaml --episodes 5

Runs a few episodes with one shared engine and prints success, violation rate,
the fraction of turns whose action could not be parsed, and tokens per episode.
A high parse-failure rate means the prompt format needs work before M2 baselines.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from lcomp.actor.vllm_actor import VLLMActor, VLLMEngine
from lcomp.core.config import load_config
from lcomp.core.tokens import make_tokenizer
from lcomp.envs.synthetic.env import SyntheticEnv
from lcomp.memory.summarizer import TruncateSummarizer
from lcomp.runner.build import build_compactor, episode_seed, episode_settings
from lcomp.runner.episode import run_episode


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("config", type=Path)
    p.add_argument("--episodes", type=int, default=5)
    args = p.parse_args()

    cfg = load_config(args.config)
    if cfg.actor.kind != "vllm":
        raise SystemExit("config must use actor.kind=vllm")
    tokenizer = make_tokenizer(cfg.tokenizer)
    actor = VLLMActor(VLLMEngine(cfg.actor), tokenizer)  # load the model once

    logs = []
    for i in range(args.episodes):
        log = run_episode(
            SyntheticEnv(cfg.env),
            actor,
            build_compactor(cfg.compactor),
            TruncateSummarizer.from_config(cfg.memory.summarizer, tokenizer),
            tokenizer,
            episode_settings(cfg),
            episode_seed(cfg, i),
            episode_id=f"check-{i:03d}",
        )
        logs.append(log)
        turns = log.steps
        unparsed = sum(
            s.actor_output.action is None and not s.actor_output.is_recall for s in turns
        )
        ok = bool(log.outcome and log.outcome.success)
        print(f"episode {i}: success={ok} turns={len(turns)} unparsed={unparsed}")
        print("  last turn:", turns[-1].actor_output.text.replace("\n", " | ")[:200])

    n = len(logs)
    turns_total = sum(len(lg.steps) for lg in logs)
    unparsed_total = sum(
        s.actor_output.action is None and not s.actor_output.is_recall
        for lg in logs
        for s in lg.steps
    )
    success = sum(bool(lg.outcome and lg.outcome.success) for lg in logs) / n
    violated = sum(bool(lg.outcome and lg.outcome.constraint_violations) for lg in logs) / n
    tokens = sum(lg.ledger.actor.total_tokens for lg in logs) / n
    print(
        f"success={success:.2f} violations={violated:.2f} "
        f"unparsed_rate={unparsed_total / max(turns_total, 1):.3f} "
        f"actor_tokens/episode={tokens:.0f}"
    )


if __name__ == "__main__":
    main()
