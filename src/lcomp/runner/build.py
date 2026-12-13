"""Build every episode component from an ``ExperimentConfig`` (CLAUDE.md rule 7).

``build_runtime`` makes the parts that persist across episodes once per experiment:
tokenizer, actor, summarizer (with its cache). For a vLLM actor the model loads
once and the LLM summarizer shares it through a greedy derived engine. Env,
compactor, and archive are fresh per episode.

Seeds: episode ``i`` of an experiment uses env seed
``derive_seed(master_seed, "env", i)``; actor seeds derive from that.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

from lcomp.actor.base import Actor
from lcomp.actor.mock import MockActor
from lcomp.compactors.base import Compactor
from lcomp.compactors.heuristics import (
    FifoCompactor,
    FullCompactor,
    MemGPTPagingCompactor,
    RecursiveSummaryCompactor,
)
from lcomp.compactors.oracle import OracleCompactor
from lcomp.core.config import ActorConfig, CompactorConfig, ExperimentConfig, config_hash
from lcomp.core.seeding import derive_seed
from lcomp.core.tokens import Tokenizer, make_tokenizer
from lcomp.core.types import EpisodeLog
from lcomp.envs.synthetic.env import SyntheticEnv
from lcomp.memory.archive import make_archive
from lcomp.memory.summarizer import Summarizer, make_summarizer
from lcomp.runner.episode import EpisodeSettings, run_episode


def build_compactor(config: CompactorConfig, summary_max_tokens: int) -> Compactor:
    match config.kind:
        case "full":
            return FullCompactor()
        case "fifo":
            return FifoCompactor()
        case "oracle":
            return OracleCompactor()
        case "recursive_summary":
            return RecursiveSummaryCompactor(summary_max_tokens, config.target_fraction)
        case "memgpt_paging":
            return MemGPTPagingCompactor(config.target_fraction)
    raise ValueError(config.kind)


def build_actor(config: ActorConfig, tokenizer: Tokenizer) -> Actor:
    match config.kind:
        case "mock":
            return MockActor(tokenizer)
        case "vllm":
            from lcomp.actor.vllm_actor import VLLMActor, VLLMEngine

            return VLLMActor(VLLMEngine(config), tokenizer)
    raise ValueError(config.kind)


def episode_settings(config: ExperimentConfig) -> EpisodeSettings:
    return EpisodeSettings(
        budget=config.budget,
        max_steps=config.max_steps,
        stub_title_tokens=config.memory.archive.stub_title_tokens,
        recall_top_k=config.memory.archive.top_k,
        system_prompt=config.system_prompt,
        config_hash=config_hash(config),
        make_archive=partial(make_archive, config.memory.archive),
    )


def episode_seed(config: ExperimentConfig, index: int) -> int:
    return derive_seed(config.master_seed, "env", index)


@dataclass(frozen=True)
class Runtime:
    tokenizer: Tokenizer
    actor: Actor
    summarizer: Summarizer


def build_runtime(config: ExperimentConfig) -> Runtime:
    tokenizer = make_tokenizer(config.tokenizer)
    summarizer_cfg = config.memory.summarizer
    if config.actor.kind == "vllm":
        from lcomp.actor.vllm_actor import VLLMActor, VLLMEngine

        engine = VLLMEngine(config.actor)
        actor: Actor = VLLMActor(engine, tokenizer)
        summary_engine = engine.derive(temperature=0.0, max_tokens=summarizer_cfg.max_tokens)
        summarizer = make_summarizer(summarizer_cfg, tokenizer, summary_engine)
    else:
        actor = build_actor(config.actor, tokenizer)
        summarizer = make_summarizer(summarizer_cfg, tokenizer)
    return Runtime(tokenizer, actor, summarizer)


def run_configured_episode(
    config: ExperimentConfig, index: int, runtime: Runtime | None = None
) -> EpisodeLog:
    """Episode ``index`` of the experiment. Pass ``runtime`` to reuse a loaded model."""
    rt = runtime or build_runtime(config)
    return run_episode(
        env=SyntheticEnv(config.env),
        actor=rt.actor,
        compactor=build_compactor(config.compactor, config.memory.summarizer.max_tokens),
        summarizer=rt.summarizer,
        tokenizer=rt.tokenizer,
        settings=episode_settings(config),
        seed=episode_seed(config, index),
        episode_id=f"{config.env.kind}-{index:05d}",
    )
