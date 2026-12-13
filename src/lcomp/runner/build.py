"""Build every episode component from an ``ExperimentConfig`` (CLAUDE.md rule 7).

Seeds: episode ``i`` of an experiment uses env seed
``derive_seed(master_seed, "env", i)``; actor seeds derive from that.
"""

from __future__ import annotations

from functools import partial

from lcomp.actor.base import Actor
from lcomp.actor.mock import MockActor
from lcomp.compactors.base import Compactor
from lcomp.compactors.heuristics import FifoCompactor, FullCompactor
from lcomp.compactors.oracle import OracleCompactor
from lcomp.core.config import ActorConfig, CompactorConfig, ExperimentConfig, config_hash
from lcomp.core.seeding import derive_seed
from lcomp.core.tokens import Tokenizer, make_tokenizer
from lcomp.core.types import EpisodeLog
from lcomp.envs.synthetic.env import SyntheticEnv
from lcomp.memory.archive import make_archive
from lcomp.memory.summarizer import TruncateSummarizer
from lcomp.runner.episode import EpisodeSettings, run_episode


def build_compactor(config: CompactorConfig) -> Compactor:
    match config.kind:
        case "full":
            return FullCompactor()
        case "fifo":
            return FifoCompactor()
        case "oracle":
            return OracleCompactor()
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


def run_configured_episode(config: ExperimentConfig, index: int) -> EpisodeLog:
    """Episode ``index`` of the experiment, with fresh components (no shared state)."""
    tokenizer = make_tokenizer(config.tokenizer)
    seed = episode_seed(config, index)
    return run_episode(
        env=SyntheticEnv(config.env),
        actor=build_actor(config.actor, tokenizer),
        compactor=build_compactor(config.compactor),
        summarizer=TruncateSummarizer.from_config(config.memory.summarizer, tokenizer),
        tokenizer=tokenizer,
        settings=episode_settings(config),
        seed=seed,
        episode_id=f"{config.env.kind}-{index:05d}",
    )
