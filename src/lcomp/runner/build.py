"""Build every episode component from an ``ExperimentConfig`` (CLAUDE.md rule 7).

``build_runtime`` makes the parts that persist across episodes once per experiment:
tokenizer, actor, summarizer (with its cache). For a vLLM actor the model loads
once and the LLM summarizer shares it through a greedy derived engine. Env,
compactor, and archive are fresh per episode.

Seeds: episode ``i`` of an experiment uses env seed
``derive_seed(master_seed, "env", i)``; actor seeds derive from that and the
repeat-run index.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path

from lcomp.actor.base import Actor
from lcomp.actor.mock import MockActor
from lcomp.compactors.base import Compactor
from lcomp.compactors.features import FeatureCompactor, LogisticModel
from lcomp.compactors.heuristics import (
    FifoCompactor,
    FullCompactor,
    MemGPTPagingCompactor,
    RecursiveSummaryCompactor,
)
from lcomp.compactors.oracle import OracleCompactor
from lcomp.compactors.prompted import GenerationEngine, PromptedCompactor
from lcomp.core.config import ActorConfig, CompactorConfig, ExperimentConfig, config_hash
from lcomp.core.seeding import derive_seed
from lcomp.core.tokens import Tokenizer, make_tokenizer
from lcomp.core.types import EpisodeLog
from lcomp.credit.branching import BranchComponents
from lcomp.envs.synthetic.env import SyntheticEnv
from lcomp.memory.archive import make_archive, stub_size
from lcomp.memory.summarizer import Summarizer, make_summarizer
from lcomp.runner.episode import EpisodeSettings, run_episode


def build_compactor(
    config: CompactorConfig,
    summary_max_tokens: int,
    stub_tokens: int,
    engine: GenerationEngine | None = None,
    tokenizer: Tokenizer | None = None,
) -> Compactor:
    """``summary_max_tokens`` and ``stub_tokens`` are what a summary and an archive stub
    cost in the actor's context. ``engine`` and ``tokenizer`` are the compactor model's,
    for ``prompted`` only."""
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
            return MemGPTPagingCompactor(config.target_fraction, stub_tokens)
        case "prompted":
            if engine is None or tokenizer is None:
                raise ValueError("prompted compactor needs its engine and tokenizer")
            return PromptedCompactor(engine, tokenizer, config.item_max_tokens)
        case "features":
            assert config.model is not None  # enforced by CompactorConfig
            model = LogisticModel.load(Path(config.model))
            return FeatureCompactor(model, config.target_fraction)
    raise ValueError(config.kind)


def configured_compactor(config: ExperimentConfig, runtime: Runtime) -> Compactor:
    return build_compactor(
        config.compactor,
        config.memory.summarizer.max_tokens,
        stub_size(runtime.tokenizer, config.memory.archive.stub_title_tokens),
        runtime.compactor_engine,
        runtime.compactor_tokenizer,
    )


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
    compactor_engine: GenerationEngine | None = None
    compactor_tokenizer: Tokenizer | None = None


def _compactor_engine(config: CompactorConfig) -> GenerationEngine:
    from lcomp.actor.vllm_actor import VLLMEngine
    from lcomp.core.config import ActorConfig

    served = ActorConfig(  # VLLMEngine's serving config; greedy, fixed output cap
        kind="vllm",
        model=config.model,
        temperature=0.0,
        max_tokens=config.max_tokens,
        gpu_memory_utilization=config.gpu_memory_utilization,
    )
    return VLLMEngine(served)


def build_runtime(config: ExperimentConfig, shared: Runtime | None = None) -> Runtime:
    """``shared`` reuses another runtime's tokenizer, actor and summarizer, which must
    come from the same tokenizer/actor/memory config (as in a sweep); only the
    compactor's own model is built."""
    if shared is not None:
        return _with_compactor(config, shared.tokenizer, shared.actor, shared.summarizer)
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
    return _with_compactor(config, tokenizer, actor, summarizer)


def _with_compactor(
    config: ExperimentConfig, tokenizer: Tokenizer, actor: Actor, summarizer: Summarizer
) -> Runtime:
    if config.compactor.kind == "prompted":
        assert config.compactor.tokenizer is not None  # enforced by CompactorConfig
        return Runtime(
            tokenizer,
            actor,
            summarizer,
            compactor_engine=_compactor_engine(config.compactor),
            compactor_tokenizer=make_tokenizer(config.compactor.tokenizer),
        )
    return Runtime(tokenizer, actor, summarizer)


def branch_components(config: ExperimentConfig, runtime: Runtime | None = None) -> BranchComponents:
    """What ``credit.branching`` needs to continue episodes logged under ``config``."""
    rt = runtime or build_runtime(config)
    return BranchComponents(
        make_env=lambda: SyntheticEnv(config.env),
        actor=rt.actor,
        compactor=configured_compactor(config, rt),
        summarizer=rt.summarizer,
        tokenizer=rt.tokenizer,
        settings=episode_settings(config),
    )


def episode_id(config: ExperimentConfig, index: int, run: int = 0) -> str:
    return f"{config.env.kind}-{index:05d}" + (f"-r{run}" if run else "")


def run_configured_episode(
    config: ExperimentConfig,
    index: int,
    runtime: Runtime | None = None,
    run: int = 0,
    compactor: Compactor | None = None,
) -> EpisodeLog:
    """Episode ``index`` of the experiment. Pass ``runtime`` to reuse a loaded model.

    ``run`` repeats task ``index`` (same env seed) with fresh actor sample seeds.
    ``compactor`` replaces the configured one (e.g. wrapped in ``KeepMovesCompactor``);
    ``config_hash`` does not see it, so give such runs their own directory.
    """
    rt = runtime or build_runtime(config)
    return run_episode(
        env=SyntheticEnv(config.env),
        actor=rt.actor,
        compactor=compactor or configured_compactor(config, rt),
        summarizer=rt.summarizer,
        tokenizer=rt.tokenizer,
        settings=episode_settings(config),
        seed=episode_seed(config, index),
        episode_id=episode_id(config, index, run),
        run=run,
    )
