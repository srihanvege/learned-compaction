"""VLLMActor on CPU with a fake engine (ROADMAP T2.1). No GPU, no model."""

import pytest
from pydantic import ValidationError

from lcomp.actor.base import Actor
from lcomp.actor.react import build_prompt
from lcomp.actor.vllm_actor import VLLMActor
from lcomp.compactors.oracle import OracleCompactor
from lcomp.core.config import (
    DEFAULT_SYSTEM_PROMPT,
    ActorConfig,
    ExperimentConfig,
    SyntheticEnvConfig,
)
from lcomp.core.tokens import RegexTokenizer
from lcomp.envs.synthetic.env import SyntheticEnv
from lcomp.memory.summarizer import TruncateSummarizer
from lcomp.runner.episode import RECALL_TOOL, EpisodeSettings, run_episode

TOK = RegexTokenizer()


class _FakeEngine:
    def __init__(self, replies: list[str]) -> None:
        self.replies = replies
        self.calls: list[tuple[str, int]] = []

    def generate(self, prompt: str, seed: int) -> str:
        self.calls.append((prompt, seed))
        return self.replies[(len(self.calls) - 1) % len(self.replies)]


def test_conforms_to_actor_protocol() -> None:
    assert isinstance(VLLMActor(_FakeEngine(["x"]), TOK), Actor)


def test_act_builds_prompt_passes_seed_and_parses() -> None:
    engine = _FakeEngine(["Thought: the key is in the attic.\nAction: go attic"])
    out = VLLMActor(engine, TOK).act("CTX", [], sample_seed=42)
    assert engine.calls == [(build_prompt("CTX", []), 42)]
    assert out.action == "go attic" and not out.is_recall
    assert out.input_tokens == TOK.count(build_prompt("CTX", []))
    assert out.output_tokens == TOK.count(out.text)


def test_recall_parsed_only_when_tool_offered() -> None:
    engine = _FakeEngine(["Action: recall(key)"])
    assert VLLMActor(engine, TOK).act("CTX", [RECALL_TOOL], 0).recall_query == "key"
    assert VLLMActor(engine, TOK).act("CTX", [], 0).action == "recall(key)"


def test_episode_runs_with_fake_engine() -> None:
    """Waits through the briefing, then declares done: a full loop through the runner."""
    cfg = SyntheticEnvConfig()
    replies = ["Thought: listen.\nAction: wait"] * (cfg.briefing_length + 1)
    replies.append("Action: done")
    log = run_episode(
        SyntheticEnv(cfg),
        VLLMActor(_FakeEngine(replies), TOK),
        OracleCompactor(),
        TruncateSummarizer(TOK, 4, "v"),
        TOK,
        EpisodeSettings(400, 60, 6, 2, DEFAULT_SYSTEM_PROMPT, "h"),
        seed=0,
    )
    assert log.steps[-1].done and log.outcome is not None and not log.outcome.success
    assert len({s.sample_seed for s in log.steps}) == len(log.steps)  # fresh seed per turn


def test_vllm_config_validation() -> None:
    with pytest.raises(ValidationError):
        ActorConfig(kind="vllm")  # no model
    base = {"name": "x", "master_seed": 0, "budget": 100}
    actor = {"kind": "vllm", "model": "Qwen/Qwen3-8B"}
    with pytest.raises(ValidationError, match="tokenizer"):
        ExperimentConfig.model_validate({**base, "actor": actor})
    ok = ExperimentConfig.model_validate(
        {**base, "actor": actor, "tokenizer": {"kind": "hf", "name": "Qwen/Qwen3-8B"}}
    )
    assert ok.actor.model == "Qwen/Qwen3-8B"
