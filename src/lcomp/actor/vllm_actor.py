"""Frozen local LLM actor served by vLLM (ARCHITECTURE.md §5; ROADMAP T2.1).

``VLLMActor`` builds the ReAct prompt, asks a ``GenerationEngine`` for one turn
with the given sample seed, and parses the action. The engine is injectable, so
the whole actor runs in CPU tests with a fake engine; ``VLLMEngine`` is the real
one and imports vLLM lazily (install it on the GPU machine: ``uv pip install vllm``).

Token counts come from ``core.tokens`` with the actor's own tokenizer (rule 4).
They count the prompt text, not the chat-template wrapper around it.

Determinism caveat (§8.2): vLLM output can vary with batch composition even with a
fixed seed. Counterfactual values must come from K-sample means, never exact equality.
"""

from __future__ import annotations

from typing import Any, Protocol

from lcomp.actor.react import STOP_SEQUENCES, build_prompt, parse_turn
from lcomp.core.config import ActorConfig
from lcomp.core.tokens import Tokenizer
from lcomp.core.types import ActorOutput, ToolSpec


class GenerationEngine(Protocol):
    def generate(self, prompt: str, seed: int) -> str:
        """One completion for ``prompt`` (a single user turn), sampled with ``seed``."""
        ...


class VLLMActor:
    def __init__(self, engine: GenerationEngine, tokenizer: Tokenizer) -> None:
        self.engine = engine
        self.tokenizer = tokenizer

    def act(self, context: str, tools: list[ToolSpec], sample_seed: int) -> ActorOutput:
        prompt = build_prompt(context, tools)
        text = self.engine.generate(prompt, sample_seed)
        parsed = parse_turn(text, recall_allowed=any(t.name == "recall" for t in tools))
        return ActorOutput(
            text=text,
            action=parsed.action,
            recall_query=parsed.recall_query,
            input_tokens=self.tokenizer.count(prompt),
            output_tokens=self.tokenizer.count(text),
        )


class VLLMEngine:
    """Loads the model once; one ``LLM.chat`` call per turn.

    ``derive`` returns an engine with other sampling settings that shares the loaded
    model, e.g. the greedy summarizer engine next to the sampled actor engine.
    """

    def __init__(self, config: ActorConfig, llm: Any = None) -> None:
        if config.kind != "vllm" or config.model is None:
            raise ValueError("VLLMEngine needs actor.kind=vllm with a model")
        self.config = config
        if llm is not None:
            self._llm = llm
            return
        try:
            from vllm import LLM
        except ImportError as e:  # pragma: no cover - GPU machine only
            msg = "vLLM is not installed; on the GPU machine: uv pip install vllm"
            raise ImportError(msg) from e
        self._llm = LLM(
            model=config.model,
            max_model_len=config.max_model_len,
            gpu_memory_utilization=config.gpu_memory_utilization,
        )

    def derive(self, *, temperature: float, max_tokens: int) -> VLLMEngine:
        """Same loaded model, other sampling settings."""
        update = {"temperature": temperature, "max_tokens": max_tokens}
        return VLLMEngine(self.config.model_copy(update=update), llm=self._llm)

    def generate(self, prompt: str, seed: int) -> str:  # pragma: no cover - GPU only
        from vllm import SamplingParams

        params = SamplingParams(
            temperature=self.config.temperature,
            top_p=self.config.top_p,
            max_tokens=self.config.max_tokens,
            seed=seed,
            stop=list(STOP_SEQUENCES),
        )
        kwargs: dict[str, Any] = {"use_tqdm": False}
        if self.config.chat_template_kwargs:
            kwargs["chat_template_kwargs"] = dict(self.config.chat_template_kwargs)
        outputs = self._llm.chat([{"role": "user", "content": prompt}], params, **kwargs)
        return outputs[0].outputs[0].text
