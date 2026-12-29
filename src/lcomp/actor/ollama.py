"""A frozen actor served by a local Ollama server, for pilots on laptops and small GPUs.

``OllamaEngine`` is a ``GenerationEngine``, so ``VLLMActor`` supplies the ReAct prompt and
the parsing. It uses the standard library only; ``post`` is injectable for CPU tests.

Sampling settings are always sent in full: a model packaged for Ollama carries its own
defaults (qwen3.5 ships presence_penalty 1.5), which would otherwise apply silently.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from lcomp.actor.base import Actor
from lcomp.actor.react import STOP_SEQUENCES
from lcomp.core.types import ActorOutput, ToolSpec

Post = Callable[[str, dict[str, Any]], dict[str, Any]]

_SEED_MASK = (1 << 31) - 1  # llama.cpp seeds are 32-bit; ours are 63-bit
_MAX_TRIES = 4


class OllamaConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str
    think: bool = False
    temperature: float = Field(default=0.7, ge=0.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    max_tokens: int = Field(default=128, gt=0)  # per actor turn
    keep_alive: str = "10m"
    timeout_s: float = Field(default=900.0, gt=0.0)
    retry_wait_s: float = Field(default=20.0, ge=0.0)


@dataclass(frozen=True)
class OllamaCall:
    seconds: float
    prompt_tokens: int  # the model's own tokens, chat template included
    output_tokens: int
    stop_reason: str
    text: str


def http_post(timeout_s: float) -> Post:
    def post(url: str, body: dict[str, Any]) -> dict[str, Any]:
        data, headers = json.dumps(body).encode(), {"Content-Type": "application/json"}
        with urllib.request.urlopen(
            urllib.request.Request(url, data, headers), timeout=timeout_s
        ) as r:
            return json.load(r)  # type: ignore[no-any-return]

    return post


class OllamaEngine:
    def __init__(
        self,
        config: OllamaConfig,
        num_ctx: int,
        url: str = "http://127.0.0.1:11434",
        post: Post | None = None,
    ) -> None:
        self.config, self.num_ctx, self.url = config, num_ctx, url
        self.calls: list[OllamaCall] = []
        self._post = post or http_post(config.timeout_s)

    def generate(self, prompt: str, seed: int) -> str:
        c = self.config
        body = {
            "model": c.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "think": c.think,
            "truncate": False,  # fail instead of silently cutting the prompt
            "keep_alive": c.keep_alive,
            "options": {
                "temperature": c.temperature,
                "top_p": c.top_p,
                "top_k": 0,
                "min_p": 0.0,
                "repeat_penalty": 1.0,
                "presence_penalty": 0.0,
                "num_predict": c.max_tokens,
                "num_ctx": self.num_ctx,
                "seed": seed & _SEED_MASK,
                "stop": list(STOP_SEQUENCES),
            },
        }
        start = time.perf_counter()
        reply = self._send(body)
        if reply["prompt_eval_count"] + c.max_tokens > self.num_ctx:
            raise ValueError(
                f"prompt of {reply['prompt_eval_count']} tokens leaves no room for a turn in "
                f"num_ctx={self.num_ctx}"
            )
        text: str = reply["message"]["content"]
        self.calls.append(
            OllamaCall(
                seconds=round(time.perf_counter() - start, 2),
                prompt_tokens=reply["prompt_eval_count"],
                output_tokens=reply["eval_count"],
                stop_reason=reply.get("done_reason", ""),
                text=text,
            )
        )
        return text

    def _send(self, body: dict[str, Any]) -> dict[str, Any]:
        """Resend on dropped connections and server errors (a laptop that slept). A 4xx
        answer, such as an unknown model, will not change, so it is raised at once."""
        for attempt in range(1, _MAX_TRIES + 1):
            try:
                return self._post(self.url + "/api/chat", body)
            except OSError as e:
                refused = isinstance(e, urllib.error.HTTPError) and e.code < 500
                if refused or attempt == _MAX_TRIES:
                    raise
                time.sleep(self.config.retry_wait_s)
        raise AssertionError("unreachable")


class ScriptedBriefingActor:
    """``scripted`` answers the ``n_briefing`` briefing turns, then ``player`` takes over.

    The synthetic env ignores actions during the briefing, so this skips ~90% of the model
    calls. It also means the model writes no notes of its own during the briefing. Holds a
    turn counter: build a new one for every episode.
    """

    def __init__(self, scripted: Actor, player: Actor, n_briefing: int) -> None:
        self.scripted, self.player, self.n_briefing = scripted, player, n_briefing
        self._turn = 0

    def act(self, context: str, tools: list[ToolSpec], sample_seed: int) -> ActorOutput:
        self._turn += 1
        if self._turn <= self.n_briefing:
            return self.scripted.act(context, tools, sample_seed)
        if self._turn == self.n_briefing + 1 and "The briefing is over." not in context:
            raise ValueError("the briefing did not end where n_briefing says")
        return self.player.act(context, tools, sample_seed)
