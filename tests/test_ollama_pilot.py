"""The local Ollama pilot on CPU: a fake server function stands in for the model."""

import importlib.util
import json
import random
import sys
import urllib.error
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from lcomp.actor.base import Actor
from lcomp.actor.mock import MockActor, choose_action, read_beliefs
from lcomp.actor.ollama import OllamaConfig, OllamaEngine, ScriptedBriefingActor
from lcomp.actor.vllm_actor import VLLMActor
from lcomp.core.logio import read_episode_logs
from lcomp.core.tokens import RegexTokenizer
from lcomp.core.types import Action, ItemKind
from lcomp.eval.metrics import episode_items

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/pilots/qwen3_5_9b_2k.yaml"
TOK = RegexTokenizer()


def _reply(text: str, **extra: Any) -> dict[str, Any]:
    return {"message": {"content": text}, "prompt_eval_count": 100, "eval_count": 5, **extra}


class _FakeOllama:
    """Plays the scripted solver through the Ollama chat API."""

    def __init__(self) -> None:
        self.bodies: list[dict[str, Any]] = []

    def __call__(self, url: str, body: dict[str, Any]) -> dict[str, Any]:
        self.bodies.append(body)
        beliefs = read_beliefs(body["messages"][0]["content"])
        action = choose_action(beliefs, random.Random(body["options"]["seed"]))
        return _reply(f"Thought: ok.\nAction: {action}")


def _engine(post: Any, **kw: Any) -> OllamaEngine:
    return OllamaEngine(OllamaConfig(model="m", **kw), num_ctx=4096, post=post)


def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "ollama_pilot_script", ROOT / "scripts/run_ollama_pilot.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses look their module up by name
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ engine


def test_engine_sends_settings_and_a_31_bit_seed() -> None:
    fake = _FakeOllama()
    _engine(fake, temperature=0.7, top_p=0.95).generate("hello", seed=(1 << 62) + 5)
    body = fake.bodies[0]
    assert body["think"] is False and body["truncate"] is False and body["stream"] is False
    opts = body["options"]
    assert opts["seed"] == 5 and opts["num_ctx"] == 4096 and opts["temperature"] == 0.7
    assert opts["presence_penalty"] == 0.0  # the model's packaged default is 1.5


def test_engine_refuses_a_prompt_that_does_not_fit() -> None:
    with pytest.raises(ValueError, match="num_ctx"):
        _engine(lambda u, b: _reply("x", prompt_eval_count=4090)).generate("p", 0)


def test_engine_resends_after_a_dropped_connection_but_not_after_a_refusal() -> None:
    answers: list[Any] = [ConnectionResetError("laptop slept"), _reply("Action: done")]

    def flaky(url: str, body: dict[str, Any]) -> dict[str, Any]:
        a = answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a

    assert _engine(flaky, retry_wait_s=0).generate("p", 0) == "Action: done"

    calls = []

    def missing(url: str, body: dict[str, Any]) -> dict[str, Any]:
        calls.append(1)
        raise urllib.error.HTTPError(url, 404, "model not found", None, None)  # type: ignore[arg-type]

    with pytest.raises(urllib.error.HTTPError):
        _engine(missing, retry_wait_s=0).generate("p", 0)
    assert len(calls) == 1


# ------------------------------------------------------------------ actor


def test_model_is_only_asked_after_the_briefing() -> None:
    fake = _FakeOllama()
    actor = ScriptedBriefingActor(MockActor(TOK), VLLMActor(_engine(fake), TOK), n_briefing=2)
    assert isinstance(actor, Actor)
    goal = "Collect these objects: key.\nThe key is in the attic."
    assert [actor.act(goal, [], 0).action for _ in range(2)] == ["wait", "wait"]
    assert fake.bodies == []
    over = goal + "\nThe briefing is over. You are in the hall."
    assert actor.act(over, [], 0).action == "go attic"
    assert len(fake.bodies) == 1


def test_briefing_boundary_is_checked() -> None:
    actor = ScriptedBriefingActor(MockActor(TOK), MockActor(TOK), n_briefing=0)
    with pytest.raises(ValueError, match="briefing"):
        actor.act("Collect these objects: key.", [], 0)


# ------------------------------------------------------------------ script


def test_pilot_runs_scores_and_resumes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)
    mod, fake = _script(), _FakeOllama()
    cfg = mod.load_pilot(CONFIG).model_copy(update={"out": str(tmp_path), "tasks": (1, 4)})
    lines: list[str] = []
    mod.run_pilot(cfg, post=fake, log=lines.append)

    table = {r.compactor: r for r in mod.scores(cfg)}
    assert list(table) == [
        "features",
        "features_keepmoves",
        "recursive_summary",
        "full",
        "oracle",
        "fifo",
    ]
    assert all(r.games == 2 for r in table.values())
    assert table["oracle"].clean == 2 and table["full"].clean == 2 and table["fifo"].solved == 0

    path = tmp_path / "features-b2048" / "task004-r1.jsonl"
    log = read_episode_logs(path)[0]
    assert log.episode_id.endswith("-r1")  # run 1: other seeds than the Mac pilot (run 0)
    assert log.steps[0].actor_output.text == "Action: wait"
    trace = json.loads(path.with_suffix(".trace.json").read_text("utf-8"))
    assert len(trace) == len(log.steps) - 136

    kept = read_episode_logs(tmp_path / "features_keepmoves-b2048" / "task004-r1.jsonl")[0]
    for ep, may_drop in ((log, True), (kept, False)):
        moves = {
            i.item_id
            for i in episode_items(ep)
            if i.kind is ItemKind.ACTOR_TURN and i.text != "Action: wait"
        }
        dropped = {
            d.item_id for e in ep.compaction_events for d in e.decisions if d.action is Action.DROP
        }
        assert bool(moves & dropped) is may_drop

    before = len(fake.bodies)
    path.unlink()
    mod.run_pilot(cfg, post=fake, log=lines.append)  # only the missing game is replayed
    assert len(fake.bodies) - before == len(trace)
    assert read_episode_logs(path)[0] == log


def test_pilot_stops_before_the_disk_fills(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)
    mod = _script()
    cfg = mod.load_pilot(CONFIG).model_copy(
        update={"out": str(tmp_path), "min_free_disk_gb": 1e9, "tasks": (1,)}
    )
    with pytest.raises(SystemExit, match="disk"):
        mod.run_pilot(cfg, post=_FakeOllama(), log=lambda s: None)


def test_pilot_uses_the_committed_model_and_heldout_games() -> None:
    cfg = _script().load_pilot(CONFIG)
    assert len(cfg.tasks) == 16 and (ROOT / cfg.features_model).is_file()
