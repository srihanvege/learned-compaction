"""Play held-out synthetic games with a real model served by a local Ollama.

    uv run python scripts/run_ollama_pilot.py configs/pilots/qwen3_5_9b_2k.yaml
    uv run python scripts/run_ollama_pilot.py configs/pilots/qwen3_5_9b_2k.yaml --scores

Runs from the repo root on Windows, macOS and Linux. Starts its own Ollama server, saves
each game as it finishes, and resumes when rerun. ``--scores`` prints the table so far and
runs nothing. Layout: <out>/<compactor>-<setting>/task<index>-r<run>.{jsonl,trace.json}.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from collections.abc import Callable, Iterator
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

from lcomp.actor.mock import MockActor
from lcomp.actor.ollama import OllamaConfig, OllamaEngine, Post, ScriptedBriefingActor, http_post
from lcomp.actor.vllm_actor import VLLMActor
from lcomp.compactors.keep_moves import SUFFIX, KeepMovesCompactor
from lcomp.core.config import ExperimentConfig, load_sweep
from lcomp.core.logio import read_episode_logs, write_episode_logs, write_text_atomic
from lcomp.core.tokens import make_tokenizer
from lcomp.memory.summarizer import make_summarizer
from lcomp.runner.build import Runtime, configured_compactor, run_configured_episode
from lcomp.runner.sweep import cells, filter_full_config


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class NumCtx(_Strict):
    budgeted: int
    full: int


class ServerConfig(_Strict):
    port: int
    env: dict[str, str]


class PilotConfig(_Strict):
    name: str
    sweep: str
    features_model: str
    tasks: tuple[int, ...]
    run: int
    out: str
    order: tuple[tuple[str, ...], ...]
    min_free_disk_gb: float
    num_ctx: NumCtx
    actor: OllamaConfig
    server: ServerConfig


@dataclasses.dataclass(frozen=True)
class Score:
    compactor: str
    games: int
    solved: int
    clean: int  # solved with no rule broken
    violations: int


def load_pilot(path: Path) -> PilotConfig:
    return PilotConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def _experiments(cfg: PilotConfig) -> dict[str, ExperimentConfig]:
    """One experiment per compactor, recording the real actor. ``model_copy`` skips the
    check that a real actor counts tokens with its own tokenizer: here the budget stays in
    the regex tokens of the scripted runs on purpose."""
    sweep = load_sweep(Path(cfg.sweep))
    found = {c.compactor: c.config for c in cells(sweep)} | {"full": filter_full_config(sweep)}
    out = {}
    for name in (n for group in cfg.order for n in group):
        exp = found[name.removesuffix(SUFFIX)]
        actor = exp.actor.model_copy(
            update={
                "kind": "vllm",
                "model": f"ollama/{cfg.actor.model}",
                "temperature": cfg.actor.temperature,
                "top_p": cfg.actor.top_p,
                "max_tokens": cfg.actor.max_tokens,
                "max_model_len": _num_ctx(cfg, name),
                "chat_template_kwargs": {"enable_thinking": cfg.actor.think},
            }
        )
        compactor = exp.compactor
        if compactor.kind == "features":
            compactor = compactor.model_copy(update={"model": cfg.features_model})
        out[name] = exp.model_copy(
            update={"name": f"{cfg.name}-{name}", "actor": actor, "compactor": compactor}
        )
    return out


def _num_ctx(cfg: PilotConfig, compactor: str) -> int:
    return cfg.num_ctx.full if compactor == "full" else cfg.num_ctx.budgeted


def _cell(cfg: PilotConfig, compactor: str, exp: ExperimentConfig) -> Path:
    return Path(cfg.out) / f"{compactor}-b{exp.budget}"


def run_pilot(
    cfg: PilotConfig, post: Post | None = None, log: Callable[[str], None] = print
) -> None:
    exps = _experiments(cfg)
    base = next(iter(exps.values()))
    tokenizer = make_tokenizer(base.tokenizer)
    summarizer = make_summarizer(base.memory.summarizer, tokenizer)
    Path(cfg.out).mkdir(parents=True, exist_ok=True)
    for group in cfg.order:
        for index in cfg.tasks:
            for name in group:
                exp = exps[name]
                path = _cell(cfg, name, exp) / f"task{index:03d}-r{cfg.run}.jsonl"
                if path.exists():
                    continue
                free = shutil.disk_usage(cfg.out).free / 1e9
                if free < cfg.min_free_disk_gb:
                    raise SystemExit(f"stopped: only {free:.1f} GB of disk space is free")
                url = f"http://127.0.0.1:{cfg.server.port}"
                engine = OllamaEngine(cfg.actor, _num_ctx(cfg, name), url, post)
                actor = ScriptedBriefingActor(
                    MockActor(tokenizer), VLLMActor(engine, tokenizer), exp.env.briefing_length
                )
                start = time.perf_counter()
                runtime = Runtime(tokenizer, actor, summarizer)
                compactor = configured_compactor(exp, runtime)
                if name.endswith(SUFFIX):
                    compactor = KeepMovesCompactor(compactor)
                episode = run_configured_episode(
                    exp, index, runtime, run=cfg.run, compactor=compactor
                )
                trace = json.dumps([dataclasses.asdict(c) for c in engine.calls], indent=1)
                write_text_atomic(path.with_suffix(".trace.json"), trace)
                write_episode_logs(path, [episode])  # last: its presence marks the game done
                dump = yaml.safe_dump(exp.model_dump(mode="json"), sort_keys=True)
                write_text_atomic(path.parent / "config.yaml", dump)
                assert episode.outcome is not None
                log(
                    f"game {index:3d}  {name:18s} solved={episode.outcome.success!s:5} "
                    f"rules_broken={len(episode.outcome.constraint_violations)} "
                    f"turns={len(engine.calls)} {time.perf_counter() - start:.0f}s"
                )


def scores(cfg: PilotConfig) -> list[Score]:
    out = []
    for name, exp in _experiments(cfg).items():
        paths = sorted(_cell(cfg, name, exp).glob(f"task*-r{cfg.run}.jsonl"))
        done = [o for p in paths if (o := read_episode_logs(p)[0].outcome) is not None]
        broken = [len(o.constraint_violations) for o in done]
        clean = sum(o.success and not b for o, b in zip(done, broken, strict=True))
        out.append(Score(name, len(done), sum(o.success for o in done), clean, sum(broken)))
    return out


def print_scores(cfg: PilotConfig) -> None:
    print(f"\n{'compactor':18s} games  solved  no rule broken  rules broken")
    for s in scores(cfg):
        print(f"{s.compactor:18s} {s.games:5d}  {s.solved:6d}  {s.clean:14d}  {s.violations:12d}")


# ------------------------------------------------------------------ server


def _is_up(url: str) -> bool:
    try:
        with urllib.request.urlopen(url + "/api/version", timeout=3):
            return True
    except OSError:
        return False


@contextlib.contextmanager
def ollama_server(cfg: PilotConfig) -> Iterator[None]:
    """A private Ollama with the pilot's settings, stopped at the end. A server already on
    the port is used as it is and left running."""
    url = f"http://127.0.0.1:{cfg.server.port}"
    if _is_up(url):
        print(f"using the Ollama server already at {url}")
        yield
        return
    exe = shutil.which("ollama")
    if exe is None:
        raise SystemExit("Ollama is not installed (or not on PATH): https://ollama.com/download")
    env = {**os.environ, **cfg.server.env, "OLLAMA_HOST": f"127.0.0.1:{cfg.server.port}"}
    log_path = Path(cfg.out) / "ollama-server.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("ab") as log_file:
        proc = subprocess.Popen([exe, "serve"], env=env, stdout=log_file, stderr=log_file)
        try:
            for _ in range(60):
                if _is_up(url):
                    break
                if proc.poll() is not None:
                    raise SystemExit(f"the Ollama server stopped at once; see {log_path}")
                time.sleep(1)
            else:
                raise SystemExit(f"the Ollama server did not start; see {log_path}")
            yield
        finally:
            with contextlib.suppress(OSError):  # unload first, so no model process is left over
                http_post(60)(url + "/api/generate", {"model": cfg.actor.model, "keep_alive": 0})
            proc.terminate()
            proc.wait(timeout=30)


def _require_model(cfg: PilotConfig) -> None:
    url = f"http://127.0.0.1:{cfg.server.port}/api/tags"
    with urllib.request.urlopen(url, timeout=30) as r:
        have = {m["name"] for m in json.load(r)["models"]}
    if cfg.actor.model not in have:
        raise SystemExit(f"model not downloaded yet; run: ollama pull {cfg.actor.model}")


def keep_awake() -> None:
    """Stop idle sleep while this process lives. Closing a laptop lid still sleeps."""
    if sys.platform == "win32":
        import ctypes

        es_continuous, es_system_required = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | es_system_required)
    elif sys.platform == "darwin":
        subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("config", type=Path)
    p.add_argument("--scores", action="store_true", help="print the table so far and exit")
    args = p.parse_args()
    cfg = load_pilot(args.config)
    if not args.scores:
        keep_awake()
        with ollama_server(cfg):
            _require_model(cfg)
            run_pilot(cfg, log=lambda s: print(s, flush=True))
    print_scores(cfg)


if __name__ == "__main__":
    main()
