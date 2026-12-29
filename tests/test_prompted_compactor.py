"""Prompted compactor with a fake engine on CPU (ROADMAP T2.3)."""

import pytest
from pydantic import ValidationError

from lcomp.actor.mock import MockActor
from lcomp.compactors.base import Compactor
from lcomp.compactors.prompted import COMPACTOR_SEED, PromptedCompactor, parse_actions
from lcomp.core.config import DEFAULT_SYSTEM_PROMPT, CompactorConfig, SyntheticEnvConfig
from lcomp.core.tokens import RegexTokenizer
from lcomp.core.types import Action, ContextItem, ItemKind
from lcomp.envs.synthetic.env import SyntheticEnv
from lcomp.memory.archive import BM25Archive
from lcomp.memory.summarizer import TruncateSummarizer
from lcomp.runner.build import build_compactor
from lcomp.runner.episode import EpisodeSettings, run_episode
from lcomp.runner.replay import iter_replay

TOK = RegexTokenizer()


class _FakeEngine:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[tuple[str, int]] = []

    def generate(self, prompt: str, seed: int) -> str:
        self.calls.append((prompt, seed))
        return self.reply


def _items() -> list[ContextItem]:
    return [
        ContextItem("g", ItemKind.GOAL, "Collect the key.", 0, n_tokens=4, pinned=True),
        ContextItem("a", ItemKind.OBSERVATION, "Rule: never enter the vault.", 1, n_tokens=7),
        ContextItem("b", ItemKind.OBSERVATION, "Rain taps softly.", 2, n_tokens=4),
        ContextItem("c", ItemKind.ACTOR_TURN, "Action: wait", 3, n_tokens=3),
    ]


def test_parse_actions_lenient_and_first_wins() -> None:
    text = "1: KEEP\n[2] - drop\n3) **Archive**\n2: keep\n9: DROP\nnoise"
    assert parse_actions(text, 3) == {1: Action.KEEP, 2: Action.DROP, 3: Action.ARCHIVE}


def test_decide_maps_numbers_to_unpinned_items_and_defaults_keep() -> None:
    engine = _FakeEngine("1: KEEP\n2: DROP")  # nothing for item 3
    c = PromptedCompactor(engine, TOK, item_max_tokens=3)
    ds = c.decide(_items(), "Collect the key.", budget=10)
    assert [(d.item_id, d.action) for d in ds] == [
        ("a", Action.KEEP),
        ("b", Action.DROP),
        ("c", Action.KEEP),
    ]
    assert c.last_parsed == 2


def test_prompt_lists_unpinned_items_truncated_and_seed_fixed() -> None:
    engine = _FakeEngine("")
    PromptedCompactor(engine, TOK, item_max_tokens=3).decide(_items(), "Collect the key.", 10)
    ((prompt, seed),) = engine.calls
    assert seed == COMPACTOR_SEED
    assert "[1] (observation, 7 tokens) Rule: never" in prompt
    assert "[3] (actor_turn, 3 tokens) Action: wait" in prompt
    assert "[4]" not in prompt and "Budget: 10 tokens. Current size: 18 tokens." in prompt


def test_cost_counted_with_compactor_tokenizer() -> None:
    engine = _FakeEngine("1: KEEP\n2: KEEP\n3: DROP")
    c = PromptedCompactor(engine, TOK, item_max_tokens=8)
    c.decide(_items(), "goal", 10)
    prompt = engine.calls[0][0]
    cost = c.last_cost()
    assert cost.calls == 1
    assert cost.input_tokens == TOK.count(prompt)
    assert cost.output_tokens == TOK.count(engine.reply)


def test_conforms_and_offers_recall() -> None:
    c = PromptedCompactor(_FakeEngine(""), TOK, 8)
    assert isinstance(c, Compactor) and c.uses_archive


def test_config_requires_model_with_matching_tokenizer() -> None:
    with pytest.raises(ValidationError):
        CompactorConfig(kind="prompted")
    with pytest.raises(ValidationError):
        CompactorConfig(kind="prompted", model="Qwen/Qwen3-0.6B")
    ok = CompactorConfig(
        kind="prompted",
        model="Qwen/Qwen3-0.6B",
        tokenizer={"kind": "hf", "name": "Qwen/Qwen3-0.6B"},  # type: ignore[arg-type]
    )
    with pytest.raises(ValueError):
        build_compactor(ok, 16, 14)  # no engine
    assert build_compactor(ok, 16, 14, _FakeEngine(""), TOK).name == "prompted"


def test_episode_and_replay_with_prompted_compactor() -> None:
    """Archives every other item; compactor cost reaches the ledger; replay matches."""
    reply = "\n".join(f"{n}: {'ARCHIVE' if n % 2 else 'KEEP'}" for n in range(1, 60))
    settings = EpisodeSettings(140, 60, 6, 2, DEFAULT_SYSTEM_PROMPT, "p", make_archive=BM25Archive)
    env_cfg = SyntheticEnvConfig(n_targets=2, n_fact_updates=2, n_constraints=1, n_rooms=8)
    compactor = PromptedCompactor(_FakeEngine(reply), TOK, 16)
    log = run_episode(
        SyntheticEnv(env_cfg),
        MockActor(TOK),
        compactor,
        TruncateSummarizer(TOK, 4, "v"),
        TOK,
        settings,
        seed=0,
    )
    assert log.compaction_events
    assert log.ledger.compactor.calls == len(log.compaction_events)
    assert log.ledger.compactor.input_tokens == sum(
        e.compactor_cost.input_tokens for e in log.compaction_events
    )
    assert len(list(iter_replay(log, TOK, TruncateSummarizer(TOK, 4, "v"), settings))) == len(
        log.compaction_events
    )
