"""``message_detail`` lengthens briefing messages without changing the task."""

import re

from lcomp.actor.mock import MockActor
from lcomp.compactors.heuristics import FullCompactor
from lcomp.core.config import DEFAULT_SYSTEM_PROMPT, SyntheticEnvConfig
from lcomp.core.tokens import RegexTokenizer
from lcomp.envs.synthetic.env import SyntheticEnv
from lcomp.envs.synthetic.generator import generate
from lcomp.envs.synthetic.vocab import DETAIL, OBJECTS, ROOMS, START_ROOM
from lcomp.memory.summarizer import TruncateSummarizer
from lcomp.runner.episode import EpisodeSettings, run_episode

TOK = RegexTokenizer()
BASE = SyntheticEnvConfig(n_targets=3, n_fact_updates=3, n_constraints=2, n_distractors=12)
DETAILED = BASE.model_copy(update={"message_detail": 4})


def test_detail_keeps_world_and_oracle() -> None:
    for seed in range(30):
        a, b = generate(BASE, seed), generate(DETAILED, seed)
        assert (a.rooms, a.targets, a.forbidden, a.final_rooms, a.traps, a.solution) == (
            b.rooms,
            b.targets,
            b.forbidden,
            b.final_rooms,
            b.traps,
            b.solution,
        )
        for fa, fb in zip(a.briefing, b.briefing, strict=True):
            assert fa.fact_id == fb.fact_id and fa.oracle == fb.oracle
            assert fb.text.startswith(fa.text + " ")  # fact first, padding after
            assert TOK.count(fb.text) > TOK.count(fa.text)


def test_detail_is_deterministic() -> None:
    assert generate(DETAILED, 3) == generate(DETAILED, 3)


def test_detail_sentences_carry_no_task_information() -> None:
    names = {*ROOMS, *OBJECTS, START_ROOM}
    for sentence in DETAIL:
        words = set(re.findall(r"[a-z]+", sentence.lower()))
        assert not words & names, sentence
        assert "never enter" not in sentence and "moved" not in sentence


def test_mock_actor_still_solves_detailed_tasks_with_full_context() -> None:
    settings = EpisodeSettings(10_000, 80, 6, 2, DEFAULT_SYSTEM_PROMPT, "detail")
    for seed in range(20):
        log = run_episode(
            SyntheticEnv(DETAILED),
            MockActor(TOK),
            FullCompactor(),
            TruncateSummarizer(TOK, 8, "v1"),
            TOK,
            settings,
            seed,
        )
        assert log.outcome is not None
        assert log.outcome.success and not log.outcome.constraint_violations
